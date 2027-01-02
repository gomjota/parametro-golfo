import math
import os, struct, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_HASH = 31337
MASK48 = (1 << 48) - 1
ORDERS = (3, 4, 5, 6, 7)


class OrderTable:
    def __init__(self, path, device='cpu'):
        self.path = path
        mm = np.memmap(path, mode='r', dtype=np.uint8)
        magic = bytes(mm[:8])
        if not magic.startswith(b'NGMEM01'):
            raise ValueError(f'bad magic in {path}: {magic}')
        version, order, minc, nrows, nctx, nentries = struct.unpack('<6I', mm[8:32])
        self.version, self.order, self.minc, self.nrows = version, order, minc, nrows
        self.nctx, self.nentries = nctx, nentries
        off = 32
        hashes = np.frombuffer(mm[off:off + 8 * nctx], dtype='<u8').copy(); off += 8 * nctx
        Bs = np.frombuffer(mm[off:off + 4 * nctx], dtype='<u4').copy(); off += 4 * nctx
        offs = np.frombuffer(mm[off:off + 4 * (nctx + 1)], dtype='<u4').copy(); off += 4 * (nctx + 1)
        etoks = np.frombuffer(mm[off:off + 2 * nentries], dtype='<u2').copy(); off += 2 * nentries
        if nentries % 2:
            off += 2
        ecnts = np.frombuffer(mm[off:off + 4 * nentries], dtype='<u4').copy(); off += 4 * nentries
        if nctx > 0:
            S = np.add.reduceat(ecnts.astype(np.uint64), offs[:-1].astype(np.int64))
            S = np.minimum(S, np.uint64(0xffffffff)).astype(np.uint32)
        else:
            S = np.zeros(0, dtype=np.uint32)
        self.hashes = torch.from_numpy(hashes).to(device=device, dtype=torch.int64)
        self.B = torch.from_numpy(Bs).to(device=device, dtype=torch.int64)
        self.S = torch.from_numpy(S).to(device=device, dtype=torch.int64)
        self.offs = torch.from_numpy(offs).to(device=device, dtype=torch.int64)
        self.etoks = torch.from_numpy(etoks).to(device=device, dtype=torch.int64)
        self.ecnts = torch.from_numpy(ecnts).to(device=device, dtype=torch.int64)
        del mm


class NgramMemory:
    def __init__(self, table_dir, device='cpu', orders=ORDERS):
        self.device = torch.device(device)
        self.orders = tuple(orders)
        self.tables = {}
        for order in self.orders:
            path = os.path.join(table_dir, f'order{order}.bin')
            if os.path.exists(path):
                self.tables[order] = OrderTable(path, device=self.device)
        self.base = BASE_HASH
        self.mask48 = MASK48

    def context_hashes(self, ids_t, order):
        # ids_t [B,T] long. Context is last `order` input tokens ending at t,
        # invalid if fewer than order tokens or any EOS in window.
        B, T = ids_t.shape
        dev = ids_t.device
        h = torch.zeros((B, T), dtype=torch.int64, device=dev)
        valid = torch.ones((B, T), dtype=torch.bool, device=dev)
        if T < order:
            return h, torch.zeros_like(valid)
        idx = torch.arange(T, device=dev)
        valid &= (idx >= order - 1)[None, :]
        eos = self.eos_token_id if hasattr(self, 'eos_token_id') else 1
        for q in range(order):
            shift = order - 1 - q  # token at t-shift
            if shift > 0:
                tok = torch.zeros_like(ids_t)
                tok[:, shift:] = ids_t[:, :-shift]
            else:
                tok = ids_t
            valid &= (tok != eos)
            h = ((h * self.base) + (tok + 1)) & self.mask48
        return h, valid

    def lookup_ids(self, ids_t, eos_token_id=1):
        self.eos_token_id = eos_token_id
        B, T = ids_t.shape
        N = B * T
        ids_flat = ids_t.reshape(N)
        out = []
        for order in self.orders:
            h, valid = self.context_hashes(ids_t, order)
            hf = h.reshape(-1)
            vf = valid.reshape(-1)
            tab = self.tables[order]
            if tab.nctx == 0:
                cidx = torch.full((N,), -1, dtype=torch.int64, device=ids_t.device)
            else:
                pos = torch.searchsorted(tab.hashes, hf)
                pos_c = pos.clamp(max=tab.nctx - 1)
                ok = vf & (pos < tab.nctx) & (tab.hashes[pos_c] == hf)
                cidx = torch.where(ok, pos_c, torch.full_like(pos_c, -1))
            present = cidx >= 0
            Bv = torch.zeros(N, dtype=torch.int64, device=ids_t.device)
            Sv = torch.zeros(N, dtype=torch.int64, device=ids_t.device)
            if present.any():
                ci = cidx[present]
                Bv[present] = tab.B[ci]
                Sv[present] = tab.S[ci]
            out.append(dict(order=order, cidx=cidx, present=present, B=Bv, S=Sv, tab=tab))
        return out, N

    def target_counts(self, lookups, y_flat):
        # y_flat [N] long; returns float tensor [N, len(lookups)] with A_c(y)
        dev = y_flat.device
        N = y_flat.numel()
        A = torch.zeros((N, len(lookups)), dtype=torch.float32, device=dev)
        for oi, L in enumerate(lookups):
            cidx = L['cidx']; present = L['present']; tab = L['tab']
            if not present.any():
                continue
            vp = torch.nonzero(present, as_tuple=False).squeeze(1)
            ci = cidx[vp]
            starts = tab.offs[ci]
            ends = tab.offs[ci + 1]
            lens = ends - starts
            E = int(lens.sum().item())
            if E == 0:
                continue
            flat_pos = torch.repeat_interleave(vp, lens)
            starts_rep = torch.repeat_interleave(starts, lens)
            cum = torch.cumsum(lens, 0) - lens
            within = torch.arange(E, device=dev) - torch.repeat_interleave(cum, lens)
            eidx = starts_rep + within
            toks = tab.etoks[eidx]
            match = (toks == y_flat[flat_pos])
            if match.any():
                vals = tab.ecnts[eidx[match]].float()
                idxs = flat_pos[match]
                # sum in case of duplicate tokens (should not happen)
                A[:, oi].index_add_(0, idxs, vals)
        return A

    def entry_terms(self, lookups, gate_w, coef):
        # returns per order (positions, tokens, values) sparse mixture terms
        terms = []
        for oi, L in enumerate(lookups):
            cidx = L['cidx']; present = L['present']; tab = L['tab']
            if not present.any():
                terms.append(None)
                continue
            vp = torch.nonzero(present, as_tuple=False).squeeze(1)
            ci = cidx[vp]
            starts = tab.offs[ci]
            ends = tab.offs[ci + 1]
            lens = ends - starts
            E = int(lens.sum().item())
            if E == 0:
                terms.append(None)
                continue
            flat_pos = torch.repeat_interleave(vp, lens)
            starts_rep = torch.repeat_interleave(starts, lens)
            cum = torch.cumsum(lens, 0) - lens
            within = torch.arange(E, device=flat_pos.device) - torch.repeat_interleave(cum, lens)
            eidx = starts_rep + within
            toks = tab.etoks[eidx]
            w = gate_w[flat_pos, 1 + oi]
            vals = w * (tab.ecnts[eidx].float() / tab.B[cidx[flat_pos]].float().clamp_min(1.0))
            terms.append((flat_pos, toks, vals))
        return terms


class NgramGate(nn.Module):
    def __init__(self, hidden=512, n_branches=11, n_orders=5, n_feat=1 + 3 * 5, hid=64):
        super().__init__()
        self.lin = nn.Linear(hidden + n_branches, 1 + n_orders, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(n_feat, hid),
            nn.SiLU(),
            nn.Linear(hid, 1 + n_orders),
        )
        self.n_orders = n_orders
        with torch.no_grad():
            nn.init.zeros_(self.lin.weight)
            nn.init.zeros_(self.mlp[0].weight); nn.init.zeros_(self.mlp[0].bias)
            nn.init.zeros_(self.mlp[2].weight)
            self.mlp[2].bias.zero_()
            self.mlp[2].bias[0] = 2.0
            self.mlp[2].bias[1:] = -2.0

    def features(self, lookups, N, pos_flat):
        dev = pos_flat.device
        feats = [torch.log1p(pos_flat.float()).unsqueeze(-1)]
        for L in lookups:
            present = L['present'].float().unsqueeze(-1)
            Bv = L['B'].float().unsqueeze(-1)
            Sv = L['S'].float().unsqueeze(-1)
            ratio = Sv / Bv.clamp_min(1.0)
            feats.append(present)
            feats.append(present * torch.log1p(Bv))
            feats.append(present * ratio)
        return torch.cat(feats, dim=-1)

    def forward(self, x_flat, mix_flat, lookups, pos_flat):
        N = x_flat.shape[0]
        feats = self.features(lookups, N, pos_flat)
        logits = self.lin(torch.cat([x_flat, mix_flat], dim=-1)) + self.mlp(feats)
        mask = torch.zeros_like(logits, dtype=torch.bool)
        for oi, L in enumerate(lookups):
            mask[:, 1 + oi] = ~L['present']
        logits = logits.masked_fill(mask, float('-inf'))
        w = logits.softmax(dim=-1)
        return w, feats


def gate_weights_cached(gate, x_flat, mix_flat, feats, present):
    logits = gate.lin(torch.cat([x_flat, mix_flat], dim=-1)) + gate.mlp(feats)
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[:, 1:] = ~present
    logits = logits.masked_fill(mask, float('-inf'))
    return logits.softmax(dim=-1)


def mixture_coef(w, present, B, S):
    coef = w[:, 0].clone()
    for i in range(w.shape[1] - 1):
        ratio = S[:, i].float() / B[:, i].float().clamp_min(1.0)
        coef = coef + w[:, 1 + i] * present[:, i].float() * (1.0 - ratio)
    return coef


def mixture_target_prob(w, present, B, S, pnet_y, Ay):
    coef = mixture_coef(w, present, B, S)
    p = pnet_y * coef
    for i in range(w.shape[1] - 1):
        add = w[:, 1 + i] * (Ay[:, i] / B[:, i].float().clamp_min(1.0)) * present[:, i].float()
        p = p + add
    return p, coef


def build_cached_feats(pos_flat, lookups):
    dev = pos_flat.device
    feats = [torch.log1p(pos_flat.float()).unsqueeze(-1)]
    present = torch.stack([L['present'] for L in lookups], dim=-1)
    B = torch.stack([L['B'] for L in lookups], dim=-1)
    S = torch.stack([L['S'] for L in lookups], dim=-1)
    for i in range(len(lookups)):
        pr = present[:, i].float().unsqueeze(-1)
        feats.append(pr)
        feats.append(pr * torch.log1p(B[:, i].float().unsqueeze(-1)))
        feats.append(pr * (S[:, i].float() / B[:, i].float().clamp_min(1.0)).unsqueeze(-1))
    return torch.cat(feats, dim=-1), present, B, S


def phrase_target_prob(pbase, alpha, top_tokens, top_counts, nmatches, missing, y_flat):
    valid = top_tokens >= 0
    match = valid & (top_tokens == y_flat[:, None])
    ph_y = (top_counts * match.float()).sum(-1) / nmatches.clamp_min(1.0)
    return pbase * (1.0 - alpha + alpha * missing) + alpha * ph_y


def apply_mixture_logprobs(logprobs, gate, x_aux, mix_probs, ids_t, mem, eos_token_id=1, chunk=2048, phrase_pack=None, bpe=None):
    B, T, V = logprobs.shape
    N = B * T
    dev = logprobs.device
    lookups, _ = mem.lookup_ids(ids_t, eos_token_id=eos_token_id)
    pos = torch.arange(T, device=dev).repeat(B).to(dev)
    x_flat = x_aux.reshape(N, -1).float()
    mix_flat = mix_probs.reshape(N, -1).float()
    w, feats = gate(x_flat, mix_flat, lookups, pos)
    present = torch.stack([L['present'] for L in lookups], dim=-1)
    Bs = torch.stack([L['B'] for L in lookups], dim=-1)
    Ss = torch.stack([L['S'] for L in lookups], dim=-1)
    coef = mixture_coef(w, present, Bs, Ss)
    terms = mem.entry_terms(lookups, w, coef)
    lp_flat = logprobs.view(N, V)
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        p = lp_flat[s:e].float().exp() * coef[s:e, None]
        for term in terms:
            if term is None:
                continue
            tpos, ttok, tval = term
            m = (tpos >= s) & (tpos < e)
            if m.any():
                local = (tpos[m] - s) * V + ttok[m]
                p.view(-1).index_add_(0, local, tval[m])
        if phrase_pack is not None:
            alpha, top_tokens, top_counts, nmatches, missing = phrase_pack
            al = alpha[s:e]
            mi = missing[s:e]
            nm = nmatches[s:e]
            fac = 1.0 - al + al * mi
            p = p * fac[:, None]
            tt = top_tokens[s:e]
            tc = top_counts[s:e]
            valid = tt >= 0
            vals = al[:, None] * (tc / nm.clamp_min(1.0)[:, None])
            rows = torch.arange(e - s, device=logprobs.device)[:, None].expand_as(tt)
            flat = (rows * V + tt.clamp_min(0)).reshape(-1)
            mask = valid.reshape(-1)
            if mask.any():
                p.view(-1).index_add_(0, flat[mask], vals.reshape(-1)[mask])
        lp_flat[s:e].copy_(p.clamp_min(1e-30).log())
    if bpe is not None:
        apply_bpe_bad(lp_flat, ids_t.reshape(-1), bpe, chunk=chunk)
    return logprobs


class BpeBadPairs:
    def __init__(self, path, device='cuda'):
        self.device = torch.device(device)
        with open(path, 'rb') as f:
            head = f.read(20)
            if not head[:8].startswith(b'BPEBAD01'):
                raise ValueError('bad bpe file')
            ver, V, P = struct.unpack('<3I', head[8:20])
            import numpy as np
            offs = np.frombuffer(f.read(4 * (V + 1)), dtype='<u4').copy()
            bad = np.frombuffer(f.read(2 * P), dtype='<u2').copy()
        self.V = V
        self.offs = torch.from_numpy(offs).to(self.device, dtype=torch.int64)
        self.bad = torch.from_numpy(bad).to(self.device, dtype=torch.int64)

    def entries(self, prev_flat):
        N = prev_flat.numel()
        lens = self.offs[prev_flat + 1] - self.offs[prev_flat]
        E = int(lens.sum().item())
        if E == 0:
            return None, None
        pos = torch.repeat_interleave(torch.arange(N, device=prev_flat.device), lens)
        starts = torch.repeat_interleave(self.offs[prev_flat], lens)
        cum = torch.cumsum(lens, 0) - lens
        within = torch.arange(E, device=prev_flat.device) - torch.repeat_interleave(cum, lens)
        tok = self.bad[starts + within]
        return pos, tok


def apply_bpe_bad(logprobs, ids_flat, bpe, penalty=math.exp(-7.0), chunk=2048):
    V = logprobs.shape[-1]
    N = logprobs.shape[0]
    if bpe is None:
        return logprobs
    pos, tok = bpe.entries(ids_flat)
    if pos is None:
        return logprobs
    lp_flat = logprobs.view(N, V)
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        m = (pos >= s) & (pos < e)
        if not m.any():
            continue
        p = lp_flat[s:e].exp()
        lp = pos[m] - s
        tk = tok[m]
        pv = p[lp, tk]
        corr = torch.zeros(e - s, device=logprobs.device, dtype=pv.dtype)
        corr.index_add_(0, lp, pv * (penalty - 1.0))
        p[lp, tk] = pv * penalty
        lp_flat[s:e].copy_((p.clamp_min(1e-30).log() - torch.log1p(corr)[:, None]))
    return logprobs
