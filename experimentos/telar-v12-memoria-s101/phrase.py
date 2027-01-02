import struct, math
import numpy as np

BASE_P = 31337
MASK35 = (1 << 35) - 1
POSBITS = 29
POSMASK = (1 << POSBITS) - 1


class PhraseIndex:
    def __init__(self, idx_path, corpus_path='/home/ubuntu/pg_cache/shard_0_tokens.uint16', nrows=500000, load_keys=True):
        with open(idx_path, 'rb') as f:
            head = f.read(24)
        if not head[:8].startswith(b'PHIDX01'):
            raise ValueError('bad phrase index magic')
        version, nr, order, nkeys = struct.unpack('<4I', head[8:24])
        self.nrows = nr
        self.nkeys = nkeys
        if load_keys:
            self.keys = np.fromfile(idx_path, dtype='<u8', offset=24, count=nkeys)
        else:
            self.keys = np.memmap(idx_path, dtype='<u8', mode='r', offset=24, shape=(nkeys,))
        self.corpus = np.memmap(corpus_path, dtype='<u2', mode='r', shape=(nrows * 1001,))
        # warm page cache optional not here

    def lookup_batch(self, ids_np, cap=96, max_len=32, topk=8):
        # ids_np: [B,T] int64 numpy
        B, T = ids_np.shape
        N = B * T
        pad = np.ones((B, 3), dtype=np.int64)
        ext = np.concatenate([pad, ids_np], axis=1)
        # win[b,t] = tokens at positions t-3..t (with left eos padding)
        win = np.lib.stride_tricks.sliding_window_view(ext, 4, axis=1)  # B,T,4
        valid = (win != 1).all(axis=-1)
        h = np.zeros((B, T), dtype=np.uint64)
        for q in range(4):
            h = (h * np.uint64(BASE_P) + (win[..., q].astype(np.uint64) + np.uint64(1))) & np.uint64(MASK35)
        flat_valid = valid.reshape(-1)
        qpos = np.flatnonzero(flat_valid)
        out = dict(
            valid=flat_valid,
            best_len=np.zeros(N, dtype=np.int16),
            nmatches=np.zeros(N, dtype=np.int32),
            top_tokens=np.full((N, topk), -1, dtype=np.int32),
            top_counts=np.zeros((N, topk), dtype=np.int32),
        )
        if qpos.size == 0:
            return out
        hq = h.reshape(-1)[qpos]
        LO = (hq << np.uint64(POSBITS)).astype(np.uint64)
        HI = ((hq + np.uint64(1)) << np.uint64(POSBITS)).astype(np.uint64)
        lo = np.searchsorted(self.keys, LO, side='left').astype(np.int64)
        hi = np.searchsorted(self.keys, HI, side='left').astype(np.int64)
        lens = np.minimum(hi - lo, cap)
        hasc = lens > 0
        if not hasc.any():
            return out
        qsel = np.flatnonzero(hasc)
        oq = qpos[qsel]
        ln = lens[qsel].astype(np.int64)
        lo = lo[qsel]
        tot = int(ln.sum())
        rep = np.repeat(np.arange(len(oq), dtype=np.int64), ln)
        cum = np.cumsum(ln) - ln
        within = np.arange(tot, dtype=np.int64) - np.repeat(cum, ln)
        key_idx = lo[rep] + within
        cand_pos = (self.keys[key_idx] & np.uint64(POSMASK)).astype(np.int64)
        # query tokens context backwards; build qpad for needed b,t
        b_idx = oq // T
        t_idx = oq % T
        # expanded per candidate query flat pos -> b,t
        eb = b_idx[rep]
        et = t_idx[rep]
        # padded left 32 tokens of ids for query, with EOS=1
        qpad = np.ones((B, T + max_len), dtype=np.int64)
        qpad[:, max_len:] = ids_np
        cand_row_start = (cand_pos // 1001) * 1001
        L = np.zeros(tot, dtype=np.int32)
        active = np.ones(tot, dtype=bool)
        corp = self.corpus
        for k in range(max_len):
            if not active.any():
                break
            act = np.flatnonzero(active)
            # query token at et - k -> qpad index max_len+et-k
            qcol = max_len + et[act] - k
            qvalid = qcol >= 0
            qcols = np.clip(qcol, 0, qpad.shape[1] - 1)
            qtok = qpad[eb[act], qcols]
            qok = qvalid & (qtok != 1)
            ccol = cand_pos[act] - 1 - k
            cok = (ccol >= cand_row_start[act])
            ccols = np.clip(ccol, 0, corp.shape[0] - 1)
            ctok = corp[ccols].astype(np.int64)
            cok = cok & (ctok != 1)
            eq = qok & cok & (qtok == ctok)
            L[act[eq]] += 1
            active[act[~eq]] = False
        keep = L >= 4
        if not keep.any():
            return out
        rep2 = rep[keep]
        Lk = L[keep]
        pos_k = cand_pos[keep]
        next_tok = corp[pos_k].astype(np.int64)
        Lmax = np.zeros(len(oq), dtype=np.int16)
        np.maximum.at(Lmax, rep2, Lk)
        sel2 = Lk == Lmax[rep2]
        rep3 = rep2[sel2]
        tok3 = next_tok[sel2]
        Lm = Lmax
        # count token occurrences per query
        comp = rep3.astype(np.int64) * 16384 + tok3
        uniq, cnts = np.unique(comp, return_counts=True)
        uq = (uniq // 16384).astype(np.int64)
        utok = (uniq % 16384).astype(np.int64)
        # sort by query asc, count desc
        order = np.lexsort((-cnts, uq))
        uq = uq[order]; utok = utok[order]; cnts = cnts[order]
        # rank within query
        starts = np.searchsorted(uq, np.arange(len(oq) + 1))
        rank = np.arange(len(uq)) - starts[uq]
        nmatches = np.bincount(rep3, minlength=len(oq)).astype(np.int32)
        orig = qpos[qsel]
        out['best_len'][orig] = Lm
        out['nmatches'][orig] = nmatches
        keeprk = rank < topk
        o3 = orig[uq[keeprk]]
        rk = rank[keeprk]
        out['top_tokens'][o3, rk] = utok[keeprk].astype(np.int32)
        out['top_counts'][o3, rk] = cnts[keeprk].astype(np.int32)
        return out


import torch
import torch.nn as nn


class PhraseGate(nn.Module):
    def __init__(self, in_feat=10, hid=32):
        super().__init__()
        self.fc1 = nn.Linear(in_feat, hid)
        self.fc2 = nn.Linear(hid, 1)
        with torch.no_grad():
            nn.init.zeros_(self.fc2.weight)
            self.fc2.bias.fill_(-5.0)

    def forward(self, feat):
        return torch.sigmoid(self.fc2(torch.nn.functional.silu(self.fc1(feat))).squeeze(-1))


def prepare_phrase_data(pi, ids_np, core_lp, topk=8):
    # ids_np [B,T] int64; core_lp [B,T,V] torch tensor log probs (before memory/phrase mixing)
    import numpy as np, torch, torch.nn.functional as F
    B, T = ids_np.shape
    N = B * T
    res = pi.lookup_batch(ids_np, topk=topk)
    best_len = res['best_len'].astype(np.int32)
    nmatches = res['nmatches'].astype(np.float32)
    top_tokens = res['top_tokens'].astype(np.int64)
    top_counts = res['top_counts'].astype(np.float32)
    present_np = best_len >= 4
    # token log-probs of input tokens (conditional on previous tokens)
    tok_lp = torch.zeros((B, T), dtype=torch.float32, device=core_lp.device)
    if T > 1:
        ids_t = torch.from_numpy(ids_np[:, 1:]).to(core_lp.device)
        tok_lp[:, 1:] = core_lp[:, :-1].gather(-1, ids_t.unsqueeze(-1)).squeeze(-1).float()
    cum = torch.zeros((B, T + 1), dtype=torch.float32, device=core_lp.device)
    cum[:, 1:] = torch.cumsum(tok_lp, dim=1)
    b_idx = torch.arange(B, device=core_lp.device).repeat_interleave(T)
    t_idx = torch.arange(T, device=core_lp.device).repeat(B)
    L_t = torch.from_numpy(np.where(present_np, best_len, 1)).clamp_min(1).to(core_lp.device)
    end = t_idx + 1
    start = (end - L_t).clamp_min(0)
    sum_lp = cum[b_idx, end] - cum[b_idx, start]
    mean_lp = sum_lp / L_t.float()
    present = torch.from_numpy(present_np).to(core_lp.device)
    best = torch.from_numpy(best_len.astype(np.float32)).to(core_lp.device)
    nm = torch.from_numpy(nmatches).to(core_lp.device)
    tt = torch.from_numpy(top_tokens).to(core_lp.device)
    tc = torch.from_numpy(top_counts).to(core_lp.device)
    valid_tok = tt >= 0
    top1_cnt = torch.where(valid_tok[:, 0], tc[:, 0], torch.zeros_like(tc[:, 0]))
    top1_ratio = top1_cnt / nm.clamp_min(1.0)
    sum_top = (tc * valid_tok.float()).sum(-1)
    coverage = sum_top / nm.clamp_min(1.0)
    nuniq = valid_tok.float().sum(-1) / float(topk)
    mlp = mean_lp.clamp(-10.0, 0.0) / 10.0
    geom = torch.exp(mean_lp.clamp(-10.0, 0.0))
    posfrac = t_idx.float() / max(1, T - 1)
    feats = torch.stack([
        present.float(),
        best / 32.0,
        torch.log1p(best) / np.log(33.0),
        torch.log1p(nm) / np.log(97.0),
        present.float() * top1_ratio,
        present.float() * coverage,
        present.float() * nuniq,
        mlp,
        geom,
        posfrac,
    ], dim=-1)
    missing = torch.where(present, (1.0 - coverage).clamp(0.0, 1.0), torch.ones_like(coverage))
    return dict(
        feats=feats, present=present, best=best, nmatches=nm,
        top_tokens=tt, top_counts=tc, coverage=coverage, missing=missing,
        prefix_mean=mean_lp,
    )
