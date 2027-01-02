"""Faro v6: low-active fine-grained MoE 1.9B-token Minigolfo candidate.

Distinct from the public top entries while reusing attributed public ideas:
14L x d=320 decoupled attention (Q=256/KV=128), MoE-48 top-3 + gated shared,
Spline-KAN7, ROSA at layer 0 and mid-depth, U-Net per-channel skips, Canon-ABCD,
GatedV, Delta-Block residuals, and an original wide shared lexical memory
(8 coprime ByteLevel/UTF-8 tables, 96 channels) read with matched-filter
collision gates, low-rank context gates, OSR-separated unigram/n-gram streams
and PLE rank-32/16 at every layer.  Output is an 11-branch adaptive mixture:
generative + 4-head multilinear pointer + 4 discounted exact suffixes +
5-6gram/skip + canonical suffix branch, routed with 14 exact statistics.

Nothing here is uploaded automatically.
"""
from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class TelarConfig(PretrainedConfig):
    model_type = "telar"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 320,
        num_hidden_layers: int = 14,
        intermediate_size: int = 1216,
        attn_dim: int = 256,
        head_dim: int = 64,
        num_kv_heads: int = 2,
        ffn_act: str = "splinekan7",
        attn_res: str = "delta_block",
        attn_res_block_layers: int = 4,
        depth_route_dim: int = 80,
        gated_v: bool = True,
        rope_dim: int = 64,
        canon_conv: bool = True,
        canon_mode: str = "abcd",
        xsa: bool = True,
        gated: bool = True,
        value_residual: bool = True,
        intra_doc_mask: bool = True,
        lag2: bool = True,
        esc_mix: bool = True,
        unet_skips: bool = True,
        unet_per_channel: bool = True,
        rosa_layer0: bool = True,
        rosa_max_order: int = 6,
        rosa_mid_canon: bool = True,
        # MoE
        moe_layers: tuple[int, ...] = tuple(range(14)),
        moe_experts: int = 48,
        moe_topk: int = 3,
        moe_shared: bool = True,
        moe_shared_dim: int = 448,
        moe_expert_dim: int = 256,
        moe_shared_gate: bool = True,
        moe_bias_balance: bool = True,
        moe_aux_weight: float = 0.005,
        # Lexical memory + PLE reader
        lex_tables: int = 8,
        lex_buckets: int = 262144,
        lex_dim: int = 96,
        lex_bytelevel: bool = True,
        uni_dim: int = 32,
        ple_sites: int = 13,
        ple_input: bool = True,
        ple_conv: bool = True,
        ple_separate: bool = True,
        ple_mf: bool = True,
        ple_mf_dim: int = 32,
        ple_ctx_gate: bool = True,
        ple_ctx_rank: int = 16,
        ple_rank_h: int = 32,
        ple_rank_u: int = 16,
        # Telar dual-stream LoomFormer core
        telar_ffn_m_dim: int = 256,
        telar_slots: int = 0,
        telar_dr: int = 0,
        telar_mask: str = "bool",
        telar_m_emb_norm: bool = True,
        telar_m_ffn_norm: bool = True,
        telar_rope_overwrite: bool = True,
        loom_value_res: bool = False,
        loom_x0_res: bool = False,
        loom_gated_attn: bool = False,
        loom_gated_attn_heads: bool = False,
        loom_qk_norm: bool = False,
        loom_hires_blocks: int = 0,
        loom_hires_n: int = 2,
        disp_loss_weight: float = 0.0,
        disp_temp: float = 1.0,
        disp_samples: int = 128,
        disp_thr: float = 1e-4,
        lex_drop: float = 0.0,
        resid_drop: float = 0.0,
        # Large Lookup Layers (L3) and context-demand controller
        l3_layers: tuple[int, ...] = (),
        l3_kmax: int = 16,
        l3_demb: int = 128,
        l3_dup: int = 1024,
        l3_counts: list[int] | None = None,
        l3_drop: float = 0.0,
        parglu_m: bool = False,
        demand_ctrl: bool = False,
        ctrl_source: str = "both",
        ctrl_alpha_max: float = 0.3,
        ctrl_g_min: float = 0.05,
        ctrl_beta_init: float = -1.0,
        ctrl_du: int = 64,
        # Output branches
        pointer: int = 128,
        pointer_heads: int = 4,
        pointer_scale: float = 1.65,
        pointer_dist_buckets: int = 32,
        pointer_null_key: bool = True,
        pointer_freq_bias: bool = True,
        pointer_lex_bias: bool = True,
        pointer_multilayer: bool = True,
        adaptive_output: bool = True,
        suffix_branch: bool = True,
        suffix_discount_v5: bool = True,
        canon_suffix_branch: bool = True,
        suffix_recency_decay: float = 0.5,
        z_loss_weight: float = 1e-4,
        logit_calib: bool = True,
        lex_head: bool = False,
        lex_order: list[int] | None = None,
        count_embed: bool = False,
        count_num_orders: int = 4,
        count_k: int = 8,
        count_amp: bool = False,
        ngmem: bool = False,
        ngmem_cfg: dict | None = None,
        ngmem_gate: dict | None = None,
        phrase_gate: dict | None = None,
        max_position_embeddings: int = 1000,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        use_cache: bool = False,
        tie_word_embeddings: bool = False,
        **kw,
    ):
        super().__init__(
            vocab_size=vocab_size,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            use_cache=use_cache,
            tie_word_embeddings=tie_word_embeddings,
            **kw,
        )
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.intermediate_size = intermediate_size
        self.attn_dim = int(attn_dim) if int(attn_dim) > 0 else hidden_size
        self.head_dim = head_dim
        self.num_attention_heads = self.attn_dim // head_dim
        self.num_kv_heads = num_kv_heads
        self.ffn_act = ffn_act
        self.attn_res = attn_res
        self.attn_res_block_layers = attn_res_block_layers
        self.depth_route_dim = depth_route_dim
        self.gated_v = gated_v
        self.rope_dim = rope_dim
        self.canon_conv = canon_conv
        self.canon_mode = canon_mode
        self.xsa = xsa
        self.gated = gated
        self.value_residual = value_residual
        self.intra_doc_mask = intra_doc_mask
        self.lag2 = lag2
        self.esc_mix = esc_mix
        self.unet_skips = unet_skips
        self.unet_per_channel = unet_per_channel
        self.rosa_layer0 = rosa_layer0
        self.rosa_max_order = rosa_max_order
        self.rosa_mid_canon = rosa_mid_canon
        self.moe_layers = tuple(moe_layers)
        self.moe_experts = moe_experts
        self.moe_topk = moe_topk
        self.moe_shared = moe_shared
        self.moe_shared_dim = moe_shared_dim
        self.moe_expert_dim = moe_expert_dim
        self.moe_shared_gate = moe_shared_gate
        self.moe_bias_balance = moe_bias_balance
        self.moe_aux_weight = moe_aux_weight
        self.lex_tables = int(lex_tables)
        self.lex_buckets = lex_buckets
        self.lex_dim = lex_dim
        self.lex_bytelevel = lex_bytelevel
        self.uni_dim = uni_dim
        self.ple_sites = ple_sites
        self.ple_input = ple_input
        self.ple_conv = ple_conv
        self.ple_separate = ple_separate
        self.ple_mf = ple_mf
        self.ple_mf_dim = ple_mf_dim
        self.ple_ctx_gate = ple_ctx_gate
        self.ple_ctx_rank = ple_ctx_rank
        self.ple_rank_h = ple_rank_h
        self.ple_rank_u = ple_rank_u
        self.telar_ffn_m_dim = int(telar_ffn_m_dim)
        self.head_dim = head_dim
        self.hidden_size = hidden_size
        assert hidden_size % head_dim == 0
        self.telar_heads = hidden_size // head_dim
        self.telar_slots = int(telar_slots) if int(telar_slots) > 0 else 2 * self.telar_heads
        self.telar_dr = int(telar_dr) if int(telar_dr) > 0 else self.telar_heads * self.telar_heads
        self.telar_mask = telar_mask
        self.telar_m_emb_norm = telar_m_emb_norm
        self.telar_m_ffn_norm = telar_m_ffn_norm
        self.telar_rope_overwrite = telar_rope_overwrite
        self.loom_value_res = bool(loom_value_res)
        self.loom_x0_res = bool(loom_x0_res)
        self.loom_gated_attn = bool(loom_gated_attn)
        self.loom_gated_attn_heads = bool(loom_gated_attn_heads)
        self.loom_qk_norm = bool(loom_qk_norm)
        self.loom_hires_blocks = int(loom_hires_blocks)
        self.loom_hires_n = int(loom_hires_n)
        self.disp_loss_weight = float(disp_loss_weight)
        self.disp_temp = float(disp_temp)
        self.disp_samples = int(disp_samples)
        self.disp_thr = float(disp_thr)
        self.lex_drop = float(lex_drop)
        self.resid_drop = float(resid_drop)
        self.l3_layers = tuple(int(x) for x in l3_layers)
        self.l3_kmax = int(l3_kmax)
        self.l3_demb = int(l3_demb)
        self.l3_dup = int(l3_dup)
        self.l3_counts = list(l3_counts) if l3_counts is not None else None
        self.l3_drop = float(l3_drop)
        self.parglu_m = bool(parglu_m)
        self.demand_ctrl = bool(demand_ctrl)
        self.ctrl_source = str(ctrl_source)
        self.ctrl_alpha_max = float(ctrl_alpha_max)
        self.ctrl_g_min = float(ctrl_g_min)
        self.ctrl_beta_init = float(ctrl_beta_init)
        self.ctrl_du = int(ctrl_du)
        self.pointer = pointer
        self.pointer_heads = pointer_heads
        self.pointer_scale = pointer_scale
        self.pointer_dist_buckets = pointer_dist_buckets
        self.pointer_null_key = pointer_null_key
        self.pointer_freq_bias = pointer_freq_bias
        self.pointer_lex_bias = pointer_lex_bias
        self.pointer_multilayer = pointer_multilayer
        self.adaptive_output = adaptive_output
        self.suffix_branch = suffix_branch
        self.suffix_discount_v5 = suffix_discount_v5
        self.canon_suffix_branch = canon_suffix_branch
        self.suffix_recency_decay = suffix_recency_decay
        self.z_loss_weight = z_loss_weight
        self.logit_calib = logit_calib
        self.lex_head = bool(lex_head)
        self.lex_order = list(lex_order) if lex_order is not None else None
        self.count_embed = bool(count_embed)
        self.count_num_orders = int(count_num_orders)
        self.count_k = int(count_k)
        self.count_amp = bool(count_amp)
        self.ngmem = bool(ngmem)
        self.ngmem_cfg = ngmem_cfg
        self.ngmem_gate = ngmem_gate
        self.phrase_gate = phrase_gate
        self.max_position_embeddings = max_position_embeddings


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=eps)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, learnable: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if learnable else None

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.weight is not None:
            y = y * self.weight.float()
        return y.to(x.dtype)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _primes_below(buckets: int, count: int) -> tuple[int, ...]:
    out: list[int] = []
    n = max(2, int(buckets))
    while len(out) < count:
        if _is_prime(n):
            out.append(n)
        n -= 1
    return tuple(out)


def _ple_layer_indices(num_layers: int, sites: int) -> tuple[int, ...]:
    """Per-layer PLE sites. Default: every layer 1..L-1 (input injection is layer 0)."""
    if sites <= 0:
        return ()
    if sites >= num_layers - 1:
        return tuple(range(1, num_layers))
    # evenly spaced among layers 1..L-1
    avail = list(range(1, num_layers))
    k = min(sites, len(avail))
    return tuple(sorted({avail[min(len(avail) - 1, int(math.floor((i + 0.5) * len(avail) / k)))] for i in range(k)}))


def rotate_partial(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int) -> torch.Tensor:
    xn = rms_norm(x)
    if rope_dim >= x.size(-1):
        a, b = xn.chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)
    first = xn[..., :rope_dim]
    rest = xn[..., rope_dim:]
    a, b = first.chunk(2, dim=-1)
    rot = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)
    return torch.cat((rot, rest), dim=-1)


class CausalCanonConv(nn.Module):
    """Depthwise causal short convolution (k=4), <eos> reset, identity init."""

    def __init__(self, width: int, k: int = 4):
        super().__init__()
        self.k = k
        w = torch.zeros(k, width)
        w[0] = 1.0
        self.weight = nn.Parameter(w)

    def forward(self, x: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        w = self.weight.to(x.dtype)
        out = x * w[0]
        for off in range(1, self.k):
            if off >= t:
                break
            shifted = F.pad(x[:, :-off, :], (0, 0, off, 0))
            same_doc = doc_id[:, off:] == doc_id[:, :-off]
            same_doc = F.pad(same_doc, (off, 0), value=False)
            out = out + (shifted * same_doc.unsqueeze(-1).to(x.dtype)) * w[off]
        return out


def apply_spline_kan(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    """7-knot C1 quadratic per-channel spline; exact ReLU^2 at init."""
    a, b, c, d1, d2, d3, e1, e2, e3 = coeff.float().unbind(0)
    z = x.float()
    zp = z.relu()
    zn = (-z).relu()
    y = a * z + b * zp.square() - c * zn.square()
    y = (
        y
        + d1 * (z - 0.75).relu().square()
        + d2 * (z - 1.75).relu().square()
        + d3 * (z - 3.0).relu().square()
        - e1 * (-z - 0.75).relu().square()
        - e2 * (-z - 1.75).relu().square()
        - e3 * (-z - 3.0).relu().square()
    )
    return y.to(x.dtype)


def init_spline_coeff(width: int, act: str = "splinekan7") -> nn.Parameter:
    init = torch.zeros(9, width, dtype=torch.float32)
    init[1] = 1.0
    return nn.Parameter(init)


class DenseFFN(nn.Module):
    def __init__(self, d: int, h: int, canon_d: bool = False, ffn_act: str = "splinekan7"):
        super().__init__()
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        self.spline_coeff = init_spline_coeff(h, ffn_act) if ffn_act.startswith("splinekan") else None
        self.canon_d = CausalCanonConv(h) if canon_d else None

    def forward(self, z: torch.Tensor, doc_id: torch.Tensor | None = None) -> torch.Tensor:
        h = self.up(z)
        if self.canon_d is not None and doc_id is not None:
            h = self.canon_d(h, doc_id)
        if self.spline_coeff is not None:
            h = apply_spline_kan(h, self.spline_coeff)
        else:
            h = F.relu(h).square()
        return self.down(h)


class _DepthMixFn(torch.autograd.Function):
    """Additive Delta-Block depth routing with low-rank sliced keys.

    The caller appends one zero (null) source so token-wise routing can fall
    back to the identity stream.  All active sources are full-width values;
    routing keys use the last r coordinates of each source (S-LR-AttnRes).
    """

    @staticmethod
    def forward(ctx, weight, norm_gain, s0, s1, s2, s3, s4, active_count):
        sources = [s0, s1, s2, s3, s4][:active_count]
        r = weight.numel()
        wg = weight.float() * norm_gain.float()
        logits = []
        for v in sources:
            vk = v[..., -r:].float()
            sc = torch.rsqrt(vk.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            logits.append((vk * sc * wg).sum(dim=-1))
        logits = torch.stack(logits, dim=0)
        alpha = logits.softmax(dim=0)
        out = torch.zeros_like(sources[0], dtype=torch.float32)
        for i, v in enumerate(sources):
            out.add_(alpha[i].unsqueeze(-1) * v.float())
        ctx.save_for_backward(weight, norm_gain, alpha, *sources)
        ctx.active_count = active_count
        ctx.route_dim = r
        return out.to(sources[0].dtype)

    @staticmethod
    def backward(ctx, grad_out):
        saved = ctx.saved_tensors
        weight, norm_gain, alpha = saved[0], saved[1], saved[2]
        sources = saved[3:]
        r = ctx.route_dim
        w = weight.float()
        g = norm_gain.float()
        wg = w * g
        dh = grad_out.float()
        dalpha = torch.stack([(dh * v.float()).sum(dim=-1) for v in sources], dim=0)
        dlogits = alpha * (dalpha - (alpha * dalpha).sum(dim=0, keepdim=True))
        dwg = torch.zeros_like(wg)
        grads = []
        inv_r = 1.0 / r
        for i, v in enumerate(sources):
            gv = alpha[i].unsqueeze(-1).float() * dh
            vk = v[..., -r:].float()
            sc = torch.rsqrt(vk.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            p = vk * sc
            dlogit = dlogits[i]
            dwg.add_((dlogit.unsqueeze(-1) * p).sum(dim=(0, 1)))
            dp = dlogit.unsqueeze(-1) * wg
            dot_dp_vk = (dp * vk).sum(dim=-1, keepdim=True)
            gvk = dp * sc + vk * (dot_dp_vk * (-sc.pow(3) * inv_r))
            gv[..., -r:] = gv[..., -r:] + gvk
            grads.append(gv.to(v.dtype))
        zero = torch.zeros_like(grads[0])
        out_grads = [grads[i] if i < ctx.active_count else zero for i in range(5)]
        return (
            (dwg * g).to(weight.dtype),
            (dwg * w).to(norm_gain.dtype),
            out_grads[0], out_grads[1], out_grads[2], out_grads[3], out_grads[4],
            None,
        )


class DepthMix(nn.Module):
    def __init__(self, d: int, route_dim: int = 80):
        super().__init__()
        self.route_dim = min(int(route_dim), int(d))
        self.q = nn.Parameter(torch.zeros(self.route_dim))
        self.norm_gain = nn.Parameter(torch.ones(self.route_dim))

    def forward(self, sources: List[torch.Tensor], ref: torch.Tensor) -> torch.Tensor:
        # Append one null (zero) source so softmax always has an identity fallback.
        if not sources:
            return torch.zeros_like(ref)
        assert len(sources) <= 4, f"Delta Block supports at most 4 real sources, got {len(sources)}"
        s = list(sources)
        zero = torch.zeros_like(s[0])
        s.append(zero)
        n = len(s)
        while len(s) < 5:
            s.append(zero)
        out = _DepthMixFn.apply(self.q, self.norm_gain, s[0], s[1], s[2], s[3], s[4], n)
        return out


def _moe_dispatch_fallback(
    sorted_x: torch.Tensor,
    load: torch.Tensor,
    d: int,
    expand: nn.ModuleList,
    reduce: nn.ModuleList,
    shared_spline: torch.Tensor | None,
) -> torch.Tensor:
    chunks = sorted_x.split(load.tolist())
    outs = []
    for t_c, up_m, dn_m in zip(chunks, expand, reduce):
        if t_c.numel() == 0:
            outs.append(t_c.new_empty((0, d)))
        else:
            h_mid = up_m(t_c)
            if shared_spline is not None:
                h_mid = apply_spline_kan(h_mid, shared_spline)
            else:
                h_mid = F.relu(h_mid).square()
            outs.append(dn_m(h_mid))
    return torch.cat(outs, dim=0)


_COMPILED_SPLINE = None
_FORCE_EXACT_MOE = False


def _spline_eager_or_compiled(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    """Fused spline for the eager padded MoE (CUDA only); CPU keeps eager."""
    global _COMPILED_SPLINE
    if x.is_cuda and coeff.is_cuda:
        if _COMPILED_SPLINE is None:
            _COMPILED_SPLINE = torch.compile(apply_spline_kan, dynamic=True)
        return _COMPILED_SPLINE(x, coeff)
    return apply_spline_kan(x, coeff)


def _moe_dispatch_padded(
    x: torch.Tensor,
    top_idx: torch.Tensor,
    top_w: torch.Tensor,
    expand: nn.ModuleList,
    reduce: nn.ModuleList,
    shared_spline: torch.Tensor | None,
    cap_factor: float = 1.0,
) -> torch.Tensor:
    """Token routing via one fixed-capacity batched expert GEMM + batched overflow.

    Used on CUDA SM<90 where F.grouped_mm is unavailable.  Every expert gets
    ceil(cap_factor * mean_load) slots in one batched GEMM/spline; assignments
    above that capacity are gathered per overflow expert, projected up in a
    loop, splined once as one concatenated tensor, projected down and added
    exactly.  With cap_factor=1.0, padded + overflow expert work is only the
    unavoidable load-imbalance deficit (about 7-8% on this 48-expert router).
    """
    n_tok, k = top_idx.shape
    e_cnt = len(expand)
    d = x.size(-1)
    flat_idx = top_idx.reshape(-1)
    flat_w = top_w.reshape(-1).to(x.dtype)
    m_total = flat_idx.numel()
    cap = max(1, int(math.ceil((m_total / e_cnt) * cap_factor)))
    order = torch.argsort(flat_idx)
    sorted_e = flat_idx[order]
    counts = torch.bincount(flat_idx, minlength=e_cnt)
    offsets = torch.cumsum(counts, 0) - counts
    positions = torch.arange(m_total, device=x.device, dtype=torch.long)
    rank = positions - offsets[sorted_e]
    tok_sorted = order // k
    w_sorted = flat_w[order]
    in_pad = rank < cap
    slots = sorted_e[in_pad] * cap + rank[in_pad]
    pad_idx = torch.zeros(e_cnt * cap, dtype=torch.long, device=x.device)
    pad_w = torch.zeros(e_cnt * cap, dtype=x.dtype, device=x.device)
    pad_idx[slots] = tok_sorted[in_pad]
    pad_w[slots] = w_sorted[in_pad]
    px = x[pad_idx].reshape(e_cnt, cap, d)
    w_up = torch.stack([m.weight for m in expand], dim=0).transpose(1, 2)
    w_dn = torch.stack([m.weight for m in reduce], dim=0).transpose(1, 2)
    h_mid = torch.bmm(px, w_up)
    if shared_spline is not None:
        h_mid = _spline_eager_or_compiled(h_mid, shared_spline)
    else:
        h_mid = F.relu(h_mid).square()
    y = torch.bmm(h_mid, w_dn).reshape(-1, d) * pad_w.reshape(-1, 1)
    out = x.new_zeros((n_tok, d)).index_add(0, pad_idx, y)

    counts_l = counts.tolist()
    offs_l = offsets.tolist()
    active = [e for e in range(e_cnt) if counts_l[e] > cap]
    if active:
        tok_segs: list[torch.Tensor] = []
        w_segs: list[torch.Tensor] = []
        h_segs: list[torch.Tensor] = []
        for e in active:
            s = offs_l[e] + cap
            t = offs_l[e] + counts_l[e]
            tk = tok_sorted[s:t]
            tok_segs.append(tk)
            w_segs.append(w_sorted[s:t])
            h_segs.append(expand[e](x[tk]))
        h_all = torch.cat(h_segs, dim=0)
        if shared_spline is not None:
            h_all = _spline_eager_or_compiled(h_all, shared_spline)
        else:
            h_all = F.relu(h_all).square()
        y_segs = []
        start = 0
        for e, ws in zip(active, w_segs):
            n = ws.numel()
            y_segs.append(reduce[e](h_all[start : start + n]) * ws.unsqueeze(-1))
            start += n
        out = out.index_add(0, torch.cat(tok_segs, dim=0), torch.cat(y_segs, dim=0))
    return out


if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    _moe_dispatch_fallback = torch.compiler.disable(_moe_dispatch_fallback)
    _moe_dispatch_padded = torch.compiler.disable(_moe_dispatch_padded)


def _moe_grouped_available(x: torch.Tensor) -> bool:
    if not (
        x.is_cuda
        and hasattr(F, "grouped_mm")
        and (x.dtype == torch.bfloat16 or torch.is_autocast_enabled("cuda"))
    ):
        return False
    try:
        major, _minor = torch.cuda.get_device_capability(x.device)
    except Exception:
        return False
    return major >= 8


class TelarSwiGLU(nn.Module):
    def __init__(self, d: int, inter: int):
        super().__init__()
        self.gate = nn.Linear(d, inter, bias=False)
        self.up = nn.Linear(d, inter, bias=False)
        self.down = nn.Linear(inter, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class ParGLU(nn.Module):
    """Parallel partial-gated FFN: SwiGLU branch + ReLU^2 branch, equal budget to SwiGLU(d, inter)."""
    def __init__(self, d: int, inter: int, alpha: float = 0.5):
        super().__init__()
        S = max(1, int(round(alpha * inter)))
        R = max(1, int(round(1.5 * (1.0 - alpha) * inter)))
        self.gate = nn.Linear(d, S, bias=False)
        self.up = nn.Linear(d, S, bias=False)
        self.down_s = nn.Linear(S, d, bias=False)
        self.up_r = nn.Linear(d, R, bias=False)
        self.down_r = nn.Linear(R, d, bias=False)

    def forward(self, x):
        a = self.down_s(F.silu(self.gate(x)) * self.up(x))
        b = self.down_r(F.relu(self.up_r(x)).pow(2))
        return a + b


class LexBinHead(nn.Module):
    """Exact hierarchical binary softmax over a balanced lexicographic token tree."""
    def __init__(self, vocab: int, d: int, init_std: float = 0.02, lex_order=None, depth: int | None = None):
        super().__init__()
        import numpy as np
        self.vocab = int(vocab)
        self.d = int(d)
        if depth is None:
            depth = self.vocab.bit_length() - 1
        self.depth = int(depth)
        assert self.vocab == (1 << self.depth)
        if lex_order is None:
            lex_order = list(range(self.vocab))
        assert len(lex_order) == self.vocab
        rank = np.zeros(self.vocab, dtype=np.int64)
        for pos, tid in enumerate(lex_order):
            rank[int(tid)] = pos
        nodes = np.zeros((self.vocab, self.depth), dtype=np.int64)
        signs = np.zeros((self.vocab, self.depth), dtype=np.int8)
        for tid in range(self.vocab):
            p = int(rank[tid])
            for dep in range(self.depth):
                nodes[tid, dep] = ((1 << dep) - 1) + (p >> (self.depth - dep))
                signs[tid, dep] = 1 if ((p >> (self.depth - dep - 1)) & 1) else -1
        self.register_buffer("path_nodes", torch.from_numpy(nodes), persistent=True)
        self.register_buffer("path_signs", torch.from_numpy(signs), persistent=True)
        self.register_buffer("leaf_ids", torch.tensor([int(t) for t in lex_order], dtype=torch.long), persistent=True)
        self.node_emb = nn.Embedding(self.vocab - 1, self.d)
        self.node_bias = nn.Embedding(self.vocab - 1, 1)
        nn.init.normal_(self.node_emb.weight, 0.0, init_std)
        nn.init.zeros_(self.node_bias.weight)

    def _node_logits(self, h, node, calib_a, calib_b):
        e = self.node_emb(node)
        b = self.node_bias(node).squeeze(-1)
        logit = (h * e).sum(-1) + b
        if calib_a is not None:
            half = 0.5 * logit
            logit = logit + F.logsigmoid(calib_a.float() * half + calib_b.float()) - F.logsigmoid(
                -calib_a.float() * half - calib_b.float()
            )
        return logit

    def token_logprobs(self, h, y, calib_a=None, calib_b=None):
        shape = h.shape[:-1]
        hf = h.reshape(-1, self.d).float()
        yf = y.reshape(-1)
        lp = torch.zeros(yf.shape[0], device=h.device, dtype=torch.float32)
        for dep in range(self.depth):
            node = self.path_nodes[yf, dep]
            sgn = self.path_signs[yf, dep].float()
            logit = self._node_logits(hf, node, calib_a, calib_b)
            lp = lp - F.softplus(-sgn * logit)
        return lp.view(shape)

    def path_aux(self, h, y, calib_a=None, calib_b=None):
        shape = h.shape[:-1]
        hf = h.reshape(-1, self.d).float()
        yf = y.reshape(-1)
        aux = torch.zeros(yf.shape[0], device=h.device, dtype=torch.float32)
        for dep in range(self.depth):
            node = self.path_nodes[yf, dep]
            logit = self._node_logits(hf, node, calib_a, calib_b)
            aux = aux + logit.square()
        return (aux / self.depth).view(shape)

    def full_logprobs(self, h, calib_a=None, calib_b=None, chunk: int = 1024):
        b, t, d = h.shape
        n = b * t
        hf = h.reshape(n, d)
        out = torch.empty((n, self.vocab), device=h.device, dtype=torch.float32)
        W = self.node_emb.weight.float()
        bias = self.node_bias.weight.float().squeeze(-1)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            x = hf[s:e].float()
            L = x @ W.t() + bias.unsqueeze(0)
            if calib_a is not None:
                half = 0.5 * L
                L = L + F.logsigmoid(calib_a.float() * half + calib_b.float()) - F.logsigmoid(
                    -calib_a.float() * half - calib_b.float()
                )
            lp1 = F.logsigmoid(L)
            lp0 = F.logsigmoid(-L)
            p = torch.zeros((e - s, 1), device=h.device, dtype=torch.float32)
            for dep in range(self.depth):
                a = (1 << dep) - 1
                bnd = (1 << (dep + 1)) - 1
                left = p + lp0[:, a:bnd]
                right = p + lp1[:, a:bnd]
                p = torch.stack([left, right], dim=-1).reshape(e - s, (1 << (dep + 1)))
            outc = torch.empty((e - s, self.vocab), device=h.device, dtype=torch.float32)
            outc[:, self.leaf_ids] = p
            out[s:e] = outc
        return out.view(b, t, self.vocab)


class L3Lookup(nn.Module):
    """Token-specific Large Lookup Layer (Tseng & De Sa, 2026), packed static slots."""
    def __init__(self, vocab: int, d_in: int, d_emb: int, d_up: int, kmax: int, counts, drop: float = 0.0):
        super().__init__()
        self.vocab = vocab
        self.d_in = d_in
        self.d_emb = d_emb
        self.d_up = d_up
        self.kmax = int(kmax)
        self.drop = float(drop)
        import numpy as np
        c_arr = np.clip(np.asarray(counts, dtype=np.int64), 1, self.kmax)
        assert c_arr.shape[0] == vocab
        off_arr = np.cumsum(c_arr) - c_arr
        total = int(c_arr.sum())
        self.register_buffer("counts", torch.from_numpy(c_arr), persistent=True)
        self.register_buffer("offsets", torch.from_numpy(off_arr), persistent=True)
        self.register_buffer("slot_arange", torch.arange(self.kmax, dtype=torch.long))
        self.k_emb = nn.Embedding(total, d_in)
        self.v_emb = nn.Embedding(total, d_emb)
        self.norm_in = RMSNorm(d_in, eps=1e-6)
        self.w_up = nn.Linear(d_emb, d_up, bias=False)
        self.norm_out = RMSNorm(d_up, eps=1e-6)
        self.w_mix = nn.Linear(d_up + d_in, d_in, bias=False)
        self.total_slots = total

    def forward(self, x, ids):
        b, t, d = x.shape
        K = self.kmax
        cnt = self.counts[ids]
        off = self.offsets[ids]
        idx = off.unsqueeze(-1) + self.slot_arange.view(1, 1, K)
        mask = self.slot_arange.view(1, 1, K) < cnt.unsqueeze(-1)
        idx = idx.clamp(max=self.total_slots - 1)
        ke = self.k_emb(idx)
        ve = self.v_emb(idx)
        xin = self.norm_in(x)
        if x.is_cuda:
            ke = ke.to(torch.bfloat16)
            ve = ve.to(torch.bfloat16)
            xin_b = xin.to(torch.bfloat16)
            scores = torch.einsum("btkd,btd->btk", ke, xin_b).float()
            scores = scores.masked_fill(~mask, -1.0e9)
            w = torch.softmax(scores, dim=-1)
            agg = torch.einsum("btk,btke->bte", w.to(torch.bfloat16), ve).float().to(x.dtype)
        else:
            scores = torch.einsum("btkd,btd->btk", ke.float(), xin.float())
            scores = scores.masked_fill(~mask, -1.0e9)
            w = torch.softmax(scores, dim=-1)
            agg = torch.einsum("btk,btke->bte", w, ve.float()).to(x.dtype)
        if self.training and self.drop > 0.0:
            agg = F.dropout(agg, p=self.drop)
        h = self.w_up(agg).to(x.dtype)
        return self.w_mix(torch.cat([self.norm_out(h).to(x.dtype), x], dim=-1)).to(x.dtype)


def alloc_counts_from_freq(freq, vocab: int, kmax: int = 16, avg_slots: float = 6.0, alpha: float = 0.5):
    import numpy as np
    f = np.asarray(freq, dtype=np.float64)
    f = f + f[f > 0].mean() * 0.01
    w = np.power(f, alpha)
    w = w / w.mean() * avg_slots
    c = np.rint(w).astype(np.int64)
    c = np.clip(c, 1, kmax)
    target = int(round(vocab * avg_slots))
    cur = int(c.sum())
    if cur < target:
        for idx in np.argsort(-w):
            if cur >= target:
                break
            if c[idx] < kmax:
                c[idx] += 1
                cur += 1
    elif cur > target:
        for idx in np.argsort(w):
            if cur <= target:
                break
            if c[idx] > 1:
                c[idx] -= 1
                cur -= 1
    return c.tolist()


def _telar_gelu(x):
    return F.gelu(x, approximate="tanh")


def _telar_rmsnorm_last(x, eps: float = 1e-4):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


class TelarRotary:
    @staticmethod
    def apply(x, cos, sin):
        # x: [B,T,H,D], cos/sin: [T, D/2]
        c = cos[None, :, None, :].to(x.dtype)
        s = sin[None, :, None, :].to(x.dtype)
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * c - b * s, b * c + a * s), dim=-1)


class TelarEmbedWrite(nn.Module):
    def __init__(self, d, n_heads, head_dim, d_k, d_r, eps=1e-6, m_emb_norm=True, divisor=1.0):
        super().__init__()
        self.n = n_heads
        self.hd = head_dim
        self.d_k = d_k
        self.eps = eps
        self.m_emb_norm = m_emb_norm
        self.divisor = divisor
        self.W_e = nn.Linear(d, n_heads * head_dim, bias=False)
        self.W_w1 = nn.Linear(d, d_r, bias=False)
        self.W_w2 = nn.Linear(d_r, n_heads * d_k, bias=True)
        self.W_wg = nn.Linear(d, n_heads, bias=True)

    def forward(self, x):
        b, t, _ = x.shape
        content = self.W_e(x).view(b, t, self.n, self.hd)
        if self.m_emb_norm:
            content = _telar_rmsnorm_last(content, self.eps)
        else:
            content = (content.float() / self.divisor).to(x.dtype)
        wk = self.W_w2(_telar_gelu(self.W_w1(x))).view(b, t, self.n, self.d_k)
        wk = _telar_rmsnorm_last(wk, self.eps)
        gate = torch.sigmoid(self.W_wg(x))[..., None]
        return torch.einsum("btnk,btnd->btkd", wk, gate * content)


class TelarLoomMHA(nn.Module):
    def __init__(self, d, n_heads, head_dim, d_k, d_r, rope_dim, rope_overwrite, eps=1e-6,
                 read_gate_init=0.05, static_read_gate_init=0.99, write_gate_init=0.1,
                 m_shift_init=0.5, read_key_scale=0.1, write_M=True, gated_v=False, gated_attn=False, qk_norm=False,
                 gated_attn_heads=False):
        super().__init__()
        self.gated_v = gated_v
        self.gated_attn = bool(gated_attn)
        self.gated_attn_heads = bool(gated_attn_heads)
        self.qk_norm = bool(qk_norm)
        if self.gated_attn:
            out_dim = n_heads if self.gated_attn_heads else n_heads * head_dim
            self.W_gate = nn.Linear(d, out_dim, bias=True)
        if self.qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=eps)
            self.k_norm = RMSNorm(head_dim, eps=eps)
        self.d = d
        self.n = n_heads
        self.hd = head_dim
        self.d_k = d_k
        self.rope_dim = rope_dim
        self.rope_overwrite = rope_overwrite
        self.eps = eps
        self.write_M = write_M
        self.static_init = static_read_gate_init
        self.read_gate_init = read_gate_init
        self.write_gate_init = write_gate_init
        self.m_shift_init = m_shift_init
        self.read_key_scale = read_key_scale
        self.W_sg = nn.Linear(d, d_k, bias=True)
        self.W_q = nn.Linear(d, n_heads * rope_dim, bias=False)
        self.W_k = nn.Linear(d, n_heads * rope_dim, bias=False)
        self.W_r1 = nn.Linear(d, d_r, bias=False)
        for arm in ("q", "k", "v", "o"):
            setattr(self, f"W_r2_{arm}", nn.Linear(d_r, n_heads * d_k, bias=True))
            setattr(self, f"W_rg_{arm}", nn.Linear(d, n_heads, bias=True))
            setattr(self, f"q_bar_{arm}", nn.Parameter(torch.zeros(n_heads, d_k)))
            setattr(self, f"W_rg_bar_{arm}", nn.Linear(d, n_heads, bias=True))
        self.c_qk = nn.Parameter(torch.ones(1))
        self.c_vo = nn.Parameter(torch.ones(1))
        self.W_o = nn.Linear(n_heads * head_dim, d, bias=False)
        self.logit_scale = math.sqrt(head_dim)
        if write_M:
            self.W_w1 = nn.Linear(d, d_r, bias=False)
            self.W_w2 = nn.Linear(d_r, n_heads * d_k, bias=True)
            self.W_wg = nn.Linear(d, n_heads, bias=True)

    def _m_shift_and_norm(self, x, M, shift_valid):
        sg = torch.sigmoid(self.W_sg(x).float()).to(M.dtype)[..., None]
        M_prev = torch.cat([M[:, :1], M[:, :-1]], dim=1)
        mixed = (1.0 - sg) * M + sg * M_prev
        Ms = torch.where(shift_valid[..., None, None], mixed, M)
        Mf = Ms.float()
        return (Mf * torch.rsqrt(Mf.pow(2).mean((-2, -1), keepdim=True) + self.eps)).to(M.dtype)

    def _m_read(self, Mt, arm, x, rd, scale):
        b, t, _ = x.shape
        key = getattr(self, f"W_r2_{arm}")(rd).view(b, t, self.n, self.d_k)
        key = _telar_rmsnorm_last(key, 1e-4)
        dg = (self.read_key_scale * torch.sigmoid(getattr(self, f"W_rg_{arm}")(x)))[..., None]
        dyn = torch.einsum("btnk,btkd->btnd", dg * key, Mt)
        sg = ((1.1 / self.static_init) * torch.sigmoid(getattr(self, f"W_rg_bar_{arm}")(x)))[..., None]
        qb = getattr(self, f"q_bar_{arm}").to(Mt.dtype)
        stat = torch.einsum("nk,btkd->btnd", qb, Mt) * sg
        return ((dyn + stat).float() * scale.float()).to(x.dtype)

    @staticmethod
    def _masked_attention(q, k, v, allowed_strict):
        # q,k,v: [B,T,H,D]; allowed_strict: [B,1,T,T] or [B,T,T] bool, doc-aware strictly causal
        if allowed_strict is not None:
            allowed = allowed_strict if allowed_strict.dim() == 4 else allowed_strict[:, None]
            has = allowed.any(-1, keepdim=True)
            t = q.shape[1]
            eye = torch.eye(t, device=q.device, dtype=torch.bool)[None, None]
            mask = allowed | ((~has) & eye)
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, scale=1.0
            ).transpose(1, 2)
            return out * has.transpose(1, 2).to(out.dtype)
        keys = torch.arange(q.shape[1], device=q.device)[None, :]
        queries = torch.arange(q.shape[1], device=q.device)[:, None]
        m = (keys < queries)[None, None].expand(q.shape[0], 1, q.shape[1], q.shape[1]).clone()
        m[:, :, 0, 0] = True
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=m, scale=1.0
        ).transpose(1, 2)
        out = out.clone()
        out[:, 0] = 0
        return out

    def forward(self, x, M, cos, sin, allowed_strict, shift_valid, beta=None, v0=None, v_gate=None):
        b, t, _ = x.shape
        Mt = self._m_shift_and_norm(x, M, shift_valid)
        rd = _telar_gelu(self.W_r1(x))
        qt = self._m_read(Mt, "q", x, rd, self.c_qk)
        kt = self._m_read(Mt, "k", x, rd, self.c_qk)
        v = self._m_read(Mt, "v", x, rd, self.c_vo)
        if self.gated_v:
            v = F.silu(v)
        if v0 is not None and v_gate is not None:
            vg = torch.sigmoid(v_gate).view(1, 1, self.n, 1).to(v.dtype)
            v = (1.0 - vg) * v + vg * v0
        om = self._m_read(Mt, "o", x, rd, self.c_vo)
        qr = TelarRotary.apply(self.W_q(x).view(b, t, self.n, self.rope_dim), cos, sin)
        kr = TelarRotary.apply(self.W_k(x).view(b, t, self.n, self.rope_dim), cos, sin)
        if self.rope_overwrite:
            content = self.hd - self.rope_dim
            q = torch.cat([qt[..., :content], qr], dim=-1)
            k = torch.cat([kt[..., :content], kr], dim=-1)
        else:
            q = torch.cat([qt, qr], dim=-1)
            k = torch.cat([kt, kr], dim=-1)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = q / self.logit_scale
        if beta is not None:
            # Add beta_{i,h} * j to logits via one extra QK channel; softmax ignores the -beta*i constant.
            # Pad to a multiple-of-8 head dimension (72) so SDPA uses the fast memory-efficient kernel.
            pos = torch.arange(t, device=x.device, dtype=q.dtype).view(1, t, 1, 1)
            pad = 7
            zq = torch.zeros((b, t, self.n, pad), device=q.device, dtype=q.dtype)
            q2 = torch.cat([q, zq, beta.unsqueeze(-1).to(q.dtype)], dim=-1)
            zk = torch.zeros((b, t, self.n, pad), device=k.device, dtype=k.dtype)
            k2 = torch.cat([k, zk, pos.expand(b, t, self.n, 1)], dim=-1)
            zv = torch.zeros((b, t, self.n, pad + 1), device=v.device, dtype=v.dtype)
            v2 = torch.cat([v, zv], dim=-1)
            attn_core = self._masked_attention(q2, k2, v2, allowed_strict)[..., :self.hd]
        else:
            attn_core = self._masked_attention(q, k, v, allowed_strict)
        if self.gated_attn:
            ag = 2.0 * torch.sigmoid(self.W_gate(x))
            if self.gated_attn_heads:
                ag = ag.view(b, t, self.n, 1)
            else:
                ag = ag.view(b, t, self.n, self.hd)
            attn_core = attn_core * ag.to(attn_core.dtype)
        attn = attn_core + om
        dx = self.W_o(attn.reshape(b, t, self.n * self.hd))
        if not self.write_M:
            return dx, None, v
        content = torch.sigmoid(self.W_wg(x))[..., None] * rms_norm(attn)
        wk = self.W_w2(_telar_gelu(self.W_w1(x))).view(b, t, self.n, self.d_k)
        wk = _telar_rmsnorm_last(wk, self.eps)
        return dx, (wk, content), v


class TelarBlock(nn.Module):
    def __init__(self, c: TelarConfig, layer_idx: int):
        super().__init__()
        d = c.hidden_size
        self.d = d
        self.layer_idx = layer_idx
        self.head_dim = c.head_dim
        self.heads = c.telar_heads
        self.slots = c.telar_slots
        self.dr = c.telar_dr
        self.rope_dim = c.rope_dim
        self.use_dense = layer_idx not in set(c.moe_layers)
        self.is_moe = not self.use_dense
        self.write_M = layer_idx < c.num_hidden_layers - 1
        self.ln1 = RMSNorm(d, eps=1e-6)
        self.ln2 = RMSNorm(d, eps=1e-6)
        self.loom = TelarLoomMHA(
            d, self.heads, self.head_dim, self.slots, self.dr, self.rope_dim,
            c.telar_rope_overwrite, eps=1e-6, write_M=self.write_M, gated_v=bool(getattr(c, "gated_v", False)),
            gated_attn=bool(getattr(c, "loom_gated_attn", False)),
            gated_attn_heads=bool(getattr(c, "loom_gated_attn_heads", False)),
            qk_norm=bool(getattr(c, "loom_qk_norm", False)),
        )
        self.canon_a = CausalCanonConv(d) if c.canon_conv else None
        self.canon_c = CausalCanonConv(d) if c.canon_conv else None
        if self.write_M:
            if getattr(c, "parglu_m", False):
                self.ffn_m = ParGLU(d, c.telar_ffn_m_dim)
            else:
                self.ffn_m = TelarSwiGLU(d, c.telar_ffn_m_dim)
            self.ffn_W_w1 = nn.Linear(d, self.dr, bias=False)
            self.ffn_W_w2 = nn.Linear(self.dr, self.heads * self.slots, bias=True)
            self.ffn_W_wg = nn.Linear(d, self.heads, bias=True)
        else:
            self.ffn_m = None
            self.ffn_W_w1 = None
            self.ffn_W_w2 = None
            self.ffn_W_wg = None
        if self.use_dense:
            self.ffn = DenseFFN(d, c.intermediate_size, canon_d=(c.canon_conv and c.canon_mode == "abcd"), ffn_act=c.ffn_act)
            self.router = None
            self.shared_ffn = None
            self.shared_gate = None
        else:
            self.ffn = None
            self.router = nn.Linear(d, c.moe_experts, bias=False)
            if c.moe_bias_balance:
                self.register_buffer("router_bias", torch.zeros(c.moe_experts))
            self.shared_ffn = (
                DenseFFN(d, c.moe_shared_dim, canon_d=(c.canon_conv and c.canon_mode == "abcd"), ffn_act=c.ffn_act)
                if c.moe_shared else None
            )
            self.shared_gate = nn.Linear(d, 1, bias=False) if (c.moe_shared and c.moe_shared_gate) else None
            self.expand = nn.ModuleList(nn.Linear(d, c.moe_expert_dim, bias=False) for _ in range(c.moe_experts))
            self.reduce = nn.ModuleList(nn.Linear(c.moe_expert_dim, d, bias=False) for _ in range(c.moe_experts))
            self.moe_spline_coeff = init_spline_coeff(c.moe_expert_dim, c.ffn_act) if c.ffn_act.startswith("splinekan") else None
            self._last_load = None

    @staticmethod
    def _resid_dropout(x, p):
        if isinstance(p, torch.Tensor):
            pp = p.float().clamp(0.0, 0.95)
            keep = 1.0 - pp
            mask = (torch.rand(x.shape, device=x.device, dtype=torch.float32) >= pp).to(x.dtype) / keep.to(x.dtype)
            return x * mask
        if p > 0.0:
            return F.dropout(x, p=p)
        return x

    def forward(self, h, M, cos, sin, allowed_strict, shift_valid, doc, resid_drop=0.0, ctrl=None, v0=None, v_gate=None):
        res_base = h
        beta = None
        if ctrl is not None:
            e0, ctrl_c, beta, alpha = ctrl[:4]
            if alpha is not None:
                h = h + (alpha.unsqueeze(-1) * e0).to(h.dtype)
                res_base = h
        z = self.ln1(h)
        if self.canon_a is not None:
            z = self.canon_a(z, doc)
        dx, aw, v_out = self.loom(z, M, cos, sin, allowed_strict, shift_valid, beta=beta, v0=v0, v_gate=v_gate)
        if ctrl is not None:
            e0, ctrl_c, beta, alpha, g_min, theta_l, lam_r_l, lam_c_l = ctrl
            r = torch.log(dx.float().norm(dim=-1) / (res_base.float().norm(dim=-1) + 1e-6) + 1e-6)
            g = g_min + (1.0 - g_min) * torch.sigmoid(
                theta_l - lam_r_l * r - lam_c_l * ctrl_c
            )
            dx = dx * g.unsqueeze(-1).to(dx.dtype)
        if self.training:
            dx = self._resid_dropout(dx, resid_drop)
        h = res_base + dx.float()
        hidden = self.ln2(h)
        if self.canon_c is not None:
            hidden = self.canon_c(hidden, doc)
        f_out, bl = self._ffn(hidden, doc)
        if self.write_M and aw is not None:
            c = self.config_ref
            b, t, _ = hidden.shape
            wk_a, content_a = aw
            Mdt = M.dtype
            dM = torch.einsum("btnk,btnd->btkd", wk_a.to(Mdt), content_a.to(Mdt))
            mc = self.ffn_m(hidden).view(b, t, self.heads, self.head_dim)
            if c.telar_m_ffn_norm:
                mc = _telar_rmsnorm_last(mc, 1e-6)
            gate_f = torch.sigmoid(self.ffn_W_wg(hidden))[..., None].to(Mdt)
            content_f = gate_f * mc.to(Mdt)
            wk_f = _telar_rmsnorm_last(
                self.ffn_W_w2(_telar_gelu(self.ffn_W_w1(hidden))).view(b, t, self.heads, self.slots), 1e-6
            )
            dM = dM + torch.einsum("btnk,btnd->btkd", wk_f.to(Mdt), content_f)
            M = M + dM
        if self.training:
            f_out = self._resid_dropout(f_out, resid_drop)
        h = h + f_out.float()
        return h, M, bl, v_out

    def _route_moe(self, z: torch.Tensor):
        c = self.config_ref
        x = z.reshape(-1, self.d)
        n_tok = x.size(0)
        scores = self.router(x).float()
        sel_scores = scores + self.router_bias if c.moe_bias_balance else scores
        k = c.moe_topk
        if k == 1:
            _, idx = sel_scores.max(-1)
            raw_val = scores.gather(-1, idx[:, None]).squeeze(-1)
            flat_idx = idx
            flat_x = x
            flat_w = (2.0 * raw_val.sigmoid()).to(x.dtype)
        else:
            _, top_idx = sel_scores.topk(k, dim=-1)
            raw_top = scores.gather(-1, top_idx)
            # Sigmoid-normalized top-k routing (DeepSeek-V3 / GLM-4-MoE style)
            raw_sig = raw_top.sigmoid()
            top_w = (raw_sig / raw_sig.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(x.dtype)
            flat_idx = top_idx.reshape(-1)
            flat_x = x.repeat_interleave(k, dim=0)
            flat_w = top_w.reshape(-1)

        load = torch.bincount(flat_idx, minlength=c.moe_experts)
        if _moe_grouped_available(x) and not _FORCE_EXACT_MOE:
            order = flat_idx.argsort()
            sorted_x = flat_x[order]
            offs = load.cumsum(0, dtype=torch.int32)
            sx = sorted_x.bfloat16()
            w_up = torch.stack([m.weight for m in self.expand]).bfloat16()
            w_dn = torch.stack([m.weight for m in self.reduce]).bfloat16()
            h_mid = F.grouped_mm(sx, w_up.mT, offs=offs)
            if self.moe_spline_coeff is not None:
                h_mid = apply_spline_kan(h_mid, self.moe_spline_coeff)
            else:
                h_mid = F.relu(h_mid).square()
            h_mid = h_mid.bfloat16()
            sorted_y = F.grouped_mm(h_mid, w_dn.mT, offs=offs).to(x.dtype)
            unsorted = torch.empty_like(sorted_y).index_copy_(0, order, sorted_y)
            weighted = unsorted * flat_w[:, None]
            out = weighted.view(n_tok, k, self.d).sum(dim=1) if k > 1 else weighted
        elif x.is_cuda and not _FORCE_EXACT_MOE:
            if k > 1:
                out = _moe_dispatch_padded(x, top_idx, top_w, self.expand, self.reduce, self.moe_spline_coeff)
            else:
                out = _moe_dispatch_padded(
                    x, top_idx.unsqueeze(1), flat_w.unsqueeze(1), self.expand, self.reduce, self.moe_spline_coeff
                )
        else:
            order = flat_idx.argsort()
            sorted_x = flat_x[order]
            sorted_y = _moe_dispatch_fallback(
                sorted_x, load, self.d, self.expand, self.reduce, self.moe_spline_coeff
            )
            unsorted = torch.empty_like(sorted_y).index_copy_(0, order, sorted_y)
            weighted = unsorted * flat_w[:, None]
            out = weighted.view(n_tok, k, self.d).sum(dim=1) if k > 1 else weighted
        if c.moe_bias_balance and self.training:
            ld = load.detach()
            self._last_load = ld if self._last_load is None else (self._last_load + ld)
        balance = (
            scores.softmax(-1).mean(0) * (c.moe_experts * load.float() / max(1, flat_idx.numel()))
        ).sum()
        return out.view_as(z), balance

    def _ffn(self, zn: torch.Tensor, doc_id: torch.Tensor):
        if self.use_dense:
            out = self.ffn(zn, doc_id)
            return out, zn.new_zeros((), dtype=torch.float32)
        out = self.shared_ffn(zn, doc_id) if self.shared_ffn is not None else 0.0
        if self.shared_gate is not None:
            out = out * (2.0 * torch.sigmoid(self.shared_gate(zn)))
        extra, bal = self._route_moe(zn)
        return out + extra, bal


class TelarLM(PreTrainedModel):
    config_class = TelarConfig
    _supports_sdpa = True

    def __init__(self, config: TelarConfig):
        super().__init__(config)
        self.all_tied_weights_keys = {}
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        self.lag2 = nn.Parameter(torch.zeros(d)) if c.lag2 else None
        self.telar_heads = int(c.telar_heads)
        self.v_gate = (
            nn.Parameter(torch.full((c.num_hidden_layers, self.telar_heads), -2.0))
            if getattr(c, "loom_value_res", False)
            else None
        )
        self.x0_gate = (
            nn.Parameter(torch.zeros(c.num_hidden_layers, d))
            if getattr(c, "loom_x0_res", False)
            else None
        )
        self.layers = nn.ModuleList(TelarBlock(c, i) for i in range(c.num_hidden_layers))
        for layer in self.layers:
            layer.config_ref = c
        if getattr(c, "loom_hires_blocks", 0) > 0:
            Bn = int(c.loom_hires_blocks)
            D = d * int(c.loom_hires_n)
            self.hires_D = D
            self.hires_emb_proj = nn.Linear(d, D, bias=False)
            self.hires_head_proj = nn.Linear(D, d, bias=False)
            self.hires_R = nn.ModuleList([nn.Linear(D, d, bias=False) for _ in range(Bn)])
            self.hires_W = nn.ModuleList([nn.Linear(d, D, bias=False) for _ in range(Bn)])
            self.hires_aR = nn.Parameter(torch.full((Bn,), -2.1972246))
            self.hires_aW = nn.Parameter(torch.full((Bn,), -2.1972246))
            self.hires_norms = nn.ModuleList([RMSNorm(D) for _ in range(Bn)])
            self.hires_head_norm = RMSNorm(d)
        self.l3 = nn.ModuleDict()
        if getattr(c, "l3_layers", ()):
            counts = getattr(c, "l3_counts", None)
            if not counts or len(counts) != c.vocab_size:
                counts = [max(1, int(c.l3_kmax) // 2)] * c.vocab_size
            for li in c.l3_layers:
                self.l3[str(int(li))] = L3Lookup(
                    c.vocab_size, d, c.l3_demb, c.l3_dup, c.l3_kmax, counts, drop=float(getattr(c, "l3_drop", 0.0))
                )
        if c.lex_head:
            self.lex_head = LexBinHead(c.vocab_size, d, 0.02, c.lex_order)
            self.head = None
        else:
            self.lex_head = None
            self.head = nn.Linear(d, c.vocab_size, bias=False)
        self.count_norm = nn.LayerNorm(d) if (getattr(c, "count_embed", False) and getattr(c, "count_amp", False)) else None
        self.count_amp = bool(getattr(c, "count_amp", False))
        _div = math.sqrt(d) * (0.02 ** 2)
        self.embed_write = TelarEmbedWrite(
            d, c.telar_heads, c.head_dim, c.telar_slots, c.telar_dr,
            eps=1e-6, m_emb_norm=c.telar_m_emb_norm, divisor=_div,
        )

        if c.attn_res == "delta_block":
            self.depth_a = nn.ModuleList(DepthMix(d, c.depth_route_dim) for _ in range(c.num_hidden_layers))
            self.depth_f = nn.ModuleList(DepthMix(d, c.depth_route_dim) for _ in range(c.num_hidden_layers))
            self.depth_out = DepthMix(d, c.depth_route_dim)
        else:
            self.depth_a = self.depth_f = self.depth_out = None
        if c.esc_mix:
            self.mix_a = nn.Parameter(torch.zeros(c.num_hidden_layers, d))
            self.mix_f = nn.Parameter(torch.zeros(c.num_hidden_layers, d))
        else:
            self.mix_a = self.mix_f = None

        if c.unet_skips:
            n_skips = c.num_hidden_layers // 2
            self.unet_scales = nn.Parameter(
                torch.zeros(n_skips, d) if c.unet_per_channel else torch.zeros(n_skips)
            )
        else:
            self.unet_scales = None

        if c.rosa_layer0:
            self.rosa_scale = nn.Parameter(torch.zeros(d))
            self.rosa_gate = nn.Linear(d, 1, bias=False)
        if c.rosa_mid_canon:
            self.rosa_mid_scale = nn.Parameter(torch.zeros(d))
            self.rosa_mid_gate = nn.Linear(d, 1, bias=False)

        # Pointer + output branch router
        ph = c.pointer_heads
        assert c.pointer % ph == 0
        self.ptr_heads = ph
        self.ptr_head_dim = c.pointer // ph
        self.pointer = nn.Linear(d, 3 * c.pointer, bias=False)
        if c.pointer_multilayer:
            assert ph == 4, "pointer_multilayer expects pointer_heads=4"
            self.pointer_mid = nn.Linear(d, 3 * (2 * self.ptr_head_dim), bias=False)
        else:
            self.pointer_mid = None
        self.n_suf_branches = 6 if c.canon_suffix_branch else 5
        n_branches = 1 + ph + self.n_suf_branches
        self.n_branches = n_branches
        self.gate = nn.Linear(d, n_branches, bias=False)
        self.n_stats = 14 if c.suffix_discount_v5 else 6
        self.suf_v4_gate = nn.Linear(self.n_stats, n_branches, bias=False)
        self.ptr_log_temp = nn.Parameter(torch.zeros(ph, dtype=torch.float32))
        self.ptr_dist_bias = nn.Parameter(torch.zeros(ph, c.pointer_dist_buckets, dtype=torch.float32))
        self.ptr_freq_scale = nn.Parameter(torch.zeros(ph, dtype=torch.float32))
        self.ptr_lex_bias_h = nn.Parameter(torch.zeros(ph, 3, dtype=torch.float32))
        self.suf56_log_w = nn.Parameter(torch.tensor([2.0, 4.0, 0.0], dtype=torch.float32))
        self.suf_discount_raw = nn.Parameter(torch.full((4,), -1.0, dtype=torch.float32)) if c.suffix_discount_v5 else None
        init_dec = math.log(math.expm1(max(1e-6, c.suffix_recency_decay)))
        self.suf_recency = nn.Parameter(torch.full((self.n_suf_branches,), init_dec, dtype=torch.float32))
        self.suf_canon_log_w = nn.Parameter(torch.tensor([0.0, 2.0, 4.0], dtype=torch.float32)) if c.canon_suffix_branch else None

        # Shared lexical tables + OSR/MF/context/PLE reader
        self.ple_layers = ()
        self.lex_v4_mods = ()
        self.ple_split = bool(c.ple_separate and c.uni_dim > 0)
        if c.lex_tables > 0:
            self.lex_v4_mods = _primes_below(c.lex_buckets, c.lex_tables)
            self.lex_embs = nn.ModuleList(nn.Embedding(m, c.lex_dim) for m in self.lex_v4_mods)
            in_dim_h = c.lex_tables * c.lex_dim
            in_dim_u = c.uni_dim
            self.in_dim_h = in_dim_h
            self.in_dim_u = in_dim_u
            self.lex_gates = nn.Linear(d, c.lex_tables, bias=False)
            if c.ple_mf:
                self.ple_mf_q = nn.ModuleList(nn.Linear(d, c.ple_mf_dim, bias=False) for _ in range(c.lex_tables))
                self.ple_mf_k = nn.ModuleList(nn.Linear(c.lex_dim, c.ple_mf_dim, bias=False) for _ in range(c.lex_tables))
                self.ple_mf_tau = nn.Parameter(torch.full((c.lex_tables,), 0.1))
                self.ple_mf_bias = nn.Parameter(torch.zeros(c.lex_tables))
            else:
                self.ple_mf_q = None
            if c.ple_ctx_gate:
                self.ple_ctx_down = nn.Linear(d, c.ple_ctx_rank, bias=False)
                self.ple_ctx_up = nn.Linear(c.ple_ctx_rank, 2 * (in_dim_h + in_dim_u), bias=False)
            else:
                self.ple_ctx_up = None
            if c.uni_dim > 0:
                self.uni_emb = nn.Embedding(c.vocab_size, c.uni_dim)
            else:
                self.uni_emb = None
            if c.ple_conv:
                self.ple_conv_h = CausalCanonConv(in_dim_h)
                self.ple_conv_u = CausalCanonConv(in_dim_u) if in_dim_u > 0 else None
            else:
                self.ple_conv_h = None
                self.ple_conv_u = None
            if c.ple_input:
                self.ple_in_h = nn.Linear(in_dim_h, d, bias=False)
                self.ple_in_u = nn.Linear(in_dim_u, d, bias=False) if in_dim_u > 0 else None
                self.ple_in_gate = nn.Linear(d, 2 if self.ple_split else 1, bias=False)
            else:
                self.ple_in_h = None
                self.ple_in_u = None
                self.ple_in_gate = None
            self.ple_layers = _ple_layer_indices(c.num_hidden_layers, c.ple_sites)
            self._ple_pos = {layer: pos for pos, layer in enumerate(self.ple_layers)}
            n_sites = len(self.ple_layers)
            self.ple_rank_h = min(c.ple_rank_h, in_dim_h)
            self.ple_rank_u = min(c.ple_rank_u, in_dim_u) if in_dim_u > 0 else 0
            self.ple_down_h = nn.Linear(in_dim_h, self.ple_rank_h, bias=False)
            self.ple_gate_h = nn.ModuleList(nn.Linear(d, self.ple_rank_h, bias=False) for _ in range(n_sites))
            self.ple_up_h = nn.ModuleList(nn.Linear(self.ple_rank_h, d, bias=False) for _ in range(n_sites))
            if self.ple_split:
                self.ple_down_u = nn.Linear(in_dim_u, self.ple_rank_u, bias=False)
                self.ple_gate_u = nn.ModuleList(nn.Linear(d, self.ple_rank_u, bias=False) for _ in range(n_sites))
                self.ple_up_u = nn.ModuleList(nn.Linear(self.ple_rank_u, d, bias=False) for _ in range(n_sites))
                self.ple_log_scale = nn.Parameter(torch.zeros(n_sites, 2))
            else:
                self.ple_down_u = None
                self.ple_log_scale = nn.Parameter(torch.zeros(n_sites))
            # Persistent deterministic tokenizer tables (populated from tokenizer.json before training)
            self.register_buffer("canon_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
            self.register_buffer("suffix_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
            self.register_buffer("prefix_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        else:
            self.lex_embs = None
            self.ple_mf_q = None
            self.ple_down_h = None

        self.demand_ctrl = bool(getattr(c, "demand_ctrl", False))
        self.ctrl_beta0 = None
        if self.demand_ctrl:
            self.ctrl_alpha_max = float(c.ctrl_alpha_max)
            self.ctrl_g_min = float(c.ctrl_g_min)
            src = str(getattr(c, "ctrl_source", "both"))
            self.ctrl_conv = CausalCanonConv(d) if src in ("conv", "both") else None
            self.ctrl_fc_conv = nn.Linear(d, c.ctrl_du, bias=True) if self.ctrl_conv is not None else None
            if getattr(self, "lex_embs", None) is not None and src in ("lex", "both"):
                self.ctrl_fc_lex = nn.Linear(self.in_dim_h + self.in_dim_u, c.ctrl_du, bias=True)
            else:
                self.ctrl_fc_lex = None
            assert self.ctrl_fc_conv is not None or self.ctrl_fc_lex is not None
            self.ctrl_out = nn.Linear(c.ctrl_du, 1, bias=True)
            self.ctrl_w_alpha = nn.Parameter(torch.zeros(c.num_hidden_layers))
            self.ctrl_b_alpha = nn.Parameter(torch.zeros(c.num_hidden_layers))
            self.ctrl_theta = nn.Parameter(torch.full((c.num_hidden_layers,), 3.0))
            self.ctrl_lam_r = nn.Parameter(torch.full((c.num_hidden_layers,), 0.5))
            self.ctrl_lam_c = nn.Parameter(torch.full((c.num_hidden_layers,), 0.5))
            self.ctrl_beta0 = nn.Parameter(torch.full((c.num_hidden_layers, self.telar_heads), float(c.ctrl_beta_init)))
            self.ctrl_beta1 = nn.Parameter(torch.zeros(c.num_hidden_layers, self.telar_heads))
        else:
            self.ctrl_conv = None
            self.ctrl_fc_conv = None
            self.ctrl_fc_lex = None
            self.ctrl_out = None
            self.ctrl_w_alpha = None
            self.ctrl_b_alpha = None
            self.ctrl_theta = None
            self.ctrl_lam_r = None
            self.ctrl_lam_c = None
            self.ctrl_beta1 = None

        if c.logit_calib:
            self.calib_a = nn.Parameter(torch.zeros(()))
            self.calib_b = nn.Parameter(torch.zeros(()))
        else:
            self.calib_a = None
            self.calib_b = None

        max_len = c.max_position_embeddings
        pos = torch.arange(max_len, dtype=torch.float32)
        rope_dim = c.rope_dim
        half = rope_dim // 2
        phase = pos[:, None] * (10000.0 ** (-torch.arange(half, dtype=torch.float32) / half))
        self.register_buffer("cos", phase.cos()[None, None])
        self.register_buffer("sin", phase.sin()[None, None])
        self.register_buffer("tri", torch.ones(max_len, max_len, dtype=torch.bool).tril())
        dist_m = (pos[:, None] - pos[None, :]).clamp_min(0.0)
        self.register_buffer("log_dist_mat", torch.log1p(dist_m))
        nb = c.pointer_dist_buckets
        dist_l = dist_m.long()
        exact = min(8, nb)
        if nb <= exact:
            buckets = dist_l.clamp(max=nb - 1)
        else:
            max_d = max(exact + 1, max_len - 1)
            ratio = torch.log(dist_l.clamp_min(exact).float() / float(exact)) / math.log(float(max_d) / float(exact))
            far = exact + (ratio * (nb - exact - 1)).long()
            buckets = torch.where(dist_l < exact, dist_l, far.clamp(max=nb - 1))
        self.register_buffer("dist_buckets", buckets)
        init_b = [0.0] + [-2.0] * ph + [-3.2, -2.6, -2.2, -1.8, -1.8]
        if c.canon_suffix_branch:
            init_b.append(-2.8)
        self.register_buffer("router_bias_init", torch.tensor(init_b, dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self):
        c = self.config
        res_std = 0.02 / math.sqrt(2 * c.num_hidden_layers)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, RMSNorm):
                nn.init.ones_(m.weight)
        if self.head is not None:
            nn.init.normal_(self.head.weight, 0.0, 0.007)
        if self.lex_head is not None:
            nn.init.normal_(self.lex_head.node_emb.weight, 0.0, 0.007)
            nn.init.zeros_(self.lex_head.node_bias.weight)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.suf_v4_gate.weight)
        nn.init.zeros_(self.ptr_log_temp)
        nn.init.zeros_(self.ptr_dist_bias)
        nn.init.zeros_(self.ptr_freq_scale)
        nn.init.zeros_(self.ptr_lex_bias_h)
        with torch.no_grad():
            self.suf56_log_w.copy_(torch.tensor([2.0, 4.0, 0.0]))
            if self.suf_canon_log_w is not None:
                self.suf_canon_log_w.copy_(torch.tensor([0.0, 2.0, 4.0]))
        if c.rosa_layer0:
            nn.init.zeros_(self.rosa_scale)
            nn.init.zeros_(self.rosa_gate.weight)
        if c.rosa_mid_canon:
            nn.init.zeros_(self.rosa_mid_scale)
            nn.init.zeros_(self.rosa_mid_gate.weight)
        if getattr(self, "lex_embs", None) is not None:
            for tbl in self.lex_embs:
                nn.init.normal_(tbl.weight, 0.0, 0.01)
            if self.uni_emb is not None:
                nn.init.normal_(self.uni_emb.weight, 0.0, 0.02)
            nn.init.zeros_(self.lex_gates.weight)
            if self.ple_mf_q is not None:
                with torch.no_grad():
                    self.ple_mf_tau.fill_(0.1)
                nn.init.zeros_(self.ple_mf_bias)
            for conv in (self.ple_conv_h, getattr(self, "ple_conv_u", None)):
                if conv is not None:
                    nn.init.zeros_(conv.weight)
            if self.ple_in_gate is not None:
                nn.init.zeros_(self.ple_in_gate.weight)
            if getattr(self, "ple_gate_h", None) is not None:
                for gm, um in zip(self.ple_gate_h, self.ple_up_h):
                    nn.init.zeros_(gm.weight)
                    nn.init.normal_(um.weight, 0.0, res_std)
                if self.ple_split:
                    for gm, um in zip(self.ple_gate_u, self.ple_up_u):
                        nn.init.zeros_(gm.weight)
                        nn.init.normal_(um.weight, 0.0, res_std)
            if getattr(self, "ple_log_scale", None) is not None:
                nn.init.zeros_(self.ple_log_scale)
        if self.unet_scales is not None:
            nn.init.zeros_(self.unet_scales)
        if self.demand_ctrl:
            nn.init.zeros_(self.ctrl_w_alpha)
            nn.init.zeros_(self.ctrl_b_alpha)
            with torch.no_grad():
                self.ctrl_theta.fill_(3.0)
                self.ctrl_lam_r.fill_(0.5)
                self.ctrl_lam_c.fill_(0.5)
                self.ctrl_beta0.fill_(float(c.ctrl_beta_init))
                self.ctrl_beta1.zero_()
        if c.logit_calib:
            nn.init.zeros_(self.calib_a)
            nn.init.zeros_(self.calib_b)
        nn.init.zeros_(self.lag)
        if self.lag2 is not None:
            nn.init.zeros_(self.lag2)
        if self.v_gate is not None:
            nn.init.constant_(self.v_gate, -2.0)
        if self.x0_gate is not None:
            nn.init.zeros_(self.x0_gate)
        if c.attn_res == "delta_block":
            for mix in list(self.depth_a) + list(self.depth_f) + [self.depth_out]:
                nn.init.zeros_(mix.q)
                nn.init.ones_(mix.norm_gain)
            if self.mix_a is not None:
                nn.init.zeros_(self.mix_a)
                nn.init.zeros_(self.mix_f)
        for layer in self.layers:
            # LoomFormer special initialization
            loom = layer.loom
            nn.init.normal_(loom.W_o.weight, 0.0, res_std)
            nn.init.zeros_(loom.W_sg.weight)
            loom.W_sg.bias.data.fill_(0.0)
            read_bias = math.log(0.05 / (1.0 - 0.05))
            stat_bias = math.log(0.99 / (1.1 - 0.99))
            for arm in ("q", "k", "v", "o"):
                rg = getattr(loom, f"W_rg_{arm}")
                srg = getattr(loom, f"W_rg_bar_{arm}")
                qb = getattr(loom, f"q_bar_{arm}")
                nn.init.zeros_(rg.weight)
                nn.init.zeros_(srg.weight)
                rg.bias.data.fill_(read_bias)
                srg.bias.data.fill_(stat_bias)
                if arm == "v":
                    qb.data.normal_(0.0, loom.d_k ** -0.5)
                else:
                    qb.data.zero_()
            loom.c_qk.data.fill_(1.0)
            loom.c_vo.data.fill_(1.0)
            loom.W_r2_v.weight.data.copy_(loom.W_r2_o.weight.data)
            if layer.write_M:
                loom.W_wg.bias.data.fill_(math.log(0.1 / 0.9))
                layer.ffn_W_wg.bias.data.fill_(math.log(0.1 / 0.9))
                if hasattr(layer.ffn_m, "down"):
                    nn.init.normal_(layer.ffn_m.down.weight, 0.0, res_std)
                else:
                    nn.init.normal_(layer.ffn_m.down_s.weight, 0.0, res_std / math.sqrt(2.0))
                    nn.init.normal_(layer.ffn_m.down_r.weight, 0.0, res_std / math.sqrt(2.0))
            if layer.ffn is not None:
                nn.init.normal_(layer.ffn.down.weight, 0.0, res_std)
            if layer.shared_ffn is not None:
                nn.init.normal_(layer.shared_ffn.down.weight, 0.0, res_std)
            if layer.shared_gate is not None:
                nn.init.zeros_(layer.shared_gate.weight)
            if layer.router is not None:
                nn.init.normal_(layer.router.weight, 0.0, 0.02)
                for m in layer.reduce:
                    nn.init.normal_(m.weight, 0.0, res_std)
        self.embed_write.W_wg.bias.data.fill_(math.log(0.1 / 0.9))
        if getattr(self, "hires_emb_proj", None) is not None:
            with torch.no_grad():
                dd = self.config.hidden_size
                self.hires_emb_proj.weight.zero_()
                self.hires_emb_proj.weight[:dd, :].copy_(torch.eye(dd))
                self.hires_head_proj.weight.zero_()
                self.hires_head_proj.weight[:, :dd].copy_(torch.eye(dd))

    @torch.no_grad()
    def update_router_biases(self, gamma: float = 0.005):
        for layer in self.layers:
            if layer.router is not None and self.config.moe_bias_balance:
                if gamma > 0.0 and layer._last_load is not None:
                    load = layer._last_load.float()
                    expected = load.mean()
                    layer.router_bias.add_(gamma * torch.sign(expected - load))
                layer._last_load = None

    def _causal_suffix_masks(self, ids, allowed):
        b, t = ids.shape
        strict_prev = allowed & self.tri[:t, :t].tril(diagonal=-1)
        eq0 = (ids[:, :, None] == ids[:, None, :]) & strict_prev
        m1 = eq0

        def shift_diag(m):
            out = torch.zeros_like(m)
            if t > 1:
                out[:, 1:, 1:] = m[:, :-1, :-1]
            return out

        same_prev_doc = strict_prev & shift_diag(allowed)
        m2 = m1 & shift_diag(eq0) & same_prev_doc
        m3 = m2 & shift_diag(m2) & same_prev_doc
        m4 = m3 & shift_diag(m3) & same_prev_doc
        m5 = m4 & shift_diag(m4) & same_prev_doc
        m6 = m5 & shift_diag(m5) & same_prev_doc
        m_skip = m1 & shift_diag(shift_diag(eq0)) & same_prev_doc & shift_diag(same_prev_doc)
        cont_toks = F.pad(ids[:, 1:], (0, 1), value=0)
        return eq0, same_prev_doc, m1, m2, m3, m4, m5, m6, m_skip, cont_toks

    def _local_context(self, ids):
        eos = self.config.eos_token_id
        w = rms_norm(self.tokens(ids)).detach()
        t = w.size(1)
        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos)
        prev2 = F.pad(prev1[:, :-1], (1, 0), value=eos)
        p1 = torch.zeros_like(w)
        p2 = torch.zeros_like(w)
        if t > 1:
            p1[:, 1:] = w[:, :-1]
        if t > 2:
            p2[:, 2:] = w[:, :-2]
        valid1 = ((ids != eos) & (prev1 != eos)).unsqueeze(-1).to(w.dtype)
        valid2 = ((ids != eos) & (prev1 != eos) & (prev2 != eos)).unsqueeze(-1).to(w.dtype)
        return (w + (1.0 / math.sqrt(2.0)) * p1 * valid1 + 0.5 * p2 * valid2) / math.sqrt(3.0)

    def _lexical_features(self, ids):
        c = self.config
        eos = c.eos_token_id
        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        prev2 = F.pad(prev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
        cid = self.canon_table[ids]
        cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
        cprev3 = F.pad(cprev2[:, :-1], (1, 0), value=eos).masked_fill(
            (ids == eos) | (prev1 == eos) | (prev2 == eos), eos
        )
        suf_id = self.suffix_table[ids]
        pref_id = self.prefix_table[ids]
        mods = self.lex_v4_mods
        all_idxs = [
            (prev1 * 40503 + ids) % mods[0],                                              # 0: raw bigram
            (cid * 32771 + cprev1) % mods[1],                                             # 1: canon bigram
            (cprev2 * 68917 + cprev1 * 31337 + cid) % mods[min(2, len(mods) - 1)],        # 2: canon trigram
            (cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid) % mods[min(3, len(mods) - 1)],  # 3: canon 4g
            (cprev2 * 92821 + cid) % mods[min(4, len(mods) - 1)],                          # 4: canon skip-bigram
            (cprev1 * 65599 + suf_id) % mods[min(5, len(mods) - 1)],                       # 5: morph suffix bigram
            (prev2 * 104729 + prev1 * 40503 + ids) % mods[min(6, len(mods) - 1)],          # 6: raw trigram
            (cprev1 * 92821 + pref_id * 31337 + suf_id) % mods[min(7, len(mods) - 1)],     # 7: morph pref+suf
        ]
        if c.lex_tables > 8:
            cprev4 = F.pad(cprev3[:, :-1], (1, 0), value=eos).masked_fill(
                (ids == eos) | (prev1 == eos) | (prev2 == eos), eos
            )
            prev3 = F.pad(prev2[:, :-1], (1, 0), value=eos).masked_fill(
                (ids == eos) | (prev1 == eos) | (prev2 == eos), eos
            )
            all_idxs.extend([
                (cprev4 * 262147 + cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid) % mods[min(8, len(mods) - 1)],  # 8: canon 5g
                (prev3 * 262147 + prev2 * 104729 + prev1 * 40503 + ids) % mods[min(9, len(mods) - 1)],  # 9: raw 4g
                (cprev3 * 92821 + cprev1 * 65599 + cid) % mods[min(10, len(mods) - 1)],        # 10: canon skip-trigram
                (prev2 * 68917 + ids) % mods[min(11, len(mods) - 1)],                          # 11: raw skip-bigram
                (cprev2 * 92821 + cprev1 * 65599 + suf_id) % mods[min(12, len(mods) - 1)],     # 12: morph suffix trigram
                (cprev1 * 65599 + pref_id) % mods[min(13, len(mods) - 1)],                     # 13: morph prefix bigram
                (cprev3 * 92821 + cid) % mods[min(14, len(mods) - 1)],                         # 14: canon skip-4
                (cprev2 * 92821 + pref_id * 31337 + suf_id) % mods[min(15, len(mods) - 1)],    # 15: morph pref+suf+prev2
            ])
        return all_idxs[: c.lex_tables], cid

    def _read_lexical(self, ids, x, lex_drop_t=None):
        c = self.config
        eos = c.eos_token_id
        t = ids.size(1)
        doc = (ids == eos).cumsum(-1)
        idxs, cid = self._lexical_features(ids)
        ctx = self._local_context(ids)

        rows = []
        for j, (tbl, ix) in enumerate(zip(self.lex_embs, idxs)):
            row = rms_norm(tbl(ix))
            if self.ple_mf_q is not None:
                q = rms_norm(self.ple_mf_q[j](ctx))
                k = rms_norm(self.ple_mf_k[j](row))
                cos = (q * k.to(q.dtype)).sum(-1) / float(c.ple_mf_dim)
                gate = 2.0 * torch.sigmoid(self.ple_mf_tau[j].float() * cos.float() + self.ple_mf_bias[j].float())
                row = row * gate.to(row.dtype).unsqueeze(-1)
            rows.append(row)
        if self.training:
            if lex_drop_t is not None:
                keep_t = (1.0 - lex_drop_t.float()).clamp_min(1e-6)
                bsz = rows[0].shape[0]
                tsz = rows[0].shape[1]
                m = (torch.rand(bsz, tsz, len(rows), device=rows[0].device, dtype=torch.float32) < keep_t).float() / keep_t
                m = m.to(rows[0].dtype)
                rows = [row * m[..., j:j + 1] for j, row in enumerate(rows)]
            elif c.lex_drop > 0.0:
                keep = 1.0 - c.lex_drop
                bsz = rows[0].shape[0]
                tsz = rows[0].shape[1]
                m = (torch.rand(bsz, tsz, len(rows), device=rows[0].device, dtype=torch.float32) < keep).float() / keep
                m = m.to(rows[0].dtype)
                rows = [row * m[..., j:j + 1] for j, row in enumerate(rows)]
        H = torch.cat(rows, dim=-1)  # [B,T,K*lex_dim]

        U = None
        if self.uni_emb is not None:
            U = rms_norm(self.uni_emb(ids))
        pre_h = post_h = pre_u = post_u = None
        if self.ple_ctx_up is not None:
            g = 2.0 * torch.sigmoid(self.ple_ctx_up(self.ple_ctx_down(ctx)).float())
            d_h, d_u = self.in_dim_h, self.in_dim_u
            pre_h = g[..., :d_h]
            post_h = g[..., d_h : 2 * d_h]
            if U is not None:
                pre_u = g[..., 2 * d_h : 2 * d_h + d_u]
                post_u = g[..., 2 * d_h + d_u :]
        if pre_h is not None:
            H = H * pre_h.to(H.dtype)
        if self.ple_conv_h is not None:
            H = H + F.silu(self.ple_conv_h(rms_norm(H), doc))
        if post_h is not None:
            H = H * post_h.to(H.dtype)
        if U is not None:
            if pre_u is not None:
                U = U * pre_u.to(U.dtype)
            if self.ple_conv_u is not None:
                U = U + F.silu(self.ple_conv_u(rms_norm(U), doc))
            if post_u is not None:
                U = U * post_u.to(U.dtype)

        # Per-table hidden gates at the input injection (cheap; same idea as lex_v4_gates).
        if self.lex_gates is not None and self.config.ple_input:
            g_tab = torch.sigmoid(self.lex_gates(x) - 1.5)  # [B,T,K]
            H_in = (H.view(ids.size(0), t, c.lex_tables, c.lex_dim) * g_tab.unsqueeze(-1)).reshape(ids.size(0), t, -1)
        else:
            H_in = H
        if self.ple_in_h is not None:
            g_in = 2.0 * torch.sigmoid(self.ple_in_gate(x).float())
            if self.ple_in_gate.out_features == 1:
                inj = self.ple_in_h(H_in)
                if U is not None and self.ple_in_u is not None:
                    inj = inj + self.ple_in_u(U)
                inj = g_in[..., 0:1].to(inj.dtype) * inj
            else:
                inj = g_in[..., 0:1].to(H_in.dtype) * self.ple_in_h(H_in)
                if U is not None and self.ple_in_u is not None:
                    inj = inj + g_in[..., 1:2].to(U.dtype) * self.ple_in_u(U)
            x = x + inj.float()

        u_h = rms_norm(self.ple_down_h(H)) if self.ple_down_h is not None else None
        u_u = rms_norm(self.ple_down_u(U)) if self.ple_down_u is not None and U is not None else None
        return x, u_h, u_u, cid, doc, H, U

    def _ple_residual(self, h, u_h, u_u, layer_idx):
        pos = self._ple_pos[layer_idx]
        hn = rms_norm(h)
        gh = torch.sigmoid(self.ple_gate_h[pos](hn).float() - 2.0)
        yh = self.ple_up_h[pos]((u_h * gh.to(u_h.dtype)).to(self.ple_up_h[pos].weight.dtype))
        if self.ple_split:
            out = yh * torch.exp(self.ple_log_scale[pos, 0].float().clamp(-3.0, 1.5)).to(yh.dtype)
            if u_u is not None:
                gu = torch.sigmoid(self.ple_gate_u[pos](hn).float() - 2.0)
                yu = self.ple_up_u[pos]((u_u * gu.to(u_u.dtype)).to(self.ple_up_u[pos].weight.dtype))
                out = out + yu * torch.exp(self.ple_log_scale[pos, 1].float().clamp(-3.0, 1.5)).to(yu.dtype)
            return out
        return yh * torch.exp(self.ple_log_scale[pos].float().clamp(-3.0, 1.5)).to(yh.dtype)

    def _rosa_layer0_inject(self, ids, x, m2, m3, m4, m5, m6, cont_toks):
        t = ids.size(1)
        pos_idx = torch.arange(1, t + 1, device=ids.device, dtype=torch.long)[None, None, :]
        stride = t + 2
        prio = (
            m6.long() * (5 * stride + pos_idx)
            + m5.long() * (4 * stride + pos_idx)
            + m4.long() * (3 * stride + pos_idx)
            + m3.long() * (2 * stride + pos_idx)
            + m2.long() * pos_idx
        )
        best_val, best_j = prio.max(dim=-1)
        has_rosa = (best_val > 0).unsqueeze(-1).to(x.dtype)
        pred_tok = cont_toks.gather(-1, best_j)
        rosa_emb = rms_norm(self.tokens(pred_tok))
        gate = torch.sigmoid(self.rosa_gate(x) - 1.5).to(x.dtype)
        return x + (self.rosa_scale.to(x.dtype) * gate * has_rosa) * rosa_emb

    def _rosa_mid_canon_inject(self, h, cid, allowed, m3, m4):
        t = cid.size(1)
        with torch.no_grad():
            strict_prev = allowed & self.tri[:t, :t].tril(diagonal=-1)
            cm1 = (cid[:, :, None] == cid[:, None, :]) & strict_prev

            def shift_d(m):
                out = torch.zeros_like(m)
                if t > 1:
                    out[:, 1:, 1:] = m[:, :-1, :-1]
                return out

            same_prev_doc = strict_prev & shift_d(allowed)
            cm2 = cm1 & shift_d(cm1) & same_prev_doc
            cm3 = cm2 & shift_d(cm2) & same_prev_doc
            cm4 = cm3 & shift_d(cm3) & same_prev_doc
            pos_idx = torch.arange(1, t + 1, device=cid.device, dtype=torch.long)[None, None, :]
            stride = t + 2
            prio = (
                m4.long() * (4 * stride + pos_idx)
                + cm4.long() * (3 * stride + pos_idx)
                + m3.long() * (2 * stride + pos_idx)
                + cm3.long() * (stride + pos_idx)
                + cm2.long() * pos_idx
            )
            best_val, best_j = prio.max(dim=-1)
            has_mid = (best_val > 0).unsqueeze(-1).to(h.dtype)
        h_cont = F.pad(h[:, 1:, :], (0, 0, 0, 1))
        idx_exp = best_j.unsqueeze(-1).expand(-1, -1, h.size(-1))
        gathered = rms_norm(h_cont.gather(1, idx_exp))
        gate = torch.sigmoid(self.rosa_mid_gate(rms_norm(h)) - 2.0).to(h.dtype)
        return h + (self.rosa_mid_scale.to(h.dtype) * gate * has_mid) * gathered

    def _suffix_branches(self, ids, cid, allowed, precomp):
        c = self.config
        eq0, same_prev_doc, m1, m2, m3, m4, m5, m6, m_skip, cont_toks = precomp
        t = ids.size(1)
        pos = torch.arange(t, device=ids.device, dtype=torch.float32)
        dist = (pos[:, None] - pos[None, :]).clamp_min(0.0) / float(max(1, c.max_position_embeddings))
        decays = F.softplus(self.suf_recency.float())

        div_list: list[torch.Tensor] = []
        ent_list: list[torch.Tensor] = []
        raw_masks: list[torch.Tensor] = []
        if c.suffix_discount_v5 and self.suf_discount_raw is not None:
            discounts = torch.sigmoid(self.suf_discount_raw.float())
            for idx_k, (mk, mk1) in enumerate(((m1, m2), (m2, m3), (m3, m4), (m4, m5))):
                with torch.no_grad():
                    ordinal = 1 + mk1.sum(dim=-1)
                    first_j = F.pad(ordinal[:, 1:] == 1, (0, 1), value=False)
                    ord_j = F.pad(ordinal[:, 1:], (0, 1), value=1).float()
                    cnt_k = mk.float().sum(dim=-1)
                    uniq_k = (mk & first_j[:, None, :]).float().sum(dim=-1)
                    div_k = uniq_k / cnt_k.clamp_min(1.0)
                    om1 = (ord_j - 1.0).clamp_min(1.0)
                    inc_j = ord_j * torch.log(ord_j.clamp_min(1.0)) - (ord_j - 1.0) * torch.log(om1)
                    sum_clogc = (mk.float() * inc_j[:, None, :]).sum(dim=-1)
                    h_k = (torch.log(cnt_k.clamp_min(1.0)) - sum_clogc / cnt_k.clamp_min(1.0)).clamp_min(0.0)
                    div_list.append(div_k)
                    ent_list.append(h_k)
                raw_masks.append(mk.float() * (1.0 - discounts[idx_k] * first_j[:, None, :].float()))
        else:
            raw_masks = [m1.float(), m2.float(), m3.float(), m4.float()]

        ow = F.softplus(self.suf56_log_w.float())
        m56 = ow[0] * (m5 & ~m6).float() + ow[1] * m6.float() + ow[2] * (m_skip & ~m3).float()
        raw_masks.append(m56)

        if c.canon_suffix_branch:
            strict_prev = allowed & self.tri[:t, :t].tril(diagonal=-1)
            ceq0 = (cid[:, :, None] == cid[:, None, :]) & strict_prev

            def shift_d(m):
                out = torch.zeros_like(m)
                if t > 1:
                    out[:, 1:, 1:] = m[:, :-1, :-1]
                return out

            same_doc_c = strict_prev & shift_d(allowed)
            cm2 = ceq0 & shift_d(ceq0) & same_doc_c
            cm3 = cm2 & shift_d(ceq0 & shift_d(ceq0)) & same_doc_c
            cm1 = ceq0 & ~m1
            cm2 = cm2 & ~m2
            cm3 = cm3 & ~m3
            cw = F.softplus(self.suf_canon_log_w.float()).clamp(-4.0, 12.0)
            canon_mask = cw[0] * cm1.float() + cw[1] * cm2.float() + cw[2] * cm3.float()
            raw_masks.append(canon_mask)

        weights_list: list[torch.Tensor] = []
        has_match_list: list[torch.Tensor] = []
        for idx_k, wk in enumerate(raw_masks):
            wk = wk * torch.exp(-decays[idx_k] * dist)[None, :, :]
            denom = wk.sum(dim=-1, keepdim=True)
            has_k = denom.squeeze(-1) > 0.0
            wk = torch.where(denom > 0.0, wk / denom.clamp_min(1e-12), torch.zeros_like(wk))
            weights_list.append(wk)
            has_match_list.append(has_k)

        with torch.no_grad():
            c1 = torch.log1p(m1.float().sum(dim=-1))
            c2 = torch.log1p(m2.float().sum(dim=-1))
            c3 = torch.log1p(m3.float().sum(dim=-1))
            c4 = torch.log1p(m4.float().sum(dim=-1))
            c56 = torch.log1p((m5 | m6 | m_skip).float().sum(dim=-1))
            max_ord = (
                m1.any(-1).float() + m2.any(-1).float() + m3.any(-1).float()
                + m4.any(-1).float() + m5.any(-1).float() + m6.any(-1).float()
            ) / 6.0
            feats_seq = [c1, c2, c3, c4, c56, max_ord]
            if c.suffix_discount_v5:
                feats_seq.extend(div_list)
                feats_seq.extend(ent_list)
            v4_feats = torch.stack(feats_seq, dim=-1)
        return weights_list, has_match_list, v4_feats, cont_toks

    def distributions(self, ids, aux=False, lex_drop_t=None, resid_drop_t=None,
                      count_tokens=None, count_scores=None):
        c = self.config
        b, t = ids.shape
        eos = c.eos_token_id
        doc = (ids == eos).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]) & self.tri[:t, :t]
        precomp = self._causal_suffix_masks(ids, allowed)
        _, _, m1, m2, m3, m4, m5, m6, m_skip, cont_toks = precomp

        e_in = self.tokens(ids)
        if count_tokens is not None:
            if self.head is None:
                raise ValueError("COUNT embedding requires flat output head")
            vecs = F.embedding(count_tokens.long(), self.head.weight)
            wts = count_scores.to(torch.float32).exp().to(vecs.dtype)
            f_count = (vecs * wts.unsqueeze(-1)).sum(dim=(-3, -2)) / float(self.config.count_num_orders)
            comb = e_in + f_count.to(e_in.dtype)
            if self.count_amp and self.count_norm is not None:
                x = self.count_norm(comb.float()).to(comb.dtype) * math.sqrt(float(e_in.size(-1)))
            else:
                x = rms_norm(comb)
        else:
            x = rms_norm(e_in)
        prev_x = F.pad(x[:, :-1], (0, 0, 1, 0))
        x = x + self.lag.to(x.dtype) * prev_x * (ids != eos).unsqueeze(-1)
        if self.lag2 is not None and t >= 2:
            prev1_id = F.pad(ids[:, :-1], (1, 0), value=eos)
            prev2_x = F.pad(x[:, :-2], (0, 0, 2, 0))
            valid2 = (ids != eos) & (prev1_id != eos)
            x = x + self.lag2.to(x.dtype) * prev2_x * valid2.unsqueeze(-1)

        u_h = u_u = cid = None
        H_lex = U_lex = None
        if self.lex_embs is not None:
            x, u_h, u_u, cid, doc, H_lex, U_lex = self._read_lexical(ids, x, lex_drop_t=lex_drop_t)

        if self.rosa_scale is not None:
            x = self._rosa_layer0_inject(ids, x, m2, m3, m4, m5, m6, cont_toks)

        start = x
        ctrl_c = None
        if self.demand_ctrl:
            if c.attn_res == "delta_block":
                raise ValueError("demand_ctrl currently requires attn_res='none'")
            feats = None
            if self.ctrl_fc_conv is not None:
                ce = self.ctrl_conv(start, doc)
                fc = self.ctrl_fc_conv(F.silu(rms_norm(ce)))
                feats = fc if feats is None else feats + fc
            if self.ctrl_fc_lex is not None:
                lex_parts = [rms_norm(H_lex)]
                if U_lex is not None:
                    lex_parts.append(rms_norm(U_lex))
                lex_in = torch.cat(lex_parts, dim=-1)
                fl = self.ctrl_fc_lex(F.silu(lex_in))
                feats = fl if feats is None else feats + fl
            ctrl_c = torch.sigmoid(self.ctrl_out(F.silu(feats))).squeeze(-1)
        if getattr(c, "l3_layers", ()) and c.attn_res == "delta_block":
            raise ValueError("l3_layers currently requires attn_res='none'")
        attn_mask = allowed.unsqueeze(1) if c.intra_doc_mask else None
        cos, sin = self.cos[:, :, :t].to(x.dtype), self.sin[:, :, :t].to(x.dtype)

        balance = x.new_zeros((), dtype=torch.float32)
        n_moe = 0
        v0 = None
        half_l = c.num_hidden_layers // 2
        enc_skips: list[torch.Tensor] = []
        x_mid = None

        if c.attn_res == "delta_block":
            residual = start
            block_deltas: list[torch.Tensor] = []
            block_start = start
            partial_exists = False
            block_layers = c.attn_res_block_layers
            for idx_l, layer in enumerate(self.layers):
                if idx_l >= 1 and u_h is not None and idx_l in self._ple_pos:
                    pos = self._ple_pos[idx_l]
                    hn = rms_norm(residual)
                    gh = torch.sigmoid(self.ple_gate_h[pos](hn).float() - 2.0)
                    yh = self.ple_up_h[pos]((u_h * gh.to(u_h.dtype)).to(self.ple_up_h[pos].weight.dtype))
                    if self.ple_split:
                        ple_out = yh * torch.exp(self.ple_log_scale[pos, 0].float().clamp(-3.0, 1.5)).to(yh.dtype)
                        if u_u is not None:
                            gu = torch.sigmoid(self.ple_gate_u[pos](hn).float() - 2.0)
                            yu = self.ple_up_u[pos]((u_u * gu.to(u_u.dtype)).to(self.ple_up_u[pos].weight.dtype))
                            ple_out = ple_out + yu * torch.exp(self.ple_log_scale[pos, 1].float().clamp(-3.0, 1.5)).to(yu.dtype)
                    else:
                        ple_out = yh * torch.exp(self.ple_log_scale[pos].float().clamp(-3.0, 1.5)).to(yh.dtype)
                    residual = residual + ple_out.float()
                if idx_l == half_l:
                    if c.rosa_mid_canon and cid is not None:
                        residual = self._rosa_mid_canon_inject(residual, cid, allowed, m3, m4)
                    if self.pointer_mid is not None:
                        x_mid = rms_norm(residual)
                if c.unet_skips and idx_l >= c.num_hidden_layers - half_l:
                    skip_idx = c.num_hidden_layers - 1 - idx_l
                    residual = residual + self.unet_scales[skip_idx].to(residual.dtype) * enc_skips[skip_idx]

                sources = list(block_deltas)
                if partial_exists:
                    sources.append(residual - block_start)
                h_a = residual + self.depth_a[idx_l](sources, residual)
                if self.mix_a is not None:
                    h_a = h_a + self.mix_a[idx_l].to(h_a.dtype) * start
                z = rms_norm(h_a)
                if layer.canon_a is not None:
                    z = layer.canon_a(z, doc)
                a_out, v0 = layer._attention(z, cos, sin, v0, attn_mask, doc)
                residual = residual + a_out.float()
                partial_exists = True

                sources = list(block_deltas)
                sources.append(residual - block_start)
                h_f = residual + self.depth_f[idx_l](sources, residual)
                if self.mix_f is not None:
                    h_f = h_f + self.mix_f[idx_l].to(h_f.dtype) * start
                zn = rms_norm(h_f)
                if layer.canon_c is not None:
                    zn = layer.canon_c(zn, doc)
                f_out, bl = layer._ffn(zn, doc)
                residual = residual + f_out.float()
                if layer.router is not None:
                    balance = balance + bl
                    n_moe += 1
                if c.unet_skips and idx_l < half_l:
                    enc_skips.append(residual)
                if (idx_l + 1) % block_layers == 0 or idx_l == c.num_hidden_layers - 1:
                    block_deltas.append(residual - block_start)
                    block_start = residual
                    partial_exists = False
                if len(block_deltas) > 4:
                    block_deltas = block_deltas[-4:]
            x = rms_norm(residual + self.depth_out(block_deltas, residual))
        else:
            x = start
            hires_on = int(getattr(c, "loom_hires_blocks", 0)) > 0
            hires_cuts = None
            h_outer = None
            hires_bi = 0
            if hires_on:
                Bn = int(c.loom_hires_blocks)
                D = int(self.hires_D)
                hires_cuts = [round(kk * c.num_hidden_layers / Bn) for kk in range(Bn + 1)]
                h_outer = self.hires_emb_proj(x)
                gR0 = torch.sigmoid(self.hires_aR[0]).to(h_outer.dtype)
                x = h_outer[..., :c.hidden_size] + gR0 * self.hires_R[0](h_outer)
            M = self.embed_write(x)
            eye_t = torch.eye(t, device=ids.device, dtype=torch.bool)
            allowed_strict = allowed & (~eye_t)[None, :, :]
            shift_valid = torch.cat(
                [torch.zeros((b, 1), device=ids.device, dtype=torch.bool), doc[:, 1:] == doc[:, :-1]], dim=1
            )
            cos_t = self.cos[0, 0, :t].to(x.dtype)
            sin_t = self.sin[0, 0, :t].to(x.dtype)
            enc_skips = [] if c.unet_skips else None
            v0_loom = None
            for idx_l, layer in enumerate(self.layers):
                if c.unet_skips and idx_l >= half_l:
                    skip_idx = c.num_hidden_layers - 1 - idx_l
                    if 0 <= skip_idx < len(enc_skips):
                        sc = self.unet_scales[skip_idx].to(x.dtype)
                        if sc.ndim > 0:
                            x = x + sc * enc_skips[skip_idx]
                        else:
                            x = x + sc * enc_skips[skip_idx]
                if idx_l >= 1 and u_h is not None and idx_l in self._ple_pos:
                    pos = self._ple_pos[idx_l]
                    hn = rms_norm(x)
                    gh = torch.sigmoid(self.ple_gate_h[pos](hn).float() - 2.0)
                    yh = self.ple_up_h[pos]((u_h * gh.to(u_h.dtype)).to(self.ple_up_h[pos].weight.dtype))
                    if self.ple_split:
                        ple_out = yh * torch.exp(self.ple_log_scale[pos, 0].float().clamp(-3.0, 1.5)).to(yh.dtype)
                        if u_u is not None:
                            gu = torch.sigmoid(self.ple_gate_u[pos](hn).float() - 2.0)
                            yu = self.ple_up_u[pos]((u_u * gu.to(u_u.dtype)).to(self.ple_up_u[pos].weight.dtype))
                            ple_out = ple_out + yu * torch.exp(self.ple_log_scale[pos, 1].float().clamp(-3.0, 1.5)).to(yu.dtype)
                    else:
                        ple_out = yh * torch.exp(self.ple_log_scale[pos].float().clamp(-3.0, 1.5)).to(yh.dtype)
                    x = x + ple_out.float()
                if idx_l == half_l:
                    if c.rosa_mid_canon and cid is not None:
                        x = self._rosa_mid_canon_inject(x, cid, allowed, m3, m4)
                    if self.pointer_mid is not None:
                        x_mid = rms_norm(x)
                ctrl = None
                if self.x0_gate is not None:
                    x = x + self.x0_gate[idx_l].to(x.dtype) * start
                if self.demand_ctrl:
                    alpha = None
                    if idx_l >= 1:
                        alpha = (self.ctrl_alpha_max / idx_l) * torch.sigmoid(
                            self.ctrl_w_alpha[idx_l] * ctrl_c + self.ctrl_b_alpha[idx_l]
                        )
                    beta = F.softplus(
                        self.ctrl_beta0[idx_l].view(1, 1, self.telar_heads)
                        + self.ctrl_beta1[idx_l].view(1, 1, self.telar_heads) * ctrl_c[:, :, None]
                    )
                    ctrl = (
                        start, ctrl_c, beta, alpha, self.ctrl_g_min,
                        self.ctrl_theta[idx_l], self.ctrl_lam_r[idx_l], self.ctrl_lam_c[idx_l],
                    )
                rdrop = c.resid_drop if resid_drop_t is None else resid_drop_t
                x, M, bl, v_out = layer(
                    x, M, cos_t, sin_t, allowed_strict, shift_valid, doc,
                    rdrop, ctrl=ctrl,
                    v0=v0_loom if (self.v_gate is not None and idx_l > 0) else None,
                    v_gate=self.v_gate[idx_l] if (self.v_gate is not None and idx_l > 0) else None,
                )
                if self.v_gate is not None and idx_l == 0:
                    v0_loom = v_out
                if str(idx_l) in self.l3:
                    x = self.l3[str(idx_l)](x, ids)
                if c.unet_skips and idx_l < half_l:
                    enc_skips.append(x)
                if layer.router is not None:
                    balance = balance + bl
                    n_moe += 1
                if hires_cuts is not None and (idx_l + 1) == hires_cuts[hires_bi + 1]:
                    bi = hires_bi
                    gW = torch.sigmoid(self.hires_aW[bi]).to(x.dtype)
                    wout = F.pad(x, (0, D - c.hidden_size)) + gW * self.hires_W[bi](x)
                    h_outer = self.hires_norms[bi](h_outer + wout)
                    hires_bi += 1
                    if idx_l + 1 < c.num_hidden_layers:
                        gR = torch.sigmoid(self.hires_aR[hires_bi]).to(h_outer.dtype)
                        x = h_outer[..., :c.hidden_size] + gR * self.hires_R[hires_bi](h_outer)
            if hires_on:
                x = self.hires_head_norm(self.hires_head_proj(h_outer))
            else:
                x = rms_norm(x)

        self._aux_x = x
        if self.lex_head is not None:
            logits = x
        else:
            logits = self.head(x).float()
            if c.logit_calib:
                logits = logits + F.logsigmoid(self.calib_a * logits + self.calib_b)

        # Pointer (4 heads, optionally multilayer) + adaptive suffix mixture
        w_list, has_list, v4_feats, cont_toks = self._suffix_branches(ids, cid if cid is not None else ids, allowed, precomp)
        ph = self.ptr_heads
        pd = self.ptr_head_dim
        pq, pbefore, pcurr = self.pointer(x).chunk(3, -1)
        non_eos = (ids != eos).unsqueeze(-1).to(pcurr.dtype)
        pkey = pcurr + F.pad(pbefore[:, :-1], (0, 0, 1, 0)) * non_eos
        pq_h = pq.view(b, t, ph, pd).transpose(1, 2)
        pk_h = pkey.view(b, t, ph, pd).transpose(1, 2)
        if self.pointer_mid is not None and x_mid is not None:
            pq_m, pb_m, pc_m = self.pointer_mid(x_mid).chunk(3, -1)
            pk_m = pc_m + F.pad(pb_m[:, :-1], (0, 0, 1, 0)) * non_eos
            pq_mh = pq_m.view(b, t, 2, pd).transpose(1, 2)
            pk_mh = pk_m.view(b, t, 2, pd).transpose(1, 2)
            pq_h = torch.cat((pq_h[:, 0:2], pq_mh[:, 0:1], pq_h[:, 3:4]), dim=1)
            pk_h = torch.cat((pk_h[:, 0:2], pk_mh[:, 0:1], pk_mh[:, 1:2]), dim=1)
        temps = (c.pointer_scale / math.sqrt(pd)) * torch.exp(self.ptr_log_temp.float().clamp(-2.0, 2.0))
        sc_all = (rms_norm(pq_h) @ rms_norm(pk_h).mT).float() * temps[None, :, None, None]
        sc_all = sc_all + self.ptr_dist_bias[:, self.dist_buckets[:t, :t]].float().unsqueeze(0)
        same_tok_causal = (ids[:, :, None] == ids[:, None, :]) & allowed
        tok_freq = torch.log1p(same_tok_causal.sum(dim=-1).float())
        if c.pointer_freq_bias:
            sc_all = sc_all + self.ptr_freq_scale.float()[None, :, None, None] * tok_freq[:, None, None, :]
        m1_s = F.pad(m1[:, :, :-1], (1, 0), value=False) & allowed
        m2_s = F.pad(m2[:, :, :-1], (1, 0), value=False) & allowed
        m3_s = F.pad(m3[:, :, :-1], (1, 0), value=False) & allowed
        if c.pointer_lex_bias:
            lb = self.ptr_lex_bias_h.float()
            sc_all = (
                sc_all
                + lb[:, 0][None, :, None, None] * m1_s[:, None].float()
                + lb[:, 1][None, :, None, None] * m2_s[:, None].float()
                + lb[:, 2][None, :, None, None] * m3_s[:, None].float()
            )
        sc_all = sc_all.masked_fill(~allowed.unsqueeze(1), float("-inf"))
        copy_list = []
        null_list = []
        for hi in range(ph):
            sc = sc_all[:, hi]
            if c.pointer_null_key:
                null_col = torch.zeros((b, t, 1), device=sc.device, dtype=torch.float32)
                fc = torch.cat([sc, null_col], dim=-1).softmax(-1)
                copy_list.append(fc[..., :-1])
                null_list.append(fc[..., -1])
            else:
                copy_list.append(sc.softmax(-1))
                null_list.append(None)

        r_logits = self.gate(x).float() + self.router_bias_init
        r_logits = r_logits + self.suf_v4_gate(v4_feats.to(self.suf_v4_gate.weight.dtype)).float()
        no_mask = torch.zeros((b, t), device=ids.device, dtype=torch.bool)
        branch_mask = torch.stack([no_mask] * (1 + ph) + [~hk for hk in has_list], dim=-1)
        r_logits = r_logits.masked_fill(branch_mask, float("-inf"))
        mix_probs = r_logits.softmax(dim=-1)
        suffix_pkg = (w_list, cont_toks)
        if aux:
            return logits, copy_list, mix_probs, null_list, suffix_pkg, balance / max(1, n_moe)
        return logits, copy_list, mix_probs, null_list, suffix_pkg

    def objective(self, ids, y, row_weights=None, global_rw_norm=False, z_loss_scale=1.0, tok_weights=None,
                  lex_drop_t=None, resid_drop_t=None, count_tokens=None, count_scores=None):
        logits, copy_list, mix_probs, null_list, suffix_pkg, balance = self.distributions(
            ids, aux=True, lex_drop_t=lex_drop_t, resid_drop_t=resid_drop_t,
            count_tokens=count_tokens, count_scores=count_scores
        )
        w_list, cont_toks = suffix_pkg
        if self.lex_head is not None:
            cal_a = self.calib_a if self.config.logit_calib else None
            cal_b = self.calib_b if self.config.logit_calib else None
            ce = -self.lex_head.token_logprobs(logits, y, cal_a, cal_b)
            log_z = None
        else:
            log_z = logits.logsumexp(-1)
            ce = log_z - logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        id_eq = ids[:, None, :] == y[:, :, None]
        cont_eq = cont_toks[:, None, :] == y[:, :, None]

        w_gen = mix_probs[..., 0]
        p_non_gen = torch.zeros_like(w_gen)
        for hi, (cpy, nm) in enumerate(zip(copy_list, null_list)):
            w_h = mix_probs[..., 1 + hi]
            if nm is not None:
                w_gen = w_gen + w_h * nm
            p_non_gen = p_non_gen + w_h * (cpy * id_eq).sum(-1)
        suf_off = 1 + self.ptr_heads
        for idx_k, wk in enumerate(w_list):
            p_non_gen = p_non_gen + mix_probs[..., suf_off + idx_k] * (wk * cont_eq).sum(-1)
        log_p_gen = w_gen.clamp_min(1e-30).log() - ce
        log_p_cpy = p_non_gen.clamp_min(1e-30).log()
        tok_nll = -torch.logaddexp(log_p_gen, log_p_cpy)

        if tok_weights is not None:
            tw = tok_weights.float()
            per_row = (tok_nll * tw).sum(dim=-1) / tw.sum(dim=-1).clamp_min(1e-6)
        else:
            per_row = tok_nll.mean(dim=-1)
        if row_weights is not None:
            rw = row_weights.float()
            if global_rw_norm:
                main_loss = (per_row * rw).mean()
            else:
                main_loss = (per_row * rw).sum() / rw.sum().clamp_min(1e-12)
        else:
            main_loss = per_row.mean()
        loss = main_loss
        if self.config.disp_loss_weight > 0.0 and self.lex_head is not None:
            xh = logits
            try:
                am_ctx = torch.autocast(device_type=xh.device.type, enabled=False)
            except Exception:
                am_ctx = torch.autocast(device_type="cpu", enabled=False)
            with am_ctx:
                T_ = xh.shape[1]
                M_ = min(int(self.config.disp_samples), T_)
                if M_ >= 2:
                    idx = torch.linspace(0, T_ - 1, M_, device=xh.device).long()
                    z = xh[:, idx, :].float()
                    z = F.normalize(z, dim=-1, eps=1e-6)
                    cos = (z @ z.transpose(1, 2)).clamp(-1.0, 1.0)
                    thr = float(self.config.disp_thr)
                    cc = cos.clamp(-1.0 + thr, 1.0 - thr)
                    cc = cos + (cc - cos).detach()
                    disp_d = torch.acos(cc) / math.pi
                    dmask = torch.eye(M_, device=xh.device, dtype=torch.bool)
                    dlogit = (-disp_d / float(self.config.disp_temp))[:, ~dmask]
                    disp = (torch.logsumexp(dlogit, dim=1) - math.log(M_ * (M_ - 1))).mean()
                    loss = loss + float(self.config.disp_loss_weight) * disp
        if self.config.moe_layers and self.config.moe_aux_weight > 0.0:
            loss = loss + self.config.moe_aux_weight * balance
        if self.config.z_loss_weight > 0.0:
            if self.lex_head is not None:
                loss = loss + (self.config.z_loss_weight * z_loss_scale) * self.lex_head.path_aux(
                    logits, y, cal_a, cal_b
                ).mean()
            else:
                loss = loss + (self.config.z_loss_weight * z_loss_scale) * log_z.square().mean()
        return loss, tok_nll.detach()

    def _ensure_posthoc(self, device):
        if getattr(self, "_posthoc_ready", False):
            return
        import os, sys
        from pathlib import Path
        here = Path(__file__).resolve().parent
        if str(here) not in sys.path:
            sys.path.insert(0, str(here))
        cfg = getattr(self.config, "ngmem_cfg", None) or {}
        files = cfg.get("files", {})
        nop = str(getattr(self.config, "_name_or_path", "") or "")
        roots = [here]
        if nop and Path(nop).is_dir():
            roots.append(Path(nop))

        def _ph_file(fn):
            for root in roots:
                cand = root / fn
                if cand.is_file():
                    return str(cand)
            if nop and not Path(nop).is_dir():
                try:
                    from huggingface_hub import hf_hub_download
                    sub = str(cfg.get("subfolder", "") or "").strip("/")
                    prefix = (sub + "/") if sub else ""
                    return hf_hub_download(repo_id=nop, filename=prefix + fn)
                except Exception:
                    pass
            return str(here / fn)

        mem = NgramMemory.__new__(NgramMemory)
        mem.device = torch.device(device)
        mem.orders = ORDERS
        mem.tables = {}
        for order in ORDERS:
            fn = files.get(f"order{order}", f"ngmem_order{order}.safetensors.bin")
            mem.tables[order] = OrderTable(_ph_file(fn), device=device)
        mem.base = BASE_HASH
        mem.mask48 = MASK48
        self._ngmem = mem
        self._phrase_idx = PhraseIndex(
            _ph_file(cfg.get("phrase_index", "phrase_index.safetensors.bin")),
            corpus_path=_ph_file(cfg.get("corpus", "corpus_tokens.safetensors.bin")),
            nrows=int(cfg.get("corpus_rows", 500000)),
            load_keys=True,
        )
        bp = Path(_ph_file(cfg.get("bpe", "bpe_bad.safetensors.bin")))
        self._bpe = BpeBadPairs(str(bp), device=device) if bp.is_file() else None
        gate = NgramGate(512, 11, 5, 16, 64)
        gs = getattr(self.config, "ngmem_gate", None) or {}
        gate.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in gs.items()})
        gate.to(device).eval()
        self._ng_gate = gate
        pgate = PhraseGate(10, 32)
        ps = getattr(self.config, "phrase_gate", None) or {}
        pgate.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in ps.items()})
        pgate.to(device).eval()
        self._pgate = pgate
        self._posthoc_ready = True

    def _apply_posthoc(self, ids, lp, aux_x, mix_probs):
        import sys
        from pathlib import Path
        here = Path(__file__).resolve().parent
        if str(here) not in sys.path:
            sys.path.insert(0, str(here))
        self._ensure_posthoc(ids.device)
        ids_np = ids.detach().cpu().numpy()
        with torch.no_grad():
            pd = prepare_phrase_data(self._phrase_idx, ids_np, lp, topk=8)
            alpha = self._pgate(pd["feats"].float()) * pd["present"].float()
            pack = (alpha, pd["top_tokens"], pd["top_counts"], pd["nmatches"], pd["missing"])
            return apply_mixture_logprobs(
                lp, self._ng_gate, aux_x, mix_probs, ids, self._ngmem,
                eos_token_id=self.config.eos_token_id, phrase_pack=pack, bpe=self._bpe,
            )

    def forward(self, input_ids, labels=None, count_tokens=None, count_scores=None, return_aux=False, **_):
        logits, copy_list, mix_probs, null_list, suffix_pkg = self.distributions(
            input_ids, aux=False, count_tokens=count_tokens, count_scores=count_scores
        )
        aux_x = getattr(self, "_aux_x", None)
        if self.lex_head is not None:
            cal_a = self.calib_a if self.config.logit_calib else None
            cal_b = self.calib_b if self.config.logit_calib else None
            logits = self.lex_head.full_logprobs(logits, cal_a, cal_b)
        w_list, cont_toks = suffix_pkg
        t = input_ids.size(1)
        w_gen = mix_probs[..., 0:1]
        cpy_w_total = None
        for hi, (cpy, nm) in enumerate(zip(copy_list, null_list)):
            w_h = mix_probs[..., 1 + hi : 2 + hi]
            if nm is not None:
                w_gen = w_gen + w_h * nm.unsqueeze(-1)
            term = w_h * cpy
            cpy_w_total = term if cpy_w_total is None else (cpy_w_total + term)
        gen_probs = torch.exp(logits) if self.lex_head is not None else logits.softmax(-1)
        probs = w_gen * gen_probs
        probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, t, -1), cpy_w_total)
        suf_off = 1 + self.ptr_heads
        suf_w_total = None
        for idx_k, wk in enumerate(w_list):
            term = mix_probs[..., suf_off + idx_k : suf_off + idx_k + 1] * wk
            suf_w_total = term if suf_w_total is None else (suf_w_total + term)
        probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, t, -1), suf_w_total)
        logprobs = probs.clamp_min(1e-30).log()
        loss = None
        if labels is not None:
            loss = F.nll_loss(logprobs[:, :-1].reshape(-1, logprobs.size(-1)), labels[:, 1:].reshape(-1))
        if return_aux:
            return CausalLMOutput(loss=loss, logits=logprobs), aux_x, mix_probs
        if getattr(self.config, "ngmem", False) and aux_x is not None:
            logprobs = self._apply_posthoc(input_ids, logprobs, aux_x, mix_probs)
        return CausalLMOutput(loss=loss, logits=logprobs)


TelarConfig.register_for_auto_class()
TelarLM.register_for_auto_class("AutoModelForCausalLM")


# ===== Embedded post-hoc memory and phrase modules =====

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
