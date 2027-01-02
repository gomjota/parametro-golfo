"""Frontier optimizer suite: Muon, Polar Express NS-k, NorMuon variance-normalized updates, Cautious WD, WSD."""
from __future__ import annotations

import math
import torch

# Polar Express optimal minimax polynomial coefficients for steps 1..5 (Amsel et al. 2025)
POLAR_EXPRESS_COEFFS = (
    (8.2051, -22.9019, 16.4607),
    (4.0664, -2.8612, 0.5184),
    (3.9096, -2.8234, 0.5250),
    (3.2856, -2.4153, 0.4853),
    (2.2779, -1.6198, 0.3985),
)


class FrontierOptim:
    def __init__(
        self,
        model: torch.nn.Module,
        batch: int = 32,
        lr_muon: float = 0.010,
        lr_tokens: float = 0.007,
        lr_pairs: float = 0.006,
        lr_head: float = 0.0014,
        lr_scalar: float = 0.008,
        lr_l3: float = 0.0,
        wd_muon: float = 0.02,
        wd_tokens: float = 0.1,
        wd_pairs: float = 0.08,
        wd_head: float = 0.1,
        ns_iters: int = 5,
        expert_ns_iters: int = 3,
        polar_express: bool = False,
        normuon: bool = False,
        normuon_v4: bool = False,
        normuon_power: float = 0.25,
        beta2_base: float = 0.96,
        beta2_ref_batch: float = 100.0,
        warmup: int = 30,
        ramp: int = 1000,
        decay_frac: float = 0.45,
        decay_shape: str = "linear",  # "linear", "sqrt", "cosine"
        floor: float = 0.03,
        expert_opt: str = "muon",     # "muon" or "adamw"
        cautious_wd: bool = False,
        l3_adamw: bool = False,
    ):
        self.lr_muon = lr_muon
        self.wd_muon = wd_muon
        self.ns_iters = ns_iters
        self.expert_ns_iters = expert_ns_iters
        self.polar_express = polar_express
        self.normuon = normuon
        self.normuon_v4 = normuon_v4
        self.normuon_power = normuon_power
        self.warmup = warmup
        self.ramp = ramp
        self.decay_frac = decay_frac
        self.decay_shape = decay_shape
        self.floor = floor
        self.cautious_wd = cautious_wd

        self.groups: dict[tuple[int, int, str], list[torch.nn.Parameter]] = {}
        adam_buckets: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
        cfg = getattr(model, "config", None)
        self.d_model = getattr(cfg, "hidden_size", 768)
        self.q_dim = getattr(cfg, "attn_dim", 0) or self.d_model
        self.kv_dim = getattr(cfg, "num_kv_heads", 4) * getattr(cfg, "head_dim", 64)

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_small_or_aux = (
                p.ndim != 2
                or name.endswith("router.weight")
                or ".canon_" in name
                or ".spline_coeff" in name
                or ".moe_spline_coeff" in name
                or ".expert_splines." in name
                or min(p.shape) < 32
            )
            use_muon = (
                p.ndim == 2
                and not is_small_or_aux
                and (
                    name.startswith("layers.")
                    or name.startswith("hires_")
                    or (name.startswith("l3.") and not l3_adamw and (".w_up." in name or ".w_mix." in name))
                )
                and (expert_opt == "muon" or not (".expand." in name or ".reduce." in name))
            )
            if use_muon:
                if ".expand." in name or ".reduce." in name:
                    role = "exp_up" if ".expand." in name else "exp_down"
                else:
                    role = "qkv" if name.endswith("qkv.weight") else ("up" if ".up.weight" in name else "std")
                self.groups.setdefault((p.shape[0], p.shape[1], role), []).append(p)
            else:
                if (
                    p.ndim != 2
                    or ".canon_" in name
                    or ".spline_coeff" in name
                    or ".moe_spline_coeff" in name
                ):
                    lr, wd = lr_scalar, 0.0
                elif name == "tokens.weight":
                    lr, wd = lr_tokens, wd_tokens
                elif name == "uni_emb.weight":
                    lr, wd = lr_tokens, wd_tokens
                elif name.startswith("lex_embs."):
                    lr, wd = lr_pairs, wd_pairs
                elif name.startswith("l3."):
                    lr, wd = (lr_l3 if lr_l3 and lr_l3 > 0 else lr_pairs), wd_pairs
                elif name.startswith(("ctrl_fc", "ctrl_out.")):
                    lr, wd = lr_scalar, 0.0
                elif name.startswith("lex_head.node_bias."):
                    lr, wd = lr_scalar, 0.0
                elif name.startswith("lex_head.node_emb."):
                    lr, wd = lr_tokens, wd_tokens
                elif (
                    name in (
                        "lex_gates.weight",
                        "gate.weight",
                        "suf_v4_gate.weight",
                        "rosa_gate.weight",
                        "rosa_mid_gate.weight",
                    )
                    or name.endswith("router.weight")
                    or name.endswith("shared_gate.weight")
                    or name.startswith(("ple_gate_h.", "ple_gate_u."))
                ):
                    lr, wd = lr_head, 0.0
                else:
                    lr, wd = lr_head, wd_head
                adam_buckets.setdefault((lr, wd), []).append(p)

        beta2 = beta2_base ** (batch / beta2_ref_batch)
        is_cuda = next(model.parameters()).is_cuda
        self.adam = torch.optim.AdamW(
            [dict(params=g, lr=lr, peak=lr, weight_decay=wd) for (lr, wd), g in adam_buckets.items()],
            betas=(0.9, beta2),
            fused=is_cuda,
        )
        self.n_adamw_params = sum(p.numel() for g in self.adam.param_groups for p in g["params"])
        self.buffers = [ps[0].new_zeros(len(ps), m, n) for (m, n, _), ps in self.groups.items()]
        # Second-moment buffers: row-wise for std/qkv/exp_down, col-wise for MLP up / exp_up (PR #67 NorMuon V4!)
        self.row_v = []
        if normuon or normuon_v4:
            for (m, n, role), ps in self.groups.items():
                if normuon_v4 and role in ("up", "exp_up"):
                    self.row_v.append(ps[0].new_zeros(len(ps), 1, n))
                else:
                    self.row_v.append(ps[0].new_zeros(len(ps), m, 1))

    def muon_flops_per_step(self) -> int:
        def ns_cost(m: int, n: int, iters: int) -> int:
            a, b = sorted((m, n))
            return 2 * iters * (a * a) * (2 * b + a)

        total = 0
        for (m, n, role), g in self.groups.items():
            iters = self.expert_ns_iters if role in ("exp_up", "exp_down") else self.ns_iters
            if self.normuon_v4 and role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
                q_cost = 2 * ns_cost(self.q_dim // 2, n, iters) if self.q_dim % 2 == 0 else ns_cost(self.q_dim, n, iters)
                total += len(g) * (q_cost + 2 * ns_cost(self.kv_dim, n, iters))
            else:
                total += len(g) * ns_cost(m, n, iters)
        return total

    def total_flops(self, steps: int) -> int:
        return self.muon_flops_per_step() * steps

    def state_dict(self) -> dict:
        return dict(
            kind="muon",
            adam=self.adam.state_dict(),
            muon_bufs=[b.detach().cpu() for b in self.buffers],
            row_v=[b.detach().cpu() for b in self.row_v],
        )

    def load_state_dict(self, state: dict, device: str | torch.device | None = None) -> None:
        self.adam.load_state_dict(state["adam"])
        for dst_b, src_b in zip(self.buffers, state["muon_bufs"], strict=True):
            dst_b.copy_(src_b.to(dst_b.device if device is None else device))
        if self.row_v and state.get("row_v"):
            for dst_b, src_b in zip(self.row_v, state["row_v"], strict=True):
                dst_b.copy_(src_b.to(dst_b.device if device is None else device))

    def _ortho(self, mat: torch.Tensor, refine: bool = False, iters: int | None = None) -> torch.Tensor:
        n_it = self.ns_iters if iters is None else iters
        m, n = mat.shape[-2], mat.shape[-1]
        x = mat / (mat.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        if x.is_cuda:
            x = x.bfloat16()
        if m > n:
            x = x.mT
        if self.polar_express:
            x = x * 0.99
            for k_it in range(n_it):
                a_c, b_c, c_c = POLAR_EXPRESS_COEFFS[min(k_it, len(POLAR_EXPRESS_COEFFS) - 1)]
                a = x @ x.mT
                b = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
                x = torch.baddbmm(x, b, x, beta=a_c)
        else:
            for k_it in range(n_it):
                if n_it >= 5 and k_it == n_it - 1:
                    a_c, b_c, c_c = 1.875, -1.25, 0.375  # Exact fixed-point polish (PR #67)
                else:
                    a_c, b_c, c_c = 3.4445, -4.775, 2.0315
                a = x @ x.mT
                b = torch.baddbmm(a, a, a, beta=b_c, alpha=c_c)
                x = torch.baddbmm(x, b, x, beta=a_c)
        return (x.mT if m > n else x).float()

    def lr_scale(self, i: int, steps: int) -> float:
        u = i / max(1, steps - 1)
        warm = min((i + 1) / max(1, self.warmup), 1.0)
        start_d = 1.0 - self.decay_frac
        if u <= start_d:
            return warm
        prog = min(1.0, max(0.0, (u - start_d) / max(1e-9, self.decay_frac)))
        if self.decay_shape == "sqrt":
            dec = self.floor + (1.0 - self.floor) * (1.0 - math.sqrt(prog))
        elif self.decay_shape == "cosine":
            dec = self.floor + (1.0 - self.floor) * 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            dec = self.floor + (1.0 - self.floor) * (1.0 - prog)
        return min(warm, dec)

    @torch.no_grad()
    def step(self, i: int, steps: int) -> float:
        scale = self.lr_scale(i, steps)
        for group in self.adam.param_groups:
            group["lr"] = group["peak"] * scale
        self.adam.step()

        beta = min(0.95, 0.85 + i / max(1, self.ramp))
        lr = self.lr_muon * scale
        for gi, (buf, ((m, n, role), ps)) in enumerate(zip(self.buffers, self.groups.items(), strict=True)):
            grad = torch.stack([p.grad if p.grad is not None else torch.zeros_like(p) for p in ps])
            is_exp = role in ("exp_up", "exp_down")
            active = grad.ne(0).any(dim=(-2, -1), keepdim=True) if is_exp else None
            if self.normuon_v4:
                # Adaptive cosine-opposition momentum (PR #67): reduce beta when grad opposes history
                dot = (grad * buf).sum(dim=(-2, -1), keepdim=True)
                denom_c = (grad.norm(dim=(-2, -1), keepdim=True) * buf.norm(dim=(-2, -1), keepdim=True)).clamp_min(1e-30)
                mom = (beta + 0.05 * (dot / denom_c).clamp(-1.0, 0.0)).clamp_min(0.0)
                new_buf = buf.lerp(grad, 1.0 - mom)
                if active is not None:
                    buf.copy_(torch.where(active, new_buf, buf))
                else:
                    buf.copy_(new_buf)
                upd_in = grad.lerp(buf, mom)
            else:
                new_buf = buf.lerp(grad, 1.0 - beta)
                if active is not None:
                    buf.copy_(torch.where(active, new_buf, buf))
                else:
                    buf.copy_(new_buf)
                upd_in = grad.lerp(buf, beta)

            iters_g = self.expert_ns_iters if is_exp else self.ns_iters
            if self.normuon_v4 and role == "qkv" and m == self.q_dim + 2 * self.kv_dim:
                # Split Q (2 head groups), K, V separately (PR #67)
                q_g, k_g, v_g = upd_in.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-2)
                if self.q_dim % 2 == 0:
                    q1, q2 = q_g.chunk(2, dim=-2)
                    q_o = torch.cat((self._ortho(q1, iters=iters_g), self._ortho(q2, iters=iters_g)), dim=-2)
                else:
                    q_o = self._ortho(q_g, iters=iters_g)
                k_o = self._ortho(k_g, iters=iters_g)
                v_o = self._ortho(v_g, iters=iters_g)
                update = torch.cat((q_o, k_o, v_o), dim=-2)
            else:
                update = self._ortho(upd_in, iters=iters_g)

            step_scale = lr * max(1.0, math.sqrt(m / n))
            if self.normuon_v4:
                # Inverse power second-moment scaling (v^-p, p=0.25 V4 or p=0.125 V5 soft), col-wise on up/exp_up & row-wise elsewhere + 2% trust cap
                rv = self.row_v[gi]
                if role in ("up", "exp_up"):
                    stat = grad.square().mean(dim=-2, keepdim=True)
                    floor_v = stat.mean(dim=-1, keepdim=True) * 1e-4
                else:
                    stat = grad.square().mean(dim=-1, keepdim=True)
                    floor_v = stat.mean(dim=-2, keepdim=True) * 1e-4
                new_rv = rv.lerp(stat, 0.05)
                if active is not None:
                    rv.copy_(torch.where(active, new_rv, rv))
                else:
                    rv.copy_(new_rv)
                target = update.norm(dim=(-2, -1), keepdim=True)
                if step_scale > 0.0:
                    w_norm = torch.stack([p.detach() for p in ps]).norm(dim=(-2, -1), keepdim=True)
                    limit = w_norm * (0.02 / step_scale)
                    target = torch.where(limit > 0, target.minimum(limit), target)
                denom = rv.maximum(floor_v).clamp_min(1e-30).pow(self.normuon_power)
                update = update / denom
                update = update * (target / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30))
            elif self.normuon:
                rv = self.row_v[gi]
                row_sq = update.square().mean(dim=-1, keepdim=True)
                new_rv = rv.lerp(row_sq, 0.05)
                if active is not None:
                    rv.copy_(torch.where(active, new_rv, rv))
                else:
                    rv.copy_(new_rv)
                denom = rv.sqrt().clamp_min(1e-6)
                raw_norm = update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
                update = update / denom
                update = update * (raw_norm / update.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7))

            if active is not None:
                update = torch.where(active, update, torch.zeros_like(update))

            if self.cautious_wd and self.wd_muon > 0.0:
                u_list = update.unbind()
                w_stack = torch.stack([p.detach() for p in ps])
                wd_mask = (update * w_stack) > 0
                if active is not None:
                    wd_mask = wd_mask & active
                wd_delta = (w_stack * wd_mask.to(w_stack.dtype)).unbind()
                torch._foreach_add_(ps, wd_delta, alpha=-self.wd_muon * lr)
                torch._foreach_add_(ps, u_list, alpha=-step_scale)
            else:
                if self.wd_muon > 0.0:
                    if active is not None:
                        w_stack = torch.stack([p.detach() for p in ps])
                        wd_delta = (w_stack * active.to(w_stack.dtype)).unbind()
                        torch._foreach_add_(ps, wd_delta, alpha=-self.wd_muon * lr)
                    else:
                        torch._foreach_mul_(ps, 1.0 - self.wd_muon * lr)
                torch._foreach_add_(ps, update.unbind(), alpha=-step_scale)
        return lr
