"""Local correctness tests for the Faro v6 candidate."""
import tempfile
from pathlib import Path

import torch

from model_faro import FaroConfig, FaroLM, _DepthMixFn


def tiny_config(**kw):
    base = dict(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=4,
        intermediate_size=64,
        attn_dim=32,
        head_dim=16,
        num_kv_heads=2,
        attn_res="delta_block",
        depth_route_dim=8,
        attn_res_block_layers=2,
        gated_v=True,
        rope_dim=8,
        canon_conv=True,
        canon_mode="abcd",
        moe_layers=(0, 1, 2, 3),
        moe_experts=4,
        moe_topk=2,
        moe_shared=True,
        moe_shared_dim=16,
        moe_expert_dim=16,
        moe_shared_gate=True,
        lex_tables=4,
        lex_buckets=251,
        lex_dim=8,
        uni_dim=4,
        ple_sites=3,
        ple_mf_dim=4,
        ple_ctx_rank=4,
        ple_rank_h=8,
        ple_rank_u=4,
        pointer=16,
        pointer_heads=2,
        pointer_multilayer=False,
        pointer_dist_buckets=8,
        suffix_discount_v5=True,
        canon_suffix_branch=True,
        max_position_embeddings=16,
    )
    base.update(kw)
    return FaroConfig(**base)


def test_depth_mix_gradients():
    torch.manual_seed(0)
    B, T, D, N = 2, 5, 8, 4
    for R in (D, 4):
        w0, g0 = torch.randn(R), torch.randn(R)
        vs0 = [torch.randn(B, T, D) for _ in range(N)]
        up = torch.randn(B, T, D)
        w = w0.clone().requires_grad_(True)
        g = g0.clone().requires_grad_(True)
        vs = [v.clone().requires_grad_(True) for v in vs0]
        out = _DepthMixFn.apply(w, g, vs[0], vs[1], vs[2], vs[3], torch.zeros_like(vs[0]), N + 1)
        (out * up).sum().backward()
        w2 = w0.clone().requires_grad_(True)
        g2 = g0.clone().requires_grad_(True)
        vs2 = [v.clone().requires_grad_(True) for v in vs0]
        logits = []
        for v in vs2:
            vk = v[..., -R:]
            sc = torch.rsqrt(vk.pow(2).mean(-1, keepdim=True) + 1e-6)
            logits.append((vk * sc * (w2 * g2)).sum(-1))
        logits.append(torch.zeros_like(logits[0]))
        alpha = torch.stack(logits, 0).softmax(0)
        out2 = sum(alpha[i].unsqueeze(-1) * vs2[i] for i in range(N))
        (out2 * up).sum().backward()
        assert (out - out2).abs().max().item() < 1e-6
        assert (w.grad - w2.grad).abs().max().item() < 1e-4
        assert (g.grad - g2.grad).abs().max().item() < 1e-4
        for x, y in zip(vs, vs2):
            assert (x.grad - y.grad).abs().max().item() < 1e-4


def test_forward_matches_objective_and_normalised():
    torch.manual_seed(1)
    cfg = tiny_config(z_loss_weight=0.0, moe_aux_weight=0.0)
    m = FaroLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 12))
    y = torch.randint(0, cfg.vocab_size, (2, 12))
    with torch.no_grad():
        loss, _ = m.objective(ids, y)
        out = m(input_ids=ids).logits
        manual = -out.gather(-1, y.unsqueeze(-1)).squeeze(-1).mean()
        norm_err = (out.exp().sum(-1) - 1).abs().max().item()
    assert torch.isfinite(loss)
    assert abs(loss.item() - manual.item()) < 2e-3
    assert norm_err < 1e-4


def test_causal_prefix_invariance():
    torch.manual_seed(2)
    cfg = tiny_config()
    m = FaroLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 14))
    altered = ids.clone()
    altered[0, 10:] = torch.randint(0, cfg.vocab_size, (4,))
    with torch.no_grad():
        a = m(input_ids=ids).logits
        b = m(input_ids=altered).logits
    assert (a[:, :10] - b[:, :10]).abs().max().item() < 1e-4


def test_eos_document_isolation():
    torch.manual_seed(3)
    cfg = tiny_config()
    m = FaroLM(cfg).eval()
    ids = torch.tensor([[5, 6, 7, 1, 8, 9, 10, 11]])
    changed = ids.clone()
    changed[0, :3] = torch.tensor([2, 3, 4])
    with torch.no_grad():
        a = m(input_ids=ids).logits
        b = m(input_ids=changed).logits
    assert (a[:, 3:5] - b[:, 3:5]).abs().max().item() < 1e-4


def test_feature_toggles():
    torch.manual_seed(4)
    for kw in [
        dict(attn_res="none"),
        dict(adaptive_output=False),
        dict(gated_v=False, rope_dim=16, canon_mode="ac"),
        dict(lex_tables=0, adaptive_output=False),
        dict(ple_sites=1),
        dict(ple_input=False, ple_conv=False),
        dict(ple_separate=False, ple_mf=False, unet_skips=False),
        dict(ple_ctx_gate=False),
        dict(canon_suffix_branch=False, suffix_discount_v5=False),
        dict(pointer_heads=4, pointer=32, pointer_multilayer=False),
        dict(attn_dim=32, num_kv_heads=1),
    ]:
        cfg = tiny_config(**kw)
        m = FaroLM(cfg).train()
        ids = torch.randint(0, cfg.vocab_size, (2, 10))
        y = torch.randint(0, cfg.vocab_size, (2, 10))
        loss, _ = m.objective(ids, y)
        loss.backward()
        assert torch.isfinite(loss)


def test_ple_gradient_and_sites():
    torch.manual_seed(6)
    cfg = tiny_config(ple_sites=3)
    m = FaroLM(cfg).train()
    assert m.ple_layers == (1, 2, 3)
    ids = torch.tensor([[5, 6, 5, 6, 5, 6, 5, 6, 5, 6], [7, 8, 7, 8, 7, 8, 7, 8, 7, 8]])
    y = torch.tensor([[6, 5, 6, 5, 6, 5, 6, 5, 6, 5], [8, 7, 8, 7, 8, 7, 8, 7, 8, 7]])
    loss, _ = m.objective(ids, y)
    loss.backward()
    grads = {n: p.grad for n, p in m.named_parameters() if p.grad is not None}
    for k in (
        "ple_gate_h.0.weight", "ple_up_h.0.weight", "ple_gate_u.0.weight", "ple_up_u.0.weight",
        "ple_in_h.weight", "ple_in_u.weight", "ple_in_gate.weight",
        "ple_conv_h.weight", "ple_conv_u.weight", "lex_embs.0.weight",
        "ple_mf_q.0.weight", "ple_mf_k.0.weight", "ple_mf_tau", "ple_log_scale",
        "ple_ctx_down.weight", "ple_ctx_up.weight",
        "uni_emb.weight", "unet_scales",
        "depth_a.0.q", "pointer_mid.weight" if cfg.pointer_multilayer else "pointer.weight",
        "suf_v4_gate.weight", "suf_discount_raw",
    ):
        if k not in grads:
            continue
        assert grads[k].abs().sum() > 0, k


def test_full_step_and_state_roundtrip():
    torch.manual_seed(5)
    cfg = tiny_config()
    m = FaroLM(cfg).train()
    ids = torch.randint(0, cfg.vocab_size, (2, 10))
    y = torch.randint(0, cfg.vocab_size, (2, 10))
    loss, _ = m.objective(ids, y, row_weights=torch.tensor([1.0, 0.5]), global_rw_norm=True, z_loss_scale=0.5)
    loss.backward()
    assert any(p.grad is not None for p in m.parameters())
    with tempfile.TemporaryDirectory() as d:
        m.save_pretrained(d)
        m2 = FaroLM.from_pretrained(d)
        for a, b in zip(m.state_dict().values(), m2.state_dict().values()):
            assert torch.equal(a, b)
        m.eval(); m2.eval()
        with torch.no_grad():
            assert torch.allclose(m(input_ids=ids).logits, m2(input_ids=ids).logits, atol=1e-5)


if __name__ == "__main__":
    test_depth_mix_gradients()
    test_forward_matches_objective_and_normalised()
    test_causal_prefix_invariance()
    test_eos_document_isolation()
    test_feature_toggles()
    test_ple_gradient_and_sites()
    test_full_step_and_state_roundtrip()
    print("ALL OK")
