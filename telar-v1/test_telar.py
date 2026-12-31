"""Local correctness tests for Telar v1 (LoomFormer dual-stream core + Faro memory/readout)."""
import tempfile

import torch

from model_telar import TelarConfig, TelarLM


def tiny_config(**kw):
    base = dict(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=3,
        intermediate_size=64,
        attn_dim=0,
        head_dim=16,
        num_kv_heads=1,
        attn_res="none",
        gated_v=False,
        rope_dim=8,
        canon_conv=True,
        canon_mode="abcd",
        esc_mix=False,
        unet_skips=False,
        lag2=True,
        rosa_layer0=True,
        rosa_mid_canon=True,
        moe_layers=(0, 1, 2),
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
        ple_sites=2,
        ple_mf_dim=4,
        ple_ctx_rank=4,
        ple_rank_h=8,
        ple_rank_u=4,
        pointer=32,
        pointer_heads=4,
        pointer_multilayer=True,
        pointer_dist_buckets=8,
        suffix_discount_v5=True,
        canon_suffix_branch=True,
        telar_ffn_m_dim=16,
        telar_slots=4,
        telar_dr=8,
        telar_rope_overwrite=True,
        telar_m_emb_norm=True,
        telar_m_ffn_norm=True,
        lex_drop=0.0,
        resid_drop=0.0,
        max_position_embeddings=32,
    )
    base.update(kw)
    return TelarConfig(**base)


def test_forward_matches_objective_and_normalised():
    torch.manual_seed(1)
    cfg = tiny_config(z_loss_weight=0.0, moe_aux_weight=0.0)
    m = TelarLM(cfg).eval()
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
    m = TelarLM(cfg).eval()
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
    m = TelarLM(cfg).eval()
    ids = torch.tensor([[5, 6, 7, 1, 8, 9, 10, 11]])
    changed = ids.clone()
    changed[0, :3] = torch.tensor([2, 3, 4])
    with torch.no_grad():
        a = m(input_ids=ids).logits
        b = m(input_ids=changed).logits
    assert (a[:, 3:] - b[:, 3:]).abs().max().item() < 1e-4


def test_loom_document_reset_and_strict_causality():
    torch.manual_seed(13)
    cfg = tiny_config()
    m = TelarLM(cfg).eval()
    ids = torch.tensor([[5, 6, 7, 1, 8, 9, 10, 11, 12, 13]])
    # Change only the token inside the first document; positions after <eos> must be identical.
    altered = ids.clone()
    altered[0, 1] = 9
    with torch.no_grad():
        a = m(input_ids=ids).logits
        b = m(input_ids=altered).logits
    assert (a[:, 3:] - b[:, 3:]).abs().max().item() < 1e-4
    # Strict causality: changing future tokens must not alter earlier logits.
    future = ids.clone()
    future[0, 6:] = 4
    with torch.no_grad():
        c = m(input_ids=future).logits
    assert (a[:, :6] - c[:, :6]).abs().max().item() < 1e-4


def test_feature_toggles():
    torch.manual_seed(4)
    for kw in [
        dict(adaptive_output=False),
        dict(canon_conv=False, rope_dim=16, head_dim=16, telar_rope_overwrite=False, telar_slots=4),
        dict(lex_tables=0, adaptive_output=False),
        dict(ple_sites=1),
        dict(ple_input=False, ple_conv=False),
        dict(ple_separate=False, ple_mf=False),
        dict(ple_ctx_gate=False),
        dict(canon_suffix_branch=False, suffix_discount_v5=False),
        dict(pointer_multilayer=False),
        dict(lex_drop=0.2, resid_drop=0.1),
        dict(telar_m_emb_norm=False, telar_m_ffn_norm=False),
    ]:
        cfg = tiny_config(**kw)
        m = TelarLM(cfg).train()
        ids = torch.randint(0, cfg.vocab_size, (2, 10))
        y = torch.randint(0, cfg.vocab_size, (2, 10))
        loss, _ = m.objective(ids, y)
        loss.backward()
        assert torch.isfinite(loss)


def test_ple_and_loom_gradients():
    torch.manual_seed(6)
    cfg = tiny_config(ple_sites=2, telar_rope_overwrite=True)
    m = TelarLM(cfg).train()
    assert m.ple_layers == (1, 2)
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
        "uni_emb.weight",
        "embed_write.W_e.weight", "embed_write.W_w1.weight", "embed_write.W_w2.weight",
        "layers.0.loom.W_q.weight", "layers.0.loom.W_r1.weight", "layers.0.loom.W_r2_q.weight",
        "layers.0.loom.W_sg.bias", "layers.0.loom.W_w1.weight", "layers.0.loom.W_o.weight",
        "layers.0.ffn_W_w1.weight", "layers.0.ffn_W_w2.weight", "layers.0.ffn_m.gate.weight",
        "pointer_mid.weight", "suf_v4_gate.weight", "suf_discount_raw",
    ):
        if k not in grads:
            continue
        assert grads[k].abs().sum() > 0, k
    # Last layer must not own write branches.
    assert m.layers[-1].ffn_m is None
    assert not m.layers[-1].write_M


def test_full_step_and_state_roundtrip():
    torch.manual_seed(5)
    cfg = tiny_config()
    m = TelarLM(cfg).train()
    ids = torch.randint(0, cfg.vocab_size, (2, 10))
    y = torch.randint(0, cfg.vocab_size, (2, 10))
    loss, _ = m.objective(ids, y, row_weights=torch.tensor([1.0, 0.5]), global_rw_norm=True, z_loss_scale=0.5)
    loss.backward()
    assert any(p.grad is not None for p in m.parameters())
    with tempfile.TemporaryDirectory() as d:
        m.save_pretrained(d)
        m2 = TelarLM.from_pretrained(d)
        for a, b in zip(m.state_dict().values(), m2.state_dict().values()):
            assert torch.equal(a, b)
        m.eval()
        m2.eval()
        with torch.no_grad():
            assert torch.allclose(m(input_ids=ids).logits, m2(input_ids=ids).logits, atol=1e-5)


if __name__ == "__main__":
    test_forward_matches_objective_and_normalised()
    test_causal_prefix_invariance()
    test_eos_document_isolation()
    test_loom_document_reset_and_strict_causality()
    test_feature_toggles()
    test_ple_and_loom_gradients()
    test_full_step_and_state_roundtrip()
    print("ALL OK")
