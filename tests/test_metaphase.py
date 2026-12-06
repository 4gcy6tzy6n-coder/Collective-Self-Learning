"""Unit and sanity tests for the unified metaphase package."""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.datasets import (
    generate_burgers_pde_dataset,
    generate_networkx_graph_dataset,
    generate_sequence_hybrid,
    load_real_code_lm_dataset,
    load_real_vision_dataset,
    make_grid_geometry,
)
from metaphase.models import (
    FixedCNN2D,
    MLPMixer,
    MetaPhaseNet,
    MetaPhaseRLAgent,
    RecurrentRL_GRU,
    RecurrentRL_LSTM,
    StaticPolicyRL,
)
from metaphase.trainer import adiabatic_schedule, focal_anti_hijack_ce


def test_causality_all_ops() -> None:
    for op in ("local_kernel", "ssm_linear", "fast_weight_ttt", "global_attn", None):
        m = MetaPhaseNet(vocab_size=64, out_dim=64, d_model=64, n_heads=4, n_layers=2, d_ff=128, causal=True, n_bins=0, fixed_op=op)
        m.eval()
        x1 = torch.randint(1, 64, (2, 48))
        x2 = x1.clone()
        x2[:, 31:] = torch.randint(1, 64, (2, 17))
        with torch.no_grad():
            y1 = m(x1)
            y2 = m(x2)
        diff = (y1[:, :31, :] - y2[:, :31, :]).abs().max().item()
        assert diff < 1e-5, f"Op={op} violated strict causality! diff={diff}"
    print("[PASS] Strict causality verified across all 5 primitives + full MetaPhaseNet")


def test_compilation_and_grads() -> None:
    m = MetaPhaseNet(vocab_size=64, out_dim=64, d_model=64, n_heads=4, n_layers=3, d_ff=128, causal=True, n_bins=0)
    x = torch.randint(1, 64, (4, 48))
    y = torch.randint(1, 64, (4, 48))
    logits = m(x)
    loss = focal_anti_hijack_ce(logits, y) + 0.1 * m.expected_metabolic_cost(48)
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"

    before = sum(p.numel() for p in m.parameters())
    compiled = m.compile_full()
    after = sum(p.numel() for p in m.parameters())
    assert after < before, f"compile_full did not prune params: {before} -> {after}"
    out = m(x)
    assert out.shape == (4, 48, 64)
    print(f"[PASS] Compilation pruned {before:,} -> {after:,} params; compiled={compiled['ops']}")


def test_all_datasets_and_models() -> None:
    vis = load_real_vision_dataset(max_train=256, max_val=64)
    rb, lm, _ = make_grid_geometry(vis["grid_hw"], vis["grid_hw"])
    m_v = MetaPhaseNet(in_dim=vis["in_dim"], out_dim=vis["out_dim"], d_model=32, n_heads=4, n_layers=2, d_ff=64, pooling="mean")
    assert m_v(vis["x_tr"][:4], rel_bins=rb, local_mask=lm).shape == (4, 10)
    m_cnn = FixedCNN2D(grid_hw=vis["grid_hw"], in_ch=vis["in_dim"], d_model=32, n_layers=2, out_dim=10)
    assert m_cnn(vis["x_tr"][:4]).shape == (4, 10)
    m_mix = MLPMixer(in_dim=vis["in_dim"], out_dim=10, n_tokens=vis["grid_hw"] ** 2, d_model=32, n_layers=2, d_ff=64, pooling="mean")
    assert m_mix(vis["x_tr"][:4]).shape == (4, 10)
    print(f"[PASS] Real Vision ({vis['name']}) + CNN + MLPMixer")

    code = load_real_code_lm_dataset(seq_len=64)
    assert code["x_tr"].shape[1] == 64 and code["vocab_size"] > 20
    print(f"[PASS] Real Code LM corpus ({code['corpus_chars']:,} chars, vocab={code['vocab_size']})")

    pde = generate_burgers_pde_dataset(16, seed=1, nx=32, n_steps=6)
    assert pde.shape == (16, 6, 32, 1) and torch.isfinite(pde).all()
    m_pde = MetaPhaseNet(in_dim=1, out_dim=1, d_model=32, n_heads=4, n_layers=2, d_ff=64, n_bins=0, circular_1d=True, residual_out=True)
    assert m_pde(pde[:4, 0]).shape == (4, 32, 1)
    print("[PASS] Burgers 1D Physics PDE solver & residual circular model")

    xg, yg, bg, mg = generate_networkx_graph_dataset(16, seed=2, n_nodes=24)
    assert xg.shape == (16, 24, 6) and yg.shape == (16, 24)
    print("[PASS] NetworkX BA+WS Graph dataset")

    for cls in (StaticPolicyRL, RecurrentRL_GRU, RecurrentRL_LSTM, MetaPhaseRLAgent):
        ag = cls(8, 4, 32)
        st = ag.init_state(4, torch.device("cpu"))
        obs = torch.randn(4, 8)
        logits, val, st, phi = ag.step_forward(obs, st)
        assert logits.shape == (4, 4) and val.shape == (4,)
    print("[PASS] All 4 RL agents verified")


if __name__ == "__main__":
    test_causality_all_ops()
    test_compilation_and_grads()
    test_all_datasets_and_models()
