"""RTX 4090 Native Code LM Inference Throughput Benchmark (1k & 4k Specs).

Matches the exact architecture hyperparameters & CUDA bfloat16 timing protocol of:
  - Code 1k (e8a spec, ~3.7M): vocab=256, d=256, heads=8, layers=6, d_ff=640, L=1024, bs=4, warmup=3, iters=10
  - Code 4k (Large_26M spec, ~25.6M): vocab=256, d=512, heads=8, layers=10, d_ff=1408, L=4096, bs=4, warmup=3, iters=12

Benchmarks:
  1) Sanity anchors: StandardTransformer, PureSSM, PureTTT, MetaPhase (compiled)
  2) 2024-2026 Frontier Baselines: xLSTM, Mamba2, GatedDeltaNet, DyT_Transformer, MesaNet
  3) Classic Baselines: Conv1D, CausalMLPMixer, LSTM, GRU
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metaphase.models import MetaPhaseNet, count_parameters
from metaphase.operators import RMSNorm
from metaphase.run_frontier_full import DynamicTanh, FrontierLayerSplit

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(ROOT_DIR, "results_gpu/srv_code_speed.json")


class CausalMLPMixerBlock(nn.Module):
    """Strictly causal 2x-expanded token-mixing + channel-mixing MLP block."""

    def __init__(self, n_tokens: int, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.n_tokens = n_tokens
        self.norm1 = RMSNorm(d_model)
        self.w1 = nn.Parameter(torch.randn(n_tokens * 2, n_tokens) * (1.0 / max(n_tokens, 1) ** 0.5))
        self.b1 = nn.Parameter(torch.zeros(n_tokens * 2))
        self.w2 = nn.Parameter(torch.randn(n_tokens, n_tokens * 2) * (1.0 / max(n_tokens * 2, 1) ** 0.5))
        self.b2 = nn.Parameter(torch.zeros(n_tokens))
        idx_t = torch.arange(n_tokens)
        idx_h = torch.arange(n_tokens * 2) // 2
        self.register_buffer("m1", (idx_h.unsqueeze(1) >= idx_t.unsqueeze(0)).float())
        self.register_buffer("m2", (idx_t.unsqueeze(1) >= idx_h.unsqueeze(0)).float())
        self.norm2 = RMSNorm(d_model)
        self.ch_mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        h = self.norm1(x).transpose(1, 2)  # [B, D, T]
        w1 = (self.w1[: 2 * t, :t] * self.m1[: 2 * t, :t]).to(h.dtype)
        b1 = self.b1[: 2 * t].to(h.dtype)
        z = F.gelu(F.linear(h, w1, b1))
        w2 = (self.w2[:t, : 2 * t] * self.m2[:t, : 2 * t]).to(h.dtype)
        b2 = self.b2[:t].to(h.dtype)
        x = x + F.linear(z, w2, b2).transpose(1, 2)
        return x + self.ch_mlp(self.norm2(x))


class CausalMLPMixerLM(nn.Module):
    def __init__(self, vocab: int, d_model: int, n_layers: int, d_ff: int, seq_len: int) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Embedding(seq_len + 16, d_model)
        self.blocks = nn.ModuleList([CausalMLPMixerBlock(seq_len, d_model, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        h = self.tok_emb(x) + self.pos_emb(torch.arange(t, device=x.device)).unsqueeze(0)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))


class RecurrentLM(nn.Module):
    def __init__(self, cell_type: str, vocab: int, d_model: int, n_layers: int, seq_len: int) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Embedding(seq_len + 16, d_model)
        rnn_cls = nn.LSTM if cell_type == "LSTM" else nn.GRU
        self.rnn = rnn_cls(d_model, d_model, num_layers=n_layers, batch_first=True)
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        h = self.tok_emb(x) + self.pos_emb(torch.arange(t, device=x.device)).unsqueeze(0)
        y, _ = self.rnn(h)
        return self.head(self.norm(y))


def _verify_mixer_causality() -> None:
    m = CausalMLPMixerLM(16, 8, 2, 16, 12).eval()
    x1 = torch.randint(0, 16, (2, 12))
    x2 = x1.clone()
    x2[:, 6:] = (x2[:, 6:] + 1) % 16
    with torch.no_grad():
        y1 = m(x1)
        y2 = m(x2)
    diff = float((y1[:, :6] - y2[:, :6]).abs().max().item())
    assert diff == 0.0, f"CausalMLPMixer leaked future tokens! max_diff={diff}"


class FrontierLMWrapper(nn.Module):
    def __init__(self, family: str, vocab: int, d_model: int, n_heads: int, n_layers: int, d_ff: int, max_len: int) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.pos_scale = nn.Parameter(torch.ones(1))
        self.layers = nn.ModuleList([FrontierLayerSplit(family, d_model, n_heads, d_ff, causal=True) for _ in range(n_layers)])
        self.out_norm = DynamicTanh(d_model) if family == "DyT_Transformer" else RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        h = self.tok_emb(x) + self.pos_emb(torch.arange(t, device=x.device)).unsqueeze(0) * self.pos_scale
        for layer in self.layers:
            h = layer(h)
        return self.head(self.out_norm(h))


def _build_compiled_metaphase(vocab: int, d_model: int, n_heads: int, d_ff: int, seq_len: int, ops: List[str], device: torch.device) -> MetaPhaseNet:
    max_len = seq_len + 16 if seq_len == 1024 else 4096
    csize = 64 if seq_len == 1024 else 32
    m = MetaPhaseNet(
        vocab_size=vocab, out_dim=vocab, d_model=d_model, n_heads=n_heads, n_layers=len(ops),
        d_ff=d_ff, max_len=max_len, causal=True, n_bins=0, chunk_size=csize,
    ).to(device)
    with torch.no_grad():
        for li, op in enumerate(ops):
            m.layers[li].op_bank.logits.fill_(-50.0)
            op_idx = list(m.layers[li].op_bank.OP_NAMES).index(op)
            m.layers[li].op_bank.logits[op_idx] = 50.0
    m.compile_full()
    return m


def _bench_one(name: str, model: nn.Module, sx: torch.Tensor, seq_len: int, warmup: int, iters: int, device: torch.device) -> Dict[str, Any]:
    model.eval()
    bs = sx.shape[0]
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(warmup):
            _ = model(sx)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(sx)
        torch.cuda.synchronize(device)
    dt_ms = (time.perf_counter() - t0) / iters * 1000.0
    tok_s = (bs * seq_len) / (dt_ms / 1000.0)
    params = count_parameters(model)
    print(f"    [{name:20s}] L={seq_len:4d} | params={params:11,d} | lat={dt_ms:7.2f}ms | {tok_s/1e3:7.1f} ktok/s")
    return {"params": params, "latency_ms_bs4": dt_ms, "tokens_per_sec": tok_s, "ktok_s": tok_s / 1e3}


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required for srv_code_speed"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"=== RTX Server Code LM Speed Benchmark on {gpu_name} ===")
    _verify_mixer_causality()

    vocab = 256
    bs = 4
    specs = [
        ("1024", 1024, 256, 8, 6, 640, 3, 10, ["local_kernel"] * 4 + ["fast_weight_ttt"] * 2),
        ("4096", 4096, 512, 8, 10, 1408, 3, 12, ["fast_weight_ttt", "local_kernel", "local_kernel", "local_kernel", "local_kernel", "ssm_linear", "fast_weight_ttt", "local_kernel", "local_kernel", "local_kernel"]),
    ]
    out: Dict[str, Any] = {"gpu": gpu_name, "torch": torch.__version__, "specs": {}}

    for tag, seq_len, d_model, n_heads, n_layers, d_ff, warmup, iters, mp_ops in specs:
        print(f"\n  -- Spec L={seq_len} (d={d_model}, L={n_layers}, d_ff={d_ff}, bs={bs}) --")
        sx = torch.randint(0, vocab, (bs, seq_len), device=device)
        res_spec: Dict[str, Any] = {}

        # 1) Anchors + Conv1D
        mlen = seq_len + 16 if seq_len == 1024 else 4096
        csize = 64 if seq_len == 1024 else 32
        anchor_defs = [
            ("MetaPhase_anchor", lambda: _build_compiled_metaphase(vocab, d_model, n_heads, d_ff, seq_len, mp_ops, device)),
            ("StandardTransformer", lambda: MetaPhaseNet(vocab_size=vocab, out_dim=vocab, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff, max_len=mlen, causal=True, n_bins=0, chunk_size=csize, fixed_op="global_attn", compile_fixed_submodules=True).to(device)),
            ("PureSSM", lambda: MetaPhaseNet(vocab_size=vocab, out_dim=vocab, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff, max_len=mlen, causal=True, n_bins=0, chunk_size=csize, fixed_op="ssm_linear", compile_fixed_submodules=True).to(device)),
            ("PureTTT", lambda: MetaPhaseNet(vocab_size=vocab, out_dim=vocab, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff, max_len=mlen, causal=True, n_bins=0, chunk_size=csize, fixed_op="fast_weight_ttt", compile_fixed_submodules=True).to(device)),
            ("Conv1D", lambda: MetaPhaseNet(vocab_size=vocab, out_dim=vocab, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff, max_len=mlen, causal=True, n_bins=0, chunk_size=csize, fixed_op="local_kernel", compile_fixed_submodules=True).to(device)),
        ]
        for mname, ctor in anchor_defs:
            m = ctor()
            res_spec[mname] = _bench_one(mname, m, sx, seq_len, warmup, iters, device)
            del m; torch.cuda.empty_cache()

        # 2) Frontier 2024-2026 models
        for fam in ["xLSTM", "Mamba2", "GatedDeltaNet", "DyT_Transformer", "MesaNet"]:
            m = FrontierLMWrapper(fam, vocab, d_model, n_heads, n_layers, d_ff, mlen).to(device)
            res_spec[fam] = _bench_one(fam, m, sx, seq_len, warmup, iters, device)
            del m; torch.cuda.empty_cache()

        # 3) Classic Mixer, LSTM, GRU
        for cname, ctor in [
            ("CausalMLPMixer", lambda: CausalMLPMixerLM(vocab, d_model, n_layers, d_ff, seq_len).to(device)),
            ("LSTM", lambda: RecurrentLM("LSTM", vocab, d_model, n_layers, seq_len).to(device)),
            ("GRU", lambda: RecurrentLM("GRU", vocab, d_model, n_layers, seq_len).to(device)),
        ]:
            m = ctor()
            res_spec[cname] = _bench_one(cname, m, sx, seq_len, warmup, iters, device)
            del m; torch.cuda.empty_cache()

        out["specs"][tag] = res_spec

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, OUT_PATH)
    print(f"\nSaved server Code LM throughput -> {OUT_PATH}")


if __name__ == "__main__":
    main()
