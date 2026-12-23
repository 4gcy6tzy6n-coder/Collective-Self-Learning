#!/usr/bin/env python3
"""
72.7B Frontier Model Validation on 192GB AMD GPU (ROCm/HIP) under 100GB Disk Quota!
Downloads Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4 (~41 GB on disk < 100 GB quota!).
Loads via native transformers GPTQ if available; if ROCm lacks a compiled GPTQ kernel,
dequantizes GPTQ-Int4 safetensor weights directly into native bfloat16 (~146 GB) on our
191.7 GB AMD GPU in pure PyTorch — ZERO CUDA-only kernel dependencies!

Runs the exact frozen 3-law protocol:
  1. High-rank finite-dimensional spherical Gamma moment law (q=1,2,4) + 7-way geometry controls
  2. SHA-256-frozen blind prospective critical-rank prediction (M in {3,4,6,8,10}) + scale-free alpha
  3. Zero-task-token counterfactual virtual-spine continual learning
Saves strict RFC 8259 JSON to /mnt/workspace/exp_192g_qwen25_72b_gptq4.json.
"""
import os, gc, sys, glob, json, time, shutil
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM

# Reuse exact frozen evaluation functions from exp_192g_parallel_frontier
sys.path.insert(0, "/mnt/workspace")
from exp_192g_parallel_frontier import (
    WORK_DIR, shannon_rank, participation_ratio,
    build_rich_passages, run_exp1_gamma, run_exp2_prospective, run_exp3_virtual_spines,
)

MODEL_ID = "Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4"
TAG = "qwen25_72b_gptq4"


def dequantize_gptq_int4_to_bf16(qweight, scales, qzeros, g_idx=None, group_size=128):
    """Pure PyTorch GPU dequantization of standard 4-bit GPTQ weights -> [out_features, in_features] bfloat16."""
    # qweight: [in_features // 8, out_features] int32
    # scales:  [num_groups, out_features] fp16/bf16
    # qzeros:  [num_groups, out_features // 8] int32
    device = qweight.device
    shifts = torch.arange(0, 32, 4, device=device, dtype=torch.int32)

    # Unpack qweight -> [in_features, out_features]
    wf = torch.bitwise_right_shift(qweight.unsqueeze(1), shifts.view(1, 8, 1)) & 0xF
    wf = wf.reshape(-1, qweight.shape[1])  # [in_features, out_features]

    # Unpack qzeros -> [num_groups, out_features] (+1 per GPTQ convention)
    zf = torch.bitwise_right_shift(qzeros.unsqueeze(2), shifts.view(1, 1, 8)) & 0xF
    zf = zf.reshape(qzeros.shape[0], -1) + 1  # [num_groups, out_features]

    in_features = wf.shape[0]
    if g_idx is not None:
        g_idx_l = g_idx.long()
        s_exp = scales[g_idx_l]
        z_exp = zf[g_idx_l]
    else:
        gs = group_size if group_size > 0 else in_features
        s_exp = scales.repeat_interleave(gs, dim=0)[:in_features]
        z_exp = zf.repeat_interleave(gs, dim=0)[:in_features]

    w_deq = (wf.to(torch.float32) - z_exp.to(torch.float32)) * s_exp.to(torch.float32)
    return w_deq.T.contiguous().to(torch.bfloat16)  # [out_features, in_features]


def load_72b_gptq4_pure_bf16_on_192g(local_dir):
    """Dequantize 41GB GPTQ-Int4 checkpoint directly into ~146GB native bf16 on 191.7GB AMD GPU!"""
    print(f"[{TAG}] Building empty Qwen2.5-72B architecture in bfloat16 (pure PyTorch dequant -> 192GB VRAM)...", flush=True)
    cfg = AutoConfig.from_pretrained(local_dir, trust_remote_code=True)
    if hasattr(cfg, "quantization_config"):
        qcfg = cfg.quantization_config
        group_size = int(qcfg.get("group_size", 128)) if isinstance(qcfg, dict) else 128
        delattr(cfg, "quantization_config")
    else:
        group_size = 128

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16)

    # Index all safetensor shards
    idx_file = os.path.join(local_dir, "model.safetensors.index.json")
    if os.path.exists(idx_file):
        with open(idx_file) as f:
            weight_map = json.load(f)["weight_map"]
    else:
        shards = sorted(glob.glob(os.path.join(local_dir, "*.safetensors")))
        weight_map = {}
        for sh in shards:
            with safe_open(sh, framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    weight_map[k] = os.path.basename(sh)

    # Group keys by module prefix
    shard_handles = {}
    def get_tensor(key):
        sh_path = os.path.join(local_dir, weight_map[key])
        if sh_path not in shard_handles:
            shard_handles[sh_path] = safe_open(sh_path, framework="pt", device="cuda:0")
        return shard_handles[sh_path].get_tensor(key)

    # Materialize every parameter on cuda:0 in bfloat16
    named_mods = dict(model.named_modules())
    total_deq = 0
    t0 = time.time()
    for mod_name, mod in named_mods.items():
        # Check if this module has GPTQ qweight
        qw_key = f"{mod_name}.qweight" if mod_name else "qweight"
        if qw_key in weight_map:
            qw = get_tensor(qw_key)
            sc = get_tensor(f"{mod_name}.scales")
            qz = get_tensor(f"{mod_name}.qzeros")
            gi_key = f"{mod_name}.g_idx"
            gi = get_tensor(gi_key) if gi_key in weight_map else None
            w_bf16 = dequantize_gptq_int4_to_bf16(qw, sc, qz, gi, group_size=group_size)
            mod._parameters["weight"] = torch.nn.Parameter(w_bf16, requires_grad=False)
            del qw, sc, qz, gi
            b_key = f"{mod_name}.bias"
            if b_key in weight_map:
                mod._parameters["bias"] = torch.nn.Parameter(get_tensor(b_key).to(torch.bfloat16), requires_grad=False)
            total_deq += 1
            if total_deq % 100 == 0:
                print(f"[{TAG}] Dequantized {total_deq} linear layers -> VRAM={torch.cuda.memory_allocated()/1024**3:.1f} GB ({time.time()-t0:.1f}s)", flush=True)
        else:
            # Standard non-quantized params (embed_tokens, lm_head, layernorms, rotary)
            for pname, p in list(mod._parameters.items()):
                if p is None:
                    continue
                full_k = f"{mod_name}.{pname}" if mod_name else pname
                if full_k in weight_map:
                    mod._parameters[pname] = torch.nn.Parameter(get_tensor(full_k).to(torch.bfloat16), requires_grad=False)

    # Materialize rotary_emb / non-persistent buffers on cuda:0
    for mod_name, mod in named_mods.items():
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type == "meta":
                # Re-init inv_freq if rotary
                if bname == "inv_freq" and hasattr(mod, "rope_init_fn"):
                    inv_freq, _ = mod.rope_init_fn(cfg, device="cuda:0")
                    mod._buffers[bname] = inv_freq
                else:
                    mod._buffers[bname] = torch.zeros(buf.shape, dtype=buf.dtype, device="cuda:0")

    shard_handles.clear()
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[{TAG}] Pure-PyTorch GPTQ-Int4 -> bf16 complete ({total_deq} layers, VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GB, {time.time()-t0:.1f}s)", flush=True)
    model.eval()
    return model, cfg


def main():
    from modelscope import snapshot_download
    t_all = time.time()
    cache_dir = os.path.join(WORK_DIR, f"ms_cache_{TAG}")
    os.makedirs(cache_dir, exist_ok=True)
    print(f"[{TAG}] Downloading {MODEL_ID} (~41 GB < 100 GB disk quota)...", flush=True)
    t0 = time.time()
    local_dir = snapshot_download(MODEL_ID, cache_dir=cache_dir)
    dl_sec = time.time() - t0
    print(f"[{TAG}] Downloaded in {dl_sec:.1f}s", flush=True)

    t1 = time.time()
    tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    quant_mode = "gptq_int4_dequant_bf16_192g"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            local_dir, device_map={"": 0}, trust_remote_code=True
        )
        model.eval()
        cfg = model.config
        quant_mode = "gptq_int4_native"
    except Exception as ex:
        print(f"[{TAG}] Native GPTQ loader unavailable on ROCm ({ex}); using pure-PyTorch GPTQ->bf16 on 192GB GPU!", flush=True)
        model, cfg = load_72b_gptq4_pure_bf16_on_192g(local_dir)

    load_sec = time.time() - t1
    peak_vram_gb = round(torch.cuda.memory_allocated() / (1024 ** 3), 2)

    passages = build_rich_passages()
    tok_vecs, tok_labels = [], []
    t2 = time.time()
    with torch.no_grad():
        for text, lbl in passages:
            enc = tok(text, return_tensors="pt", truncation=True, max_length=96)
            enc = {k: v.to("cuda:0") for k, v in enc.items()}
            out = model(**enc, output_hidden_states=True, use_cache=False)
            L = len(out.hidden_states) - 1
            h_seq = out.hidden_states[int(0.75 * L)][0].float().cpu().numpy()[2:]
            tok_vecs.append(h_seq)
            tok_labels.extend([lbl] * len(h_seq))

    H = np.concatenate(tok_vecs, axis=0).astype(np.float32)
    y = np.array(tok_labels, dtype=np.int64)
    rng = np.random.default_rng(42)
    sel = np.concatenate([rng.choice(np.where(y == c)[0], size=min(400, int(np.sum(y == c))), replace=False) for c in [0, 1, 2]])
    perm = rng.permutation(len(sel))
    H, y = H[sel[perm]], y[sel[perm]]
    ext_sec = time.time() - t2

    meta = {
        "tag": TAG,
        "family": "Qwen2.5-72B-Quant",
        "model_id": MODEL_ID,
        "nominal_params_billions": 72.7,
        "quant_mode": quant_mode,
        "hidden_size": int(cfg.hidden_size),
        "num_layers": int(cfg.num_hidden_layers),
        "model_vram_gb": peak_vram_gb,
        "n_tokens": int(len(H)),
        "download_sec": round(dl_sec, 1),
        "load_sec": round(load_sec, 1),
        "extract_sec": round(ext_sec, 1),
        "global_shannon_rank": round(shannon_rank(H), 2),
        "global_pr_rank": round(participation_ratio(H), 2),
    }
    np.savez_compressed(os.path.join(WORK_DIR, f"extracted_{TAG}.npz"), H=H, y=y)
    with open(os.path.join(WORK_DIR, f"extracted_{TAG}_meta.json"), "w") as f:
        json.dump(meta, f, indent=2, allow_nan=False)

    print(f"[{TAG}] Extracted {len(H)} tokens (d={meta['hidden_size']}, L={meta['num_layers']}), rank={meta['global_shannon_rank']}, PR={meta['global_pr_rank']}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree(cache_dir, ignore_errors=True)
    print(f"[{TAG}] Cleaned VRAM & 41GB disk cache!", flush=True)

    e1 = run_exp1_gamma(H, y)
    e2 = run_exp2_prospective(H, seed_base=1700)
    e3 = run_exp3_virtual_spines(H, y)
    res = {
        "meta": meta,
        "exp1_highrank_gamma": e1,
        "exp2_blind_prospective": e2,
        "exp3_virtual_spines": e3,
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    out_path = os.path.join(WORK_DIR, f"exp_192g_{TAG}.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2, allow_nan=False)
    print(
        f"[{TAG}] COMPLETE ({res['elapsed_sec']}s) | "
        f"Gamma q=1/2/4={e1['gamma_q1_R2']}/{e1['gamma_q2_1_over_rH_R2']}/{e1['gamma_q4_R2']} | "
        f"Blind={e2['n_flips']} R2={e2['zero_refit_R2']} r={e2['pearson_r']} alpha={e2['scale_free_alpha']} | "
        f"VS ret={e3['VirtualSpines_FE']['return_acc']}% (-{e3['mem_reduction_vs_fixed8_pct']}% mem)",
        flush=True,
    )


if __name__ == "__main__":
    main()
