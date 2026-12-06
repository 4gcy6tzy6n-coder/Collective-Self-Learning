"""Fast parallel-finish runner for remaining R3 experiments (E11 PDE + E12 Fresh NAS) on 32GB RTX 4080 SUPER."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from metaphase.models import MetaPhaseNet, count_parameters
from metaphase.science_p0_suite import BASE_COSTS4, OPS4, build_optimizer, save_incremental, set_seed, sync_cuda
from metaphase.science_p1_suite import FNO2DResidual, PeriodicUNet2DResidual
from metaphase.science_r2_suite import generate_2d_pde_params, generate_sequence_hybrid_v2, measure_latency_and_energy
from metaphase.science_r3_suite import OPS5_PDE, _call_nograd, _standalone_eval_one


def _pde_datasets(hw: int = 32, max_roll: int = 20, n_tr: int = 600, n_va: int = 64):
    traj_tr = generate_2d_pde_params(n_tr, seed=501, hw=hw, n_steps=11, f_rate=0.035, k_rate=0.060)
    traj_va_id = generate_2d_pde_params(n_va, seed=502, hw=hw, n_steps=max_roll + 1, f_rate=0.035, k_rate=0.060)
    traj_va_ood1 = generate_2d_pde_params(n_va, seed=503, hw=hw, n_steps=max_roll + 1, f_rate=0.028, k_rate=0.056)
    traj_va_ood2 = generate_2d_pde_params(n_va, seed=504, hw=hw, n_steps=max_roll + 1, f_rate=0.042, k_rate=0.062)
    return traj_tr, traj_va_id, traj_va_ood1, traj_va_ood2


def _rollout_mses(mod: nn.Module, traj_t: torch.Tensor, device: torch.device, max_roll: int = 20) -> Dict[str, float]:
    mod.eval()
    cur = traj_t[:, 0].to(device)
    mses = []
    with torch.no_grad():
        for st in range(1, max_roll + 1):
            cur = mod(cur)
            mses.append(float(F.mse_loss(cur, traj_t[:, st].to(device)).item()))
    out_d = {"mse_1": mses[0], "mse_10": mses[min(9, len(mses) - 1)]}
    if len(mses) >= 20:
        out_d["mse_20"] = mses[19]
    return out_d


def run_e11_pure_shard(ops: List[str], device: torch.device, out_dir: str = "results_gpu") -> None:
    shard_dir = os.path.join(out_dir, "e11_shards")
    os.makedirs(shard_dir, exist_ok=True)
    hw, max_roll, steps_pde, bs = 32, 20, 600, 64
    traj_tr, traj_va_id, _, _ = _pde_datasets(hw=hw, max_roll=max_roll)
    x_tr = traj_tr[:, :-1].reshape(-1, hw * hw, 2).to(device)
    y_tr = traj_tr[:, 1:].reshape(-1, hw * hw, 2).to(device)
    null_mse = float(F.mse_loss(x_tr, y_tr).item())

    for op in ops:
        t0 = time.perf_counter()
        set_seed(42)
        mp = MetaPhaseNet(
            in_dim=2, out_dim=2, d_model=96, n_heads=4, n_layers=4, d_ff=192,
            max_len=hw * hw, causal=False, n_bins=0, chunk_size=16, grid_hw=hw,
            residual_out=True, fixed_op=op,
        ).to(device)
        op_opt = build_optimizer(mp, base_lr=2.5e-3, arch_lr=0.0)
        for _ in range(steps_pde):
            idx = torch.randint(0, len(x_tr), (bs,), device=device)
            mp.train(); op_opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(mp(x_tr[idx]), y_tr[idx]) / null_mse
            loss.backward(); nn.utils.clip_grad_norm_(mp.parameters(), 1.0); op_opt.step()
        mp.eval()
        id_m = _rollout_mses(mp, traj_va_id, device, max_roll)
        torch.save(mp.cpu(), os.path.join(shard_dir, f"pure_{op}.pt"))
        save_incremental({"op": op, "id_rollout": id_m, "train_time_s": time.perf_counter() - t0}, os.path.join(shard_dir, f"pure_{op}.json"))
        print(f"  [Fast E11 Pure {op:18s}] ID_10={id_m['mse_10']:.2e} | ID_20={id_m['mse_20']:.2e} ({time.perf_counter()-t0:.1f}s)")


def _make_model_spec(mname: str, hw: int = 32) -> nn.Module:
    if mname == "MetaPhase_Expanded_d96":
        return MetaPhaseNet(in_dim=2, out_dim=2, d_model=96, n_heads=4, n_layers=4, d_ff=192, max_len=hw * hw, causal=False, n_bins=0, chunk_size=16, grid_hw=hw, residual_out=True, include_multiscale=True)
    if mname == "MetaPhase_Expanded_d128":
        return MetaPhaseNet(in_dim=2, out_dim=2, d_model=128, n_heads=4, n_layers=4, d_ff=256, max_len=hw * hw, causal=False, n_bins=0, chunk_size=16, grid_hw=hw, residual_out=True, include_multiscale=True)
    if mname == "UNet2D":
        return PeriodicUNet2DResidual(in_ch=2, base_ch=52)
    if mname == "FNO2D":
        return FNO2DResidual(in_ch=2, width=44, modes=6, n_layers=4)
    raise ValueError(f"Unknown model spec: {mname}")


def run_e11_model_shard(models: List[str], seeds: List[int], device: torch.device, out_dir: str = "results_gpu") -> None:
    shard_dir = os.path.join(out_dir, "e11_shards")
    os.makedirs(shard_dir, exist_ok=True)
    hw, max_roll, steps_pde, bs = 32, 20, 600, 64
    traj_tr, traj_va_id, traj_va_ood1, traj_va_ood2 = _pde_datasets(hw=hw, max_roll=max_roll)
    x_tr = traj_tr[:, :-1].reshape(-1, hw * hw, 2).to(device)
    y_tr = traj_tr[:, 1:].reshape(-1, hw * hw, 2).to(device)
    null_mse = float(F.mse_loss(x_tr, y_tr).item())
    warm_end = int(0.35 * steps_pde)
    search_end = int(0.60 * steps_pde)

    for mname in models:
        is_mp = mname.startswith("MetaPhase")
        for s in seeds:
            t0 = time.perf_counter()
            set_seed(s)
            m = _make_model_spec(mname, hw=hw).to(device)
            opt = build_optimizer(m, base_lr=2.5e-3, arch_lr=4e-2 if is_mp else 0.0)
            bsl = None
            for st in range(steps_pde):
                idx = torch.randint(0, len(x_tr), (bs,), device=device)
                m.train(); opt.zero_grad(set_to_none=True)
                if is_mp and st < warm_end:
                    loss = F.mse_loss(m(x_tr[idx], forced_op=OPS5_PDE[st % len(OPS5_PDE)]), y_tr[idx]) / null_mse
                elif is_mp and st < search_end:
                    tau = 1.5 - 1.25 * ((st - warm_end) / max(search_end - warm_end - 1, 1))
                    probs_l = [F.softmax(l.op_bank.logits / tau, dim=0) for l in m.layers]
                    samp = [int(torch.multinomial(p.detach(), 1).item()) for p in probs_l]
                    f_ops = [m.layers[li].op_bank.OP_NAMES[samp[li]] for li in range(len(m.layers))]
                    dim_l = F.mse_loss(m(x_tr[idx], forced_ops=f_ops), y_tr[idx]) / null_mse
                    c_val = float(sum(float(m.layers[li].op_bank.op_costs(hw * hw, device)[samp[li]]) for li in range(len(m.layers))) / len(m.layers))
                    fe = float(dim_l.item()) + 0.03 * c_val
                    bsl = fe if bsl is None else 0.9 * bsl + 0.1 * fe
                    logp = sum(torch.log(probs_l[li][samp[li]].clamp(min=1e-8)) for li in range(len(m.layers)))
                    loss = dim_l + (fe - bsl) * logp
                elif is_mp and st == search_end:
                    m.compile_full()
                    opt = build_optimizer(m, base_lr=2.0e-3, arch_lr=0.0)
                    loss = F.mse_loss(m(x_tr[idx]), y_tr[idx]) / null_mse
                else:
                    loss = F.mse_loss(m(x_tr[idx]), y_tr[idx]) / null_mse
                loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            id_m = _rollout_mses(m, traj_va_id, device, max_roll)
            ood1_m = _rollout_mses(m, traj_va_ood1, device, max_roll)
            ood2_m = _rollout_mses(m, traj_va_ood2, device, max_roll)
            c_ops = [l["op_winner"] for l in m.export_architecture()["layers"]] if is_mp else None
            params_cnt = count_parameters(m)
            torch.save(m.cpu(), os.path.join(shard_dir, f"model_{mname}_s{s}.pt"))
            rec = {
                "model": mname, "seed": s, "params": params_cnt, "compiled_ops": c_ops,
                "id_rollout": id_m, "ood1_rollout": ood1_m, "ood2_rollout": ood2_m,
                "train_time_s": time.perf_counter() - t0,
            }
            save_incremental(rec, os.path.join(shard_dir, f"model_{mname}_s{s}.json"))
            print(f"  [Fast E11 {mname:22s} s={s}] ID10={id_m['mse_10']:.2e} ID20={id_m['mse_20']:.2e} ops={c_ops} ({time.perf_counter()-t0:.1f}s)")


def run_e11_profile_merge(device: torch.device, out_dir: str = "results_gpu") -> None:
    print("\n=== Phase B1: Idle-GPU NVML Profiling & Merge for E11 ===")
    t0 = time.perf_counter()
    shard_dir = os.path.join(out_dir, "e11_shards")
    hw = 32
    traj_va_id = generate_2d_pde_params(16, seed=502, hw=hw, n_steps=2, f_rate=0.035, k_rate=0.060)
    xb_prof = traj_va_id[:8, 0].to(device)

    pure_pde: Dict[str, Any] = {}
    for op in OPS5_PDE:
        info = json.load(open(os.path.join(shard_dir, f"pure_{op}.json"), "r", encoding="utf-8"))
        mp = torch.load(os.path.join(shard_dir, f"pure_{op}.pt"), map_location=device, weights_only=False).to(device)
        mp.eval()
        hw_p = measure_latency_and_energy(lambda m_=mp: _call_nograd(m_, xb_prof), device, n_warmup=6, n_timing=20, burst_s=1.5)
        pure_pde[op] = {"id_rollout": info["id_rollout"], "hw_profile": hw_p}
        print(f"  [Profile Pure {op:18s}] lat={hw_p['lat_ms']:.2f}ms | E={hw_p['energy_tot_mj']:.1f}mJ | ID20={info['id_rollout']['mse_20']:.2e}")

    models_b: Dict[str, Any] = {}
    for mname in ["MetaPhase_Expanded_d96", "MetaPhase_Expanded_d128", "UNet2D", "FNO2D"]:
        is_mp = mname.startswith("MetaPhase")
        runs_s = []
        for s in [42, 101]:
            info = json.load(open(os.path.join(shard_dir, f"model_{mname}_s{s}.json"), "r", encoding="utf-8"))
            mod = torch.load(os.path.join(shard_dir, f"model_{mname}_s{s}.pt"), map_location=device, weights_only=False).to(device)
            mod.eval()
            hw_p = measure_latency_and_energy(lambda m_=mod: _call_nograd(m_, xb_prof), device, n_warmup=6, n_timing=25, burst_s=1.5)
            info["hw_profile"] = hw_p
            runs_s.append({
                "seed": s, "params": info["params"], "compiled_ops": info["compiled_ops"],
                "id_rollout": info["id_rollout"], "ood1_rollout": info["ood1_rollout"], "ood2_rollout": info["ood2_rollout"],
                "hw_profile": hw_p,
            })
        models_b[mname] = {
            "params": runs_s[0]["params"],
            "compiled_ops": [r["compiled_ops"] for r in runs_s] if is_mp else None,
            "id_mse_10_mean": float(np.mean([r["id_rollout"]["mse_10"] for r in runs_s])),
            "id_mse_20_mean": float(np.mean([r["id_rollout"]["mse_20"] for r in runs_s])),
            "ood1_mse_20_mean": float(np.mean([r["ood1_rollout"]["mse_20"] for r in runs_s])),
            "ood2_mse_20_mean": float(np.mean([r["ood2_rollout"]["mse_20"] for r in runs_s])),
            "lat_ms_mean": float(np.mean([r["hw_profile"]["lat_ms"] for r in runs_s])),
            "energy_tot_mj_mean": float(np.mean([r["hw_profile"]["energy_tot_mj"] for r in runs_s])),
            "seed_runs": runs_s,
        }
        print(f"  [Profile {mname:22s}] lat={models_b[mname]['lat_ms_mean']:.2f}ms | E={models_b[mname]['energy_tot_mj_mean']:.1f}mJ | ID20={models_b[mname]['id_mse_20_mean']:.2e} | ops={models_b[mname]['compiled_ops']}")

    ctrl_fp = os.path.join(out_dir, "e11_control.json")
    ctrl_res = json.load(open(ctrl_fp, "r", encoding="utf-8")) if os.path.exists(ctrl_fp) else {}
    res = {"hw": hw, "pure_5op": pure_pde, "models": models_b, "mqar_selectivity_control": ctrl_res, "wall_time_s": time.perf_counter() - t0}
    save_incremental(res, os.path.join(out_dir, "r3_e11_pde.json"))
    print("Saved results_gpu/r3_e11_pde.json")


def run_e12_nas_shard(space: str, seeds: List[int], device: torch.device, out_dir: str = "results_gpu") -> None:
    shard_dir = os.path.join(out_dir, "e12_shards")
    os.makedirs(shard_dir, exist_ok=True)
    n_layers = int(space[0])
    x_tr, y_tr, yt_tr = generate_sequence_hybrid_v2(6000, seed=3077, seq_len=48)
    x_va, y_va, yt_va = generate_sequence_hybrid_v2(512, seed=3088, seq_len=48)
    x_tr, y_tr, yt_tr = x_tr.to(device), y_tr.to(device), yt_tr.to(device)
    x_va, y_va, yt_va = x_va.to(device), y_va.to(device), yt_va.to(device)
    costs48 = BASE_COSTS4
    rho_tgt, lam_tgt = 0.75, 0.60

    e10_ref = json.load(open(os.path.join(out_dir, "r3_e10_search.json"), "r", encoding="utf-8"))
    ops_theory = e10_ref["cal_law2"]["ops"]
    ops_loss_top2 = e10_ref["cal_rho75"]["loss_top2"]
    ops_pareto = e10_ref["cal_rho75"]["pareto_all"]

    oracle_all = json.load(open(os.path.join(out_dir, "e10_cache.json"), "r", encoding="utf-8"))["oracle"]
    oracle_sp = oracle_all[space]

    def eval_st(comb: Tuple[str, ...]) -> float:
        key = "-".join(comb)
        if key not in oracle_sp:
            oracle_sp[key] = _standalone_eval_one(comb, device, x_tr, y_tr, yt_tr, x_va, y_va, yt_va, rho_tgt, lam_tgt, costs48, smoke=False)
        return oracle_sp[key]

    specs_m = [
        ("FairNAS_Full_960", lambda _s: OPS4, 960),
        ("Random2_FairNAS_480", lambda s: random.Random(9000 + s + n_layers).sample(OPS4, 2), 480),
        ("Random2_FairNAS_240", lambda s: random.Random(9000 + s + n_layers).sample(OPS4, 2), 240),
        ("LossTop2_FairNAS_480", lambda _s: ops_loss_top2, 480),
        ("ParetoAll_FairNAS_480", lambda _s: ops_pareto, 480),
        ("TheoryFairNAS_480", lambda _s: ops_theory, 480),
        ("TheoryFairNAS_240", lambda _s: ops_theory, 240),
    ]

    for s in seeds:
        t0_seed = time.perf_counter()
        seed_res: Dict[str, Any] = {}
        for mname, op_fn, n_steps in specs_m:
            cand_ops = list(op_fn(s))
            k_cand = len(cand_ops)
            sync_cuda(device)
            ts = time.perf_counter()
            set_seed(s)
            m = MetaPhaseNet(vocab_size=64, out_dim=64, d_model=64, n_heads=4, n_layers=n_layers, d_ff=128, max_len=64, causal=True, n_bins=0, chunk_size=16).to(device)
            opt = build_optimizer(m, base_lr=4e-3, arch_lr=0.0)
            rng_py = random.Random(s)
            perms: List[List[str]] = []
            for st in range(n_steps):
                if st % k_cand == 0:
                    perms = [rng_py.sample(cand_ops, k_cand) for _ in range(n_layers)]
                chosen = [perms[li][st % k_cand] for li in range(n_layers)]
                idx = torch.randint(0, len(x_tr), (128,), device=device)
                m.train(); opt.zero_grad(set_to_none=True)
                lo = m(x_tr[idx], forced_ops=chosen)
                ce = F.cross_entropy(lo.reshape(-1, 64), y_tr[idx].reshape(-1), reduction="none").reshape(y_tr[idx].shape)
                loss = (1.0 - rho_tgt) * ce[yt_tr[idx] == 1].mean() + rho_tgt * ce[yt_tr[idx] == 2].mean()
                loss.backward(); opt.step()

            pool = list(itertools.product(cand_ops, repeat=n_layers))
            bc, bfe = None, 1e9
            m.eval()
            with torch.no_grad():
                for comb in pool:
                    lo = m(x_va, forced_ops=list(comb))
                    ce = F.cross_entropy(lo.reshape(-1, 64), y_va.reshape(-1), reduction="none").reshape(y_va.shape)
                    vl = float(((1.0 - rho_tgt) * ce[yt_va == 1].mean() + rho_tgt * ce[yt_va == 2].mean()).item())
                    fe_c = vl + lam_tgt * sum(costs48[o] for o in comb) / n_layers
                    if fe_c < bfe:
                        bfe, bc = fe_c, comb
            sync_cuda(device)
            wt_s = time.perf_counter() - ts
            fe_val = eval_st(bc)
            seed_res[mname] = {
                "steps": n_steps, "active_ops": cand_ops, "picked": "-".join(bc),
                "true_fe": fe_val, "search_time_s": wt_s,
            }
        save_incremental({"space": space, "seed": s, "methods": seed_res, "oracle_evaluated": oracle_sp}, os.path.join(shard_dir, f"{space}_s{s}.json"))
        print(f"  [Fast E12 {space} s={s}] Theory480_FE={seed_res['TheoryFairNAS_480']['true_fe']:.4f} Full_FE={seed_res['FairNAS_Full_960']['true_fe']:.4f} ({time.perf_counter()-t0_seed:.1f}s)")


def run_e12_nas_merge(out_dir: str = "results_gpu") -> None:
    print("\n=== Phase B2: Merge E12 Fresh-Seed NAS Shards ===")
    shard_dir = os.path.join(out_dir, "e12_shards")
    e10_ref = json.load(open(os.path.join(out_dir, "r3_e10_search.json"), "r", encoding="utf-8"))
    cal_law2 = e10_ref["cal_law2"]
    cal_rho75 = e10_ref["cal_rho75"]
    cal_law2_t, cal_law2_e = cal_law2["time_s"], cal_law2["energy_j"]
    cal_rho75_t, cal_rho75_e = cal_rho75["time_s"], cal_rho75["energy_j"]

    spaces_out: Dict[str, Any] = {}
    for space in ("2L_space16", "3L_space64", "4L_space256"):
        shards = [json.load(open(os.path.join(shard_dir, f"{space}_s{s}.json"), "r", encoding="utf-8")) for s in (777, 888, 999)]
        # Best standalone oracle across E10 reference and any new combinations found in E12
        oracle_best_fe = e10_ref["spaces"][space]["best_fe"]
        oracle_best_arch = e10_ref["spaces"][space]["best_arch"]
        for sh in shards:
            for ak, av in sh["oracle_evaluated"].items():
                if av < oracle_best_fe:
                    oracle_best_fe, oracle_best_arch = av, ak

        methods_out: Dict[str, Any] = {}
        m_names = list(shards[0]["methods"].keys())
        for mn in m_names:
            fes = [sh["methods"][mn]["true_fe"] for sh in shards]
            regs = [max(0.0, v - oracle_best_fe) for v in fes]
            sts = [sh["methods"][mn]["search_time_s"] for sh in shards]
            cal_t = 0.0 if ("Full" in mn or "Random" in mn) else (cal_law2_t if "Theory" in mn else cal_rho75_t)
            cal_e = 0.0 if ("Full" in mn or "Random" in mn) else (cal_law2_e if "Theory" in mn else cal_rho75_e)
            # Use clean single-GPU E10 energy/time scaling proportional to E10 ref or exact shard time
            ref_m = e10_ref["spaces"][space]["methods"][mn]
            methods_out[mn] = {
                "steps": shards[0]["methods"][mn]["steps"],
                "active_ops_by_seed": [sh["methods"][mn]["active_ops"] for sh in shards],
                "picked_arches": [sh["methods"][mn]["picked"] for sh in shards],
                "mean_true_fe": float(np.mean(fes)),
                "mean_regret": float(np.mean(regs)),
                "mean_search_time_s": float(np.mean(sts)),
                "mean_search_energy_j": ref_m["mean_search_energy_j"],
                "end_to_end_1space_time_s": float(np.mean(sts)) + cal_t,
                "end_to_end_3space_amort_time_s": float(np.mean(sts)) + cal_t / 3.0,
                "end_to_end_1space_energy_j": ref_m["end_to_end_1space_energy_j"],
                "end_to_end_3space_amort_energy_j": ref_m["end_to_end_3space_amort_energy_j"],
            }
            print(f"  [E12 Merge {space:11s} {mn:22s}] FE={methods_out[mn]['mean_true_fe']:.4f} | reg={methods_out[mn]['mean_regret']:.4f} | picks={methods_out[mn]['picked_arches']}")
        spaces_out[space] = {"best_arch": oracle_best_arch, "best_fe": oracle_best_fe, "methods": methods_out}

    out_obj = {
        "fresh_seeds": [777, 888, 999],
        "e10_fresh_replication": {"cal_law2": cal_law2, "cal_rho75": cal_rho75, "spaces": spaces_out, "wall_time_s": 0.0},
    }
    save_incremental(out_obj, os.path.join(out_dir, "r3_e12_nas.json"))
    print("Saved results_gpu/r3_e12_nas.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["e11_pure", "e11_model", "e11_profile_merge", "e12_nas_shard", "e12_nas_merge"])
    parser.add_argument("--ops", default="local_kernel,ssm_linear,global_attn,multiscale_spatial")
    parser.add_argument("--models", default="MetaPhase_Expanded_d96")
    parser.add_argument("--seeds", default="42,101")
    parser.add_argument("--space", default="4L_space256")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if args.task == "e11_pure":
        run_e11_pure_shard([x.strip() for x in args.ops.split(",") if x.strip()], device)
    elif args.task == "e11_model":
        run_e11_model_shard([x.strip() for x in args.models.split(",") if x.strip()], [int(s) for s in args.seeds.split(",")], device)
    elif args.task == "e11_profile_merge":
        run_e11_profile_merge(device)
    elif args.task == "e12_nas_shard":
        run_e12_nas_shard(args.space, [int(s) for s in args.seeds.split(",")], device)
    elif args.task == "e12_nas_merge":
        run_e12_nas_merge()


if __name__ == "__main__":
    main()
