"""Recompute December 18 comparisons from archived runs without retraining."""

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def read(name, folder="results_v3"):
    return json.loads((ROOT / folder / (name + ".json")).read_text())


def compare(label, delta):
    test = stats.ttest_1samp(delta, 0)
    lo, hi = test.confidence_interval()
    print(f"{label} n={len(delta)} wins={sum(delta > 0)} mean={delta.mean():+.6f} "
          f"CI=[{lo:+.6f},{hi:+.6f}] p={test.pvalue:.6g} Wp={stats.wilcoxon(delta).pvalue:.6g}")


def factorial():
    data = read("h8_factorial_prereg")
    names = data["meta"]["regimes"]
    assert [n[:3] for n in names[:4]] == ["F00", "F10", "F01", "F11"]
    count = 0
    for width, records in data["runs"].items():
        rows = [records[str(i)] for i in data["meta"]["seeds"]]
        offset = np.array([r["baselines"]["000000"]["test_utility"]
                           - r["baselines"]["010000"]["test_utility"]
                           - r["baselines"]["000100"]["test_utility"] for r in rows])
        count += 3 * len(rows)
        for mask in ["010100", "111111"]:
            u = np.array([[r["regimes"][g][mask]["test_utility"] for r in rows] for g in names])
            count += u.size
            if mask == "010100":
                interaction = u + offset
                print(width, "I24", interaction.mean(axis=1).round(6))
                for g, mean in zip(names, interaction.mean(axis=1)):
                    np.testing.assert_allclose(mean, data["summary"][width]["regimes"][g]["I24_mean"])
                compare("F11 I24 vs zero", interaction[3])
            print(width, mask, "utilities", u.mean(axis=1).round(6))
            for i in range(3):
                compare("F11 vs " + names[i][:3], u[3] - u[i])
            compare("factorial contrast", u[3] - u[1] - u[2] + u[0])
    print("Archived training records", count)


def scaling():
    data = read("crossdomain_scaling_5scales_merged", "results_v2")
    for domain, grid in data["runs"].items():
        for width, records in grid.items():
            rows = [records[str(i)] for i in data["meta"]["seeds"]]
            summary = data["summary"][domain][width]
            values = {}
            for key in rows[0].keys() - {"n_params"}:
                values[key] = np.array([r[key]["test_utility"] for r in rows])
                np.testing.assert_allclose(values[key].mean(), summary[key]["u_mean"])
            rank = np.mean([r["All6_MP3"]["eff_rank"] for r in rows])
            np.testing.assert_allclose(rank, summary["All6_MP3"]["eff_rank_mean"])
            print(domain, width, summary["n_params"], "rank", round(rank, 2),
                  "All6-Fixed", round(np.mean(values["All6_MP3"] - values["Fixed"]), 6))
            for group in ("M24", "All6"):
                compare(group, values[group + "_MP3"] - values[group + "_MP2"])


def controls():
    primary = read("delayed_control_bridge")
    expanded = read("delayed_control_expanded")
    for env in ["fly", "cartpole", "rotary_pendulum_T2"]:
        grid = (expanded if env == "rotary_pendulum_T2" else primary)[env]
        def means(field):
            return {k[:2]: np.mean([r[field] for r in v.values()], axis=0) for k, v in grid.items()}
        print(env, "survival", np.round(list(means("survival_rate").values()), 4))
        u = means("per_seed_u_sil")
        for base in ("C4", "C5"):
            compare("C6 utility vs " + base, u["C6"] - u[base])
        if env in primary:
            rmse = means("per_seed_post_rmse")
            compare("C4 minus C6 RMSE", rmse["C4"] - rmse["C6"])
            print("RMSE reduction", 1 - rmse["C6"].mean() / rmse["C4"].mean())
            ps = {k: stats.ttest_rel(u["C6"], v).pvalue for k, v in u.items() if k != "C6"}
            order = sorted(ps, key=ps.get)
            adjusted = np.maximum.accumulate([ps[k] * (len(ps) - i) for i, k in enumerate(order)])
            print("C6 vs C4 utility Holm p", min(1, adjusted[order.index("C4")]))


def wiring_and_latency():
    for name in ("h10_priorfree", "h10_taskdriven_priorfree"):
        d = read(name)
        for key in ("edr_r2", "rho_murray", "acc" if name == "h10_priorfree" else "acc_slow"):
            a, b = [np.array([r[key] for r in d[k]]) for k in ("bio", "silicon")]
            print(name, key, a.mean(), b.mean())
            compare(key, a - b)
    hw = read("silicon_hw_calibration")
    for width, row in hw["measurements"].items():
        print(hw["device"], width, {k: round(v["ms_per_step"] / row["R5_frozen"]["ms_per_step"], 4)
                                    for k, v in row.items()})


if __name__ == "__main__":
    factorial()
    scaling()
    controls()
    wiring_and_latency()
