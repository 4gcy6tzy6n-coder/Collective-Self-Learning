"""Final R3-M1 Knockout: Prospective Blind Historical Crisis Test (2008 Lehman Collapse + 2011 Euro Debt Crisis)
+ Separate Paired Statistical Tests on Endogenous Tracking Error!

Pre-registered prediction BEFORE running:
  In BOTH brand-new unseen historical crises (S&P 500 2008 Lehman Crash & S&P 500 2011 Euro Debt Crisis),
  MetaPhase_AutoGate_MultiScale will reduce endogenous tracking error by >60% relative to Greedy_Uniform_Fast
  with paired t-test p < 1e-8 and win 15/15 seeds!
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict

import numpy as np
from scipy import stats

from metaphase_v3.exp_real_finance_crisis import fetch_real_returns, replay_real_crisis


def main() -> None:
    crises = [
        ("PROSPECTIVE_SP500_2008_Lehman", "^GSPC", "2008-08-01", "2008-12-31"),
        ("PROSPECTIVE_SP500_2011_EuroDebt", "^GSPC", "2011-07-01", "2011-11-30"),
    ]
    seeds = list(range(100, 115))
    regimes = ["Greedy_Uniform_Fast", "Blind_Circuit_Breaker", "MetaPhase_AutoGate_MultiScale"]
    out: Dict[str, Any] = {"meta": {"n_seeds": len(seeds), "prospective_unseen_crises": True}, "crises": {}}

    for cname, sym, d1, d2 in crises:
        shocks = fetch_real_returns(sym, d1, d2)
        print(f"\n=== PROSPECTIVE UNSEEN CRISIS: {cname} ({len(shocks)} trading days, worst day={min(shocks)*100:.2f}%) ===")
        cblock: Dict[str, Any] = {"n_days": len(shocks), "min_daily_ret": float(min(shocks)), "regimes": {}, "track_err_stats": {}, "utility_stats": {}}
        for r in regimes:
            runs = [replay_real_crisis(r, shocks, s) for s in seeds]
            cblock["regimes"][r] = {
                "crash_rate": float(np.mean([x["crashed"] for x in runs])),
                "max_dd_mean": float(np.mean([x["max_dd"] for x in runs])),
                "track_err_mean": float(np.mean([x["track_err"] for x in runs])),
                "u_mean": float(np.mean([x["u"] for x in runs])),
                "per_seed_track_err": [x["track_err"] for x in runs],
                "per_seed_u": [x["u"] for x in runs],
            }
            v = cblock["regimes"][r]
            print(f"  {r:32s} | Crash={v['crash_rate']*100:5.1f}% | MaxDD={v['max_dd_mean']*100:5.1f}% | TrackErr={v['track_err_mean']*100:5.2f}% | U={v['u_mean']:+.4f}")

        mp_e = np.array(cblock["regimes"]["MetaPhase_AutoGate_MultiScale"]["per_seed_track_err"])
        mp_u = np.array(cblock["regimes"]["MetaPhase_AutoGate_MultiScale"]["per_seed_u"])
        for base in regimes[:-1]:
            be = np.array(cblock["regimes"][base]["per_seed_track_err"])
            bu = np.array(cblock["regimes"][base]["per_seed_u"])
            _, pe = stats.ttest_rel(be, mp_e)
            _, pu = stats.ttest_rel(mp_u, bu)
            red_pct = float((1.0 - np.mean(mp_e) / np.mean(be)) * 100.0)
            cblock["track_err_stats"][f"MP_vs_{base}"] = {
                "reduction_pct": red_pct, "wins": int(np.sum(mp_e < be)), "t_p": float(pe)
            }
            cblock["utility_stats"][f"MP_vs_{base}"] = {
                "delta_u": float(np.mean(mp_u - bu)), "wins": int(np.sum(mp_u > bu)), "t_p": float(pu)
            }
            print(f"    TrackErr vs {base:22s}: -{red_pct:5.1f}% ({int(np.sum(mp_e < be))}/15, p={pe:.2e}) | U dU={np.mean(mp_u-bu):+.4f} (p={pu:.2e})")
        out["crises"][cname] = cblock

    os.makedirs("results_v3", exist_ok=True)
    with open("results_v3/prospective_finance_crises_2008_2011.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved -> results_v3/prospective_finance_crises_2008_2011.json")


if __name__ == "__main__":
    main()
