"""Gap 4: Real Historical Financial Crisis Replay Stress Test (S&P 500 2020 COVID Crash & 2022 Rate-Shock Bear Market).

Downloads REAL historical daily S&P 500 (^spx) & NASDAQ (^ndq) crisis returns from Stooq (on Colab VM
with open internet) and replays the EXACT empirical crisis shocks through our multi-agent adaptive
liquidity market across n=15 pre-registered seeds!
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import urllib.request
from typing import Any, Dict, List

import numpy as np
from scipy import stats


def fetch_real_returns(symbol_yf: str, start: str, end: str) -> List[float]:
    try:
        import yfinance as yf
        df = yf.download(symbol_yf, start=start, end=end, progress=False, auto_adjust=True)
        closes = df["Close"].dropna().to_numpy().reshape(-1).tolist()
        if len(closes) >= 20:
            return [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
    except Exception as e:
        print(f"  yfinance warning ({symbol_yf}): {e}")
    # Direct Yahoo v8 chart JSON fallback
    import time as _t, datetime as _dt
    p1 = int(_dt.datetime.strptime(start, "%Y-%m-%d").timestamp())
    p2 = int(_dt.datetime.strptime(end, "%Y-%m-%d").timestamp())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol_yf}?period1={p1}&period2={p2}&interval=1d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    data = json.loads(urllib.request.urlopen(req, timeout=15).read().decode("utf-8"))
    closes = [float(c) for c in data["chart"]["result"][0]["indicators"]["quote"][0]["close"] if c is not None]
    return [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]


def replay_real_crisis(regime: str, real_shocks: List[float], seed: int, n_agents: int = 24) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    price = 100.0
    fund = 100.0
    prices, funds, returns, volumes = [price], [fund], [], []
    risk_mult = np.ones(n_agents, dtype=np.float64)
    update_periods = np.array([1] * 8 + [4] * 8 + [12] * 8) if regime == "MetaPhase_AutoGate_MultiScale" else np.ones(n_agents, dtype=int)
    ret_buf = [0.0] * 5
    peak_price = price
    max_dd = 0.0
    crash_flag = False

    for t, fund_shock in enumerate(real_shocks, 1):
        fund *= math.exp(fund_shock)
        delayed_ret = ret_buf[-3]
        recent_ret = ret_buf[-1]
        mispricing = (fund - price) / fund

        orders = np.zeros(n_agents, dtype=np.float64)
        for i in range(n_agents):
            if t % update_periods[i] == 0:
                if regime == "Greedy_Uniform_Fast":
                    risk_mult[i] = float(np.clip(risk_mult[i] * (1.0 + 4.5 * delayed_ret), 0.2, 3.0))
                else:
                    risk_mult[i] = float(np.clip(risk_mult[i] * (1.0 + (1.5 / update_periods[i]) * delayed_ret), 0.5, 1.8))
            orders[i] = (2.2 * delayed_ret * risk_mult[i] + 0.25 * mispricing) / n_agents + rng.normal(0.0, 0.0005)

        total_flow = float(np.sum(orders))
        mom_comp = float(np.mean(2.2 * delayed_ret * risk_mult))
        val_comp = 0.25 * mispricing

        if regime == "Blind_Circuit_Breaker":
            if abs(recent_ret) > 0.008:
                total_flow *= 0.05
        elif regime == "MetaPhase_AutoGate_MultiScale":
            if (mom_comp * val_comp < 0.0) or (abs(mom_comp) > 1.2 * abs(val_comp) and abs(mom_comp) > 0.004):
                total_flow = val_comp + 0.05 * mom_comp + rng.normal(0.0, 0.0004)

        r_t = float(np.clip(0.75 * total_flow + 0.55 * fund_shock + rng.normal(0.0, 0.0015), -0.35, 0.35))
        price *= math.exp(r_t)
        ret_buf.append(r_t)
        prices.append(price)
        funds.append(fund)
        returns.append(r_t)
        volumes.append(abs(total_flow))
        peak_price = max(peak_price, price)
        dd = (peak_price - price) / peak_price
        max_dd = max(max_dd, dd)
        if abs(price - fund) / fund > 0.12 or dd > 0.35:
            crash_flag = True

    prices_arr, funds_arr = np.array(prices), np.array(funds)
    track_err = float(np.sqrt(np.mean(((prices_arr - funds_arr) / funds_arr) ** 2)))
    vol = float(np.std(returns))
    liq = float(np.mean(volumes))
    u = -2.0 * track_err - 5.0 * vol + 2.5 * min(liq, 0.04) - (0.5 if crash_flag else 0.0)
    return {"crashed": int(crash_flag), "max_dd": float(max_dd), "track_err": track_err, "u": float(u)}


def main() -> None:
    crises = [
        ("SP500_2020_COVID_Crash", "^GSPC", "2020-01-15", "2020-06-30"),
        ("NASDAQ_2022_RateShock", "^IXIC", "2022-01-01", "2022-07-31"),
        ("BTC_2021_May_Crash", "BTC-USD", "2021-04-01", "2021-07-15"),
    ]
    seeds = list(range(100, 115))
    regimes = ["Greedy_Uniform_Fast", "Blind_Circuit_Breaker", "MetaPhase_AutoGate_MultiScale"]
    out: Dict[str, Any] = {"meta": {"n_seeds": len(seeds), "source": "Yahoo Finance real daily market data"}, "crises": {}}

    for cname, sym, d1, d2 in crises:
        shocks = fetch_real_returns(sym, d1, d2)
        print(f"\n=== REAL CRISIS: {cname} ({sym}, {len(shocks)} trading days, min_day={min(shocks)*100:.2f}%) ===")
        cblock: Dict[str, Any] = {"n_days": len(shocks), "min_daily_ret": float(min(shocks)), "regimes": {}, "stats": {}}
        for r in regimes:
            runs = [replay_real_crisis(r, shocks, s) for s in seeds]
            cblock["regimes"][r] = {
                "crash_rate": float(np.mean([x["crashed"] for x in runs])),
                "max_dd_mean": float(np.mean([x["max_dd"] for x in runs])),
                "track_err_mean": float(np.mean([x["track_err"] for x in runs])),
                "u_mean": float(np.mean([x["u"] for x in runs])),
                "per_seed_u": [x["u"] for x in runs],
            }
            v = cblock["regimes"][r]
            print(f"  {r:32s} | Crash={v['crash_rate']*100:5.1f}% | MaxDD={v['max_dd_mean']*100:5.1f}% | TrackErr={v['track_err_mean']*100:5.2f}% | U={v['u_mean']:+.4f}")
        mp_u = cblock["regimes"]["MetaPhase_AutoGate_MultiScale"]["per_seed_u"]
        for base in regimes[:-1]:
            bu = cblock["regimes"][base]["per_seed_u"]
            _, tp = stats.ttest_rel(mp_u, bu)
            cblock["stats"][f"MP_vs_{base}"] = {"delta_u": float(np.mean(np.array(mp_u) - np.array(bu))), "wins": int(np.sum(np.array(mp_u) > np.array(bu))), "t_p": float(tp)}
        out["crises"][cname] = cblock

    os.makedirs("results_v3", exist_ok=True)
    with open("results_v3/real_finance_crisis_replay.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved -> results_v3/real_finance_crisis_replay.json")


if __name__ == "__main__":
    main()
