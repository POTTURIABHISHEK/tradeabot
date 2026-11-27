import time
import pandas as pd
import numpy as np
from dataclasses import replace
from nse_agent.strategy import BASE
from nse_agent.backtest import run_portfolio, build_candidates
from nse_agent.marketdata import load_market_data
from nse_agent.config import DEFAULT_CONFIG

t0 = time.time()
print("Loading market data...", flush=True)
md = load_market_data("market_data", "nse_agent/universe.json")
print(f"Loaded in {time.time()-t0:.1f}s", flush=True)

cache = {}
results = []

# Test 2 candidate sets (with shared indicator cache!) and 3 portfolio configs = 6 fast runs
configs = [
    (1.2, 0.60, 1.3, 65.0),
    (1.5, 0.70, 1.3, 65.0),
    (1.5, 0.70, 1.5, 65.0),
    (1.5, 0.70, 1.5, 70.0),
]

cand_cache = {}
for rvol, cp, target_r, score_th in configs:
    key = (rvol, cp)
    if key not in cand_cache:
        t1 = time.time()
        variant = replace(BASE, breakout_min_rvol=rvol, breakout_min_close_pos=cp, longs_only=True)
        cand_cache[key] = build_candidates(md, DEFAULT_CONFIG, variant, cache=cache)
        print(f"Built candidates (rvol={rvol}, cp={cp}) in {time.time()-t1:.1f}s -> {len(cand_cache[key])} rows", flush=True)

    cands = cand_cache[key]
    if cands.empty:
        continue

    t2 = time.time()
    cfg = replace(DEFAULT_CONFIG, reward_risk_1=target_r, min_score=score_th, half_size_score=score_th)
    pf = run_portfolio(md, cands, cfg)
    trades = pf.trades_frame()
    if trades.empty:
        print(f"rvol={rvol}, cp={cp}, T1={target_r}R, score>={score_th} -> 0 trades ({time.time()-t2:.1f}s)", flush=True)
        continue

    wins = trades[trades["net_pnl"] > 0]
    wr = len(wins) / len(trades) * 100
    gross = trades["net_pnl"].sum() + trades["costs"].sum()
    net = trades["net_pnl"].sum()
    costs = trades["costs"].sum()
    gross_wins = wins["net_pnl"].sum()
    gross_losses = abs(trades[trades["net_pnl"] < 0]["net_pnl"].sum())
    pf_ratio = gross_wins / gross_losses if gross_losses > 0 else float("inf")

    results.append({
        "rvol": rvol, "cp": cp, "target_r": target_r, "score_th": score_th,
        "trades": len(trades), "win_rate": wr, "gross": gross, "costs": costs,
        "net": net, "pf": pf_ratio
    })
    print(f"rvol={rvol}, cp={cp}, T1={target_r}R, score>={score_th} -> Trades={len(trades)}, WR={wr:.1f}%, Net=Rs {net:.2f}, Gross=Rs {gross:.2f}, PF={pf_ratio:.2f} ({time.time()-t2:.1f}s)", flush=True)

df_res = pd.DataFrame(results)
if not df_res.empty:
    df_res.sort_values("net", ascending=False, inplace=True)
    print("\n=== TOP CONFIGURATIONS BY NET PROFIT ===", flush=True)
    print(df_res.to_string(), flush=True)
    df_res.to_csv("output/optimization_results.csv", index=False)
