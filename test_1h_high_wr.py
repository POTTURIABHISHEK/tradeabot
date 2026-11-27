import pandas as pd
from dataclasses import replace
from pathlib import Path
from nse_agent.engine_1h import CONFIG_1H, day_context_1h, candidates_1h
from nse_agent.hourly import clean_volume_start
from nse_agent.marketdata import load_market_data
from nse_agent.backtest import run_portfolio, metrics

md = load_market_data("market_data", "nse_agent/universe.json")
vix_path = Path("market_data") / "daily" / "INDIA_VIX.csv"
vix = pd.read_csv(vix_path, parse_dates=["datetime"], index_col="datetime") if vix_path.exists() else None
sectors60 = {}
for sec in set(md.sector_of.values()):
    p = Path("market_data") / "60m" / f"{sec}_SECTOR.csv"
    if p.exists():
        sectors60[sec] = pd.read_csv(p, parse_dates=["datetime"], index_col="datetime")
clean = {s: clean_volume_start(b) for s, b in md.stocks60.items()}

ctx = day_context_1h(md.nifty60, vix, CONFIG_1H)
cache = {}
frames = [candidates_1h(s, md.stocks60[s], md.nifty60, ctx, md.sector_of.get(s, ""),
                        sectors60.get(md.sector_of.get(s, "")), CONFIG_1H, ("V14", "BREAKOUT"),
                        cache=cache, longs_only=True, breakout_source="swing_structure")
          for s in md.stocks60]
cands = pd.concat([f for f in frames if not f.empty], ignore_index=True).sort_values(["time", "score"], ascending=[True, False])

for rr1, be_r in [(1.3, 0.75), (1.0, 0.55), (0.85, 0.45), (0.75, 0.40), (0.65, 0.35)]:
    cfg = replace(CONFIG_1H, reward_risk_1=rr1, be_trail_r=be_r)
    pf = run_portfolio(md, cands, cfg, bars=clean)
    m = metrics(pf, 1070)
    print(f"T1={rr1:.2f}R, BE={be_r:.2f}R -> Trades={m['trades']}, WR={m['win_rate_pct']}%, Net=Rs {m['net_pnl']}, PF={m['profit_factor']}, MaxDD=Rs {m['max_drawdown']}", flush=True)
