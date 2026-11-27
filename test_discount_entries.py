import pandas as pd
import numpy as np
from nse_agent.strategy import BASE, stock_candidates
from nse_agent.backtest import run_portfolio, build_candidates
from nse_agent.marketdata import load_market_data
from nse_agent.config import DEFAULT_CONFIG
from dataclasses import replace

print("Loading data...")
md = load_market_data("market_data", "nse_agent/universe.json")

# Let's test different discount entry offsets: 0.0 ATR (current close), 0.15 ATR, 0.25 ATR, 0.35 ATR
cands = build_candidates(md, DEFAULT_CONFIG, BASE)
print(f"Base candidates: {len(cands)}")

for discount in [0.0, 0.10, 0.20, 0.30]:
    mod_cands = cands.copy()
    if discount > 0:
        # Lower entry price by discount * atr
        mod_cands["entry"] = mod_cands["entry"] - discount * mod_cands["atr"]
        # Stop distance is adjusted: stop level stays same, so stop_dist is smaller
        mod_cands["stop_dist"] = np.maximum(mod_cands["stop_dist"] - discount * mod_cands["atr"], 0.5 * mod_cands["atr"])
    
    pf = run_portfolio(md, mod_cands, DEFAULT_CONFIG)
    trades = pf.trades_frame()
    if not trades.empty:
        wins = trades[trades["net_pnl"] > 0]
        wr = len(wins) / len(trades) * 100
        gross = trades["net_pnl"].sum() + trades["costs"].sum()
        net = trades["net_pnl"].sum()
        costs = trades["costs"].sum()
        gross_wins = wins["net_pnl"].sum()
        gross_losses = abs(trades[trades["net_pnl"] < 0]["net_pnl"].sum())
        pf_ratio = gross_wins / gross_losses if gross_losses > 0 else float("inf")
        print(f"Discount {discount:.2f} ATR: Trades={len(trades)}, WinRate={wr:.1f}%, Gross=Rs {gross:.2f}, Costs=Rs {costs:.2f}, Net=Rs {net:.2f}, PF={pf_ratio:.2f}")
    else:
        print(f"Discount {discount:.2f} ATR: 0 trades")
