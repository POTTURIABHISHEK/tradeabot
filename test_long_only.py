import pandas as pd
from dataclasses import replace
from nse_agent.strategy import BASE, stock_candidates
from nse_agent.backtest import run_portfolio, build_candidates
from nse_agent.marketdata import load_market_data
from nse_agent.market_context import day_context
from nse_agent.config import DEFAULT_CONFIG

print("Running test with longs_only = True...")
md = load_market_data("market_data", "nse_agent/universe.json")
variant = replace(BASE, longs_only=True)

cands = build_candidates(md, DEFAULT_CONFIG, variant)
print(f"Total candidates: {len(cands)}")

pf = run_portfolio(md, cands, DEFAULT_CONFIG)
trades = pf.trades_frame()
print(f"Total Trades: {len(trades)}")
if not trades.empty:
    wins = trades[trades["net_pnl"] > 0]
    wr = len(wins) / len(trades) * 100
    gross = trades["net_pnl"].sum() + trades["costs"].sum()
    net = trades["net_pnl"].sum()
    costs = trades["costs"].sum()
    print(f"Win Rate: {wr:.1f}%")
    print(f"Gross PnL: Rs {gross:.2f}")
    print(f"Total Costs: Rs {costs:.2f}")
    print(f"Net PnL: Rs {net:.2f}")
    
    # Calculate Profit Factor
    gross_wins = trades[trades["net_pnl"] > 0]["net_pnl"].sum()
    gross_losses = abs(trades[trades["net_pnl"] < 0]["net_pnl"].sum())
    pf_ratio = gross_wins / gross_losses if gross_losses > 0 else float("inf")
    print(f"Profit Factor: {pf_ratio:.2f}")
