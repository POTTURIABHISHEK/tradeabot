import pandas as pd
import numpy as np
from nse_agent.config import DEFAULT_CONFIG
from nse_agent.marketdata import load_market_data
from nse_agent.strategy import BASE, VARIANTS, StrategyVariant, stock_candidates
from nse_agent.market_context import day_context
from nse_agent.portfolio import Portfolio, Order
from nse_agent.backtest import run_portfolio, build_candidates
import json

print("Loading market data...")
md = load_market_data("market_data", "nse_agent/universe.json")

print(f"Loaded stocks: {len(md.stocks15)}, nifty15: {len(md.nifty15)}")
