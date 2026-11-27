"""Paper trading.

The fill-and-exit simulation now lives in portfolio.py and is shared with the
backtest (so paper and backtest can never disagree). The paper book is stored
by persistence.Journal.save_book on every scan; see agent.scan.

The old PaperEngine had a look-ahead in its fills (it only filled a limit order
if the candle also CLOSED beyond the limit, which silently removed losing
trades). It has been removed.
"""
from .portfolio import Order, Portfolio, Position

__all__ = ["Order", "Portfolio", "Position"]
