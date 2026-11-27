"""Reusable long-only holdings simulator for the investing system (daily candles, paper only).

`simulate(P, select, ...)` runs equal-weight portfolios: on each review date (end of month or
quarter) `select(t, held)` returns the symbol indices to hold; trades execute at the NEXT day's
open, paying delivery charges and slippage. `P` comes from `rotation.prepare`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .costs import DELIVERY_COSTS

SLIPPAGE = 0.001


def review_mask(dates: pd.DatetimeIndex, every: str = "Q") -> np.ndarray:
    """True on the last trading day of each month ('M') or calendar quarter ('Q')."""
    per = dates.to_period("M" if every == "M" else "Q")
    return np.r_[per[1:] != per[:-1], False]


def simulate(P: dict, select, *, every: str = "Q", capital: float = 60_000.0, start_idx: int = 300,
             n_hold: int = 10) -> dict:
    cf, of = P["cf"], P["of"]
    dates = cf.index
    cfa, ofa = cf.to_numpy(float), of.to_numpy(float)
    n = cfa.shape[1]
    is_review = review_mask(dates, every)
    shares, cash = np.zeros(n), capital
    nav = np.full(len(dates), np.nan)
    pending, traded, fees, first_exec = None, 0.0, 0.0, None
    log = []
    for t in range(len(dates)):
        if pending is not None:
            target, pending = pending, None
            px = np.where(np.isfinite(ofa[t]), ofa[t], cfa[t - 1])
            px = np.where(np.isfinite(px) & (px > 0), px, 0.0)
            nav_open = cash + float(np.sum(shares * px))
            tv = np.zeros(n)
            if len(target):
                tv[target] = nav_open / n_hold
            diff = np.where(px > 0, tv / np.where(px > 0, px, 1.0) - shares, 0.0)
            for i in np.flatnonzero(np.abs(diff) * px > 1.0):
                qty, buy = abs(diff[i]), diff[i] > 0
                price = px[i] * (1 + SLIPPAGE if buy else 1 - SLIPPAGE)
                fee = DELIVERY_COSTS.order_cost(price, qty, is_buy=buy)
                cash += -(price * qty + fee) if buy else (price * qty - fee)
                shares[i] += diff[i]
                traded += price * qty
                fees += fee + abs(price - px[i]) * qty
                log.append((dates[t], P["cf"].columns[i], "BUY" if buy else "SELL", qty, price))
            shares[np.abs(shares) < 1e-9] = 0.0
            first_exec = first_exec or t
        mark = np.where(np.isfinite(cfa[t]), cfa[t], 0.0)
        nav[t] = cash + float(np.sum(shares * mark))
        if t >= start_idx and (is_review[t] or t == start_idx):
            pending = np.asarray(select(t, np.flatnonzero(shares > 0)), dtype=int)
    s = pd.Series(nav, index=dates)
    return {"nav": s[s.index >= dates[start_idx]], "traded": traded, "fees": fees, "trades": log}


def stats(nav: pd.Series, traded: float = 0.0, fees: float = 0.0) -> dict:
    r = nav.pct_change().dropna()
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-9)
    avg = float(nav.mean())
    return {"cagr_pct": round(100 * ((nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1), 1),
            "vol_pct": round(100 * float(r.std() * np.sqrt(252)), 1),
            "sharpe": round(float(r.mean() / r.std() * np.sqrt(252)), 2) if r.std() > 0 else None,
            "max_dd_pct": round(100 * float((nav / nav.cummax() - 1).min()), 1),
            "turnover_x_yr": round(traded / avg / years, 1) if avg else None,
            "costs_pct_yr": round(100 * fees / avg / years, 2) if avg else None}
