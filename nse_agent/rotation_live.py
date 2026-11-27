"""Live plan for the near-high momentum rotation (the version that survived the backtests). Paper only: it never sends orders.

Rules, identical to the backtest (rotation_v2_bt / rotation_v3_bt 'nh15', 10 stocks, keep zone 2):
  * universe: the 500 most liquid NSE stocks (20-day traded value), above their 200-day average, normal EQ series
  * eligible only if the price is within 15% of its 252-day high
  * rank by return from 252 trading days ago to 21 days ago (skips the last month)
  * hold the top 10; a held stock stays while its rank is inside the top 20, otherwise it is sold
  * equal weight; new cash buys the most under-weight names, whole shares only, nothing bought above one slot's price
Protection (added after the loss-reduction study): while NIFTY 500 is below its 200-day average, hold NIFTYBEES instead of
stocks (sell every stock, buy the ETF); when it is back above, sell the ETF and rotate into the stocks at the next
15-day check. In the backtest this cut the typical worst fall from about -49% to about -32% and the worst 1-year loss
from about -40% to about -15%, with no worse median return over 2017-2026 (but less return in 2023-26).
Backtest (NSE data incl. delisted stocks, SIP Rs 60,000 + Rs 5,000 per 15 days): about +16 points a year over
NIFTYBEES on normal costs, about +9 with double slippage and total loss on delisted stocks; dips of ~30% are normal.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import bhav_panel

K = 10
BUFFER = 2
NEAR = 0.15
SKIP, LOOKBACK = 21, 252
TOP_LIQUID = 500
RISK_OFF = True                                 # the protection rule above
ETF = "NIFTYBEES"
PAD = 1.003                                     # buy-side cost/slippage allowance used when sizing orders


def signal(root: Path, refresh: bool = False) -> dict:
    P = bhav_panel.build(root, refresh=refresh)
    cf, n = P["cf"], len(P["cf"])
    last = cf.iloc[-1]
    mom = cf.iloc[n - 1 - SKIP] / cf.iloc[n - 1 - LOOKBACK] - 1
    hi = cf.iloc[-LOOKBACK:].max()
    elig = ((P["rank_turn"].iloc[-1] <= TOP_LIQUID) & P["trend"].iloc[-1] & P["listed"].iloc[-1] & P["eq"].iloc[-1]
            & mom.notna() & (last >= (1 - NEAR) * hi))
    order = mom[elig].sort_values(ascending=False)
    px = P["cf_val"].iloc[-1]
    n500 = P["n500"]
    return {"date": cf.index[-1].date(), "regime_up": bool(P["regime_up"].iloc[-1]),
            "n500": float(n500.iloc[-1]), "n500_ma": float(n500.rolling(200).mean().iloc[-1]), "order": list(order.index), "mom": order.to_dict(),
            "px": {s: float(v) for s, v in px.items() if np.isfinite(v)}, "eligible": int(elig.sum()),
            "delisted": {s for s, d in P["delisted"].items() if d}}


def make_plan(order: list[str], px: dict[str, float], holdings: dict[str, int], cash: float,
              k: int = K, buffer: int = BUFFER, risk_off: bool = False) -> dict:
    """Sells and buys for today. holdings = {symbol: quantity}. risk_off: market weak, hold the index ETF instead."""
    etf_q = holdings.get(ETF, 0)
    stocks = {s: q for s, q in holdings.items() if s != ETF}
    etf_px = px.get(ETF, 0.0)
    if risk_off:
        budget = cash + sum(q * px.get(s, 0.0) for s, q in stocks.items()) * 0.997
        q = int(budget // (etf_px * PAD)) if etf_px > 0 else 0
        return {"sell": dict(stocks), "buy": {ETF: q} if q >= 1 else {}, "keep": [], "slot": 0.0, "risk_off": True,
                "total": cash + sum(q * px.get(s, 0.0) for s, q in holdings.items()), "cash_left": budget - q * etf_px * PAD}
    cash += etf_q * etf_px * 0.997                              # market strong again: the parked ETF funds the stocks
    rank = {s: i for i, s in enumerate(order)}
    value = lambda s: stocks[s] * px.get(s, 0.0)
    total = cash + sum(value(s) for s in stocks)
    keep = sorted((s for s in stocks if rank.get(s, 10**9) < buffer * k), key=lambda s: rank[s])[:k]
    drop = [s for s in stocks if s not in keep]
    budget = cash + sum(value(s) for s in drop) * 0.997
    slot = total / k
    targets = list(keep)
    for s in order:
        if len(targets) >= k:
            break
        if s not in targets and 0 < px.get(s, 0) <= slot:
            targets.append(s)
    want: dict[str, int] = {}
    while targets:
        gaps = {s: slot - (stocks.get(s, 0) + want.get(s, 0)) * px[s] for s in targets}
        ok = [s for s in targets if px[s] * PAD <= budget and gaps[s] > 0.5 * px[s]]
        if not ok:
            break
        s = max(ok, key=gaps.get)
        want[s] = want.get(s, 0) + 1
        budget -= px[s] * PAD
    sell = {s: stocks[s] for s in drop}
    if etf_q:
        sell[ETF] = etf_q
    return {"sell": sell, "buy": want, "keep": keep, "slot": slot, "total": total, "cash_left": budget, "risk_off": False}


def plan_text(sig: dict, holdings: dict[str, dict], cash: float) -> tuple[str, dict]:
    qty = {s: int(v["qty"]) for s, v in holdings.items()}
    off = RISK_OFF and not sig["regime_up"]
    plan = make_plan(sig["order"], sig["px"], qty, cash, risk_off=off)
    px, rank = sig["px"], {s: i + 1 for i, s in enumerate(sig["order"])}
    gap = 100 * (sig["n500"] / sig["n500_ma"] - 1)
    L = [f"# Rotation plan (data as of {sig['date']})", ""]
    if off:
        L += [f"**MARKET WEAK - PROTECTION ON.** NIFTY 500 is {abs(gap):.1f}% below its 200-day average, so the plan holds "
              f"{ETF} instead of stocks. Stocks come back at the first 15-day check after the market is above that average again.", ""]
    else:
        L += [f"Market strong: NIFTY 500 is {gap:+.1f}% vs its 200-day average, stocks are allowed.", ""]
    L += [f"Money: cash Rs {cash:,.0f}, total value Rs {plan['total']:,.0f}"
          + ("." if off else f", one slot = Rs {plan['slot']:,.0f} (10 equal slots). {sig['eligible']} stocks qualify today."), "", "## SELL", ""]
    if plan["sell"]:
        for s, q in plan["sell"].items():
            why = "market weak: protection rule" if off else "market strong again: the parked index ETF funds the stocks" if s == ETF else "stopped trading" if s in sig["delisted"] else (f"rank {rank[s]} is outside the top {BUFFER * K}" if s in rank else "no longer qualifies (below 200-day average, more than 15% under its high, or too illiquid)")
            L.append(f"- SELL {s}: {q} shares at about Rs {px.get(s, 0):,.2f} - {why}")
    else:
        L.append("- nothing to sell")
    L += ["", "## BUY", ""]
    if plan["buy"]:
        for s, q in sorted(plan["buy"].items(), key=lambda x: rank.get(x[0], 999)):
            tail = "   [protection: index ETF]" if s == ETF else f"   [rank {rank.get(s, '-')}, {100 * sig['mom'].get(s, 0):+.0f}% 12-1 month]"
            L.append(f"- BUY {s}: {q} shares at about Rs {px[s]:,.2f} (limit near Rs {px[s] * 1.003:,.2f}) = Rs {q * px[s]:,.0f}{tail}")
    else:
        L.append("- nothing to buy (cash is below one share of any target)")
    L += ["", f"Cash left after these orders: about Rs {plan['cash_left']:,.0f}", "",
          ("## Top 15 ranked today (what the plan buys once the market is strong again)" if off else "## Top 15 ranked today"), ""]
    for i, s in enumerate(sig["order"][:15], 1):
        tag = "HELD" if s in holdings else ("buy" if s in plan["buy"] else "")
        L.append(f"{i:>2}. {s:12s} Rs {px[s]:>9,.2f}  {100 * sig['mom'][s]:+6.0f}%  {tag}")
    L += ["", "Orders fill at tomorrow's open in the backtest; use limit orders near the prices above. After placing them, record each fill:",
          "`python -m nse_agent.investor record buy SYMBOL QTY PRICE` (or `sell`)."]
    return "\n".join(L), plan
