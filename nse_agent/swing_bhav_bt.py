"""Swing system, built separately on the corrected NSE panel (delisted stocks included), with a SIP like the real plan.

Idea: buy stocks that break out to a new N-day high (liquid, above the 200-day average, market trend up), hold
while they keep trending, sell on a trailing stop from the peak close or a time limit. Daily scan, whole shares,
delivery charges + slippage, orders fill at the next day's open. Compared with putting the SAME deposits
(Rs 60,000 + Rs 5,000 per 15 days) into NIFTYBEES.

Protocol: every choice is made on TUNING data only (prices to 2022-12-30). 2023 onward is read once at the end.
Bounded rounds; every variant tried is printed.

    python -m nse_agent.swing_bhav_bt
"""
from __future__ import annotations

import math
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import rotation
from .costs import DELIVERY_COSTS
from .invest_agent import xirr
from .rotation_sip_bt import ETF, SLIP, SLIP_SMALL, START_IDX, prepare

TUNE_END = "2022-12-30"
HAIRCUT = 0.5
SLOTS = 10


def add_signals(D: dict) -> None:
    P = D["P"]
    cf = P["cf"]
    base = (P["rank_turn"] <= 500) & P["trend"] & P["listed"] & P["eq"]
    mom = cf.shift(rotation.SKIP) / cf.shift(126) - 1
    D["brk"], D["swing_mom"] = {}, mom.fillna(-9).to_numpy(float)
    for n in (50, 100):
        hi = cf.shift(1).rolling(n, min_periods=n - 5).max()
        D["brk"][n] = ((cf >= hi) & base & mom.notna() & (mom > 0)).to_numpy(bool)
    D["regime"] = P["regime_up"].to_numpy(bool)


def run(D: dict, start_idx: int, end_idx: int, rule: str = "swing", n: int = 50, stop: float = 0.15,
        maxhold: int | None = None, regime: bool = True, park: bool = False, per15: float = 5000.0,
        start_cash: float = 60_000.0, haircut: float = HAIRCUT) -> dict:
    dates, cfa, ofa = D["P"]["cf"].index, D["cfa"], D["ofa"]
    brk, mom = D["brk"][n], D["swing_mom"]
    cash, etf_sh, sh, peak, since = start_cash, 0, {}, {}, {}
    flows = [(dates[start_idx].date(), start_cash)]
    put_in, pending, next_check, worst, trades = start_cash, [], dates[start_idx], 1.0, 0
    check_day = False

    def open_px(i: int, t: int) -> float:
        if i == ETF:
            v = D["etf_o"][t]
            return float(v if np.isfinite(v) and v > 0 else D["etf_c"][t - 1])
        v = ofa[t, i]
        return float(v if np.isfinite(v) and v > 0 else cfa[t - 1, i])

    for t in range(start_idx, end_idx + 1):
        for i in D["exits"].get(t, ()):
            if i in sh:
                cash += sh.pop(i) * cfa[t - 1, i] * (1 - haircut)
                peak.pop(i, None)
        for i, qty in sorted(pending, key=lambda x: x[1] > 0):          # sells first
            slip = SLIP if i == ETF or D["rank"][t - 1, i] <= 200 else SLIP_SMALL
            base = open_px(i, t)
            if not base > 0:
                continue
            if qty > 0:
                px = base * (1 + slip)
                while qty > 0 and px * qty + DELIVERY_COSTS.order_cost(px, qty, is_buy=True) > cash:
                    qty -= 1
                if qty <= 0:
                    continue
                cash -= px * qty + DELIVERY_COSTS.order_cost(px, qty, is_buy=True)
                trades += i != ETF
            else:
                qty = max(qty, -(etf_sh if i == ETF else sh.get(i, 0)))
                if qty == 0:
                    continue
                px = base * (1 - slip)
                cash += px * -qty - DELIVERY_COSTS.order_cost(px, -qty, is_buy=False)
            if i == ETF:
                etf_sh += qty
            else:
                if i not in sh:
                    peak[i], since[i] = 0.0, t
                sh[i] = sh.get(i, 0) + qty
                if sh[i] <= 0:
                    sh.pop(i)
                    peak.pop(i, None)
        pending = []
        px_c, etf_c = cfa[t], D["etf_c"][t]
        check_day = False
        for i in sh:
            if np.isfinite(px_c[i]):
                peak[i] = max(peak[i], px_c[i])
        if dates[t] >= next_check and t < end_idx:
            if t > start_idx:
                cash += per15
                put_in += per15
                flows.append((dates[t].date(), per15))
            while next_check <= dates[t]:
                next_check += timedelta(days=15)
            check_day = True
                if rule == "swing" and t < end_idx:
            for i in list(sh):                                    # exits: trailing stop from peak close, or time limit
                if np.isfinite(px_c[i]) and (px_c[i] < peak[i] * (1 - stop) or (maxhold and t - since[i] >= maxhold)):
                    pending.append((i, -sh[i]))
            gone = {i for i, q in pending if q < 0}
            free = SLOTS - (len(sh) - len(gone))
            if free > 0 and (not regime or D["regime"][t]):
                nav_now = cash + etf_sh * etf_c + sum(q * np.nan_to_num(px_c[i]) for i, q in sh.items())
                slot = nav_now / SLOTS
                cand = [int(i) for i in np.flatnonzero(brk[t]) if i not in sh]
                cand.sort(key=lambda i: -mom[t, i])
                avail = cash + (etf_sh * etf_c * 0.997 if park else 0.0)
                buys = []
                for i in cand:
                    if len(buys) >= free:
                        break
                    q = math.floor(min(slot, avail) / (px_c[i] * 1.003)) if px_c[i] > 0 else 0
                    if q >= 1:
                        buys.append((i, q))
                        avail -= q * px_c[i] * 1.003
                if buys and park:
                    need = sum(q * px_c[i] * 1.003 for i, q in buys) - cash
                    if need > 0 and etf_sh > 0:
                        pending.append((ETF, -min(etf_sh, math.ceil(need * 1.01 / etf_c))))
                pending += buys
        spend = sum(q * cfa[t, i] * 1.003 for i, q in pending if i != ETF and q > 0)
        if t < end_idx and check_day and (rule == "etf" or park) and not any(i == ETF for i, _ in pending):
            q = math.floor(max(0.0, cash - spend) / etf_c / 1.003)
            if q >= 1:
                pending.append((ETF, q))
        nav = cash + etf_sh * etf_c + sum(q * np.nan_to_num(px_c[i]) for i, q in sh.items())
        if (dates[t] - dates[start_idx]).days > 60:
            worst = min(worst, nav / put_in)
    return {"xirr": xirr(flows, float(nav), dates[end_idx].date()), "low": worst, "trades": trades}


def evaluate(D: dict, starts: list[int], end_idx: int, **kw) -> dict:
    edge, low, wins, tr = [], [], 0, []
    for s in starts:
        b = run(D, s, end_idx, rule="etf")
        r = run(D, s, end_idx, **kw)
        if b["xirr"] is None or r["xirr"] is None:
            continue
        edge.append(100 * (r["xirr"] - b["xirr"]))
        low.append(r["low"])
        tr.append(r["trades"] / max(1, (end_idx - s) / 250))
        wins += r["xirr"] > b["xirr"]
    e = np.array(edge)
    return {"n": len(e), "win": 100 * wins / max(1, len(e)), "mean": float(e.mean()), "median": float(np.median(e)),
            "worst": float(e.min()), "low": 100 * (float(np.median(low)) - 1), "trades": float(np.mean(tr))}


def show(tag: str, r: dict) -> None:
    print(f"  {tag:46s} n={r['n']:<3d} beats ETF {r['win']:>4.0f}%  mean {r['mean']:>+6.1f}  median {r['median']:>+6.1f}  "
          f"worst {r['worst']:>+6.1f}  low {r['low']:>+4.0f}%  buys/yr {r['trades']:>4.0f}", flush=True)


def main() -> int:
    D = prepare(Path("market_data"))
    add_signals(D)
    dates = D["P"]["cf"].index
    tune_end = int(np.searchsorted(dates, pd.Timestamp(TUNE_END), side="right") - 1)
    tune_starts = [i for i in range(START_IDX, tune_end, 63) if (dates[tune_end] - dates[i]).days >= 365 * 1.5]
    print(f"SWING TUNING data to {dates[tune_end].date()}; {len(tune_starts)} starts; delisting loss {int(HAIRCUT * 100)}%\n")
    best = {"n": 50, "stop": 0.15, "maxhold": None, "regime": True, "park": False}
    score = lambda r: r["mean"] + 0.02 * r["low"]
    r0 = evaluate(D, tune_starts, tune_end, **best)
    print("Round 0  first design"); show(str(best), r0)
    cur = score(r0)
    rounds = [
        ("Round 1  idle cash: keep as cash vs park in index ETF", [{"park": False}, {"park": True}]),
        ("Round 2  breakout length", [{"n": 50}, {"n": 100}]),
        ("Round 3  trailing stop", [{"stop": s} for s in (0.08, 0.12, 0.15, 0.2, 0.3)]),
        ("Round 4  time limit and market filter", [{"maxhold": m, "regime": g} for m in (None, 40, 80) for g in (True, False)]),
    ]
    for title, options in rounds:
        print(f"\n{title}")
        res = []
        for o in options:
            r = evaluate(D, tune_starts, tune_end, **{**best, **o})
            show(str(o), r)
            res.append((score(r), o))
        s, o = max(res, key=lambda x: x[0])
        if s > cur + 0.3:
            best.update(o)
            cur = s
            print(f"  -> adopted {o}")
        else:
            print("  -> no clear gain, keep current")
    print(f"\nFINAL SWING SETTING (tuned only on data to {TUNE_END}): {best}")
    full_end = len(dates) - 1
    test = [i for i in range(START_IDX, full_end, 63) if dates[i] >= pd.Timestamp("2023-01-01") and (dates[-1] - dates[i]).days >= 365]
    print(f"\nUNTOUCHED TEST: starts from 2023 ({len(test)} starts, 1+ year each), data to {dates[-1].date()}")
    show("swing", evaluate(D, test, full_end, **best))
    allst = [i for i in range(START_IDX, full_end, 63) if (dates[-1] - dates[i]).days >= 365 * 2]
    print(f"\nWHOLE PERIOD for reference ({len(allst)} starts, includes tuning years)")
    show("swing", evaluate(D, allst, full_end, **best))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
