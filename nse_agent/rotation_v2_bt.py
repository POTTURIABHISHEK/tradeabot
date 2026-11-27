"""Improvement loop for the momentum rotation (v1 is backed up in output/backup_rotation_v1).

Honest protocol: every choice is made on TUNING data only (prices up to 2022-12-31, starts 2017-2020). The 2023+
data is looked at once, at the end, for the final choice and for v1 side by side. Rounds are bounded and every
variant tried is printed.

    python -m nse_agent.rotation_v2_bt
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
HAIRCUT = 0.5                                   # harsh delisting case is used for every decision


def add_signals(D: dict) -> None:
    P = D["P"]
    cf = P["cf"]
    base = (P["rank_turn"] <= 500) & P["trend"] & ~P["jumpbad"] & P["listed"] & P["eq"]
    m = lambda lb: cf.shift(rotation.SKIP) / cf.shift(lb) - 1
    m126, m252 = m(126), m(252)
    vol = cf.pct_change(fill_method=None).rolling(126, min_periods=100).std() * math.sqrt(252)
    near = cf >= 0.85 * cf.rolling(252, min_periods=200).max()
    sig = {
        "m252": (m252, base),
        "m126+252": ((m126 + m252) / 2, base & m126.notna()),
        "m252/vol": (m252 / vol, base & vol.notna()),
        "m252 near-high": (m252, base & near),
        "m252/vol near-high": (m252 / vol, base & near & vol.notna()),
    }
    D["sig"] = {k: (v.where(e & v.notna()).to_numpy(float), (e & v.notna()).to_numpy(bool)) for k, (v, e) in sig.items()}
    D["regime"] = P["regime_up"].to_numpy(bool)


def run(D: dict, start_idx: int, end_idx: int, rule: str = "rot", sig: str = "m252", k: int = 10, buffer: int = 2,
        regime: bool = False, stop: float | None = None, park: bool = False, riskoff: str | None = None,
        dstop: float | None = None, stock_frac: float = 1.0, istop: float | None = None, be_after: float | None = None,
        trail: float = 0.15, cb: float | None = None, every: int = 15, per15: float = 5000.0,
        start_cash: float = 60_000.0, haircut: float = HAIRCUT) -> dict:
    dates, cfa, ofa = D["P"]["cf"].index, D["cfa"], D["ofa"]
    mom_a, elig_a = D["sig"][sig]
    cash, etf_sh, sh, peak = start_cash, 0, {}, {}
    flows = [(dates[start_idx].date(), start_cash)]
    put_in, pending, next_check, worst, navs = start_cash, [], dates[start_idx], 1.0, []
    entry, trades, nav_peak, halted = {}, [], start_cash, False

    def open_px(i: int, t: int) -> float:
        if i == ETF:
            v = D["etf_o"][t]
            return float(v if np.isfinite(v) and v > 0 else D["etf_c"][t - 1])
        v = ofa[t, i]
        return float(v if np.isfinite(v) and v > 0 else cfa[t - 1, i])

    for t in range(start_idx, end_idx + 1):
        for i in D["exits"].get(t, ()):
            if i in sh:
                trades.append(cfa[t - 1, i] * (1 - haircut) / entry.get(i, cfa[t - 1, i]) - 1)
                cash += sh.pop(i) * cfa[t - 1, i] * (1 - haircut)
                peak.pop(i, None)
                entry.pop(i, None)
        pending = [(i, q) for i, q in pending if (i == ETF and (q > 0 or etf_sh > 0)) or i in sh or (i != ETF and q > 0)]
        for i, qty in sorted(pending, key=lambda x: x[1] > 0):
            rk = D["rank"][t - 1, i] if i != ETF else 0
            slip = SLIP if rk <= 200 else (SLIP_SMALL if rk <= 500 else 2 * SLIP_SMALL)    # thinner than top-500: 0.5%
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
                if i != ETF:
                    entry[i] = (entry.get(i, 0.0) * sh.get(i, 0) + px * qty) / (sh.get(i, 0) + qty)
            else:
                qty = max(qty, -(etf_sh if i == ETF else sh.get(i, 0)))
                if qty == 0:
                    continue
                px = base * (1 - slip)
                cash += px * -qty - DELIVERY_COSTS.order_cost(px, -qty, is_buy=False)
                if i != ETF and i in entry:
                    trades.append(px / entry[i] - 1)
            if i == ETF:
                etf_sh += qty
            else:
                sh[i] = sh.get(i, 0) + qty
                if sh[i] <= 0:
                    sh.pop(i)
                    peak.pop(i, None)
                    entry.pop(i, None)
        pending = []
        px_c = cfa[t]
        for i in sh:
            if np.isfinite(px_c[i]):
                peak[i] = max(peak.get(i, 0.0), px_c[i])
        if dates[t] >= next_check and t < end_idx:
            if t > start_idx:
                cash += per15 * every / 15
                put_in += per15 * every / 15
                flows.append((dates[t].date(), per15 * every / 15))
            if rule == "etf":
                q = math.floor(cash / D["etf_c"][t])
                if q >= 1:
                    pending.append((ETF, q))
            else:
                up = (not (regime or riskoff)) or bool(D["regime"][t])
                etf_c = D["etf_c"][t]
                total = cash + etf_sh * etf_c + sum(q * np.nan_to_num(px_c[i]) for i, q in sh.items())
                cand = np.flatnonzero(elig_a[t])
                order = cand[np.argsort(-mom_a[t][cand])]
                rank = {int(i): r for r, i in enumerate(order)}
                keep = [i for i in sh if rank.get(i, 10**9) < buffer * k]
                if stop:
                    keep = [i for i in keep if px_c[i] >= peak.get(i, 0) * (1 - stop)]
                keep = sorted(keep, key=lambda i: rank[i])[:k]
                drop = [i for i in sh if i not in keep]
                pending += [(i, -sh[i]) for i in drop]
                budget = cash + sum(sh[i] * np.nan_to_num(px_c[i]) for i in drop) * 0.997
                free_cash = budget
                if up and etf_sh > 0:
                    if park:
                        budget += etf_sh * etf_c * 0.997              # parked index units can be sold to fund new buys
                    else:
                        pending.append((ETF, -etf_sh))
                        budget += etf_sh * etf_c * 0.997
                slot = total * stock_frac / k
                targets = list(keep)
                if up:
                    for i in order:
                        if len(targets) >= k:
                            break
                        i = int(i)
                        if i not in targets and np.isfinite(px_c[i]) and 0 < px_c[i] <= slot:
                            targets.append(i)
                want = {}
                while targets:
                    gaps = {i: slot - (sh.get(i, 0) + want.get(i, 0)) * px_c[i] for i in targets}
                    ok = [i for i in targets if px_c[i] * 1.003 <= budget and gaps[i] > 0.5 * px_c[i]]
                    if not ok:
                        break
                    i = max(ok, key=gaps.get)
                    want[i] = want.get(i, 0) + 1
                    budget -= px_c[i] * 1.003
                pending += list(want.items())
                if park and up:
                    spend = sum(q * px_c[i] * 1.003 for i, q in want.items())
                    short = spend - free_cash
                    if short > 0 and etf_sh > 0:
                        pending.append((ETF, -min(etf_sh, math.ceil(short * 1.01 / (etf_c * 0.997)))))
                    elif short < 0:
                        q = math.floor(-short / (etf_c * 1.003))
                        if q >= 1:
                            pending.append((ETF, q))
                if not up and riskoff != "cash":            # market below its 200-day average: park new money in the index ETF
                    q = math.floor(budget / etf_c)
                    if q >= 1:
                        pending.append((ETF, q))
            while next_check <= dates[t]:
                next_check += timedelta(days=every)
        if riskoff and t < end_idx and not D["regime"][t]:           # market weak: sell every stock at tomorrow's open
            pending += [(i, -q) for i, q in sh.items()]
        if dstop and t < end_idx:                                    # daily trailing stop from the peak close
            pending += [(i, -sh[i]) for i in sh if np.isfinite(px_c[i]) and px_c[i] < peak[i] * (1 - dstop)]
        if istop and t < end_idx:                                    # stop from the buy price; after a gain: breakeven, then trailing
            for i in sh:
                if np.isfinite(px_c[i]) and i in entry:
                    cost = entry[i]
                    level = max(cost * 1.005, peak[i] * (1 - trail)) if (be_after and peak[i] >= cost * (1 + be_after)) else cost * (1 - istop)
                    if px_c[i] < level:
                        pending.append((i, -sh[i]))
        if cb and t < end_idx:                                       # portfolio breaker: account down cb from its high -> all to cash
            nv = cash + etf_sh * D["etf_c"][t] + sum(q * np.nan_to_num(px_c[i]) for i, q in sh.items())
            nav_peak = max(nav_peak, nv)
            if nv < (1 - cb) * nav_peak and sh:
                pending += [(i, -q) for i, q in sh.items()]
        nav = cash + etf_sh * D["etf_c"][t] + sum(q * np.nan_to_num(px_c[i]) for i, q in sh.items())
        navs.append(float(nav))
        if (dates[t] - dates[start_idx]).days > 60:
            worst = min(worst, nav / put_in)
    return {"xirr": xirr(flows, float(nav), dates[end_idx].date()), "low": worst, "nav": np.array(navs), "put_in": put_in, "final": float(nav), "trades": trades}


def evaluate(D: dict, starts: list[int], end_idx: int, **kw) -> dict:
    edge, low, wins = [], [], 0
    for s in starts:
        b = run(D, s, end_idx, rule="etf")
        r = run(D, s, end_idx, **kw)
        if b["xirr"] is None or r["xirr"] is None:
            continue
        edge.append(100 * (r["xirr"] - b["xirr"]))
        low.append(r["low"])
        wins += r["xirr"] > b["xirr"]
    e = np.array(edge)
    return {"n": len(e), "win": 100 * wins / max(1, len(e)), "mean": float(e.mean()), "median": float(np.median(e)),
            "worst": float(e.min()), "low": 100 * (float(np.median(low)) - 1)}


def show(tag: str, r: dict) -> None:
    print(f"  {tag:44s} n={r['n']:<3d} beats ETF {r['win']:>4.0f}%  mean {r['mean']:>+6.1f}  median {r['median']:>+6.1f}  "
          f"worst {r['worst']:>+6.1f}  low pt {r['low']:>+5.0f}%", flush=True)


def main() -> int:
    D = prepare(Path("market_data"))
    add_signals(D)
    dates = D["P"]["cf"].index
    tune_end = int(np.searchsorted(dates, pd.Timestamp(TUNE_END), side="right") - 1)
    tune_starts = [i for i in range(START_IDX, tune_end, 42) if (dates[tune_end] - dates[i]).days >= 365 * 1.5]
    print(f"TUNING data to {dates[tune_end].date()}; {len(tune_starts)} starts {dates[tune_starts[0]].date()}..{dates[tune_starts[-1]].date()}; "
          f"delisting loss {int(HAIRCUT * 100)}%\n")
    best = {"sig": "m252", "k": 10, "buffer": 2, "regime": False, "stop": None}
    score = lambda r: r["mean"] + 0.02 * r["low"]            # mean edge, small credit for shallower dips
    base = evaluate(D, tune_starts, tune_end, **best)
    print("Round 0  v1 baseline"); show("v1: m252 top10 buffer2", base)
    cur = score(base)

    rounds = [
        ("Round 1  ranking signal", [{"sig": s} for s in D["sig"]]),
        ("Round 2  number of stocks / keep zone", [{"k": k, "buffer": b} for k in (5, 8, 10, 15) for b in (1, 2, 3)]),
        ("Round 3  market-below-200-day: park new money in index", [{"regime": True}, {"regime": False}]),
        ("Round 4  trailing stop from peak", [{"stop": s} for s in (None, 0.2, 0.3, 0.4)]),
    ]
    for title, options in rounds:
        print(f"\n{title}")
        results = []
        for o in options:
            cfg = {**best, **o}
            r = evaluate(D, tune_starts, tune_end, **cfg)
            show(str({k: v for k, v in o.items()}), r)
            results.append((score(r), o, r))
        s, o, r = max(results, key=lambda x: x[0])
        if s > cur + 0.3:                                    # must clearly beat the current choice
            best.update(o)
            cur = s
            print(f"  -> adopted {o}")
        else:
            print("  -> no clear gain, keep current")
    print(f"\nFINAL CHOICE (tuned only on data to {TUNE_END}): {best}")

    full_end = len(dates) - 1
    test_starts = [i for i in range(START_IDX, full_end, 63)
                   if dates[i] >= pd.Timestamp("2023-01-01") and (dates[-1] - dates[i]).days >= 365 * 1.0]
    print(f"\nUNTOUCHED TEST, starts from 2023 ({len(test_starts)} starts, 1+ year each), data to {dates[-1].date()}")
    show("v1 baseline", evaluate(D, test_starts, full_end, sig="m252", k=10, buffer=2))
    show("v2 final", evaluate(D, test_starts, full_end, **best))
    all_starts = [i for i in range(START_IDX, full_end, 63) if (dates[-1] - dates[i]).days >= 365 * 2.0]
    print(f"\nWHOLE PERIOD for reference ({len(all_starts)} starts, 2+ years each; includes tuning years)")
    show("v1 baseline", evaluate(D, all_starts, full_end, sig="m252", k=10, buffer=2))
    show("v2 final", evaluate(D, all_starts, full_end, **best))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
