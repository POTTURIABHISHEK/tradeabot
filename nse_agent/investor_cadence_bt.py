"""Backtest of the investor routine WITH contributions: does buying every 15 days beat monthly or quarterly?

Replays the real planner (investor.first_picks / candidates / laggards) on daily candles: whole shares, delivery
charges + 0.1% slippage, orders fill at the NEXT day's open, quarterly review needs two weak flags in a row.
Same total money in every cadence (Rs 5,000 per 15 days, scaled to the check interval).

    python -m nse_agent.investor_cadence_bt
"""
from __future__ import annotations

import math
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import investor as I
from . import rotation
from .costs import DELIVERY_COSTS
from .holdings_sim import SLIPPAGE
from .invest_agent import xirr

START_IDX = 300
ETF = "__ETF__"


def prepare(root: Path) -> dict:
    P = rotation.prepare(rotation.get_panel(root))
    cf = P["cf"]
    mom = cf.shift(21) / cf.shift(252) - 1
    pool = (P["rank_turn"] <= I.CFG.top_liquid) & P["listed"] & ~P["jumpbad"] & mom.notna()
    e = pd.read_csv(root / "daily_etf" / f"{I.CFG.core_etf}.csv", parse_dates=["datetime"], index_col="datetime").sort_index()
    e = e[~e.index.duplicated()].reindex(cf.index).ffill()
    return {"P": P, "mom": mom, "pool": pool, "etf_o": e["open"].to_numpy(float), "etf_c": e["close"].to_numpy(float)}


def sig_at(D: dict, t: int) -> dict:
    P, pool, mom = D["P"], D["pool"].iloc[t], D["mom"].iloc[t]
    cut = float(np.quantile(mom[pool], I.CFG.laggard_quantile)) if pool.sum() >= 30 else float("nan")
    return {"price": P["cf"].iloc[t], "mom": mom, "trend": P["trend"].iloc[t], "pool": pool,
            "rank": P["rank_turn"].iloc[t], "cut": cut}


def run(D: dict, every_days: int, per15: float, start_cash: float = 60_000.0, mode: str = "built",
        start_idx: int = START_IDX) -> dict:
    """mode: 'built' = the plan as coded; 'topup' = also spend leftover cash on the most underweight holding;
    'etf' = same deposits, everything into the index ETF (the baseline)."""
    P = D["P"]
    dates, cfa, ofa = P["cf"].index, P["cf"].to_numpy(float), P["of"].to_numpy(float)
    ix = {c: i for i, c in enumerate(P["cf"].columns)}
    contrib = per15 * every_days / 15
    cash, etf_sh, sh = start_cash, 0, {}
    flows = [(dates[start_idx].date(), start_cash)]
    fees, n_orders, prev_flags, last_review, pending = 0.0, 0, set(), None, []
    next_check, idle = dates[start_idx], []

    def price_of(name: str, t: int, morning: bool) -> float:
        if name == ETF:
            return float(D["etf_o"][t] if morning and np.isfinite(D["etf_o"][t]) else D["etf_c"][t - 1 if morning else t])
        i = ix[name]
        v = ofa[t, i] if morning else cfa[t, i]
        return float(v if np.isfinite(v) and v > 0 else cfa[t - 1, i])

    for t in range(start_idx, len(dates)):
        for name, qty in pending:                                   # yesterday's plan fills at this morning's open
            base = price_of(name, t, True)
            if not base > 0:
                continue
            if qty > 0:
                px = base * (1 + SLIPPAGE)
                while qty > 0 and px * qty + DELIVERY_COSTS.order_cost(px, qty, is_buy=True) > cash:
                    qty -= 1
                if qty <= 0:
                    continue
                fee = DELIVERY_COSTS.order_cost(px, qty, is_buy=True)
                cash -= px * qty + fee
            else:
                qty = -qty
                px = base * (1 - SLIPPAGE)
                fee = DELIVERY_COSTS.order_cost(px, qty, is_buy=False)
                cash += px * qty - fee
                qty = -qty
            fees += fee + abs(px - base) * abs(qty)
            n_orders += 1
            if name == ETF:
                etf_sh += qty
            else:
                sh[name] = sh.get(name, 0) + qty
                if sh[name] <= 0:
                    sh.pop(name)
        pending = []
        if dates[t] >= next_check and t < len(dates) - 1:
            if t > start_idx:                                       # first check uses the starting cash only
                cash += contrib
                flows.append((dates[t].date(), contrib))
            etf_px = float(D["etf_c"][t])
            held_val = sum(q * np.nan_to_num(cfa[t, ix[s]]) for s, q in sh.items())
            total = cash + etf_sh * etf_px + held_val
            budget = cash
            if mode == "etf":
                q = math.floor(budget / etf_px)
                if q >= 1:
                    pending.append((ETF, q))
            else:
                sig = sig_at(D, t)
                core_target, slot = I.CFG.core_weight * total, (1 - I.CFG.core_weight) * total / I.CFG.n_satellite
                want = {}
                q = math.floor(max(0.0, min(core_target - etf_sh * etf_px, budget)) / etf_px)
                if q >= 1:
                    want[ETF], budget = q, budget - q * etf_px
                free = I.CFG.n_satellite - len(sh)
                if free > 0:
                    starting = last_review is None and not sh
                    picks = I.first_picks if starting else I.candidates
                    for name in picks(sig, set(sh), slot)[:free]:
                        price = float(sig["price"][name])
                        q = math.floor(min(slot, budget) / price)
                        if q >= 1:
                            want[name], budget = q, budget - q * price
                if mode == "topup":
                    while True:
                        gaps = {ETF: core_target - (etf_sh + want.get(ETF, 0)) * etf_px}
                        gaps.update({s: slot - (q + want.get(s, 0)) * float(sig["price"][s]) for s, q in sh.items()})
                        gaps.update({s: slot - q * float(sig["price"][s]) for s, q in want.items() if s not in gaps})
                        pxs = {k: (etf_px if k == ETF else float(sig["price"][k])) for k in gaps}
                        ok = [k for k in gaps if pxs[k] <= budget and gaps[k] > 0.5 * pxs[k]]
                        if not ok:
                            break
                        k = max(ok, key=gaps.get)
                        want[k], budget = want.get(k, 0) + 1, budget - pxs[k]
                pending += list(want.items())
                if sh and (last_review is None or (dates[t] - last_review).days >= I.CFG.review_every_days):
                    flags = I.laggards(sig, list(sh))
                    drop = sorted(flags & prev_flags)
                    prev_flags, last_review = flags, dates[t]
                    pending += [(d, -sh[d]) for d in drop]
            while next_check <= dates[t]:
                next_check += timedelta(days=every_days)
        nav = cash + etf_sh * D["etf_c"][t] + sum(q * np.nan_to_num(cfa[t, ix[s]]) for s, q in sh.items())
        idle.append(cash / nav if nav else 0.0)
    final = float(nav)
    put_in = sum(a for _, a in flows)
    return {"put_in": put_in, "final": final, "xirr": xirr(flows, final, dates[-1].date()), "fees": fees,
            "orders": n_orders, "idle_cash_pct": 100 * float(np.mean(idle)), "holdings": len(sh)}


def sweep(step: int = 63, min_years: float = 3.0) -> int:
    """Top-up fix vs NIFTYBEES-only from many start dates (one every ~3 months), at 15- and 30-day cadence."""
    D = prepare(Path("market_data"))
    dates = D["P"]["cf"].index
    starts = [i for i in range(START_IDX, len(dates), step) if (dates[-1] - dates[i]).days >= 365 * min_years]
    rows = []
    for s in starts:
        row = {"start": str(dates[s].date())}
        for every in (15, 30):
            for mode in ("topup", "etf"):
                r = run(D, every, 5000.0, mode=mode, start_idx=s)
                row[f"{mode}{every}"] = None if r["xirr"] is None else 100 * r["xirr"]
        rows.append(row)
        print(row, flush=True)
    df = pd.DataFrame(rows).dropna()
    df["edge15"] = df["topup15"] - df["etf15"]
    df["edge30"] = df["topup30"] - df["etf30"]
    df.to_csv("output/investor_cadence_sweep.csv", index=False)
    print(f"\n{len(df)} start dates, {df.start.iloc[0]} to {df.start.iloc[-1]}, each at least {min_years:g} years long.")
    for c in ("15", "30"):
        e = df[f"edge{c}"]
        print(f"every {c} days: top-up fix beats NIFTYBEES-only in {100 * (e > 0).mean():.0f}% of starts; "
              f"edge mean {e.mean():+.2f} pts, median {e.median():+.2f}, worst {e.min():+.2f}, best {e.max():+.2f}")
    print(f"15-day vs 30-day top-up: 15-day better in {100 * (df.topup15 > df.topup30).mean():.0f}% of starts "
          f"(mean {df.topup15.mean() - df.topup30.mean():+.2f} pts)")
    return 0


def main() -> int:
    D = prepare(Path("market_data"))
    d0, d1 = D["P"]["cf"].index[START_IDX].date(), D["P"]["cf"].index[-1].date()
    print(f"Backtest {d0} to {d1}: Rs 60,000 at start + Rs 5,000 per 15 days (same money at every cadence), "
          f"whole shares, delivery charges + 0.1% slippage, next-day-open fills.\n")
    rows = []
    for every, label in ((15, "every 15 days"), (30, "every 30 days"), (91, "every quarter")):
        for mode, mlabel in (("built", "plan as built"), ("topup", "plan + top-up fix"), ("etf", "NIFTYBEES only")):
            r = run(D, every, 5000.0, mode=mode)
            rows.append({"cadence": label, "strategy": mlabel, "put in": f"{r['put_in']:,.0f}", "worth": f"{r['final']:,.0f}",
                         "XIRR %": "n/a" if r["xirr"] is None else f"{100 * r['xirr']:.1f}", "fees": f"{r['fees']:,.0f}",
                         "orders": r["orders"], "idle cash %": f"{r['idle_cash_pct']:.1f}"})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv("output/investor_cadence_bt.csv", index=False)
    print("\nCaveats: today's stock list (survivorship bias), one 10-year path, no taxes, final value not liquidated.")
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(sweep() if "--sweep" in sys.argv else main())
