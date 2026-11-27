"""Gap-UP fade (intraday short) and the combination with the gap-down long system.

Short at the open of a liquid stock that opens 5-12% above yesterday's close, cover at the close (or at a stop above
the open / a profit target below it). Same data, costs and honest rules as gapdown_opt: choose on 2016-2020, require
the same change to hold on 2021-2022, look at 2023-2026 once. Every variant printed.

    python -m nse_agent.gapup_opt
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import gapdown_opt as G

A_END, B_END = pd.Timestamp("2021-01-01"), pd.Timestamp("2023-01-01")
LONG = dict(lo=-0.12, hi=-0.04, trend=True, idio=None, mkt_min=-0.02, stop=None, target=0.08, n=5)


def sim_short(D, lo=0.05, hi=0.12, below_trend=False, mkt_max=None, stop=None, target=None, n=5, slip=0.0015, t0=None, t1=None):
    gap, O, C, H, L, dates = D["gap"], D["O"], D["C"], D["H"], D["L"], D["dates"]
    size = G.CAP / n
    cost0 = G.charges_pct(size) + 2 * slip
    cand = D["liq"] & (gap >= lo) & (gap < hi)
    if below_trend:
        cand &= ~D["trend"]
    if mkt_max is not None:
        cand &= (np.nan_to_num(D["mgap"]) <= mkt_max)[:, None]
    pnl, rets = {}, []
    for t in range(len(dates)):
        if (t0 and dates[t] < t0) or (t1 and dates[t] >= t1):
            continue
        idx = np.flatnonzero(cand[t])
        if not len(idx):
            continue
        day = 0.0
        for i in idx[np.argsort(-gap[t, idx])][:n]:
            o = O[t, i]
            if not (o > 0 and np.isfinite(C[t, i])):
                continue
            ex, extra = C[t, i], 0.0
            if stop and H[t, i] >= o * (1 + stop):
                ex, extra = o * (1 + stop), 0.001
            elif target and L[t, i] <= o * (1 - target):
                ex = o * (1 - target)
            r = -(ex / o - 1) - cost0 - extra
            rets.append(r)
            day += size * r
        pnl[dates[t]] = day
    return stats(pnl, rets, D, t0, t1)


def stats(pnl, rets, D, t0, t1):
    s = pd.Series(pnl, dtype=float).sort_index()
    idxall = [d for d in D["dates"] if (not t0 or d >= t0) and (not t1 or d < t1)]
    allm = pd.Series(0.0, index=idxall).add(s, fill_value=0.0)
    m = allm.groupby([allm.index.year, allm.index.month]).sum()
    r = np.array(rets)
    cum = s.cumsum()
    return {"n": len(r), "avg": 100 * r.mean() if len(r) else np.nan, "worst_trade": 100 * r.min() if len(r) else np.nan,
            "m_mean": m.mean(), "m_med": m.median(), "m_worst": m.min(), "loss": 100 * (m < 0).mean(),
            "dd": (cum - cum.cummax()).min(), "day_worst": s.min() if len(s) else np.nan,
            "sharpe": m.mean() / m.std() if m.std() > 0 else 0.0, "daily": s}


def line(tag, a, b):
    print(f"  {tag:52s} | 2016-20: n={a['n']:<4d} avg {a['avg']:+.2f}% month {a['m_mean']:>+6,.0f} worst {a['m_worst']:>+7,.0f} sh {a['sharpe']:.2f}"
          f" | 2021-22: n={b['n']:<4d} avg {b['avg']:+.2f}% month {b['m_mean']:>+6,.0f} worst {b['m_worst']:>+7,.0f} sh {b['sharpe']:.2f}", flush=True)


def main() -> int:
    D = G.load()
    base = {}
    variants = [("gap up 5-12%", {}), ("gap up 4-12%", dict(lo=0.04)), ("gap up 6-12%", dict(lo=0.06)), ("gap up 5-15%", dict(hi=0.15)),
                ("5-12% + below 200d avg", dict(below_trend=True)), ("5-12% + market not up >1%", dict(mkt_max=0.01)),
                ("5-12% + both filters", dict(below_trend=True, mkt_max=0.01)),
                ("5-12% + stop 5% above open", dict(stop=0.05)), ("5-12% + stop 7%", dict(stop=0.07)), ("5-12% + stop 10%", dict(stop=0.10)),
                ("5-12% + target 8% down", dict(target=0.08)), ("5-12% + market filter + stop 7%", dict(mkt_max=0.01, stop=0.07)),
                ("5-12% + market filter + stop 7% + target 8%", dict(mkt_max=0.01, stop=0.07, target=0.08))]
    print("SHORT side, Rs 3 lakh (5 slots of Rs 60,000), normal costs. Selection 2016-2020, check 2021-2022.\n")
    res = {}
    for name, kw in variants:
        a, b = sim_short(D, t1=A_END, **kw), sim_short(D, t0=A_END, t1=B_END, **kw)
        res[name] = (a, b, kw)
        line(name, a, b)
    ok = [(n, a, b, kw) for n, (a, b, kw) in res.items() if a["avg"] > 0 and b["avg"] > 0 and a["n"] >= 150]
    best = max(ok, key=lambda x: min(x[1]["sharpe"], x[2]["sharpe"]))
    print(f"\nChosen (best of the worse of the two periods' Sharpe): {best[0]}  {best[3]}")
    kw = best[3]
    print("\nUNTOUCHED 2023-2026 (short side), normal and harsh:")
    for slip, tag in ((0.0015, "normal"), (0.0035, "harsh")):
        r = sim_short(D, t0=B_END, slip=slip, **kw)
        print(f"  {tag:7s} n={r['n']:<4d} avg/trade {r['avg']:+.2f}%  month mean {r['m_mean']:>+7,.0f} median {r['m_med']:>+7,.0f} worst month {r['m_worst']:>+8,.0f}  losing {r['loss']:.0f}%  "
              f"worst day {r['day_worst']:>+8,.0f}  worst trade {r['worst_trade']:+.1f}%  drawdown {r['dd']:>+9,.0f}")
    print("\nCOMBINED long (gap-down) + short (gap-up) systems, each up to 5 trades of Rs 60,000:")
    for tag, (t0, t1) in (("FULL 2016-2026", (None, None)), ("UNTOUCHED 2023-2026", (B_END, None))):
        for slip, st in ((0.0015, "normal"), (0.0035, "harsh")):
            lg = G.simulate(D, **LONG, slip=slip, t0=t0, t1=t1)["daily"]
            sh = sim_short(D, slip=slip, t0=t0, t1=t1, **kw)["daily"]
            tot = lg.add(sh, fill_value=0.0)
            idxall = [d for d in D["dates"] if (not t0 or d >= t0) and (not t1 or d < t1)]
            allm = pd.Series(0.0, index=idxall).add(tot, fill_value=0.0)
            m = allm.groupby([allm.index.year, allm.index.month]).sum()
            cum = tot.sort_index().cumsum()
            print(f"  {tag:20s} {st:7s} month mean {m.mean():>+7,.0f} median {m.median():>+7,.0f} worst {m.min():>+8,.0f} losing {100 * (m < 0).mean():.0f}%  "
                  f"day avg (days with trades) {tot.mean():>+6,.0f}  worst day {tot.min():>+8,.0f}  drawdown {(cum - cum.cummax()).min():>+9,.0f}  trade-days {100 * len(tot) / len(idxall):.0f}% of days")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
