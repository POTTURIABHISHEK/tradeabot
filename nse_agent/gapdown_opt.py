"""Sharpening the same-day gap-down system: gap range, filters, stops/targets, trades per day.

Trade = buy at the open of a liquid stock that opens 5-12% (base) below yesterday's close, sell at the close (or at a
stop / target hit during the day). Daily NSE data 2016-2026 incl. delisted stocks, prices adjusted for splits/bonuses.
Capital Rs 3 lakh = N slots of Rs 300,000/N. Costs: real intraday charges + slippage each way (0.15% normal, 0.35% harsh;
stop exits pay 0.1% extra). If a stop and a target are both reachable on the same day the stop is assumed first.

TUNING = 2016-2022 only. 2023-2026 is read once at the end. Every variant is printed.

    python -m nse_agent.gapdown_opt
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import bhav_panel
from .costs import DEFAULT_COSTS

CACHE = Path("output") / "_gapdown_hl.pkl"
CAP = 300_000.0
SPLIT = pd.Timestamp("2023-01-01")


def load() -> dict:
    root = Path("market_data")
    P = bhav_panel.build(root)
    hl = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else None
    if hl is None or hl["H"].shape != P["cf"].shape:
        df = bhav_panel.load_raw(root)
        piv = lambda c: df.pivot(index="date", columns="symbol", values=c).sort_index()
        close, high, low = piv("close"), piv("high"), piv("low")
        del df
        idx, cols = P["cf"].index, P["cf"].columns
        adj = (P["cf"] / close.reindex(index=idx, columns=cols))
        hl = {"H": (high.reindex(index=idx, columns=cols) * adj).to_numpy(np.float32),
              "L": (low.reindex(index=idx, columns=cols) * adj).to_numpy(np.float32)}
        CACHE.write_bytes(pickle.dumps(hl))
    n5 = pd.read_csv(root / "daily_index" / "NIFTY500.csv", parse_dates=["datetime"], index_col="datetime").sort_index()
    n5 = n5[~n5.index.duplicated()].reindex(P["cf"].index)
    mgap = (n5["open"] / n5["close"].shift(1) - 1).to_numpy(float)
    cf, of = P["cf"], P["of"]
    D = {"dates": cf.index, "O": of.to_numpy(float), "C": cf.to_numpy(float), "H": hl["H"], "L": hl["L"],
         "gap": (of / cf.shift(1) - 1).to_numpy(float), "liq": ((P["rank_turn"] <= 500) & P["eq"] & P["listed"] & (of >= 20)).to_numpy(bool),
         "trend": P["trend"].shift(1, fill_value=False).to_numpy(bool), "mgap": mgap, "rkt": P["rank_turn"].to_numpy(float)}   # YESTERDAY's trend: today's close is not known at the open
    return D


def charges_pct(size: float) -> float:
    q = max(1, int(size // 500))
    return DEFAULT_COSTS.round_trip(500, 500, q, "BUY") / (q * 500)


def simulate(D: dict, lo=-0.12, hi=-0.05, trend=False, idio=None, mkt_min=None, stop=None, target=None, n=5,
             slip=0.0015, t0=None, t1=None) -> dict:
    gap, O, C, H, L, dates = D["gap"], D["O"], D["C"], D["H"], D["L"], D["dates"]
    size = CAP / n
    base_cost = charges_pct(size) + 2 * slip
    cand = D["liq"] & (gap >= lo) & (gap < hi)
    if trend:
        cand &= D["trend"]
    if idio is not None:                                  # stock gap minus market gap at least this far down
        cand &= (gap - np.nan_to_num(D["mgap"])[:, None]) <= idio
    if mkt_min is not None:                               # skip days when the whole market gaps down hard
        cand &= (np.nan_to_num(D["mgap"]) >= mkt_min)[:, None]
    pnl, rets = {}, []
    for t in range(len(dates)):
        if (t0 and dates[t] < t0) or (t1 and dates[t] >= t1):
            continue
        idx = np.flatnonzero(cand[t])
        if not len(idx):
            continue
        idx = idx[np.argsort(gap[t, idx])][:n]
        day = 0.0
        for i in idx:
            o = O[t, i]
            if not (o > 0 and np.isfinite(C[t, i])):
                continue
            ex, extra = C[t, i], 0.0
            if stop and L[t, i] <= o * (1 - stop):
                ex, extra = o * (1 - stop), 0.001
            elif target and H[t, i] >= o * (1 + target):
                ex = o * (1 + target)
            r = ex / o - 1 - base_cost - extra
            rets.append(r)
            day += size * r
        pnl[dates[t]] = day
    s = pd.Series(pnl).sort_index()
    allm = pd.Series(0.0, index=[d for d in dates if (not t0 or d >= t0) and (not t1 or d < t1)])
    allm = allm.add(s, fill_value=0.0)
    m = allm.groupby([allm.index.year, allm.index.month]).sum()
    cum = s.cumsum()
    r = np.array(rets)
    return {"n": len(r), "mean": 100 * r.mean() if len(r) else np.nan, "win": 100 * (r > 0).mean() if len(r) else np.nan,
            "worst_trade": 100 * r.min() if len(r) else np.nan, "m_mean": m.mean(), "m_med": m.median(), "m_worst": m.min(),
            "m_loss": 100 * (m < 0).mean(), "dd": (cum - cum.cummax()).min(), "day_worst": s.min() if len(s) else np.nan,
            "sharpe": m.mean() / m.std() if m.std() > 0 else 0.0, "m3": m.rolling(3).sum().min(), "years": len(allm) / 252, "daily": s, "ndays": len(allm), "rets": r}


def show(tag: str, r: dict) -> None:
    print(f"  {tag:46s} trades {r['n']:>5d}  avg/trade {r['mean']:+5.2f}%  win {r['win']:>3.0f}%  worst trade {r['worst_trade']:>+6.1f}%  "
          f"month mean {r['m_mean']:>+7,.0f} med {r['m_med']:>+7,.0f} worst {r['m_worst']:>+8,.0f}  losing {r['m_loss']:>3.0f}%  "
          f"drawdown {r['dd']:>+9,.0f}  sharpe {r['sharpe']:.2f}", flush=True)


def main() -> int:
    D = load()
    T = dict(t1=SPLIT)
    best = dict(lo=-0.12, hi=-0.05, trend=False, idio=None, mkt_min=None, stop=None, target=None, n=5)
    cur = simulate(D, **best, **T)
    print("TUNING 2016-2022 only. Capital Rs 3 lakh, normal costs.\nRound 0  baseline"); show("gap -12%..-5%, 5 trades, no stop", cur)
    score = lambda r: r["sharpe"] if r["n"] >= 300 else -9
    cs = score(cur)
    rounds = [
        ("Round 1  gap range", [dict(lo=lo, hi=hi) for lo, hi in ((-0.12, -0.05), (-0.12, -0.06), (-0.12, -0.07), (-0.12, -0.08), (-0.15, -0.05), (-0.20, -0.05), (-0.10, -0.05), (-0.12, -0.04))]),
        ("Round 2  filters", [dict(trend=True), dict(idio=-0.04), dict(idio=-0.05), dict(mkt_min=-0.02), dict(mkt_min=-0.01), dict(trend=True, mkt_min=-0.02), dict(trend=False)]),
        ("Round 3  stop-loss and profit target", [dict(stop=s, target=t) for s in (None, 0.03, 0.04, 0.05, 0.07) for t in (None, 0.04, 0.08)]),
        ("Round 4  trades per day", [dict(n=k) for k in (3, 4, 5, 6, 8)]),
    ]
    for title, options in rounds:
        print(f"\n{title}")
        res = []
        for o in options:
            r = simulate(D, **{**best, **o}, **T)
            show(str(o), r)
            res.append((score(r), o, r))
        s, o, r = max(res, key=lambda x: x[0])
        if s > cs * 1.05:
            best.update(o); cs = s
            print(f"  -> adopted {o}")
        else:
            print("  -> no clear gain, keep current")
    print(f"\nFINAL (tuned only on 2016-2022): {best}")
    base = dict(lo=-0.12, hi=-0.05, trend=False, idio=None, mkt_min=None, stop=None, target=None, n=5)
    for slip, tag in ((0.0015, "normal costs"), (0.0035, "HARSH costs")):
        print(f"\nUNTOUCHED 2023-2026, {tag}")
        show("baseline", simulate(D, **base, slip=slip, t0=SPLIT))
        show("final (tuned)", simulate(D, **best, slip=slip, t0=SPLIT))
    print("\nFULL 2016-2026 for reference")
    show("baseline", simulate(D, **base)); show("final (tuned)", simulate(D, **best))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
