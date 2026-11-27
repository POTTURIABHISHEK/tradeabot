"""Gap-down system, round 2 of sharpening: pick order, liquidity, prior-day move, size by gap, stop.

Walk-forward inside the old tuning years: choose on 2016-2020, require the same change to help on 2021-2022, then look at
2023-2026 once (a SECOND look at those years for this system, so treat that line with less weight). Every variant printed.

    python -m nse_agent.gapdown_opt2
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import gapdown_opt as G

A_END, B_END = pd.Timestamp("2021-01-01"), pd.Timestamp("2023-01-01")
BASE = dict(lo=-0.12, hi=-0.04, trend=True, mkt_min=-0.02, target=0.08, n=5)


def extend(D: dict) -> None:
    C, H, L = D["C"], D["H"].astype(float), D["L"].astype(float)
    cp = np.vstack([np.full((1, C.shape[1]), np.nan), C[:-1]])
    tr = np.nanmax(np.stack([H - L, np.abs(H - cp), np.abs(L - cp)]), axis=0) / cp
    D["atr"] = pd.DataFrame(tr).rolling(14, min_periods=10).mean().shift(1).to_numpy()
    c = pd.DataFrame(C)
    D["ret5"] = (c.shift(1) / c.shift(6) - 1).to_numpy()
    D["pret"] = (c.shift(1) / c.shift(2) - 1).to_numpy()


def sim(D, rank_by="gap", liq=500, pret_min=None, weighted=False, stop=None, slip=0.0015, t0=None, t1=None, **kw):
    p = {**BASE, **kw}
    gap, O, C, H, L, dates = D["gap"], D["O"], D["C"], D["H"], D["L"], D["dates"]
    n = p["n"]
    size0 = G.CAP / n
    cost0 = G.charges_pct(size0) + 2 * slip
    cand = D["liq"] & (gap >= p["lo"]) & (gap < p["hi"]) & D["trend"] & (np.nan_to_num(D["mgap"]) >= p["mkt_min"])[:, None]
    if liq < 500:
        cand &= D["rkt"] <= liq
    if pret_min is not None:
        cand &= np.nan_to_num(D["pret"], nan=-1) >= pret_min
    score = {"gap": gap, "gapatr": gap / D["atr"], "ret5": D["ret5"], "liq": D["rkt"] * 0 - D["rkt"]}[rank_by]
    pnl, rets = {}, []
    for t in range(len(dates)):
        if (t0 and dates[t] < t0) or (t1 and dates[t] >= t1):
            continue
        idx = np.flatnonzero(cand[t] & np.isfinite(score[t]))
        if not len(idx):
            continue
        order = np.argsort(score[t, idx]) if rank_by != "liq" else np.argsort(-score[t, idx])
        day = 0.0
        for i in idx[order][:n]:
            o = O[t, i]
            if not (o > 0 and np.isfinite(C[t, i])):
                continue
            ex, extra = C[t, i], 0.0
            if stop and L[t, i] <= o * (1 - stop):
                ex, extra = o * (1 - stop), 0.001
            elif p["target"] and H[t, i] >= o * (1 + p["target"]):
                ex = o * (1 + p["target"])
            size = size0 * (min(2.0, abs(gap[t, i]) / 0.07) if weighted else 1.0)
            r = ex / o - 1 - (G.charges_pct(size) + 2 * slip) - extra
            rets.append(r)
            day += size * r
        pnl[dates[t]] = day
    s = pd.Series(pnl).sort_index()
    idxall = [d for d in dates if (not t0 or d >= t0) and (not t1 or d < t1)]
    allm = pd.Series(0.0, index=idxall).add(s, fill_value=0.0)
    m = allm.groupby([allm.index.year, allm.index.month]).sum()
    r = np.array(rets)
    cum = s.cumsum()
    return {"n": len(r), "avg": 100 * r.mean(), "worst_trade": 100 * r.min(), "m_mean": m.mean(), "m_worst": m.min(),
            "loss": 100 * (m < 0).mean(), "dd": (cum - cum.cummax()).min(), "day_worst": s.min(),
            "sharpe": m.mean() / m.std() if m.std() > 0 else 0.0}


def show(tag, a, b):
    print(f"  {tag:40s} | 2016-20: n={a['n']:<4d} avg/trade {a['avg']:+.2f}% month {a['m_mean']:>+6,.0f} worst {a['m_worst']:>+7,.0f} sharpe {a['sharpe']:.2f}"
          f" | 2021-22: n={b['n']:<4d} avg {b['avg']:+.2f}% month {b['m_mean']:>+6,.0f} worst {b['m_worst']:>+7,.0f} sharpe {b['sharpe']:.2f}", flush=True)


def main() -> int:
    D = G.load()
    import pickle
    from pathlib import Path
    from . import bhav_panel
    D["rkt"] = bhav_panel.build(Path("market_data"))["rank_turn"].to_numpy(float)
    extend(D)
    variants = [("baseline (current final)", {}),
                ("pick by gap / ATR", dict(rank_by="gapatr")), ("pick most oversold 5d", dict(rank_by="ret5")), ("pick most liquid", dict(rank_by="liq")),
                ("top-300 liquid only", dict(liq=300)), ("top-200 liquid only", dict(liq=200)),
                ("skip if prior day <= -3%", dict(pret_min=-0.03)), ("skip if prior day <= -5%", dict(pret_min=-0.05)),
                ("size grows with gap (max 2x)", dict(weighted=True)),
                ("stop 7%", dict(stop=0.07)), ("stop 5%", dict(stop=0.05))]
    print("Capital Rs 3 lakh, normal costs. Selection on 2016-2020, check on 2021-2022.\n")
    res = {}
    for name, kw in variants:
        a, b = sim(D, t1=A_END, **kw), sim(D, t0=A_END, t1=B_END, **kw)
        res[name] = (a, b, kw)
        show(name, a, b)
    ba, bb, _ = res["baseline (current final)"]
    good = [(n, a, b, kw) for n, (a, b, kw) in res.items() if n != "baseline (current final)"
            and a["sharpe"] > ba["sharpe"] * 1.05 and b["sharpe"] > bb["sharpe"] * 1.0 and a["n"] >= 150]
    print("\nHelps in BOTH 2016-2020 and 2021-2022 (Sharpe up >=5% then not worse):", [g[0] for g in good] or "none")
    chosen = {}
    for n, a, b, kw in sorted(good, key=lambda g: -g[1]["sharpe"]):
        chosen.update(kw)
    print("combined adoption:", chosen)
    print("\nUNTOUCHED 2023-2026 (second look), normal and harsh:")
    for slip, tag in ((0.0015, "normal"), (0.0035, "harsh")):
        for name, kw in (("baseline", {}), ("sharpened again", chosen)):
            r = sim(D, t0=B_END, slip=slip, **kw)
            print(f"  {tag:7s} {name:16s} n={r['n']:<4d} avg/trade {r['avg']:+.2f}%  month mean {r['m_mean']:>+7,.0f}  worst month {r['m_worst']:>+8,.0f}  losing {r['loss']:.0f}%  "
                  f"worst day {r['day_worst']:>+8,.0f}  worst trade {r['worst_trade']:+.1f}%  drawdown {r['dd']:>+9,.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
