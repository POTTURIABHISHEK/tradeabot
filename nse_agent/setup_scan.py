"""Scan for open-to-close setups whose direction is more predictable than a coin flip, with an honest out-of-sample check.

    python -m nse_agent.setup_scan

Every stock-day since 2016 (liquid stocks): features known BEFORE the open (gap, market gap, prior-day move/range/close position,
5- and 20-day returns, distance from the 20-day average, trend flag, gap vs market, gap in ATRs). Each feature is cut into quintiles on
2016-2021 only. Every single and pair of features is a 'cell'; for each cell and each side (buy at the open / short at the open, exit at the
close) we keep cells that look good in 2016-2021 (>=400 trades, >=56% winners, >=0.3% net per trade after costs), then look at them ONCE in
2022-2026, which was not used to pick them. The count of cells tried, and how many of the picks held up, is printed so luck is visible.
Read-only research; no orders.
"""
from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd

from . import gapdown_opt as G

SPLIT = pd.Timestamp("2022-01-01")


def build():
    G.CAP = 60_000.0
    D = G.load()
    O, C, H, L, gap = D["O"], D["C"], D["H"], D["L"], D["gap"]
    dates = D["dates"]
    cd = pd.DataFrame(C)
    sh = lambda a, k: np.vstack([np.full((k, a.shape[1]), np.nan), a[:-k]])
    c1, c2, c6, c21 = sh(C, 1), sh(C, 2), sh(C, 6), sh(C, 21)
    h1, l1 = sh(H.astype(float), 1), sh(L.astype(float), 1)
    ma20 = cd.rolling(20, min_periods=15).mean().shift(1).to_numpy()
    tr = np.nanmax(np.stack([H - L, np.abs(H - sh(C, 1)), np.abs(L - sh(C, 1))]), axis=0) / sh(C, 1)
    atr = pd.DataFrame(tr).rolling(14, min_periods=10).mean().shift(1).to_numpy()
    mg = np.repeat(np.nan_to_num(D["mgap"])[:, None], C.shape[1], axis=1)
    feats = {
        "gap": gap, "mkt_gap": mg, "gap_vs_mkt": gap - mg, "prev_ret": c1 / c2 - 1,
        "prev_range": (h1 - l1) / c1, "prev_closepos": (c1 - l1) / np.where(h1 - l1 > 0, h1 - l1, np.nan),
        "ret5": c1 / c6 - 1, "ret20": c1 / c21 - 1, "dist20": c1 / ma20 - 1, "trend": D["trend"].astype(float),
        "gap_atr": gap / atr,
    }
    ok = D["liq"] & (O > 0) & np.isfinite(C) & np.isfinite(gap)
    tt, ii = np.nonzero(ok)
    X = pd.DataFrame({k: v[tt, ii] for k, v in feats.items()})
    X["date"] = np.asarray(dates)[tt]
    X["oc"] = (C[tt, ii] / O[tt, ii] - 1)
    return X.replace([np.inf, -np.inf], np.nan).dropna()


def main() -> int:
    X = build()
    cost = G.charges_pct(20_000) + 0.003
    tr, te = X[X.date < SPLIT].copy(), X[X.date >= SPLIT].copy()
    names = [c for c in X.columns if c not in ("date", "oc")]
    print(f"stock-days: train {len(tr):,} (2016-21), test {len(te):,} (2022-26); cost per trade {100 * cost:.2f}%")
    bins = {}
    for f in names:
        if f == "trend":
            bins[f] = None
            for d in (tr, te):
                d[f + "_b"] = d[f].astype(int)
            continue
        edges = np.unique(np.quantile(tr[f], np.linspace(0, 1, 6)))
        edges[0], edges[-1] = -np.inf, np.inf
        bins[f] = edges
        for d in (tr, te):
            d[f + "_b"] = np.clip(np.digitize(d[f], edges[1:-1]), 0, len(edges) - 2)
    base_tr = {s: (np.mean((sg * tr.oc - cost) > 0), np.mean(sg * tr.oc - cost)) for s, sg in (("BUY", 1), ("SHORT", -1))}
    print("baseline (every stock-day, train): BUY winners %.1f%% avg net %+.2f%% | SHORT winners %.1f%% avg net %+.2f%%" %
          (100 * base_tr["BUY"][0], 100 * base_tr["BUY"][1], 100 * base_tr["SHORT"][0], 100 * base_tr["SHORT"][1]))
    cells = [(f,) for f in names] + list(itertools.combinations(names, 2))
    tried, picks = 0, []
    for combo in cells:
        gtr = tr.groupby([c + "_b" for c in combo])
        gte = te.groupby([c + "_b" for c in combo])
        a = gtr.oc.agg(["size", "mean"]).join(gtr.oc.apply(lambda s: (s > 0).mean()).rename("up"), how="left")
        b = gte.oc.agg(["size", "mean"]).join(gte.oc.apply(lambda s: (s > 0).mean()).rename("up"), how="left")
        for key, r in a.iterrows():
            if r["size"] < 400:
                continue
            for side, sg in (("BUY", 1), ("SHORT", -1)):
                tried += 1
                win = r["up"] if sg > 0 else 1 - r["up"]
                net = sg * r["mean"] - cost
                if win >= float(__import__("os").environ.get("SCAN_WIN", "0.56")) and net >= float(__import__("os").environ.get("SCAN_NET", "0.003")):
                    t = b.loc[key] if key in b.index else None
                    if t is None or t["size"] < 150:
                        continue
                    twin = t["up"] if sg > 0 else 1 - t["up"]
                    tnet = sg * t["mean"] - cost
                    picks.append((combo, key, side, int(r["size"]), win, net, int(t["size"]), twin, tnet))
    held = [p for p in picks if p[8] > 0 and p[7] >= 0.53]
    print(f"cells tried {tried:,}; passed the 2016-21 filter {len(picks)}; of those, still profitable in 2022-26 with >=53% winners: {len(held)}")
    if picks:
        print(f"average 2022-26 net per trade over ALL {len(picks)} picks: {100 * np.mean([p[8] for p in picks]):+.2f}%  (what you would get by acting on the 2016-21 winners)")
    held.sort(key=lambda p: -p[8])
    print("\nbest survivors (train -> test): side | features | train n, winners, net | test n, winners, net")
    for combo, key, side, n1, w1, a1, n2, w2, a2 in held[:15]:
        k = key if isinstance(key, tuple) else (key,)
        label = ", ".join(f"{c} q{int(q) + 1}" for c, q in zip(combo, k))
        print(f"  {side:5s} | {label:46s} | {n1:5d} {100 * w1:4.0f}% {100 * a1:+.2f}% | {n2:5d} {100 * w2:4.0f}% {100 * a2:+.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
