"""Take the two stock 'drift' strategies apart (post-news up-moves, near-52-week-highs), against the MARKET, and keep only parts that work in both halves.

    python -m nse_agent.component_swing

Every trade buys at the next open and sells 20 days later at the close (F&O stocks only; cost 0.4% round trip). Because most stocks rose over the years, each
result is shown as EXCESS OVER THE MARKET (the average F&O stock on the same days). A slice is ROBUST only if its excess, after costs, is positive in
both 2016-21 and 2022-26 with 100+ events each. Then a combined rule is built from 2016-21 only (greedy, at most 3 filters, 300+ train events), and reported on
2022-26. Output also saved: output/swing_events.csv. Read-only research.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
from . import bhav_panel

SPL = pd.Timestamp("2022-01-01")
H, COST = 20, 0.004


def main() -> int:
    root = Path("market_data")
    P = bhav_panel.build(root)
    cf, of = P["cf"], P["of"]
    df = bhav_panel.load_raw(root)
    val = df.pivot(index="date", columns="symbol", values="value").sort_index().reindex(index=cf.index, columns=cf.columns)
    del df
    fo = set(pd.read_csv("market_data/fo/stock_options_entries.csv", usecols=["symbol"]).symbol.unique()) & set(cf.columns)
    cols = sorted(fo)
    C, O, V = cf[cols], of[cols], val[cols]
    n5 = pd.read_csv("market_data/daily_index/NIFTY500.csv", parse_dates=["datetime"], index_col="datetime").sort_index()["close"]
    n5 = n5[~n5.index.duplicated()].reindex(C.index).ffill()
    mkt_up = (n5 > n5.rolling(200, min_periods=150).mean()).astype(int)
    fwd = C.shift(-H) / O.shift(-1) - 1
    mkt = fwd.mean(axis=1)
    turn20 = V.rolling(20, min_periods=15).mean().shift(1)
    r1 = C / C.shift(1) - 1
    ma200 = C.rolling(200, min_periods=150).mean().shift(1)
    ret60 = C.shift(1) / C.shift(61) - 1
    hi252 = C.rolling(252, min_periods=150).max()
    prox = C / hi252
    volx = V / turn20
    rows = []
    for kind, cond in (("POST-NEWS UP-MOVE", (r1 >= 0.05) & (r1 < 0.25) & (volx >= 3) & (turn20 >= 1e7)),
                       ("NEW 52-WEEK-HIGH ENTRY", (prox >= 0.98) & (prox.shift(1) < 0.98) & (turn20 >= 1e7))):
        ok = cond & fwd.notna() & O.shift(-1).notna()
        tt, ii = np.nonzero(ok.to_numpy())
        d = C.index[tt]
        e = pd.DataFrame({"kind": kind, "date": d, "sym": np.array(cols)[ii], "r": fwd.to_numpy()[tt, ii], "mkt": mkt.reindex(d).to_numpy(),
                          "move": r1.to_numpy()[tt, ii], "volx": volx.to_numpy()[tt, ii], "trend": (C.to_numpy()[tt, ii] > ma200.to_numpy()[tt, ii]).astype(int),
                          "ret60": ret60.to_numpy()[tt, ii], "prox": prox.to_numpy()[tt, ii], "price": C.to_numpy()[tt, ii], "mkt_up": mkt_up.reindex(d).to_numpy()})
        rows.append(e)
    E = pd.concat(rows, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    E["ex"] = E.r - E.mkt
    md = E.date.dt.month * 100 + E.date.dt.day
    E["season"] = (((md >= 115) & (md <= 220)) | ((md >= 415) & (md <= 525)) | ((md >= 715) & (md <= 820)) | ((md >= 1015) & (md <= 1120))).astype(int)
    E.to_csv("output/swing_events.csv", index=False)
    feats = ["move", "volx", "ret60", "price", "trend", "season", "mkt_up"]
    for kind, g in E.groupby("kind"):
        a0, b0 = g[g.date < SPL], g[g.date >= SPL]
        print(f"\n== {kind}: {len(g):,} events (train {len(a0):,}, test {len(b0):,}); excess over market after costs: train {100 * (a0.ex.mean() - COST):+.2f}%, test {100 * (b0.ex.mean() - COST):+.2f}%")
        robust, cells = [], []
        for f in feats:
            if f in ("trend", "season", "mkt_up"):
                g = g.assign(**{f + "_b": g[f].astype(int)}); cuts = None
            else:
                x = g[g.date < SPL][f].dropna()
                if len(x) < 100:
                    continue
                cuts = np.unique(np.quantile(x, [0, .25, .5, .75, 1])); cuts[0], cuts[-1] = -np.inf, np.inf
                g = g.assign(**{f + "_b": np.clip(np.digitize(g[f].fillna(x.median()), cuts[1:-1]), 0, len(cuts) - 2)})
            for b, s in g.groupby(f + "_b"):
                a, c = s[s.date < SPL], s[s.date >= SPL]
                if len(a) < 100 or len(c) < 100:
                    continue
                lab = f"{f}={b}" if cuts is None else f"{f} {('<' if cuts[b] == -np.inf else f'{cuts[b]:.3g}')}..{('+' if cuts[b + 1] == np.inf else f'{cuts[b + 1]:.3g}')}"
                ok = (a.ex.mean() - COST > 0) and (c.ex.mean() - COST > 0)
                cells.append((f, b, a.ex.mean() - COST, c.ex.mean() - COST, len(a), len(c)))
                if ok:
                    robust.append(lab)
                print(f"   {lab:30s} train n={len(a):4d} {100 * (a.ex.mean() - COST):+6.2f}% | test n={len(c):4d} {100 * (c.ex.mean() - COST):+6.2f}%  {'ROBUST' if ok else ''}")
        print(f"   slices {len(cells)}, robust in both halves: {len(robust)} {robust}")
        # greedy keep-slices built from training years only
        cur = g.copy()
        chosen = []
        for _ in range(3):
            best = None
            for f, b, *_ in cells:
                if f + "_b" not in cur: continue
                s = cur[cur[f + "_b"] == b]
                tr = s[s.date < SPL]
                if len(tr) < 300: continue
                m = tr.ex.mean()
                if best is None or m > best[0]:
                    best = (m, f, b, s)
            if not best or best[0] - COST <= (cur[cur.date < SPL].ex.mean() - COST) * 1.0 + 0.001:
                break
            chosen.append((best[1], best[2])); cur = best[3]
        a, c = cur[cur.date < SPL], cur[cur.date >= SPL]
        print(f"   combined rule from 2016-21 only: {chosen}  ->  train n={len(a)} excess {100 * (a.ex.mean() - COST):+.2f}% | TEST n={len(c)} excess {100 * (c.ex.mean() - COST):+.2f}%, raw return {100 * (c.r.mean() - COST):+.2f}%, win vs market {100 * (c.ex > 0).mean():.0f}%")
    return 0

if __name__ == "__main__":
    sys.exit(main())
