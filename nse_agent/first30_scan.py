"""Does the first 30 minutes of a stock's day predict the rest of the day, after costs?

    python -m nse_agent.first30_scan

Data: the 15-minute candles in market_data/deep (about 200 liquid stocks, July 2022 to Oct 2026). For each stock-day we look at the
candles 09:15 and 09:30 (the first 30 minutes), then trade from the OPEN of the 09:45 candle to the close of the 15:00 candle (15:15), long or
short, so nothing in the signal comes from after the entry. Cost per round trip is 0.45% (charges + slippage, the same figure as the daily-bar tests).

Part 1: four simple rules written down BEFORE looking (continue the opening move, or fade it, at three sizes, plus a volume condition).
Part 2: a scan of every single and pair of 7 features cut into quintiles on 2022-07..2024-06, looking once at 2024-07..2026-10.
Both parts show the first half (picked/seen) and the second half (not used to pick). Read-only; no orders.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEEP = Path("market_data") / "deep"
SPLIT = pd.Timestamp("2024-07-01")
COST = 0.0045


def one_stock(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, parse_dates=["datetime"])
    d = d[(d.volume >= 0)].copy()
    d["date"] = d["datetime"].dt.normalize()
    d["t"] = d["datetime"].dt.strftime("%H:%M")
    d = d[(d.t >= "09:15") & (d.t <= "15:15")]
    g = lambda t, col: d[d.t == t].set_index("date")[col]
    out = pd.DataFrame({
        "O": g("09:15", "open"), "c15": g("09:15", "close"), "c30": g("09:30", "close"),
        "hi": pd.concat([g("09:15", "high"), g("09:30", "high")], axis=1).max(axis=1, skipna=False),
        "lo": pd.concat([g("09:15", "low"), g("09:30", "low")], axis=1).min(axis=1, skipna=False),
        "vol": g("09:15", "volume") + g("09:30", "volume"), "entry": g("09:45", "open"), "exit": g("15:00", "close"),
    })
    out["prevclose"] = d.groupby("date").close.last().shift(1)
    out["prevhi"] = d.groupby("date").high.max().shift(1)
    out["prevlo"] = d.groupby("date").low.min().shift(1)
    out["sym"] = path.stem
    return out.dropna().reset_index().rename(columns={"index": "date"})


def build() -> pd.DataFrame:
    parts = []
    for p in sorted(DEEP.glob("*.csv")):
        if p.stem in ("NIFTY",):
            continue
        try:
            parts.append(one_stock(p))
        except Exception:
            pass
    X = pd.concat(parts, ignore_index=True)
    X = X[(X.O > 20) & (X.entry > 0) & (X.exit > 0)]
    X["gap"] = X.O / X.prevclose - 1
    X["ret30"] = X.c30 / X.O - 1
    X["range30"] = (X.hi - X.lo) / X.O
    X["closepos"] = (X.c30 - X.lo) / (X.hi - X.lo).replace(0, np.nan)
    X["prev_range"] = (X.prevhi - X.prevlo) / X.prevclose
    X["volr"] = X.vol / X.groupby("sym").vol.transform(lambda s: s.shift(1).rolling(20, min_periods=10).mean())
    X["ret30_vs_range"] = X.ret30 / X.prev_range.replace(0, np.nan)
    X["aligned"] = np.sign(X.gap) * np.sign(X.ret30)
    X["fwd"] = X.exit / X.entry - 1                                          # long return from the 09:45 open to 15:15
    X = X.replace([np.inf, -np.inf], np.nan).dropna(subset=["gap", "ret30", "volr", "closepos", "fwd"])
    return X


def stats(sig: pd.Series, fwd: pd.Series) -> str:
    r = sig * fwd - COST
    r = r[sig != 0]
    if len(r) < 30:
        return f"n={len(r):6d} (too few)"
    return f"n={len(r):6d} right {100 * ((sig * fwd)[sig != 0] > 0).mean():4.0f}%  net {100 * r.mean():+.2f}%"


def main() -> int:
    X = build()
    tr, te = X[X.date < SPLIT].copy(), X[X.date >= SPLIT].copy()
    print(f"stock-days {len(X):,}: first half {len(tr):,} (2022-07..2024-06), second half {len(te):,} (2024-07..2026-10); {X.sym.nunique()} stocks; cost {100 * COST:.2f}%")
    print(f"baseline: buy every stock at 09:45 -> 15:15: average {100 * X.fwd.mean():+.2f}% before costs, up on {100 * (X.fwd > 0).mean():.0f}% of days\n")
    print("PART 1: simple rules written down in advance (continue = go the way of the first 30 minutes)")
    for q in (0.01, 0.02, 0.03):
        for name, sign in (("continue", 1), ("fade", -1)):
            sig = lambda d: sign * np.where(d.ret30 >= q, 1, np.where(d.ret30 <= -q, -1, 0))
            print(f"  {name:8s} when |first-30-min move| >= {q:.0%}: first half {stats(pd.Series(sig(tr), index=tr.index), tr.fwd)} | second half {stats(pd.Series(sig(te), index=te.index), te.fwd)}")
    for name, sign in (("continue", 1), ("fade", -1)):
        cond = lambda d: (d.volr >= 2) & (d.ret30.abs() >= 0.01) & (d.aligned > 0)
        sg = lambda d: sign * np.where(cond(d), np.sign(d.ret30), 0)
        print(f"  {name:8s} when volume >= 2x normal, move >= 1% and the same way as the gap: first half {stats(pd.Series(sg(tr), index=tr.index), tr.fwd)} | second half {stats(pd.Series(sg(te), index=te.index), te.fwd)}")

    print("\nPART 2: scan of single and pair-of-feature cells (quintiles from the first half)")
    names = ["gap", "ret30", "range30", "closepos", "volr", "prev_range", "ret30_vs_range"]
    for f in names:
        edges = np.unique(np.quantile(tr[f], np.linspace(0, 1, 6)))
        edges[0], edges[-1] = -np.inf, np.inf
        for d in (tr, te):
            d[f + "_b"] = np.clip(np.digitize(d[f], edges[1:-1]), 0, len(edges) - 2)
    picks, tried = [], 0
    for combo in [(f,) for f in names] + list(itertools.combinations(names, 2)):
        keys = [c + "_b" for c in combo]
        a = tr.groupby(keys).fwd.agg(["size", "mean"]).join(tr.groupby(keys).fwd.apply(lambda s: (s > 0).mean()).rename("up"))
        b = te.groupby(keys).fwd.agg(["size", "mean"]).join(te.groupby(keys).fwd.apply(lambda s: (s > 0).mean()).rename("up"))
        for key, r in a.iterrows():
            if r["size"] < 300:
                continue
            for side, sg in (("BUY", 1), ("SHORT", -1)):
                tried += 1
                net = sg * r["mean"] - COST
                right = r["up"] if sg > 0 else 1 - r["up"]
                if right >= 0.52 and net > 0:
                    t = b.loc[key] if key in b.index else None
                    if t is None or t["size"] < 100:
                        continue
                    picks.append((combo, key, side, int(r["size"]), right, net, int(t["size"]), t["up"] if sg > 0 else 1 - t["up"], sg * t["mean"] - COST))
    held = [p for p in picks if p[8] > 0]
    print(f"cells tried {tried:,}; looked good in the first half {len(picks)}; still net-positive in the second half {len(held)}")
    if picks:
        print(f"average second-half net per trade over ALL {len(picks)} first-half picks: {100 * np.mean([p[8] for p in picks]):+.2f}%")
    held.sort(key=lambda p: -p[8])
    print("best survivors: side | features | first half n, right, net | second half n, right, net")
    for combo, key, side, n1, w1, a1, n2, w2, a2 in held[:12]:
        k = key if isinstance(key, tuple) else (key,)
        print(f"  {side:5s} | {', '.join(f'{c} q{int(q) + 1}' for c, q in zip(combo, k)):44s} | {n1:5d} {100 * w1:4.0f}% {100 * a1:+.2f}% | {n2:5d} {100 * w2:4.0f}% {100 * a2:+.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
