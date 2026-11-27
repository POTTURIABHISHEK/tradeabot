"""Map where same-day returns are predictable BEFORE building any system: the 'gaps' in the intraday market.

For every stock-day (53 stocks, 2022-07..2026-10) the raw same-day return (gross, before costs) is split by one
condition at a time. A bucket counts as a GAP (a usable opportunity) only if, trading it in the direction the
tuning years (to 2023-12-31) favoured, it earns more than the cost hurdle (about 0.22% per trade) in BOTH the
tuning years and the untouched test years (2024+), with enough trades in each.

    python -m nse_agent.intraday_gaps
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .intraday_scan import SPLIT, load

HURDLE = 0.22          # % per trade: real charges on Rs 30,000 + 0.05% slippage each way
MIN_N = 150


def build(stocks: list[dict]) -> pd.DataFrame:
    rows = []
    for S in stocks:
        O, H, L, C = S["O"], S["H"], S["L"], S["C"]
        dts = S["dates"]
        n = len(dts)
        pc = S["pc"]
        ppc = np.r_[np.nan, pc[:-1]]
        d = pd.DataFrame({
            "sym": S["sym"], "date": dts,
            "gap": 100 * (O[:, 0] / pc - 1),
            "prev_ret": 100 * (pc / ppc - 1),
            "f30": 100 * (C[:, 1] / O[:, 0] - 1),
            "f60": 100 * (C[:, 3] / O[:, 0] - 1),
            "vrel": S["vrel"],
            "rng30": 100 * (np.maximum(H[:, :2].max(1) - L[:, :2].min(1), 0) / O[:, 0]),
            "atr_pct": 100 * S["atr"] / pc,
            "dow": dts.dayofweek,
            "r_open": 100 * (O[:, 24] / O[:, 0] - 1),          # 09:15 open -> 15:15 open
            "r_945": 100 * (O[:, 24] / O[:, 2] - 1),           # 09:45 open -> 15:15 open
            "r_1145": 100 * (O[:, 24] / O[:, 10] - 1),
            "r_1315": 100 * (O[:, 24] / O[:, 16] - 1),
        })
        for b in range(24):
            d[f"bar{b}"] = 100 * (O[:, b + 1] / O[:, b] - 1) if b < 24 else np.nan
        rows.append(d.iloc[20:])
    df = pd.concat(rows, ignore_index=True)
    df["rng30_atr"] = df["rng30"] / df["atr_pct"]
    df["f30_atr"] = df["f30"] / df["atr_pct"]
    df["gap_atr"] = df["gap"] / df["atr_pct"]
    df["tune"] = df["date"] < SPLIT
    return df


CONDITIONS = [       # (label, column, bucket edges, target return column)
    ("overnight gap %", "gap", [-99, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 99], "r_open"),
    ("overnight gap in ATR units", "gap_atr", [-99, -1.5, -1, -0.5, 0.5, 1, 1.5, 99], "r_open"),
    ("previous-day return %", "prev_ret", [-99, -4, -2, -1, 1, 2, 4, 99], "r_open"),
    ("first 30 min move %", "f30", [-99, -2, -1, -0.5, 0.5, 1, 2, 99], "r_945"),
    ("first 30 min move in ATR", "f30_atr", [-99, -1.5, -1, -0.5, 0.5, 1, 1.5, 99], "r_945"),
    ("first 60 min move %", "f60", [-99, -2, -1, -0.5, 0.5, 1, 2, 99], "r_1145"),
    ("first-30-min volume vs 20-day avg", "vrel", [0, 0.5, 1, 1.5, 2, 3, 99], "r_945"),
    ("first-30-min range / ATR", "rng30_atr", [0, 0.2, 0.35, 0.5, 0.75, 99], "r_945"),
    ("day of week (0=Mon)", "dow", [-1, 0, 1, 2, 3, 4], "r_open"),
]


def main() -> int:
    stocks = load(Path("market_data"))
    df = build(stocks)
    print(f"{len(stocks)} stocks, {len(df):,} stock-days. All figures = gross same-day return %, before costs (hurdle {HURDLE}%).\n")
    tdf, edf = df[df.tune], df[~df.tune]
    print("TIME OF DAY: mean 15-minute bar return % (tuning | test) -- is there a drift at a certain hour?")
    for b in range(24):
        h, m = divmod(9 * 60 + 15 + 15 * b, 60)
        a, c = tdf[f"bar{b}"].mean(), edf[f"bar{b}"].mean()
        print(f"  {h}:{m:02d}  {a:+.3f} | {c:+.3f}")
    gaps = []
    for label, col, edges, tgt in CONDITIONS:
        b = pd.cut(df[col], edges, right=False)
        print(f"\n{label}  (target: {tgt})")
        print(f"  {'bucket':>16s}{'n tune':>8s}{'mean':>8s}{'n test':>8s}{'mean':>8s}{'edge long/short?':>20s}")
        for iv in b.cat.categories:
            m = b == iv
            a, c = df[m & df.tune][tgt].dropna(), df[m & ~df.tune][tgt].dropna()
            if len(a) < 30 or len(c) < 30:
                continue
            side = "long" if a.mean() > 0 else "short"
            net_a, net_c = (abs(a.mean()) - HURDLE), (np.sign(a.mean()) * c.mean() - HURDLE)
            flag = ""
            if len(a) >= MIN_N and len(c) >= MIN_N and net_a > 0 and net_c > 0:
                flag = f"GAP {side}"
                gaps.append((label, str(iv), side, len(a), a.mean(), len(c), c.mean()))
            print(f"  {str(iv):>16s}{len(a):>8d}{a.mean():>+8.3f}{len(c):>8d}{c.mean():>+8.3f}{flag:>20s}")
    print("\nPER STOCK: 5 stocks with the largest same-day drift in tuning years, and what they did in the test years")
    g = df.groupby("sym").apply(lambda x: pd.Series({"tune": x[x.tune].r_open.mean(), "test": x[~x.tune].r_open.mean(), "n": len(x)}))
    for s, r in g.reindex(g.tune.abs().sort_values(ascending=False).index).head(5).iterrows():
        print(f"  {s:12s} tune {r.tune:+.3f}%  test {r.test:+.3f}%  ({int(r.n)} days)")
    print(f"\n=== GAPS: buckets earning more than {HURDLE}% per trade in BOTH periods (n >= {MIN_N} each) ===")
    if not gaps:
        print("  none")
    for g_ in gaps:
        print(f"  {g_[0]:36s} {g_[1]:>18s}  go {g_[2]:5s} tune {g_[4]:+.3f}% (n={g_[3]})  test {g_[6]:+.3f}% (n={g_[5]})")
    print(f"\nBuckets examined overall: {sum(len(c[2]) - 1 for c in CONDITIONS)}. By chance alone a few can pass; treat any GAP as a lead to test, not a result.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
