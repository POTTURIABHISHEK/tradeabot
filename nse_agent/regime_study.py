"""Which kind of market is it now, and how did the gap system do in that kind of market over 10 years?

    python -m nse_agent.regime_study

Step 1 (heavy, once): replays the gap system on the 10-year daily data (long: gap down 4-12%, short: gap up 4-12%; the 3 biggest
gaps a day, Rs 20,000 each, open to 15:15, costs + slippage) and saves every trade to output/regime_trades.csv.
Step 2 (light): labels every day by what the market looked like the evening before (trend vs the 200-day average,
volatility from India VIX, distance below the 12-month high), then reports average net return per trade in each state,
split into 2016-2021 and 2022-2026 so a state only counts if it worked in BOTH halves. Ends with today's state.
Uses only information known before the open. Read-only; sends no orders.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import gapdown_opt as G

TRADES = Path("output") / "regime_trades.csv"
SIZE, N = 20_000.0, 3


def replay() -> pd.DataFrame:
    G.CAP = SIZE * N
    D = G.load()
    gap, O, C, dates = D["gap"], D["O"], D["C"], D["dates"]
    cost = G.charges_pct(SIZE) + 2 * 0.0015
    rows = []
    for side, lo, hi in (("LONG", -0.12, -0.04), ("SHORT", 0.04, 0.12)):
        cand = D["liq"] & (gap >= lo) & (gap < hi)
        for t in range(len(dates)):
            idx = np.flatnonzero(cand[t])
            if not len(idx):
                continue
            order = np.argsort(gap[t, idx]) if side == "LONG" else np.argsort(-gap[t, idx])
            for i in idx[order][:N]:
                o, c = O[t, i], C[t, i]
                if not (o > 0 and np.isfinite(c)):
                    continue
                r = (c / o - 1) if side == "LONG" else -(c / o - 1)
                rows.append((dates[t], side, float(gap[t, i]), float(r - cost)))
    del D
    return pd.DataFrame(rows, columns=["date", "side", "gap", "net"])


def market_states(root: Path = Path("market_data")) -> pd.DataFrame:
    def read(n):
        d = pd.read_csv(root / "daily_index" / f"{n}.csv", parse_dates=["datetime"], index_col="datetime").sort_index()
        return d[~d.index.duplicated()]
    n5, vix = read("NIFTY500")["close"], read("INDIA_VIX")["close"]
    s = pd.DataFrame({"px": n5}).join(vix.rename("vix"), how="left")
    s["vix"] = s["vix"].ffill()
    ma200 = s["px"].rolling(200, min_periods=150).mean()
    hi252 = s["px"].rolling(252, min_periods=150).max()
    s["above200"] = s["px"] > ma200
    s["dist200"] = s["px"] / ma200 - 1
    s["dd12m"] = s["px"] / hi252 - 1
    s["ret20"] = s["px"] / s["px"].shift(20) - 1
    vmed = s["vix"].rolling(252, min_periods=120).median()
    s["vixhi"] = s["vix"] > vmed * 1.15
    s["trend"] = np.where(s["dist200"] > 0.03, "UP", np.where(s["dist200"] < -0.03, "DOWN", "FLAT"))
    s["vol"] = np.where(s["vixhi"], "HIGH-VOL", "CALM")
    s["stress"] = np.where(s["dd12m"] < -0.10, "DEEP-DIP", "NEAR-HIGH")
    return s


def report(tr: pd.DataFrame, st: pd.DataFrame) -> list[str]:
    known = st[["trend", "vol", "stress"]].shift(1)                 # yesterday evening's view: known before the open
    tr = tr.join(known, on="date").dropna(subset=["trend"])
    tr["half"] = np.where(tr["date"] < "2022-01-01", "2016-21", "2022-26")
    out = []
    for side in ("LONG", "SHORT"):
        t = tr[tr.side == side]
        out += ["", f"== {side} ({'buy gap-downs' if side == 'LONG' else 'short gap-ups'}), all {len(t)} trades: average net {100 * t.net.mean():+.2f}%, win {100 * (t.net > 0).mean():.0f}% =="]
        for col in ("trend", "vol", "stress"):
            for key, g in t.groupby(col):
                a, b = g[g.half == "2016-21"], g[g.half == "2022-26"]
                ok = "WORKED BOTH HALVES" if (len(a) >= 30 and len(b) >= 30 and a.net.mean() > 0 and b.net.mean() > 0) else \
                     "failed a half" if len(a) >= 30 and len(b) >= 30 else "too few trades"
                out.append(f"  {col:6s} {key:10s} n={len(g):5d}  avg {100 * g.net.mean():+.2f}%  win {100 * (g.net > 0).mean():.0f}%   "
                           f"2016-21 {100 * a.net.mean():+.2f}% (n={len(a)})  2022-26 {100 * b.net.mean():+.2f}% (n={len(b)})  {ok}")
        out.append("  -- combined states --")
        for (a1, a2), g in t.groupby(["trend", "vol"]):
            h1, h2 = g[g.half == "2016-21"], g[g.half == "2022-26"]
            out.append(f"  {a1:5s}+{a2:9s} n={len(g):5d}  avg {100 * g.net.mean():+.2f}%  2016-21 {100 * h1.net.mean() if len(h1) else float('nan'):+.2f}% (n={len(h1)})"
                       f"  2022-26 {100 * h2.net.mean() if len(h2) else float('nan'):+.2f}% (n={len(h2)})")
    return out


def main() -> int:
    if TRADES.exists() and "--redo" not in sys.argv:
        tr = pd.read_csv(TRADES, parse_dates=["date"])
    else:
        print("replaying 10 years of gap trades (a few minutes, needs ~1 GB free memory)...", flush=True)
        tr = replay()
        tr.to_csv(TRADES, index=False)
    st = market_states()
    for line in report(tr, st):
        print(line)
    now = st.iloc[-1]
    print(f"\nTODAY'S STATE (as of {st.index[-1].date()}): trend {now.trend} (index {100 * now.dist200:+.1f}% vs its 200-day average), "
          f"volatility {now.vol} (India VIX {now.vix:.1f}), {now.stress} ({100 * now.dd12m:+.1f}% from the 12-month high)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
