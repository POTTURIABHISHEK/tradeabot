"""Test a batch of ideas for improving the gap system, each on the same footing: choose by 2016-21, read 2022-26 once, also harsh costs.

    python -m nse_agent.gap_ideas

Base = System F: gaps 4-20%, the 5 biggest a day, money per trade grows with gap size (half to double of Rs 12,000, never more than the account).
Ideas (each came from an earlier finding, nothing is searched blindly):
  1  more, smaller trades: 8 or 10 a day
  2  rank by gap relative to the stock's normal daily range (gap / ATR) instead of gap size
  3  crash-day boost: double the money on BUYS when the whole market opens more than 3.6% down
  4  profit target: take profit once the stock has retraced 50% / 75% / 100% of the gap (a limit order; assumed filled if the day's range reached it)
  5  skip price-limit-locked stocks: gaps within 0.15% of 5%, 10% or 20% (knowable at the open) free the slot for the next gap
  6  short side only gets a minimum gap of 5.5% (the weak slice) while buys keep 4%
Read-only research.
"""
from __future__ import annotations
import sys
import numpy as np, pandas as pd
from . import gap_tune as GT, gapdown_opt as G

S0, SPL, REC, END = pd.Timestamp("2016-01-01"), pd.Timestamp("2022-01-01"), pd.Timestamp("2023-01-01"), pd.Timestamp("2100-01-01")


def run(T, n=5, rank="ga", boost=False, target=None, skip_lock=False, short_min=0.04, extra=0.0):
    d = T[(T.ga >= 0.04) & (T.ga < 0.20)]
    d = d[~(d.short & (d.ga < short_min))]
    if skip_lock:
        lock = (d.ga.sub(0.05).abs() < 0.0015) | (d.ga.sub(0.10).abs() < 0.0015) | (d.ga.sub(0.20).abs() < 0.0015)
        d = d[~lock]
    d = d.assign(score=d.ga if rank == "ga" else d.ga / d.atr.replace(0, np.nan)).dropna(subset=["score"])
    d = d.sort_values(["date", "score"], ascending=[True, False]).groupby("date").head(n).copy()
    cost = T.attrs["cost"]
    gross = d.raw + cost                                              # result before costs, exit at the close
    if target is not None:
        move = target * d.ga
        gross = np.where(d.fav >= move, move, gross)
    net = gross - cost - extra
    unit = GT.CAP / n
    size = unit * np.clip((d.ga / 0.06), 0.5, 2.0)
    if boost:
        size = np.where((~d.short) & (d.mkt_gap < -0.0363), size * 2, size)
    size = pd.Series(size, index=d.index)
    size = size * np.minimum(1.0, GT.CAP / size.groupby(d.date).transform("sum"))
    d["rs"] = net * size
    return d


def main() -> int:
    T = GT.build()
    T.attrs["cost"] = G.charges_pct(20_000) + 0.003
    T["ga"] = T.gap.abs()
    print(f"{'idea':56s} | train %/mo | TEST %/mo 2023-26 harsh | worst  losing  maxDD")
    rows = [("F  base: money grows with gap size, 5 a day", {}),
            ("1a 8 trades a day", dict(n=8)), ("1b 10 trades a day", dict(n=10)),
            ("2  rank by gap / ATR", dict(rank="atr")),
            ("3  crash-day boost on buys", dict(boost=True)),
            ("4a profit target at 50% of the gap", dict(target=0.5)), ("4b profit target at 75% of the gap", dict(target=0.75)),
            ("4c profit target at 100% of the gap", dict(target=1.0)),
            ("5  skip price-limit-locked gaps", dict(skip_lock=True)),
            ("6  shorts need a 5.5% gap", dict(short_min=0.055))]
    res = []
    for lab, kw in rows:
        d, dh = run(T, **kw), run(T, extra=0.004, **kw)
        a, b, r, h = GT.stats(d, S0, SPL), GT.stats(d, SPL, END), GT.stats(d, REC, END), GT.stats(dh, SPL, END)
        res.append((lab, a["month"], b["month"]))
        print(f"{lab:56s} | {a['month']:+9.1f} | {b['month']:+8.1f} {r['month']:+7.1f} {h['month']:+6.1f} | {b['worst']:+6.1f} {b['lose']:5.0f}% {b['dd']:+6.0f}", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
