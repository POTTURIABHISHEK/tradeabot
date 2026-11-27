"""Intraday gap fade upgrade study (research only). Base = System E/F rules; each idea chosen on 2016-21, read once on 2022-26, and with harsh costs.

    python -m nse_agent.gap_upgrade

Ideas: stops (fixed %, or a multiple of the stock's normal range), skip stocks too expensive for one trade's money, a gap-size cap, a market-wide-gap filter, trade count.
A stop is assumed hit if the day's worst move against us reached it (stop first when both stop and close are possible), filled at the stop + 0.1%.
"""
from __future__ import annotations
import sys
import numpy as np, pandas as pd
from . import gap_tune as GT, gapdown_opt as G

S0, SPL, REC, END = pd.Timestamp("2016-01-01"), pd.Timestamp("2022-01-01"), pd.Timestamp("2023-01-01"), pd.Timestamp("2100-01-01")


def run(T, n=5, hi=0.20, stop=None, atr_k=None, max_price_frac=None, mkt_skip=None, extra=0.0, sized=True):
    d = T[(T.ga >= 0.04) & (T.ga < hi)]
    if max_price_frac:                                   # one share must fit inside the trade's money (unit = CAP/n)
        d = d[d.price <= GT.CAP / n * max_price_frac]
    if mkt_skip:                                         # skip fading in the direction of a big whole-market gap
        d = d[~((d.short & (d.mkt_gap > mkt_skip)) | (~d.short & (d.mkt_gap < -mkt_skip)))]
    d = d.sort_values(["date", "ga"], ascending=[True, False]).groupby("date").head(n).copy()
    cost = T.attrs["cost"]
    net = d.raw.to_numpy() - extra
    s = None
    if stop is not None:
        s = pd.Series(stop, index=d.index)
    if atr_k is not None:
        s = (d.atr * atr_k).clip(0.02, 0.15) if s is None else s
    if s is not None:
        hit = d.adv >= s
        net = np.where(hit, -s - 0.001 - cost - extra, net)
    unit = GT.CAP / n
    size = unit * np.clip(d.ga / 0.06, 0.5, 2.0) if sized else pd.Series(unit, index=d.index)
    size = size * np.minimum(1.0, GT.CAP / size.groupby(d.date).transform("sum"))
    d["rs"] = net * size
    return d


def main() -> int:
    T = GT.build()
    T.attrs["cost"] = G.charges_pct(20_000) + 0.003
    T["ga"] = T.gap.abs()
    rows = [("E-like base: 5/day, 4-20%, no stop", dict(sized=False)),
            ("F base: size grows with gap", {}),
            ("skip stocks dearer than the unit", dict(max_price_frac=1.0, sized=False)),
            ("stop 5%", dict(stop=0.05, sized=False)), ("stop 7%", dict(stop=0.07, sized=False)),
            ("stop 10%", dict(stop=0.10, sized=False)), ("stop 15%", dict(stop=0.15, sized=False)),
            ("stop 1.5 x ATR", dict(atr_k=1.5, sized=False)), ("stop 2 x ATR", dict(atr_k=2, sized=False)), ("stop 3 x ATR", dict(atr_k=3, sized=False)),
            ("gap cap 15%", dict(hi=0.15, sized=False)), ("gap cap 12%", dict(hi=0.12, sized=False)),
            ("skip fading a big market gap (2%)", dict(mkt_skip=0.02, sized=False)),
            ("8 trades/day", dict(n=8, sized=False)), ("3 trades/day", dict(n=3, sized=False)),
            ("combo: skip dear + stop 10%", dict(max_price_frac=1.0, stop=0.10, sized=False)),
            ("combo: skip dear + stop 3xATR", dict(max_price_frac=1.0, atr_k=3, sized=False)),
            ("combo: skip dear + 8/day", dict(max_price_frac=1.0, n=8, sized=False))]
    print(f"{'idea':40s}| train %/mo | TEST %/mo 2023-26 harsh | worst  losing  maxDD")
    for lab, kw in rows:
        d, dh = run(T, **kw), run(T, extra=0.004, **kw)
        a, b, r, h = GT.stats(d, S0, SPL), GT.stats(d, SPL, END), GT.stats(d, REC, END), GT.stats(dh, SPL, END)
        print(f"{lab:40s}| {a['month']:+9.1f} | {b['month']:+8.1f} {r['month']:+7.1f} {h['month']:+6.1f} | {b['worst']:+6.1f} {b['lose']:5.0f}% {b['dd']:+6.0f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
