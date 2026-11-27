"""NIFTY gap days traded with weekly options (open to close), fade and follow, on NSE end-of-day option prices.

    python -m nse_agent.options_gap_index

On a day the index opens at least X% away from yesterday's close: FADE = buy the at-the-money weekly put after a gap up / call after a gap down;
FOLLOW = the opposite. Buy at the option's OPEN, sell at its CLOSE (the daily file's own open and close). The strike is the one nearest the
index open and the expiry the nearest weekly with at least 2 days left. Cost: 1.5 index points slippage each way plus Rs 50 per leg. The first
price of the day in a thinly traded option can be unrepresentative, so treat the result as an upper bound. Read-only research.
"""
import sys
import numpy as np, pandas as pd
from nse_agent.options_bt import FO, LOT, FEE_PER_LEG
SLIP = 1.5

def main():
    parts = []
    for ch in pd.read_csv(FO, parse_dates=["date", "expiry"], chunksize=300_000):
        parts.append(ch[(ch.symbol == "NIFTY") & ((ch.expiry - ch.date).dt.days <= 10)])
    o = pd.concat(parts, ignore_index=True)
    idx = pd.read_csv("market_data/daily_index/NIFTY.csv", parse_dates=["datetime"], index_col="datetime").sort_index()
    idx = idx[~idx.index.duplicated()]
    idx["gap"] = idx.open / idx.close.shift(1) - 1
    rows = []
    for d, r in idx[idx.index >= "2022-01-03"].iterrows():
        day = o[o.date == d]
        if day.empty:
            continue
        ex = sorted(e for e in day.expiry.unique() if (e - d).days >= 2)
        if not ex:
            continue
        e = ex[0]
        sub = day[day.expiry == e]
        k = sub.strike.iloc[(sub.strike - r.open).abs().argsort().iloc[0]]
        for typ in ("CE", "PE"):
            c = sub[(sub.strike == k) & (sub.type == typ)]
            if c.empty or c.open.iloc[0] <= 0 or c.close.iloc[0] <= 0 or c.volume.iloc[0] <= 0:
                continue
            rows.append(dict(date=d, gap=r.gap, typ=typ, buy=c.open.iloc[0] + SLIP, sell=c.close.iloc[0] - SLIP, prem=c.open.iloc[0], oc=r.close / r.open - 1))
    t = pd.DataFrame(rows)
    t["pnl_rs"] = (t.sell - t.buy) * LOT - 2 * FEE_PER_LEG
    t["ret"] = t.pnl_rs / (t.buy * LOT)
    print(f"index gap days with usable ATM options: {t.date.nunique()} of {len(idx[idx.index >= '2022-01-03'])}")
    for thr in (0.003, 0.005, 0.0075, 0.01):
        for name, rule in (("FADE", lambda g: (g.gap > 0) & (g.typ == "PE") | (g.gap < 0) & (g.typ == "CE")),
                           ("FOLLOW", lambda g: (g.gap > 0) & (g.typ == "CE") | (g.gap < 0) & (g.typ == "PE"))):
            g = t[(t.gap.abs() >= thr)]
            g = g[rule(g)]
            if len(g) < 5:
                continue
            by = g.groupby(g.date.dt.year).pnl_rs.sum()
            print(f"gap >= {thr:.2%} {name:6s}: {len(g):3d} trades | winners {100*(g.pnl_rs>0).mean():3.0f}% | avg Rs {g.pnl_rs.mean():+7,.0f} per lot | avg return on premium {100*g.ret.mean():+6.1f}% | total Rs {g.pnl_rs.sum():+9,.0f} | "
                  + " ".join(f"{y}:{v:+,.0f}" for y, v in by.items()))
if __name__ == "__main__":
    main()
