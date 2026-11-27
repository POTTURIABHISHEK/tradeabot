"""Honest replay of System E for October 2026, one day at a time, using only what was knowable before each day's open.

    python -m nse_agent.october_replay [YYYYMM]

For each trading day: liquid universe = the 500 stocks with the biggest turnover on the PREVIOUS day (series EQ, open price at least Rs 20); gap =
today's open against NSE's own adjusted previous close; pick the 5 biggest gaps of 4% to under 20% (both directions); fade them (short a gap-up, buy a
gap-down) with Rs 12,000 each, entry at the open, exit at the day's close (the daily file has no 15:15 price, so the close is used), costs = charges +
0.3% slippage. Nothing about the day's high, low or close is used to choose trades, and stocks that ended locked at one price are NOT removed (they just
show whatever the result was). The rule (4-20%, 5 trades, no stop) was chosen on 2016-2021 data; October 2026 lies in the later years we also looked at.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
from . import gapdown_opt as G

RAW = Path("market_data/bhav/raw")
import os
CAP = float(os.environ.get("REPLAY_CAP", 60_000.0))
N = 5
PER = CAP / N


def day_file(f):
    d = pd.read_csv(f, usecols=["symbol", "series", "open", "high", "low", "close", "prevclose", "value"])
    return d[d.series == "EQ"].drop_duplicates("symbol").set_index("symbol")


def main() -> int:
    ym = sys.argv[1] if len(sys.argv) > 1 else "202610"
    files = sorted(RAW.glob("*.csv"))
    idx = {f.stem: f for f in files}
    stems = sorted(idx)
    cost = G.charges_pct(PER) + 0.003
    bal, rows, daily = CAP, [], []
    for s in [x for x in stems if x.startswith(ym)]:
        prev = stems[stems.index(s) - 1]
        d, p = day_file(idx[s]), day_file(idx[prev])
        liq = p.value.rank(ascending=False) <= 500
        top = d[d.index.isin(p.index[liq]) & (d.open >= 20) & (d.prevclose > 0)].copy()
        top["gap"] = top.open / top.prevclose - 1
        top = top[(top.gap.abs() >= 0.04) & (top.gap.abs() < 0.20)]
        top = top.reindex(top.gap.abs().sort_values(ascending=False).index).head(N)
        day_pnl = 0.0
        for sym, r in top.iterrows():
            short = r.gap > 0
            qty = max(1, int(PER // r.open))
            gross = -(r.close / r.open - 1) if short else (r.close / r.open - 1)
            net = gross - cost
            pnl = net * qty * r.open
            day_pnl += pnl
            rows.append(dict(date=f"{s[:4]}-{s[4:6]}-{s[6:]}", sym=sym, side="SHORT" if short else "BUY", gap=100 * r.gap, open=r.open, close=r.close, qty=qty,
                             net=100 * net, rs=pnl, locked=bool(r.high == r.low)))
        bal += day_pnl
        daily.append(dict(date=f"{s[:4]}-{s[4:6]}-{s[6:]}", trades=len(top), rs=day_pnl, balance=bal))
    T, Dd = pd.DataFrame(rows), pd.DataFrame(daily)
    T.to_csv(f"output/october_replay_trades_{ym}.csv", index=False)
    print(f"System E replay, month {ym}, start Rs {CAP:,.0f}, Rs {PER:,.0f} per trade, up to {N} trades a day, cost per trade {100 * cost:.2f}%\n")
    for date, g in T.groupby("date"):
        print(f"{date}  ({len(g)} trades)")
        for _, r in g.iterrows():
            print(f"    {r.side:5s} {r.sym:12s} gap {r.gap:+6.1f}%  open {r.open:9.2f}  close {r.close:9.2f}  qty {r.qty:4d}  net {r.net:+6.2f}%  Rs {r.rs:+8,.0f}" + ("   [ended locked at one price]" if r.locked else ""))
        dd = Dd[Dd.date == date].iloc[0]
        print(f"    day total Rs {dd.rs:+,.0f}   balance Rs {dd.balance:,.0f}")
    for date in Dd[Dd.trades == 0].date:
        print(f"{date}  no stock qualified")
    cum = Dd.rs.cumsum()
    print(f"\nMONTH: {len(T)} trades on {int((Dd.trades > 0).sum())} of {len(Dd)} days | winners {100 * (T.rs > 0).mean():.0f}% | net Rs {Dd.rs.sum():+,.0f} ({100 * Dd.rs.sum() / CAP:+.1f}% of Rs {CAP:,.0f}) | "
          f"end balance Rs {Dd.balance.iloc[-1]:,.0f}\n       best day Rs {Dd.rs.max():+,.0f} | worst day Rs {Dd.rs.min():+,.0f} | worst fall from a peak Rs {(cum - cum.cummax()).min():+,.0f} | "
          f"shorts: {int((T.side == 'SHORT').sum())} trades Rs {T[T.side == 'SHORT'].rs.sum():+,.0f} | buys: {int((T.side == 'BUY').sum())} trades Rs {T[T.side == 'BUY'].rs.sum():+,.0f} | "
          f"locked-at-one-price trades: {int(T.locked.sum())}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
