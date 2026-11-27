"""Selling monthly STOCK option strangles, tested on NSE end-of-day prices (market_data/fo/stock_options_entries.csv).

    python -m nse_agent.options_sell_stocks_bt

For every F&O stock and monthly cycle: sell the call x% above and the put x% below the stock's close on the first trading day of the cycle, hold to
expiry, settle at the equity close on expiry day. Grid written before running: x = 5%, 7%, 10%; universe = all F&O stocks | the 50 with the most open
interest on entry day. Costs: slippage of 3% of each leg's closing price (stock options trade wide), charges 0.2% of premium, and 0.125% STT on the
intrinsic value of anything that expires in the money. Cycles where the stock moved more than 40% are skipped (a split or bonus would make the raw
prices wrong). Results are % of the stock's price (notional); 'on margin' assumes margin = 15% of notional. Every stock in a cycle gets equal
notional; a month's result is the average over the stocks sold. Weeks and months are not compounded. Read-only research.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

FILE = Path("market_data/fo/stock_options_entries.csv")
RAW = Path("market_data/bhav/raw")
MARGIN = 0.15
SLIP, CHG, STT = 0.03, 0.002, 0.00125


def eq_close(sym, day, cache={}):
    key = day
    if key not in cache:
        f = RAW / f"{day:%Y%m%d}.csv"
        if not f.exists():
            cache[key] = None
        else:
            d = pd.read_csv(f, usecols=["symbol", "series", "close"])
            cache[key] = d[d.series == "EQ"].drop_duplicates("symbol").set_index("symbol")["close"]
    c = cache[key]
    return None if c is None else c.get(sym)


def main() -> int:
    o = pd.read_csv(FILE, parse_dates=["date", "expiry"])
    first = o.groupby(["symbol", "expiry"]).date.transform("min")
    o = o[o.date == first]                                                   # entry day of each stock-cycle
    rows = []
    for (sym, exp), g in o.groupby(["symbol", "expiry"]):
        S = float(g.eq_close.iloc[0])
        d0 = g.date.iloc[0]
        Sx = None
        for back in range(0, 4):                                             # expiry may fall on a holiday: use the last close on or before it
            Sx = eq_close(sym, exp - pd.Timedelta(days=back))
            if Sx is not None:
                break
        if Sx is None or not (0.6 <= Sx / S <= 1.4):
            continue
        oi = g.oi.sum()
        for x in (0.05, 0.07, 0.10):
            c = g[(g.type == "CE") & (g.strike >= S * (1 + x)) & (g.close > 0)].sort_values("strike").head(1)
            p = g[(g.type == "PE") & (g.strike <= S * (1 - x)) & (g.close > 0)].sort_values("strike").tail(1)
            if c.empty or p.empty:
                continue
            cp, pp = float(c.close.iloc[0]), float(p.close.iloc[0])
            credit = cp * (1 - SLIP) + pp * (1 - SLIP) - CHG * (cp + pp)
            intr = max(Sx - float(c.strike.iloc[0]), 0) + max(float(p.strike.iloc[0]) - Sx, 0)
            pnl = credit - intr * (1 + STT)
            rows.append(dict(sym=sym, entry=d0, expiry=exp, x=x, pct=100 * pnl / S, premium_pct=100 * (cp + pp) / S, oi=oi))
    r = pd.DataFrame(rows)
    r["rank_oi"] = r.groupby(["entry", "x"]).oi.rank(ascending=False)
    r.to_csv("output/options_sell_stocks.csv", index=False)
    print(f"stock-cycles: {r.groupby('x').size().to_dict()}; stocks {r.sym.nunique()}; months {r.expiry.nunique()}\n")
    print(f"{'x':>4s} {'universe':9s} {'cycles':>6s} {'win%':>5s} {'avg per stock-month %':>22s} {'avg premium %':>13s} {'month on margin':>15s} {'worst stock %':>13s} {'worst month %':>13s} {'maxDD %':>8s}  years +")
    for x in (0.05, 0.07, 0.10):
        for uni in ("all", "liquid50"):
            d = r[r.x == x]
            if uni == "liquid50":
                d = d[d.rank_oi <= 50]
            m = d.groupby("expiry").pct.mean().sort_index()
            cum = m.cumsum()
            yrs = m.groupby(m.index.year).sum()
            print(f"{x:4.0%} {uni:9s} {len(d):6d} {100*(d.pct>0).mean():5.0f} {d.pct.mean():+22.3f} {d.premium_pct.mean():13.2f} {m.mean()/MARGIN:+14.1f}% {d.pct.min():+13.1f} {m.min():+13.2f} {(cum-cum.cummax()).min():+8.1f}  {(yrs>0).sum()}/{len(yrs)}")
        d = r[r.x == x]
        print("      by year (all, avg % of notional per month): " + "  ".join(f"{y}:{v:+.2f}" for y, v in d.groupby(d.expiry.dt.year).apply(lambda g: g.groupby('expiry').pct.mean().mean()).items()))
    return 0

if __name__ == "__main__":
    sys.exit(main())
