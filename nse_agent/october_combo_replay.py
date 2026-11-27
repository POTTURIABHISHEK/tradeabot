"""October 2026, replayed day by day with no hindsight, for the combined system on Rs 1.8 lakh: GAP (60%) + SWING (40%).

    python -m nse_agent.october_combo_replay

Start: 1 Oct 2026, all cash, no open positions.
GAP   System F on Rs 108,000: each day the 5 biggest gaps of 4-20% among the 500 most-traded stocks of the PREVIOUS day, faded (short gap-ups, buy gap-downs),
      money per trade grows with gap size (half to double of Rs 21,600, never above Rs 108,000 a day), open to close, cost = charges + 0.3% slippage.
SWING Rs 72,000 in Rs 7,200 slots (at most 10 open): at each close, an F&O stock that first closes within 2% of its 52-week high today, priced under the
      training-years 25th percentile, up at least the training-years top-quartile over the previous 60 days, while NIFTY 500 is above its 200-day average
      (cut-offs from 2016-21 events), is bought at the NEXT open and held 20 trading days. October entries do not reach their 20 days by 30 Oct, so they are
      valued at the 30 Oct close (open P&L), with the 0.4% round-trip cost charged in full.
Nothing about the future is used to pick a trade. Read-only.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
from . import bhav_panel, gapdown_opt as G

RAW = Path("market_data/bhav/raw")
GAP_CAP, SW_CAP = 108_000.0, 72_000.0
SLOT, MAXOPEN, H = 7_200.0, 10, 20
END = pd.Timestamp("2026-10-30")


def day_file(f):
    d = pd.read_csv(f, usecols=["symbol", "series", "open", "high", "low", "close", "prevclose", "value"])
    return d[d.series == "EQ"].drop_duplicates("symbol").set_index("symbol")


def gap_part():
    stems = sorted(p.stem for p in RAW.glob("*.csv"))
    rows, daily = [], []
    for s in [x for x in stems if x.startswith("202610") and pd.Timestamp(f"{x[:4]}-{x[4:6]}-{x[6:]}") <= END]:
        prev = stems[stems.index(s) - 1]
        d, p = day_file(RAW / f"{s}.csv"), day_file(RAW / f"{prev}.csv")
        liq = p.value.rank(ascending=False) <= 500
        t = d[d.index.isin(p.index[liq]) & (d.open >= 20) & (d.prevclose > 0)].copy()
        t["gap"] = t.open / t.prevclose - 1
        t = t[(t.gap.abs() >= 0.04) & (t.gap.abs() < 0.20)]
        t = t.reindex(t.gap.abs().sort_values(ascending=False).index).head(5)
        unit = (GAP_CAP / 5) * (t.gap.abs() / 0.06).clip(0.5, 2.0)
        if len(t):
            unit = unit * min(1.0, GAP_CAP / unit.sum())
        pnl_day = 0.0
        for sym, r in t.iterrows():
            short = r.gap > 0
            qty = max(1, int(unit[sym] // r.open))
            cost = G.charges_pct(unit[sym]) + 0.003
            net = (-(r.close / r.open - 1) if short else (r.close / r.open - 1)) - cost
            pnl = net * qty * r.open
            pnl_day += pnl
            rows.append((f"{s[:4]}-{s[4:6]}-{s[6:]}", sym, "SHORT" if short else "BUY", r.gap * 100, qty, net * 100, pnl))
        daily.append((f"{s[:4]}-{s[4:6]}-{s[6:]}", len(t), pnl_day))
    return pd.DataFrame(rows, columns=["date", "sym", "side", "gap", "qty", "net", "rs"]), pd.DataFrame(daily, columns=["date", "trades", "rs"])


def swing_part():
    root = Path("market_data")
    P = bhav_panel.build(root, refresh=True)
    cf, of = P["cf"], P["of"]
    df = bhav_panel.load_raw(root)
    val = df.pivot(index="date", columns="symbol", values="value").sort_index().reindex(index=cf.index, columns=cf.columns)
    del df
    fo = set(pd.read_csv("market_data/fo/stock_options_entries.csv", usecols=["symbol"]).symbol.unique()) & set(cf.columns)
    cols = sorted(fo)
    C, O, V = cf[cols], of[cols], val[cols]
    ev = pd.read_csv("output/swing_events.csv", parse_dates=["date"])
    tr = ev[(ev.kind == "NEW 52-WEEK-HIGH ENTRY") & (ev.date < "2022-01-01")].dropna(subset=["price", "ret60"])
    pc, rc = tr.price.quantile(.25), tr.ret60.quantile(.75)
    n5 = pd.read_csv("market_data/daily_index/NIFTY500.csv", parse_dates=["datetime"], index_col="datetime").sort_index()["close"]
    n5 = n5[~n5.index.duplicated()].reindex(C.index).ffill()
    mup = n5 > n5.rolling(200, min_periods=150).mean()
    hi252 = C.rolling(252, min_periods=150).max()
    prox = C / hi252
    turn20 = V.rolling(20, min_periods=15).mean().shift(1)
    ret60 = C.shift(1) / C.shift(61) - 1
    sig = (prox >= 0.98) & (prox.shift(1) < 0.98) & (turn20 >= 1e7) & (C < pc) & (ret60 >= rc) & mup.to_numpy()[:, None]
    days = [d for d in C.index if d >= pd.Timestamp("2026-10-01") and d <= END]
    pos, rows = [], []
    for d in days:
        i = C.index.get_loc(d)
        if i + 1 >= len(C) or C.index[i + 1] > END:
            continue
        nxt = C.index[i + 1]
        for s in np.flatnonzero(sig.iloc[i].to_numpy()):
            sym = cols[s]
            open_n = sum(1 for p in pos)
            if open_n >= MAXOPEN:
                break
            e = O.at[nxt, sym]
            if not (np.isfinite(e) and e > 0):
                continue
            last = C.at[END, sym]
            qty = max(1, int(SLOT // e))
            net = (last / e - 1) - 0.004
            pos.append(sym)
            rows.append((str(d.date()), str(nxt.date()), sym, e, last, qty, 100 * net, net * qty * e))
    return pd.DataFrame(rows, columns=["signal_day", "entry_day", "sym", "entry", "last", "qty", "net", "rs"]), pc, rc


def main() -> int:
    g, gd = gap_part()
    sw, pc, rc = swing_part()
    print("GAP engine (System F on Rs 108,000), October 2026\n")
    for date, x in g.groupby("date"):
        print(f"  {date}: " + ", ".join(f"{r.side[0]} {r.sym} {r.rs:+,.0f}" for r in x.itertuples()) + f"   day Rs {x.rs.sum():+,.0f}")
    cum = gd.rs.cumsum()
    print(f"\n  GAP month: {len(g)} trades, winners {100 * (g.rs > 0).mean():.0f}%, net Rs {gd.rs.sum():+,.0f} ({100 * gd.rs.sum() / GAP_CAP:+.1f}% of Rs {GAP_CAP:,.0f}), best day Rs {gd.rs.max():+,.0f}, worst day Rs {gd.rs.min():+,.0f}, worst fall from a peak Rs {(cum - cum.cummax()).min():+,.0f}")
    print(f"\nSWING engine (Rs {SW_CAP:,.0f}; cut-offs: price < {pc:.0f}, 60-day return >= {100 * rc:.0f}%, market above 200-day average)")
    if sw.empty:
        print("  no stock met the rule in October")
    else:
        for r in sw.itertuples():
            print(f"  signal {r.signal_day} -> bought {r.entry_day} {r.sym:12s} at {r.entry:9.2f}, 30 Oct close {r.last:9.2f}, qty {r.qty:4d}: {r.net:+6.2f}%  Rs {r.rs:+8,.0f}   (open position)")
    srs = sw.rs.sum() if len(sw) else 0.0
    print(f"  SWING month (all positions still open at 30 Oct, valued at the close): {len(sw)} positions, net Rs {srs:+,.0f} ({100 * srs / SW_CAP:+.1f}% of Rs {SW_CAP:,.0f}), winners {100 * (sw.rs > 0).mean() if len(sw) else 0:.0f}%")
    tot = gd.rs.sum() + srs
    print(f"\nCOMBINED on Rs 180,000: GAP Rs {gd.rs.sum():+,.0f} + SWING Rs {srs:+,.0f} = Rs {tot:+,.0f} ({100 * tot / 180000:+.1f}%), end value Rs {180000 + tot:,.0f}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
