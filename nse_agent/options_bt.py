"""Weekly NIFTY option strategies, tested on NSE's official end-of-day option prices (market_data/fo/index_options.csv).

    python -m nse_agent.options_bt

Four strategies, written down before the first run (no tuning afterwards):
  IC   Iron condor: sell the call 1.5% above and the put 1.5% below the index, buy the wings 3% away. Risk is fixed (width - credit).
  SS   Short strangle: sell the same 1.5% call and put, no wings. UNLIMITED risk; shown only because retail traders sell it.
  LS   Long straddle: buy the at-the-money call and put.
  DIR  Directional: buy the at-the-money call if the index closed above its 20-day average, else the at-the-money put.
Timing: enter at the CLOSE of the first trading day after the previous weekly expiry; hold to expiry; the option's value at expiry is its
intrinsic value from the index close. Entry fills use the day's closing price plus ONE POINT of slippage per leg (a deliberately
unfavourable allowance: the files hold no bid-ask spread). Brokerage Rs 20 per leg entered and a flat Rs 30 for charges per leg.
A week is skipped if any leg did not trade that day. Rupee figures use a 75-unit lot (today's size; older lots were different, so
points are the primary figure). Read-only research; no orders.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

LOT = 75
SLIP_PTS = 1.0
FEE_PER_LEG = 50.0
FO = Path("market_data") / "fo" / "index_options.csv"


def load():
    parts = []
    for ch in pd.read_csv(FO, parse_dates=["date", "expiry"], chunksize=300_000):
        ch = ch[(ch.symbol == "NIFTY") & ((ch.expiry - ch.date).dt.days <= 10)]      # only the front-week contracts are needed
        parts.append(ch)
    o = pd.concat(parts, ignore_index=True)
    idx = pd.read_csv("market_data/daily_index/NIFTY.csv", parse_dates=["datetime"], index_col="datetime").sort_index()
    idx = idx[~idx.index.duplicated()]["close"]
    return o, idx


def weeks(o: pd.DataFrame):
    exps = sorted(o.expiry.unique())
    days = sorted(o.date.unique())
    for p, e in zip(exps[:-1], exps[1:]):
        if (e - p).days > 9:                       # a gap this long means monthly-only, not a weekly cycle
            continue
        d0 = next((d for d in days if d > p), None)
        if d0 is not None and d0 < e:
            yield pd.Timestamp(d0), pd.Timestamp(e)


def px(o, day, exp, strike, typ):
    r = o[(o.date == day) & (o.expiry == exp) & (o.strike == strike) & (o.type == typ)]
    return (float(r.close.iloc[0]), float(r.volume.iloc[0])) if len(r) else (None, 0.0)


def near(strikes, target, direction):
    s = np.array(sorted(strikes))
    return float(s[s >= target][0]) if direction > 0 else float(s[s <= target][-1])


def main() -> int:
    o, idx = load()
    ma20 = idx.rolling(20).mean()
    rows = []
    for d0, e in weeks(o):
        if d0 not in idx.index or e not in idx.index:
            continue
        S, Sx = float(idx.loc[d0]), float(idx.loc[e])
        sub = o[(o.date == d0) & (o.expiry == e)]
        strikes = sub.strike.unique()
        if len(strikes) < 10:
            continue
        atm = near(strikes, S, -1) if abs(near(strikes, S, -1) - S) <= abs(near(strikes, S, 1) - S) else near(strikes, S, 1)
        k_c, k_p = near(strikes, S * 1.015, 1), near(strikes, S * 0.985, -1)
        w_c, w_p = near(strikes, S * 1.03, 1), near(strikes, S * 0.97, -1)
        call_i = lambda k: max(Sx - k, 0.0)
        put_i = lambda k: max(k - Sx, 0.0)

        def leg(k, t, side):                       # side +1 buy, -1 sell; returns (points at expiry, entry price) or None
            p, v = px(o, d0, e, k, t)
            if p is None or v <= 0 or p <= 0:
                return None
            fill = p + SLIP_PTS * side
            final = call_i(k) if t == "CE" else put_i(k)
            return side * (final - fill), fill

        def pack(name, legs, risk_pts):
            if any(x is None for x in legs):
                return
            pts = sum(x[0] for x in legs)
            rows.append(dict(strategy=name, entry=d0, expiry=e, S=S, Sx=Sx, move=100 * (Sx / S - 1), points=pts, risk_pts=risk_pts, legs=len(legs)))
        sc, sp = leg(k_c, "CE", -1), leg(k_p, "PE", -1)
        bc, bp = leg(w_c, "CE", +1), leg(w_p, "PE", +1)
        if None not in (sc, sp, bc, bp):
            width = max(w_c - k_c, k_p - w_p)
            credit_pts = sc[1] + sp[1] - bc[1] - bp[1]                 # the fills already include the slippage
            pack("IC", [sc, sp, bc, bp], width - max(credit_pts, 0))
        pack("SS", [sc, sp], float("nan"))
        ac, ap = leg(atm, "CE", +1), leg(atm, "PE", +1)
        if ac and ap:
            pack("LS", [ac, ap], ac[1] + ap[1])
            up = d0 in ma20.index and S > float(ma20.loc[d0])
            leg1 = ac if up else ap
            pack("DIR", [leg1], leg1[1])
    r = pd.DataFrame(rows)
    r["fees"] = r.legs * FEE_PER_LEG / LOT                      # fees converted to index points so everything is in points
    r["net_pts"] = r.points - r.fees
    r["rs"] = r.net_pts * LOT
    r["year"] = r.entry.dt.year
    r.to_csv("output/options_bt_weeks.csv", index=False)
    print(f"weekly cycles tested: {r.entry.nunique()} ({r.entry.min().date()} to {r.entry.max().date()})\n")
    for name, g in r.groupby("strategy"):
        eq = g.sort_values("entry").rs.cumsum()
        dd = (eq - eq.cummax()).min()
        risk = (g.risk_pts * LOT).median() if g.risk_pts.notna().any() else float("nan")
        print(f"{name}: {len(g)} weeks | winners {100 * (g.rs > 0).mean():.0f}% | average per week Rs {g.rs.mean():+,.0f} | median Rs {g.rs.median():+,.0f} | "
              f"worst week Rs {g.rs.min():+,.0f} | best week Rs {g.rs.max():+,.0f} | drawdown Rs {dd:+,.0f} | total Rs {g.rs.sum():+,.0f}"
              + (f" | typical risk per lot Rs {risk:,.0f}" if risk == risk else ""))
        print("    by year (Rs per lot): " + "  ".join(f"{y}: {v:+,.0f}" for y, v in g.groupby("year").rs.sum().items()))
    print("\nweekly NIFTY move: average absolute %.2f%%, weeks beyond +-1.5%%: %.0f%%, beyond +-3%%: %.0f%%" %
          (r.drop_duplicates("entry").move.abs().mean(), 100 * (r.drop_duplicates("entry").move.abs() > 1.5).mean(), 100 * (r.drop_duplicates("entry").move.abs() > 3).mean()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
