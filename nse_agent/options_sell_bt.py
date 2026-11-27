"""Selling index options, tested properly: strikes, stop-losses and a volatility filter, on NSE end-of-day option prices.

    python -m nse_agent.options_sell_bt

Weekly short strangle on NIFTY and BANKNIFTY (BANKNIFTY weeklies existed until Nov 2024). Entry at the CLOSE of the first trading day after the
previous expiry (open prints are not used: they are unreliable), selling the call and put x% away from the index close.
Grid written down before running (48 combinations, all shown):
  x            1%, 1.5%, 2%, 3% from the index
  exit         hold to expiry | stop when the strangle's daily closing value reaches 2x the credit | 3x the credit
  filter       every week | only weeks where India VIX is above its 1-year median on the entry day
Costs: 1 point slippage per leg at entry and at a stop exit, Rs 50 per leg per transaction, and 0.125% STT on the intrinsic value of an option that
expires in the money. Stops are checked on daily CLOSING values only (no intraday data), so a real stop would fire sooner and fill worse:
the stop columns are optimistic. Results are as a % of the index level (notional), and 'on margin' assumes margin is 10% of notional
(an approximation for a NIFTY or BANKNIFTY strangle; the real figure moves with volatility). Weeks are not compounded. Read-only research.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FO = Path("market_data") / "fo" / "index_options.csv"
SLIP, FEE, STT_ITM = 1.0, 50.0, 0.00125
MARGIN = 0.10
LOTS = {"NIFTY": 75, "BANKNIFTY": 30}
INDEX = {"NIFTY": "NIFTY", "BANKNIFTY": "BANK_SECTOR"}


def load(sym):
    parts = []
    for ch in pd.read_csv(FO, parse_dates=["date", "expiry"], chunksize=300_000):
        parts.append(ch[(ch.symbol == sym) & ((ch.expiry - ch.date).dt.days <= 10)])
    o = pd.concat(parts, ignore_index=True)
    px = pd.read_csv(f"market_data/daily_index/{INDEX[sym]}.csv", parse_dates=["datetime"], index_col="datetime").sort_index()
    return o, px[~px.index.duplicated()]["close"]


def cycles(o):
    ex = sorted(o.expiry.unique())
    days = sorted(o.date.unique())
    for p, e in zip(ex[:-1], ex[1:]):
        if (e - p).days <= 9:
            d0 = next((d for d in days if d > p), None)
            if d0 is not None and d0 < e:
                yield pd.Timestamp(d0), pd.Timestamp(e)


def run(sym):
    o, idx = load(sym)
    vix = pd.read_csv("market_data/daily_index/INDIA_VIX.csv", parse_dates=["datetime"], index_col="datetime")["close"].sort_index()
    vmed = vix.rolling(252, min_periods=120).median()
    byk = {k: g for k, g in o.groupby(["expiry"])}
    out = []
    for d0, e in cycles(o):
        if d0 not in idx.index or e not in idx.index:
            continue
        S, Sx = float(idx.loc[d0]), float(idx.loc[e])
        ce = o[o.expiry == e]
        strikes = np.sort(ce.strike.unique())
        hv = bool(vix.get(d0, np.nan) > vmed.get(d0, np.inf))
        path_days = sorted(d for d in ce.date.unique() if d0 < d < e)
        for x in (0.01, 0.015, 0.02, 0.03):
            kc, kp = strikes[strikes >= S * (1 + x)][:1], strikes[strikes <= S * (1 - x)][-1:]
            if not len(kc) or not len(kp):
                continue
            kc, kp = float(kc[0]), float(kp[0])
            c0 = ce[(ce.date == d0) & (ce.strike == kc) & (ce.type == "CE")]
            p0 = ce[(ce.date == d0) & (ce.strike == kp) & (ce.type == "PE")]
            if c0.empty or p0.empty or c0.volume.iloc[0] <= 0 or p0.volume.iloc[0] <= 0 or c0.close.iloc[0] <= 0 or p0.close.iloc[0] <= 0:
                continue
            credit = c0.close.iloc[0] + p0.close.iloc[0] - 2 * SLIP
            if credit <= 0:
                continue
            cc = ce[(ce.strike == kc) & (ce.type == "CE")].set_index("date").close
            pp = ce[(ce.strike == kp) & (ce.type == "PE")].set_index("date").close
            expiry_cost = max(Sx - kc, 0) + max(kp - Sx, 0)
            expiry_cost += STT_ITM * expiry_cost                                       # STT on exercised intrinsic value
            for rule, mult in (("hold", None), ("stop2x", 2.0), ("stop3x", 3.0)):
                pnl_pts, exit_day = credit - expiry_cost, e
                if mult:
                    for t in path_days:
                        v = cc.get(t, np.nan) + pp.get(t, np.nan)
                        if np.isfinite(v) and v >= mult * (c0.close.iloc[0] + p0.close.iloc[0]):
                            pnl_pts, exit_day = credit - v - 2 * SLIP, t
                            break
                fees = (FEE * (2 + (2 if exit_day != e else 0))) / LOTS[sym]
                pnl_pts -= fees
                out.append(dict(sym=sym, entry=d0, x=x, rule=rule, hv=hv, pts=pnl_pts, S=S, pct=100 * pnl_pts / S))
    return pd.DataFrame(out)


def main() -> int:
    res = pd.concat([run("NIFTY"), run("BANKNIFTY")], ignore_index=True)
    res.to_csv("output/options_sell_results.csv", index=False)
    print("per week % of index level; 'month' = 4.3 weeks; 'on margin' assumes margin = 10% of notional; maxDD = worst fall of cumulative %-of-notional\n")
    hdr = f"{'index':9s} {'x':>5s} {'exit':7s} {'filter':7s} {'weeks':>5s} {'win%':>5s} {'avg/wk%':>8s} {'month on margin':>15s} {'worst wk%':>9s} {'maxDD%':>7s}  years positive"
    print(hdr)
    for (sym, x, rule, filt), g in itertools.product(["NIFTY", "BANKNIFTY"], [0.01, 0.015, 0.02, 0.03], ["hold", "stop2x", "stop3x"], ["all", "highVIX"]) and \
            [((s, x, r, f), None) for s in ["NIFTY", "BANKNIFTY"] for x in [0.01, 0.015, 0.02, 0.03] for r in ["hold", "stop2x", "stop3x"] for f in ["all", "highVIX"]]:
        d = res[(res.sym == sym) & (res.x == x) & (res.rule == rule)]
        if filt == "highVIX":
            d = d[d.hv]
        if len(d) < 20:
            continue
        d = d.sort_values("entry")
        cum = d.pct.cumsum()
        yrs = d.groupby(d.entry.dt.year).pct.sum()
        print(f"{sym:9s} {x:5.1%} {rule:7s} {filt:7s} {len(d):5d} {100 * (d.pct > 0).mean():5.0f} {d.pct.mean():+8.3f} {d.pct.mean() * 4.3 / MARGIN:+14.1f}% {d.pct.min():+9.2f} {(cum - cum.cummax()).min():+7.1f}  "
              f"{(yrs > 0).sum()}/{len(yrs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
