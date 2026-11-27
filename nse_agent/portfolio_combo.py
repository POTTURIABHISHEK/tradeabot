"""Combine the best parts into one portfolio and compare it with each engine alone (2022-2026, the years not used to choose anything).

    python -m nse_agent.portfolio_combo

Engines (each shown as % of its own capital per month):
  GAP    System F: fade 4-20% gaps, 5 a day, money by gap size (Rs 60,000)
  SWING  new-52-week-high entries on stocks priced under the training-years 25th percentile, up in the top quartile over the previous 60 days, while
         the market is above its 200-day average (cut-offs come from 2016-21). Rs 6,000 per event, at most 10 open at once, buy next open, sell 20 days later
         at the close, cost 0.4% (Rs 60,000)
  OPTS   NIFTY weekly 1.5% strangle, all weeks, 1 lot on an assumed Rs 1.8 lakh margin
Combined portfolios split the money by the weights shown. Read-only research.
"""
from __future__ import annotations
import sys
import numpy as np, pandas as pd
from . import gap_tune as GT, gap_ideas as GI, gapdown_opt as G, bhav_panel
from pathlib import Path

SPL = pd.Timestamp("2022-01-01")
H, COST = 20, 0.004


def swing_monthly() -> pd.Series:
    E = pd.read_csv("output/swing_events.csv", parse_dates=["date"])
    E = E[E.kind == "NEW 52-WEEK-HIGH ENTRY"].dropna(subset=["price", "ret60", "mkt_up"])
    tr = E[E.date < SPL]
    pc, rc = tr.price.quantile(.25), tr.ret60.quantile(.75)
    E = E[(E.price < pc) & (E.ret60 >= rc) & (E.mkt_up == 1)].sort_values("date")
    idx = bhav_panel.build(Path("market_data"))["cf"].index
    pos = {d: i for i, d in enumerate(idx)}
    open_exits, pnl = [], {}
    for _, e in E.iterrows():
        i = pos.get(e.date)
        if i is None or i + H >= len(idx):
            continue
        open_exits = [x for x in open_exits if x > e.date]
        if len(open_exits) >= 10:
            continue
        ex = idx[i + H]
        open_exits.append(ex)
        pnl[ex] = pnl.get(ex, 0.0) + (e.r - COST) * 6000.0
    s = pd.Series(pnl).sort_index()
    print(f"SWING engine: {len(E)} events pass the rule ({int((E.date < SPL).sum())} train, {int((E.date >= SPL).sum())} test); cut-offs price < {pc:.0f}, 60-day return >= {100 * rc:.0f}%")
    return s.groupby(s.index.to_period("M")).sum() / 60000 * 100


def gap_monthly() -> pd.Series:
    T = GT.build(); T.attrs["cost"] = G.charges_pct(20_000) + 0.003; T["ga"] = T.gap.abs()
    d = GI.run(T)
    day = d.groupby("date").rs.sum()
    return day.groupby(day.index.to_period("M")).sum() / GT.CAP * 100


def opts_monthly() -> pd.Series:
    r = pd.read_csv("output/options_sell_results.csv", parse_dates=["entry"])
    s = r[(r.sym == "NIFTY") & (r.x == 0.015) & (r.rule == "hold")].copy()
    s["d"] = s.entry + pd.Timedelta(days=6)
    return (s.set_index("d").pts * 75).groupby(lambda d: d.to_period("M")).sum() / 180000 * 100


def line(name, m):
    cum = m.cumsum()
    print(f"  {name:44s} avg {m.mean():+5.1f}%/mo | median {m.median():+5.1f}% | worst {m.min():+6.1f}% | losing months {100 * (m < 0).mean():3.0f}% | maxDD {(cum - cum.cummax()).min():+6.1f}% | Sharpe {m.mean() / m.std():.2f}")


def main() -> int:
    g, s, o = gap_monthly(), swing_monthly(), opts_monthly()
    start = pd.Period("2022-01")
    df = pd.concat([g.rename("GAP"), s.rename("SWING"), o.rename("OPTS")], axis=1)
    df = df[df.index >= start].fillna(0.0)
    print(f"\nmonths {len(df)} ({df.index[0]} to {df.index[-1]}); correlations of monthly results:")
    print(df.corr().round(2).to_string())
    print("\nEach engine alone (% of its own capital):")
    for c in df:
        line(c, df[c])
    print("\nCombined portfolios (% of the total money):")
    for lab, w in (("GAP 50% + SWING 50%", dict(GAP=.5, SWING=.5)), ("GAP 60% + SWING 40%", dict(GAP=.6, SWING=.4)),
                   ("GAP 40% + SWING 40% + OPTS 20%", dict(GAP=.4, SWING=.4, OPTS=.2)), ("GAP 45% + SWING 35% + OPTS 20%", dict(GAP=.45, SWING=.35, OPTS=.2))):
        line(lab, sum(df[k] * v for k, v in w.items()))
    print("\nby year (avg %/month): " + "  ".join(f"{y}: GAP {df.GAP[df.index.year == y].mean():+.1f} SWING {df.SWING[df.index.year == y].mean():+.1f}" for y in range(2022, 2027)))
    return 0

if __name__ == "__main__":
    sys.exit(main())
