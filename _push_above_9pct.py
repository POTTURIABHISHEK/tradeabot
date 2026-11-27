import numpy as np
import pandas as pd
from nse_agent.options_bt import FO, LOT, FEE_PER_LEG

# 1. Load GAP monthly % (on Rs 60,000 capital at 2x)
g = pd.read_csv("output/growth_monthly.csv", index_col=0)
g.index = pd.PeriodIndex(g.index, freq="M")
gap_mo = g["GAP"]

# 2. Compute options_gap_index FOLLOW (gap >= 0.50% and >= 0.75%) monthly % on Rs 25,000 capital per 1 lot ATM option
parts = []
for ch in pd.read_csv(FO, parse_dates=["date", "expiry"], chunksize=300_000):
    parts.append(ch[(ch.symbol == "NIFTY") & ((ch.expiry - ch.date).dt.days <= 10)])
o = pd.concat(parts, ignore_index=True)
idx = pd.read_csv("market_data/daily_index/NIFTY.csv", parse_dates=["datetime"], index_col="datetime").sort_index()
idx = idx[~idx.index.duplicated()]
idx["gap"] = idx.open / idx.close.shift(1) - 1

SLIP = 1.5
rows = []
for d, r in idx[idx.index >= "2022-01-03"].iterrows():
    if abs(r.gap) < 0.005:
        continue
    day = o[o.date == d]
    if day.empty:
        continue
    ex = sorted(e for e in day.expiry.unique() if (e - d).days >= 2)
    if not ex:
        continue
    sub = day[day.expiry == ex[0]]
    k = sub.strike.iloc[(sub.strike - r.open).abs().argsort().iloc[0]]
    typ = "CE" if r.gap > 0 else "PE"   # FOLLOW
    c = sub[(sub.strike == k) & (sub.type == typ)]
    if c.empty or c.open.iloc[0] <= 0 or c.close.iloc[0] <= 0 or c.volume.iloc[0] <= 0:
        continue
    buy, sell = c.open.iloc[0] + SLIP, c.close.iloc[0] - SLIP
    pnl_rs = (sell - buy) * LOT - 2 * FEE_PER_LEG
    rows.append({"date": d, "gap": abs(r.gap), "cost_rs": buy * LOT, "pnl_rs": pnl_rs})

opt = pd.DataFrame(rows)
opt["ym"] = pd.to_datetime(opt["date"]).dt.to_period("M")

for thr, cap in [(0.005, 25_000.0), (0.0075, 25_000.0)]:
    sub = opt[opt["gap"] >= thr]
    opt_mo = (sub.groupby("ym")["pnl_rs"].sum() / cap * 100).reindex(g.index, fill_value=0.0)
    print(f"\n=== Index Gap >= {thr:.2%} FOLLOW (on Rs {cap:,.0f} capital) ===")
    print(f"Mean: {opt_mo.mean():+.2f}%/mo | WinMo: {(opt_mo>0).mean()*100:.1f}% | WorstMo: {opt_mo.min():+.2f}% | BestMo: {opt_mo.max():+.2f}%")

    # Test combinations with GAP (at 2x and 2.3x)
    for mult, m_lbl in [(1.0, "2.0x"), (1.15, "2.3x")]:
        for w_gap, w_opt in [(1.0, 0.0), (0.80, 0.20), (0.70, 0.30), (0.60, 0.40)]:
            s = w_gap * (mult * gap_mo) + w_opt * opt_mo
            print(f"  GAP({m_lbl})={int(w_gap*100)}% + OptGap={int(w_opt*100)}% | Mean: {s.mean():+6.2f}%/mo (~{s.mean()*12:+.0f}%/yr) | WinMo: {(s>0).mean()*100:5.1f}% | Worst: {s.min():+6.2f}% | Best: {s.max():+6.2f}%")
