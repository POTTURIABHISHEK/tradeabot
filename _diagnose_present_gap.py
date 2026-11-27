import pandas as pd
from datetime import date, time as dtime
from nse_agent import daily_report as R
from nse_agent.costs import CostModel

NEO = CostModel(brokerage_flat=0.0, brokerage_pct=0.0)
days = [date(int(f.stem[:4]), int(f.stem[4:6]), int(f.stem[6:8]))
        for f in sorted(R.LIVE.glob("*_trades.csv"))
        if not R.market_closed(date(int(f.stem[:4]), int(f.stem[4:6]), int(f.stem[6:8])))]

all_trades = []
for d in days:
    t = R.day_trades_e(d, size_by_gap=True, cap=R.START_CAPITAL, n=4, lev=2.3)
    if not t.empty:
        t["day"] = str(d)
        all_trades.append(t)

df = pd.concat(all_trades, ignore_index=True)
print(f"Total live trades (2026-10-28 to 2026-11-19): {len(df)} | Net: Rs {df['net_rs'].sum():+,.2f} | WR: {(df['net_rs']>0).mean()*100:.1f}%")

print("\n=== By Side (LONG = Gap-Down Fade vs SHORT = Gap-Up Fade) ===")
for s, g in df.groupby("side"):
    print(f"  {s:5s}: Trades={len(g):2d} | WR={(g['net_rs']>0).mean()*100:5.1f}% | Net=Rs {g['net_rs'].sum():+8,.2f} | Avg=Rs {g['net_rs'].mean():+7,.2f}")

df["ga"] = df["gap"].abs() * 100
df["gap_bin"] = pd.cut(df["ga"], bins=[4, 6, 9, 20])
print("\n=== By Gap Size (%) ===")
for b, g in df.groupby("gap_bin", observed=False):
    print(f"  {str(b):10s}: Trades={len(g):2d} | WR={(g['net_rs']>0).mean()*100:5.1f}% | Net=Rs {g['net_rs'].sum():+8,.2f}")

print("\n=== Worst 5 & Best 5 Trades ===")
print(df.sort_values("net_rs")[["day", "sym", "side", "gap", "entry", "exit", "net% normal", "net_rs"]].head(5).to_string(index=False))
print(df.sort_values("net_rs", ascending=False)[["day", "sym", "side", "gap", "entry", "exit", "net% normal", "net_rs"]].head(5).to_string(index=False))
