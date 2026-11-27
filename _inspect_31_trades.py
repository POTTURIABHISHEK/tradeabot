from datetime import date
import pandas as pd
from nse_agent import daily_report as R

h = R.history(date.today())
trades = []
for d in h["day"]:
    cap = R.cap_before(h, d, "net_h")
    t = R.day_trades_e(d, size_by_gap=True, cap=cap, n=4, lev=2.6)
    if not t.empty:
        t["day"] = str(d)
        trades.append(t)
df = pd.concat(trades, ignore_index=True)

print(f"All 31 trades: WR={(df.net_rs>0).mean()*100:.1f}% | Net=Rs {df.net_rs.sum():+,.2f}")
print("\n=== By Side ===")
for s, g in df.groupby("side"):
    print(f"  {s:5s}: n={len(g):2d} | WR={(g.net_rs>0).mean()*100:5.1f}% | Net=Rs {g.net_rs.sum():+8,.2f}")

print("\n=== By Entry Price (<100, 100-300, >300) ===")
df["px_bin"] = pd.cut(df["entry"], bins=[0, 100, 300, 100000])
for b, g in df.groupby("px_bin", observed=False):
    print(f"  {str(b):14s}: n={len(g):2d} | WR={(g.net_rs>0).mean()*100:5.1f}% | Net=Rs {g.net_rs.sum():+8,.2f}")

print("\n=== All 14 Losing Trades ===")
losers = df[df.net_rs <= 0].sort_values("net_rs")
print(losers[["day", "sym", "side", "gap", "entry", "exit", "stopped", "net_rs"]].to_string(index=False))
