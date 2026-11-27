import pandas as pd

g = pd.read_csv("output/growth_monthly.csv", index_col=0)
g.index = pd.PeriodIndex(g.index, freq="M")
g26 = g.loc["2026-01":]

v2 = pd.read_csv("output/strangle_replay_v2.csv")
v2["ym"] = pd.to_datetime(v2["entry"]).dt.to_period("M")
v2_26 = v2[v2["ym"] >= "2026-01"]

v3 = pd.read_csv("output/strangle_replay_v3.csv")
v3["ym"] = pd.to_datetime(v3["entry"]).dt.to_period("M")
v3_26 = v3[v3["ym"] >= "2026-01"]

print("=== 2026 ONLY PERFORMANCE (Jan 2026 - Nov 2026) ===")
print(f"GAP (2.0x old): Sum={g26['GAP'].sum():+.2f}% | Mean={g26['GAP'].mean():+.2f}%/mo | WinMo={(g26['GAP']>0).mean()*100:.0f}% | Worst={g26['GAP'].min():+.2f}%")
print(f"GAP (2.6x old): Sum={(1.3*g26['GAP']).sum():+.2f}% | Mean={(1.3*g26['GAP']).mean():+.2f}%/mo | Worst={(1.3*g26['GAP']).min():+.2f}%")
print(f"SWING         : Sum={g26['SWING'].sum():+.2f}% | Mean={g26['SWING'].mean():+.2f}%/mo | Worst={g26['SWING'].min():+.2f}%")
print(f"V2 Options    : Cycles={len(v2_26)} | WR={(v2_26.pnl_rs>0).mean()*100:.1f}% | Total=Rs {v2_26.pnl_rs.sum():+,.0f} | Worst=Rs {v2_26.pnl_rs.min():+,.0f}")
print(f"V3 1D Condor  : Cycles={len(v3_26)} | WR={(v3_26.pnl_rs>0).mean()*100:.1f}% | Total=Rs {v3_26.pnl_rs.sum():+,.0f} | Worst=Rs {v3_26.pnl_rs.min():+,.0f}")
