import pandas as pd

g = pd.read_csv("output/growth_monthly.csv", index_col=0)
g.index = pd.PeriodIndex(g.index, freq="M")
v2 = pd.read_csv("output/strangle_replay_v2.csv")
v2["ym"] = pd.to_datetime(v2["entry"]).dt.to_period("M")
v2_mo = (v2.groupby("ym")["pnl_rs"].sum() / 195_000.0 * 100).reindex(g.index, fill_value=0.0)

s = 0.90 * (1.30 * g["GAP"]) + 0.10 * v2_mo
worst_m_idx = s.idxmin()
best_m_idx = s.idxmax()
print(f"Worst Month: {worst_m_idx} = {s.min():+.2f}%")
print(f"Best Month : {best_m_idx} = {s.max():+.2f}%")
print(f"Avg Month  : {s.mean():+.2f}%/mo")

yr = s.groupby(s.index.year).sum()
print("\n=== Calendar Year Returns (Simple Sum of Monthly %) ===")
for y, v in yr.items():
    n_m = int((s.index.year == y).sum())
    print(f"  {y} ({n_m:2d} mos): {v:+6.2f}%")
print(f"Worst Year : {yr.idxmin()} = {yr.min():+.2f}%")
print(f"Best Year  : {yr.idxmax()} = {yr.max():+.2f}%")
