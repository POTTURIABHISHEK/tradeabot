import pandas as pd

g = pd.read_csv("output/growth_monthly.csv", index_col=0)
g.index = pd.PeriodIndex(g.index, freq="M")
v2 = pd.read_csv("output/strangle_replay_v2.csv")
v2["ym"] = pd.to_datetime(v2["entry"]).dt.to_period("M")
v2_mo = (v2.groupby("ym")["pnl_rs"].sum() / 195_000.0 * 100).reindex(g.index, fill_value=0.0)

# 2026 ONLY
g26 = g.loc["2026-01":, "GAP"]
v2_26 = v2_mo.loc["2026-01":]

for gm, vm, lbl in [
    (1.15, 2.0, "Pledged GAP(2.3x) + 2.0x V2 (on same capital)"),
    (1.30, 3.0, "Pledged GAP(2.6x) + 3.0x V2 (on same capital)"),
    (1.30, 4.0, "Pledged GAP(2.6x) + 4.0x V2 (on same capital)"),
]:
    s = gm * g26 + vm * v2_26
    print(f"\n=== {lbl} ===")
    print(f"2026 Sum (11 mos): {s.sum():+.2f}% | Mean: {s.mean():+.2f}%/mo | WinMo: {(s>0).mean()*100:.1f}% ({(s>0).sum()}/11) | Worst: {s.min():+.2f}% | Nov 2026 (old GAP): {s.loc['2026-11']:+.2f}%")
    # Also full 59 months
    s_all = gm * g["GAP"] + vm * v2_mo
    print(f"Full 59 mos      : Mean: {s_all.mean():+.2f}%/mo ({s_all.mean()*12:+.0f}%/yr) | WinMo: {(s_all>0).mean()*100:.1f}% ({(s_all>0).sum()}/59) | Worst: {s_all.min():+.2f}%")
