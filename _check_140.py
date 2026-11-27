import pandas as pd

g = pd.read_csv("output/growth_monthly.csv", index_col=0)
g.index = pd.PeriodIndex(g.index, freq="M")
v2 = pd.read_csv("output/strangle_replay_v2.csv")
v2["ym"] = pd.to_datetime(v2["entry"]).dt.to_period("M")
v2_mo = (v2.groupby("ym")["pnl_rs"].sum() / 195_000.0 * 100).reindex(g.index, fill_value=0.0)

for lev, wg in [(2.4, 0.90), (2.5, 0.90), (2.6, 0.90), (2.6, 0.85)]:
    s = wg * (lev / 2.0 * g["GAP"]) + (1 - wg) * v2_mo
    print(f"GAP({lev}x)={int(wg*100)}% + V2={int((1-wg)*100)}% -> Mean: {s.mean():+.2f}%/mo ({s.mean()*12:+.0f}%/yr) | WinMo: {(s>0).mean()*100:.1f}% ({(s<0).sum()} losing/59) | Worst: {s.min():+.2f}% | Best: {s.max():+.2f}%")
