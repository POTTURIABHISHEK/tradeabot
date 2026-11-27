import numpy as np
import pandas as pd

g = pd.read_csv("output/growth_monthly.csv", index_col=0)
g.index = pd.PeriodIndex(g.index, freq="M")

v2 = pd.read_csv("output/strangle_replay_v2.csv")
v2["ym"] = pd.to_datetime(v2["entry"]).dt.to_period("M")
v2_mo = (v2.groupby("ym")["pnl_rs"].sum() / 195_000.0 * 100).reindex(g.index, fill_value=0.0)

v3 = pd.read_csv("output/strangle_replay_v3.csv")
v3["ym"] = pd.to_datetime(v3["entry"]).dt.to_period("M")
v3_mo = (v3.groupby("ym")["pnl_rs"].sum() / 34_266.0 * 100).reindex(g.index, fill_value=0.0)

df = pd.DataFrame({
    "GAP20": g["GAP"],
    "GAP23": g["GAP"] * 1.15,
    "SWING": g["SWING"],
    "V2": v2_mo,
    "V3": v3_mo,
}).dropna()

rows = []
for gap_col in ("GAP20", "GAP23"):
    for wg in np.arange(0.3, 0.91, 0.1):
        for w2 in np.arange(0.0, 0.61, 0.1):
            for w3 in np.arange(0.0, 0.31, 0.1):
                for ws in np.arange(0.0, 0.31, 0.1):
                    if abs((wg + w2 + w3 + ws) - 1.0) > 1e-6:
                        continue
                    s = wg * df[gap_col] + w2 * df["V2"] + w3 * df["V3"] + ws * df["SWING"]
                    wr = (s > 0).mean() * 100
                    mean = s.mean()
                    worst = s.min()
                    losing = int((s < 0).sum())
                    if wr >= 84.5:
                        rows.append({
                            "blend": f"{gap_col}={int(round(wg*100))}% V2={int(round(w2*100))}% V3={int(round(w3*100))}% SW={int(round(ws*100))}%",
                            "win_mo%": round(wr, 1),
                            "losing": losing,
                            "mean_mo%": round(mean, 2),
                            "ann_yr%": round(mean * 12, 0),
                            "worst_mo%": round(worst, 2),
                            "best_mo%": round(s.max(), 2),
                        })

res = pd.DataFrame(rows)
if res.empty:
    print("No blend reached >=84.5% win months; showing top 10 by win_mo%:")
else:
    print(f"Found {len(res)} blends with >=84.5% winning months! Top 12 by ROI + Win%:")
    print(res.sort_values(["mean_mo%", "win_mo%", "worst_mo%"], ascending=[False, False, False]).head(12).to_string(index=False))
    print("\nTop 8 by Highest Win% (>=85%):")
    print(res.sort_values(["win_mo%", "mean_mo%"], ascending=[False, False]).head(8).to_string(index=False))
