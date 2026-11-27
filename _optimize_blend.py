import numpy as np
import pandas as pd

g = pd.read_csv("output/growth_monthly.csv", index_col=0)
g.index = pd.PeriodIndex(g.index, freq="M")

v2 = pd.read_csv("output/strangle_replay_v2.csv")
v2["ym"] = pd.to_datetime(v2["entry"]).dt.to_period("M")
# V2 margin ~195k -> monthly % on 195k
v2_mo = (v2.groupby("ym")["pnl_rs"].sum() / 195_000.0 * 100).reindex(g.index, fill_value=0.0)

v3 = pd.read_csv("output/strangle_replay_v3.csv")
v3["ym"] = pd.to_datetime(v3["entry"]).dt.to_period("M")
# V3 margin ~34.3k -> monthly % on 34.3k
v3_mo = (v3.groupby("ym")["pnl_rs"].sum() / 34_266.0 * 100).reindex(g.index, fill_value=0.0)

df = pd.DataFrame({
    "GAP": g["GAP"],
    "SWING": g["SWING"],
    "V2_99WR": v2_mo,
    "V3_1D": v3_mo,
}).dropna()

print("=== Individual Monthly Stats (2022-01 to 2026-11, 59 months) ===")
for c in df.columns:
    s = df[c]
    print(f"{c:10s} | Mean: {s.mean():+6.2f}%/mo | WinMo: {(s>0).mean()*100:5.1f}% | LosingMo: {(s<0).sum():2d}/59 | WorstMo: {s.min():+6.2f}% | BestMo: {s.max():+6.2f}%")

print("\n=== Blends (Capital Allocation % across GAP / V3_1D / V2_99WR / SWING) ===")
# Also test leveraging GAP up to 1.25x (i.e. 2.5x gap sizing instead of 2x) blended with V3/V2
best_blends = []
for w_gap in (0.6, 0.7, 0.8, 0.9, 1.0):
    for w_v3 in (0.0, 0.1, 0.2, 0.3, 0.4):
        for w_v2 in (0.0, 0.1, 0.2):
            for w_sw in (0.0, 0.1, 0.2):
                if abs((w_gap + w_v3 + w_v2 + w_sw) - 1.0) > 1e-6:
                    continue
                s = w_gap * df["GAP"] + w_v3 * df["V3_1D"] + w_v2 * df["V2_99WR"] + w_sw * df["SWING"]
                best_blends.append({
                    "weights": f"GAP={int(w_gap*100)}% V3={int(w_v3*100)}% V2={int(w_v2*100)}% SW={int(w_sw*100)}%",
                    "mean": s.mean(),
                    "win_mo": (s > 0).mean() * 100,
                    "losing_cnt": int((s < 0).sum()),
                    "worst": s.min(),
                    "sharpe": s.mean() / s.std() if s.std() > 0 else 0,
                })

res = pd.DataFrame(best_blends)
# Filter for >= 7.0%/mo and sort by highest win_mo and smallest worst loss
top = res.sort_values(["win_mo", "worst", "mean"], ascending=[False, False, False]).head(8)
print(top.to_string(index=False))

# Also show GAP 2.5x (=1.25 * GAP) blended with V3 (34k margin) or V2
print("\n=== High-ROI Blend (GAP at 2.5x size + V3 1-Day Condor + SWING) ===")
for w_gap, w_v3, w_sw in [(0.80, 0.20, 0.0), (0.75, 0.15, 0.10), (0.85, 0.15, 0.0)]:
    s = w_gap * (1.25 * df["GAP"]) + w_v3 * df["V3_1D"] + w_sw * df["SWING"]
    print(f"GAP2.5x={int(w_gap*100)}% V3={int(w_v3*100)}% SW={int(w_sw*100)}% | Mean: {s.mean():+6.2f}%/mo (~{s.mean()*12:+.0f}%/yr) | WinMo: {(s>0).mean()*100:5.1f}% ({(s<0).sum()} losing/59) | WorstMo: {s.min():+6.2f}% | BestMo: {s.max():+6.2f}%")
