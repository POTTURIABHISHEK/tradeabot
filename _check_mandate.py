import pandas as pd

g = pd.read_csv("output/growth_monthly.csv", index_col=0)
g.index = pd.PeriodIndex(g.index, freq="M")
v2 = pd.read_csv("output/strangle_replay_v2.csv")
v2["ym"] = pd.to_datetime(v2["entry"]).dt.to_period("M")
v2_mo = (v2.groupby("ym")["pnl_rs"].sum() / 195_000.0 * 100).reindex(g.index, fill_value=0.0)

print("=== Testing Pledged / Blended GAP + V2 against 4 Mandate Targets ===")
for gap_mult, v2_mult, label in [
    (1.0, 1.0, "Pledged: GAP(2.0x) + 1.0x V2 (same capital)"),
    (1.15, 1.0, "Pledged: GAP(2.3x) + 1.0x V2 (same capital)"),
    (1.15, 1.5, "Pledged: GAP(2.3x) + 1.5x V2 (same capital)"),
    (1.25, 1.0, "Pledged: GAP(2.5x) + 1.0x V2 (same capital)"),
    (1.30, 1.0, "Pledged: GAP(2.6x) + 1.0x V2 (same capital)"),
    (1.15, 2.0, "Pledged: GAP(2.3x) + 2.0x V2 (same capital)"),
]:
    s = gap_mult * g["GAP"] + v2_mult * v2_mo
    wr = (s > 0).mean() * 100
    mean = s.mean()
    ann = mean * 12
    worst = s.min()
    losing = int((s < 0).sum())
    print(f"{label:48s} | WinMo={wr:5.1f}% ({losing:2d} loss/59) | Mean={mean:+6.2f}%/mo | Ann={ann:+5.0f}%/yr | Worst={worst:+6.2f}%")
