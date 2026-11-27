import pandas as pd

shadow = pd.read_csv(r"C:\Users\User\Desktop\Abhi-Trading\output\backtest_adaptive_shadow.csv")
print("=== Shadow Columns ===")
print(shadow.columns.tolist())

print("\n=== Shadow Rejections Summary ===")
print(shadow["reason"].value_counts().head(15))

print("\n=== Shadow Performance by Trigger ===")
print(shadow.groupby("trigger")[["r_multiple", "mfe_r", "mae_r"]].agg(["count", "mean"]))

pullbacks = shadow[shadow["trigger"].str.contains("PULLBACK", na=False)]
print(f"\nTotal Pullbacks in shadow: {len(pullbacks)}")
print(pullbacks[["r_multiple", "mfe_r", "mae_r"]].describe())
