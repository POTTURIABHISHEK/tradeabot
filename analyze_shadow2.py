import pandas as pd

shadow = pd.read_csv(r"C:\Users\User\Desktop\Abhi-Trading\output\backtest_adaptive_shadow.csv")
sig = pd.read_csv(r"C:\Users\User\Desktop\Abhi-Trading\output\backtest_adaptive_signals.csv")

merged = shadow.merge(sig, on=["time", "symbol", "reason"], how="inner")
print(f"Merged shadow signals: {len(merged)}")
print("\n=== Avg R-Multiple by Trigger in Shadow ===")
print(merged.groupby("trigger")[["r_multiple", "net_pnl"]].agg(["count", "mean", "sum"]))

print("\n=== Avg R-Multiple by Reason ===")
print(merged.groupby("reason")["r_multiple"].agg(["count", "mean"]).sort_values("count", ascending=False).head(20))
