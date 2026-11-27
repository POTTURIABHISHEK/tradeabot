import pandas as pd

df = pd.read_csv(r"C:\Users\User\Desktop\Abhi-Trading\output\backtest_adaptive_trades.csv")

print("=== Performance by Trigger ===")
print(df.groupby("trigger")[["net_pnl", "costs", "mfe_r", "mae_r"]].agg(["count", "mean", "sum"]))

print("\n=== Performance by Score Deciles ===")
df["score_bin"] = pd.qcut(df["score"], q=4, duplicates="drop")
print(df.groupby("score_bin")[["net_pnl", "costs"]].agg(["count", "mean", "sum"]))

print("\n=== Performance by Side ===")
print(df.groupby("side")[["net_pnl", "costs"]].agg(["count", "mean", "sum"]))

print("\n=== Win Rate by Trigger ===")
for trig, g in df.groupby("trigger"):
    w = (g["net_pnl"] > 0).mean()
    print(f"Trigger {trig}: count={len(g)}, win_rate={w*100:.1f}%, net={g['net_pnl'].sum():.2f}")

print("\n=== Win Rate by Side ===")
for s, g in df.groupby("side"):
    w = (g["net_pnl"] > 0).mean()
    print(f"Side {s}: count={len(g)}, win_rate={w*100:.1f}%, net={g['net_pnl'].sum():.2f}")

print("\n=== Performance by Entry Hour/Minute ===")
df["hour"] = pd.to_datetime(df["opened"]).dt.strftime("%H:%M")
print(df.groupby("hour")[["net_pnl", "costs"]].agg(["count", "sum"]))
