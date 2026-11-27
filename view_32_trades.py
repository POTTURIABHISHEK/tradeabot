import pandas as pd

df = pd.read_csv(r"C:\Users\User\Desktop\Abhi-Trading\output\backtest_adaptive_trades.csv")
print("=== 32 Trades Breakdown ===")
print(df[["symbol", "side", "opened", "entry", "qty", "net_pnl", "costs", "exit_reason"]].to_string())

print("\n=== Longs vs Shorts ===")
for side, g in df.groupby("side"):
    gross = g["net_pnl"].sum() + g["costs"].sum()
    w = (g["net_pnl"] > 0).mean() * 100
    print(f"Side {side}: count={len(g)}, win_rate={w:.1f}%, gross=Rs {gross:.2f}, costs=Rs {g['costs'].sum():.2f}, net=Rs {g['net_pnl'].sum():.2f}")

print("\n=== Exit Reasons ===")
print(df["exit_reason"].value_counts())
