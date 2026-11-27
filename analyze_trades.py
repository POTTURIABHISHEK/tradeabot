import pandas as pd

df = pd.read_csv(r"C:\Users\User\Desktop\Abhi-Trading\output\backtest_adaptive_trades.csv")
print("=== Columns ===")
print(df.columns.tolist())

print("\n=== Exit Reasons ===")
print(df["exit_reason"].value_counts())

print("\n=== PnL Summary ===")
net = df["net_pnl"].sum()
costs = df["costs"].sum()
gross = net + costs
print(f"Total Trades: {len(df)}")
print(f"Gross PnL: Rs {gross:.2f}")
print(f"Total Costs: Rs {costs:.2f}")
print(f"Net PnL: Rs {net:.2f}")

print("\n=== Avg MFE and MAE by exit reason ===")
if "mfe_r" in df.columns:
    print(df.groupby("exit_reason")[["mfe_r", "mae_r", "net_pnl", "costs"]].mean())

print("\n=== Win / Loss counts and averages ===")
wins = df[df["net_pnl"] > 0]
losses = df[df["net_pnl"] <= 0]
print(f"Wins: {len(wins)}, avg win: Rs {wins['net_pnl'].mean():.2f}")
print(f"Losses: {len(losses)}, avg loss: Rs {losses['net_pnl'].mean():.2f}")
print(f"Win Rate: {len(wins)/len(df)*100:.1f}%")

print("\n=== Breakeven Stop Analysis ===")
bes = df[df["exit_reason"].str.contains("Breakeven", na=False)]
print(f"Breakeven count: {len(bes)}, net PnL: Rs {bes['net_pnl'].sum():.2f}, avg costs: Rs {bes['costs'].mean():.2f}")

print("\n=== Sample of First 5 Trades ===")
print(df[["symbol", "side", "opened", "closed", "entry", "qty", "net_pnl", "costs", "exit_reason"]].head(10))
