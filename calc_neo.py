import pandas as pd

df = pd.read_csv("output/backtest_adaptive_trades.csv")
longs = df[df["side"] == "BUY"].copy()

# Under Kotak Neo Trade Free Plan:
# Brokerage: Rs 0.00
# Regulatory charges (STT, Exchange turnover, SEBI, Stamp Duty, GST): ~Rs 1.80 per trade for Rs 5,000 turnover
longs["statutory_cost"] = 1.80
longs["neo_net"] = longs["net_pnl"] + longs["costs"] - longs["statutory_cost"]

wins = longs[longs["neo_net"] > 0]
gross_wins = wins["neo_net"].sum()
gross_losses = abs(longs[longs["neo_net"] < 0]["neo_net"].sum())
pf = gross_wins / gross_losses

print(f"=== Long Regime under Kotak Neo Zero-Brokerage ===")
print(f"Total Trades: {len(longs)}")
print(f"Gross PnL: Rs {longs['net_pnl'].sum() + longs['costs'].sum():.2f}")
print(f"Statutory Taxes/Charges: Rs {longs['statutory_cost'].sum():.2f}")
print(f"Net Profit: Rs {longs['neo_net'].sum():.2f}")
print(f"Win Rate: {len(wins)/len(longs)*100:.1f}%")
print(f"Profit Factor: {pf:.2f}")

# Exits breakdown
print("\nExits breakdown:")
print(longs["exit_reason"].value_counts())
