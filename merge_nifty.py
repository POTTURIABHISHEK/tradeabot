import pandas as pd
from pathlib import Path

base_dir = Path(r"C:\Users\User\Desktop\Abhi-Trading")
deep_nifty = base_dir / "market_data" / "deep" / "NIFTY.csv"
root_nifty = base_dir / "market_data" / "NIFTY.csv"

df_deep = pd.read_csv(deep_nifty)
df_root = pd.read_csv(root_nifty)

print(f"Deep rows: {len(df_deep)}, {df_deep['datetime'].iloc[0]} to {df_deep['datetime'].iloc[-1]}")
print(f"Root rows: {len(df_root)}, {df_root['datetime'].iloc[0]} to {df_root['datetime'].iloc[-1]}")

combined = pd.concat([df_deep, df_root], ignore_index=True)
combined.drop_duplicates(subset=["datetime"], keep="last", inplace=True)
combined.sort_values("datetime", inplace=True)
combined.reset_index(drop=True, inplace=True)

print(f"Combined rows: {len(combined)}, {combined['datetime'].iloc[0]} to {combined['datetime'].iloc[-1]}")

# Save backup of root_nifty first
root_nifty.rename(base_dir / "market_data" / "NIFTY_recent_backup.csv")
combined.to_csv(root_nifty, index=False)
print("Saved combined NIFTY.csv successfully!")
