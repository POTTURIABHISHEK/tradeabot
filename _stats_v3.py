import pandas as pd

df = pd.read_csv("output/strangle_replay_v3.csv")
w = df[df.pnl_rs > 0]
l = df[df.pnl_rs <= 0]
cum = df.pnl_rs.cumsum()
dd = (cum - cum.cummax()).min()
# Margin per 1 lot for 1.5% wing Iron Condor = max(wc - kc, kp - wp) * lot - credit * lot + buffer
avg_width = (df["wc"] - df["kc"]).mean()
avg_margin = avg_width * 75 - df["credit"].mean() * 75 + 10_000
mo_pct = (df.pnl_rs.mean() * 4.33 / avg_margin) * 100

print(f"V3 Cycles: {len(df)} | Wins: {len(w)} ({len(w)/len(df)*100:.1f}%) | Losses: {len(l)}")
print(f"Total Net: Rs {df.pnl_rs.sum():+,.0f} | Avg/Wk: Rs {df.pnl_rs.mean():+,.0f}")
print(f"Avg Win: Rs {w.pnl_rs.mean():+,.0f} | Smallest Win: Rs {w.pnl_rs.min():+,.0f} | Largest Win: Rs {w.pnl_rs.max():+,.0f}")
print(f"Avg Loss: Rs {l.pnl_rs.mean():+,.0f} | Worst Week: Rs {df.pnl_rs.min():+,.0f} | MaxDD: Rs {dd:+,.0f}")
print(f"Est Margin/Lot: Rs {avg_margin:,.0f} | Monthly % Return on Margin: {mo_pct:+.2f}%/mo")
