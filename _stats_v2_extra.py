import pandas as pd

df = pd.read_csv("output/strangle_replay_v2.csv")
w = df[df.pnl_rs > 0]
l = df[df.pnl_rs <= 0]
print("Smallest win:", w.pnl_rs.min(), "Largest win:", w.pnl_rs.max())
print("Losses:", l.pnl_rs.tolist(), "Total loss:", l.pnl_rs.sum())
