import pandas as pd

df = pd.read_csv("output/strangle_replay_v2.csv")
wins = df[df.pnl_rs > 0]
losses = df[df.pnl_rs <= 0]
cum = df.pnl_rs.cumsum()
dd = (cum - cum.cummax()).min()
pf = wins.pnl_rs.sum() / abs(losses.pnl_rs.sum()) if len(losses) else float("inf")

print(f"All Cycles: {len(df)}, Wins: {len(wins)}, Losses: {len(losses)}, WR: {len(wins)/len(df)*100:.2f}%")
print(f"Total Net: Rs {df.pnl_rs.sum():+,.0f} | Avg/Wk: Rs {df.pnl_rs.mean():+,.0f}")
print(f"Avg Win: Rs {wins.pnl_rs.mean():+,.0f} | Avg Loss: Rs {losses.pnl_rs.mean():+,.0f}")
print(f"Worst Wk: Rs {df.pnl_rs.min():+,.0f} | MaxDD: Rs {dd:+,.0f} | PF: {pf:.2f}")

pr = df[df.primary]
pr_w = pr[pr.pnl_rs > 0]
pr_l = pr[pr.pnl_rs <= 0]
print(f"Primary (VIX > median): {len(pr)} wks | WR: {len(pr_w)/len(pr)*100:.2f}% | Total: Rs {pr.pnl_rs.sum():+,.0f} | Avg/Wk: Rs {pr.pnl_rs.mean():+,.0f}")

last_S = float(df.S.iloc[-1])
lot = int(df.lot.iloc[-1])
notional = last_S * lot
print(f"Latest NIFTY: {last_S:,.0f} | Lot: {lot} | Notional: Rs {notional:,.0f} | Est Margin (~10-12%): Rs {notional*0.10:,.0f} - Rs {notional*0.12:,.0f}")
