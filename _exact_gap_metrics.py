from datetime import date
import pandas as pd
from nse_agent import daily_report as R

h = R.history(date.today())
trades = []
for d in h["day"]:
    cap = R.cap_before(h, d, "net_h")
    t = R.day_trades_e(d, size_by_gap=True, cap=cap, n=4, lev=2.3)
    if not t.empty:
        trades.append(t)
df = pd.concat(trades, ignore_index=True)

print(f"Live Trades (11 days): {len(df)} | Wins: {(df.net_rs > 0).sum()} | Trade Win Rate: {(df.net_rs > 0).mean()*100:.1f}%")
print(f"Day Win Rate: {(h.net_h > 0).sum()}/{len(h)} ({(h.net_h > 0).mean()*100:.1f}%)")
print(f"11-Day Total Net: Rs {h.net_h.sum():+,.2f} ({h.net_h.sum()/R.START_CAPITAL*100:+.2f}% in 11 trading days)")
print(f"Worst Day: Rs {h.net_h.min():+,.2f} ({h.net_h.min()/R.START_CAPITAL*100:+.2f}%) | Best Day: Rs {h.net_h.max():+,.2f} ({h.net_h.max()/R.START_CAPITAL*100:+.2f}%)")
