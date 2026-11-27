from datetime import date
from nse_agent import daily_report as R

h = R.history(date.today())
print(f"Days: {len(h)} ({h['day'].iloc[0]} to {h['day'].iloc[-1]})")
print(f"H Total Net: Rs {h['net_h'].sum():+,.2f} | Final Balance: Rs {h['balance_h'].iloc[-1]:,.2f} (from Rs {R.START_CAPITAL:,.0f})")
print(f"H Return over {len(h)} trading days: {h['net_h'].sum()/R.START_CAPITAL*100:+.2f}%")
print(h[["day", "trades_h", "net_h", "balance_h"]].to_string(index=False))
