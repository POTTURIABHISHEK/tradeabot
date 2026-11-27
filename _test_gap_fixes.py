import pandas as pd
from datetime import date
from nse_agent import daily_report as R
from nse_agent.costs import CostModel, DEFAULT_COSTS

NEO_COSTS = CostModel(brokerage_flat=0.0, brokerage_pct=0.0)

# Test on all recorded live days in output/live/
days = []
for f in sorted(R.LIVE.glob("*_trades.csv")):
    d = date(int(f.stem[:4]), int(f.stem[4:6]), int(f.stem[6:8]))
    if not R.market_closed(d):
        days.append(d)

print(f"Found {len(days)} live recorded days: {days[0]} to {days[-1]}")

for label, lev, skip_lock, use_neo in [
    ("H current (2.0x, Rs10 brok)", 2.0, False, False),
    ("H + Kotak Neo 0-brok (2.0x)", 2.0, False, True),
    ("H + Kotak Neo 0-brok (2.3x)", 2.3, False, True),
]:
    tot = 0.0
    wins = 0
    n_trades = 0
    for d in days:
        t = R.day_trades_e(d, size_by_gap=True, skip_lock=skip_lock, cap=R.START_CAPITAL, n=4, lev=lev)
        if t.empty:
            continue
        if use_neo:
            # Recalculate with zero flat brokerage (only statutory taxes + 0.003 slip)
            for idx_r, r in t.iterrows():
                side_str = "BUY" if r["side"] == "LONG" else "SELL"
                chg_old = DEFAULT_COSTS.round_trip(r["entry"], r["exit"], int(r["qty"]), side_str)
                chg_new = NEO_COSTS.round_trip(r["entry"], r["exit"], int(r["qty"]), side_str)
                pnl = r["net_rs"] + (chg_old - chg_new)
                tot += pnl
                wins += int(pnl > 0)
                n_trades += 1
        else:
            tot += t["net_rs"].sum()
            wins += int((t["net_rs"] > 0).sum())
            n_trades += len(t)
    wr = (wins / n_trades * 100) if n_trades else 0
    print(f"{label:45s} | Trades={n_trades:3d} | WR={wr:5.1f}% | Net=Rs {tot:+9,.2f}")
