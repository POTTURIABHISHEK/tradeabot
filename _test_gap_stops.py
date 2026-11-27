import pandas as pd
from datetime import date, time as dtime
from nse_agent import daily_report as R
from nse_agent.costs import CostModel

NEO = CostModel(brokerage_flat=0.0, brokerage_pct=0.0)
days = [date(int(f.stem[:4]), int(f.stem[4:6]), int(f.stem[6:8]))
        for f in sorted(R.LIVE.glob("*_trades.csv"))
        if not R.market_closed(date(int(f.stem[:4]), int(f.stem[4:6]), int(f.stem[6:8])))]

# Load actual quote paths for each trade
trade_paths = []
for d in days:
    t = R.day_trades_e(d, size_by_gap=True, cap=R.START_CAPITAL, n=4, lev=2.3)
    if t.empty:
        continue
    q = pd.read_csv(R.LIVE / f"{d:%Y%m%d}_quotes.csv", usecols=["ts", "sym", "ltp"])
    q["t"] = pd.to_datetime(d.isoformat() + " " + q["ts"])
    q = q[(q["t"].dt.time >= dtime(9, 15)) & (q["t"].dt.time <= dtime(15, 25)) & (q["ltp"] > 0)].sort_values("t")
    for _, r in t.iterrows():
        sym = r["sym"]
        path = q[q["sym"] == sym]["ltp"].to_numpy(float)
        trade_paths.append((d, sym, r["side"], float(r["entry"]), float(r["exit"]), int(r["qty"]), path))

for sl_pct in (None, 0.035, 0.04, 0.05, 0.06, 0.07):
    tot = 0.0
    wins = 0
    worst = 0.0
    for d, sym, side_str, entry, ex, qty, path in trade_paths:
        side = 1 if side_str == "LONG" else -1
        out = ex
        if sl_pct is not None and len(path):
            stop_px = entry * (1 - sl_pct) if side > 0 else entry * (1 + sl_pct)
            for px in path:
                if (side > 0 and px <= stop_px) or (side < 0 and px >= stop_px):
                    out = stop_px
                    break
        gross = side * (out / entry - 1)
        chg = NEO.round_trip(entry, out, qty, "BUY" if side > 0 else "SELL") / (qty * entry)
        pnl = (gross - chg - 0.003) * qty * entry
        tot += pnl
        wins += int(pnl > 0)
        worst = min(worst, pnl)
    lbl = "No stop" if sl_pct is None else f"Stop -{sl_pct*100:.1f}%"
    print(f"{lbl:12s} | Trades={len(trade_paths)} | WR={wins/len(trade_paths)*100:5.1f}% | Net=Rs {tot:+8,.2f} | Worst=Rs {worst:+8,.2f}")
