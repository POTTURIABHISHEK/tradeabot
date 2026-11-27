import pandas as pd
from datetime import date, time as dtime
from nse_agent import daily_report as R
from nse_agent.costs import CostModel

NEO = CostModel(brokerage_flat=0.0, brokerage_pct=0.0)
days = [date(int(f.stem[:4]), int(f.stem[4:6]), int(f.stem[6:8]))
        for f in sorted(R.LIVE.glob("*_trades.csv"))
        if not R.market_closed(date(int(f.stem[:4]), int(f.stem[4:6]), int(f.stem[6:8])))]

for min_gap in (0.04, 0.035, 0.030, 0.025):
    bal = R.START_CAPITAL
    tot_trades = 0
    wins = 0
    worst_day = 0.0
    for d in days:
        f = R.LIVE / f"{d:%Y%m%d}_quotes.csv"
        q = pd.read_csv(f, usecols=["ts", "sym", "ltp", "open", "prev", "high", "low"])
        q["t"] = pd.to_datetime(d.isoformat() + " " + q["ts"])
        q = q.sort_values("t")
        first = q[(q.t.dt.time >= dtime(9, 15)) & (q.open > 0) & (q.prev > 0)].groupby("sym").first()
        ex = q[(q.t.dt.time >= dtime(15, 10)) & (q.t.dt.time <= dtime(15, 25)) & (q.ltp > 0)].groupby("sym").last()
        first["gap"] = first.open / first.prev - 1
        c = first[(first.gap.abs() >= min_gap) & (first.gap.abs() < 0.20) & first.index.isin(ex.index) & (first.index != "NIFTYBEES")].copy()
        c = c[[(ex.loc[s].low != ex.loc[s].high) for s in c.index]]
        c = c.reindex(c.gap.abs().sort_values(ascending=False).index).head(4)
        if not len(c):
            continue
        unit = (2.6 * bal / 4) * (c.gap.abs() / 0.06).clip(0.5, 2.0)
        unit = unit * min(1.0, 2.6 * bal / unit.sum())
        q_win = q[(q.t.dt.time >= dtime(9, 15)) & (q.t.dt.time <= dtime(15, 25)) & (q.ltp > 0)]
        day_pnl = 0.0
        for sym, r in c.iterrows():
            side = -1 if r.gap > 0 else 1
            entry, out = float(r.open), float(ex.loc[sym].ltp)
            stop_px = entry * (1 - 0.035) if side > 0 else entry * (1 + 0.035)
            best_mv = 0.0
            for px in q_win[q_win.sym == sym].ltp.to_numpy(float):
                mv = side * (px / entry - 1)
                best_mv = max(best_mv, mv)
                if best_mv >= 0.020:
                    lock_px = entry * (1 + 0.005) if side > 0 else entry * (1 - 0.005)
                    stop_px = max(stop_px, lock_px) if side > 0 else min(stop_px, lock_px)
                if best_mv >= 0.025:
                    tr_px = entry * (1 + best_mv - 0.025) if side > 0 else entry * (1 - (best_mv - 0.025))
                    stop_px = max(stop_px, tr_px) if side > 0 else min(stop_px, tr_px)
                if (side > 0 and px <= stop_px) or (side < 0 and px >= stop_px):
                    out = stop_px
                    break
            qty = int(unit[sym] // entry)
            if qty < 1:
                continue
            gross = side * (out / entry - 1)
            chg = NEO.round_trip(entry, out, qty, "BUY" if side > 0 else "SELL") / (qty * entry)
            pnl = (gross - chg - 0.003) * qty * entry
            day_pnl += pnl
            wins += int(pnl > 0)
            tot_trades += 1
        bal += day_pnl
        worst_day = min(worst_day, day_pnl)
    net = bal - R.START_CAPITAL
    print(f"min_gap={min_gap*100:.1f}% | Trades={tot_trades:2d} | WR={wins/tot_trades*100:5.1f}% | 11-Day Net=Rs {net:+8,.2f} ({net/R.START_CAPITAL*100:+5.2f}%) | WorstDay=Rs {worst_day:+8,.2f}")
