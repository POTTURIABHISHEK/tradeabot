import pandas as pd
from datetime import date, time as dtime
from nse_agent import daily_report as R
from nse_agent.costs import CostModel

NEO = CostModel(brokerage_flat=0.0, brokerage_pct=0.0)
days = [date(int(f.stem[:4]), int(f.stem[4:6]), int(f.stem[6:8]))
        for f in sorted(R.LIVE.glob("*_trades.csv"))
        if not R.market_closed(date(int(f.stem[:4]), int(f.stem[4:6]), int(f.stem[6:8])))]

def run_test(sl=0.035, be_trig=0.020, be_lock=0.005, trail=0.025, tp=None, side_filter=None):
    bal = R.START_CAPITAL
    trades = wins = 0
    worst_day = 0.0
    for d in days:
        q = pd.read_csv(R.LIVE / f"{d:%Y%m%d}_quotes.csv", usecols=["ts", "sym", "ltp", "open", "prev", "high", "low"])
        q["t"] = pd.to_datetime(d.isoformat() + " " + q["ts"])
        q = q.sort_values("t")
        first = q[(q.t.dt.time >= dtime(9, 15)) & (q.open > 0) & (q.prev > 0)].groupby("sym").first()
        ex = q[(q.t.dt.time >= dtime(15, 10)) & (q.t.dt.time <= dtime(15, 25)) & (q.ltp > 0)].groupby("sym").last()
        first["gap"] = first.open / first.prev - 1
        c = first[(first.gap.abs() >= 0.035) & (first.gap.abs() < 0.20) & (first.open >= 50.0) & first.index.isin(ex.index) & (first.index != "NIFTYBEES")].copy()
        c = c[[(ex.loc[s].low != ex.loc[s].high) for s in c.index]]
        if side_filter == "SHORT":
            c = c[c.gap > 0]
        elif side_filter == "LONG":
            c = c[c.gap < 0]
        c = c.reindex(c.gap.abs().sort_values(ascending=False).index).head(4)
        if not len(c):
            continue
        unit = (2.6 * bal / 4) * (c.gap.abs() / 0.06).clip(0.5, 2.0)
        unit = unit * min(1.0, 2.6 * bal / unit.sum())
        q_win = q[(q.t.dt.time >= dtime(9, 15)) & (q.t.dt.time <= dtime(15, 25)) & (q.ltp > 0)]
        day_pnl = 0.0
        for sym, r in c.iterrows():
            side = -1 if r.gap > 0 else 1
            entry = float(r.open)
            out = float(ex.loc[sym].ltp)
            stop_px = entry * (1 - sl) if side > 0 else entry * (1 + sl)
            best_mv = 0.0
            for px in q_win[q_win.sym == sym].ltp.to_numpy(float):
                mv = side * (px / entry - 1)
                best_mv = max(best_mv, mv)
                if tp is not None and mv >= tp:
                    out = entry * (1 + tp) if side > 0 else entry * (1 - tp)
                    break
                if be_trig is not None and best_mv >= be_trig:
                    lock_px = entry * (1 + be_lock) if side > 0 else entry * (1 - be_lock)
                    stop_px = max(stop_px, lock_px) if side > 0 else min(stop_px, lock_px)
                if trail is not None and best_mv >= trail:
                    tr_px = entry * (1 + best_mv - trail) if side > 0 else entry * (1 - (best_mv - trail))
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
            trades += 1
        bal += day_pnl
        worst_day = min(worst_day, day_pnl)
    net = bal - R.START_CAPITAL
    wr = wins / trades * 100 if trades else 0
    return trades, wr, net, worst_day

tests = [
    ("Current (SL 3.5%, BE 2%->0.5%, Trail 2.5%)", dict()),
    ("SL 4.5% + BE 1.0%->0.4% + Trail 2.5%", dict(sl=0.045, be_trig=0.010, be_lock=0.004)),
    ("SL 5.0% + BE 1.0%->0.4% + Trail 2.5%", dict(sl=0.050, be_trig=0.010, be_lock=0.004)),
    ("SL 6.0% + BE 1.0%->0.4% + Trail 2.5%", dict(sl=0.060, be_trig=0.010, be_lock=0.004)),
    ("SL 5.0% + BE 0.8%->0.3% + Trail 2.5%", dict(sl=0.050, be_trig=0.008, be_lock=0.003)),
    ("SL 3.5% + BE 0.8%->0.3% + Trail 2.5%", dict(sl=0.035, be_trig=0.008, be_lock=0.003)),
    ("SHORT-only + SL 3.5% + BE 1.0%->0.4%", dict(sl=0.035, be_trig=0.010, be_lock=0.004, side_filter="SHORT")),
]

for lbl, kw in tests:
    n, wr, net, wd = run_test(**kw)
    print(f"{lbl:44s} | Trades={n:2d} | WR={wr:5.1f}% | Net=Rs {net:+9,.2f} ({net/R.START_CAPITAL*100:+5.2f}%) | WorstDay=Rs {wd:+8,.2f}")
