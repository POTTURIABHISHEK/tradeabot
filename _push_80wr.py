import pandas as pd
from datetime import date, time as dtime
from nse_agent import daily_report as R
from nse_agent.costs import CostModel

NEO = CostModel(brokerage_flat=0.0, brokerage_pct=0.0)
days = [date(int(f.stem[:4]), int(f.stem[4:6]), int(f.stem[6:8]))
        for f in sorted(R.LIVE.glob("*_trades.csv"))
        if not R.market_closed(date(int(f.stem[:4]), int(f.stem[4:6]), int(f.stem[6:8])))]

def test_rule(wait_time=None, confirm_fade=False, sl=0.035, be_trig=0.020, be_lock=0.005, trail=0.025):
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
        c = c.reindex(c.gap.abs().sort_values(ascending=False).index).head(4)
        if not len(c):
            continue
        unit = (2.6 * bal / 4) * (c.gap.abs() / 0.06).clip(0.5, 2.0)
        unit = unit * min(1.0, 2.6 * bal / unit.sum())
        day_pnl = 0.0
        for sym, r in c.iterrows():
            side = -1 if r.gap > 0 else 1
            open_px = float(r.open)
            sub_q = q[(q.sym == sym) & (q.t.dt.time >= (wait_time or dtime(9, 15))) & (q.t.dt.time <= dtime(15, 25)) & (q.ltp > 0)]
            if sub_q.empty:
                continue
            entry = float(sub_q.ltp.iloc[0]) if wait_time else open_px
            if confirm_fade and side * (entry / open_px - 1) <= 0:
                continue
            out = float(ex.loc[sym].ltp)
            stop_px = entry * (1 - sl) if side > 0 else entry * (1 + sl)
            best_mv = 0.0
            for px in sub_q.ltp.to_numpy(float):
                mv = side * (px / entry - 1)
                best_mv = max(best_mv, mv)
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
    ("Current (09:15, BE@2%->0.5%, Trail 2.5%)", dict()),
    ("BE@1.2%->0.3% + Trail 2.5%", dict(be_trig=0.012, be_lock=0.003)),
    ("BE@1.0%->0.4% + Trail 2.5%", dict(be_trig=0.010, be_lock=0.004)),
    ("Wait 09:20 (no confirm) + BE@1.2%", dict(wait_time=dtime(9, 20), be_trig=0.012, be_lock=0.003)),
    ("Wait 09:20 + Confirm Fade + BE@1.2%", dict(wait_time=dtime(9, 20), confirm_fade=True, be_trig=0.012, be_lock=0.003)),
    ("Wait 09:25 + Confirm Fade + BE@1.0%", dict(wait_time=dtime(9, 25), confirm_fade=True, be_trig=0.010, be_lock=0.004)),
    ("Wait 09:30 + Confirm Fade + BE@1.0%", dict(wait_time=dtime(9, 30), confirm_fade=True, be_trig=0.010, be_lock=0.004)),
]

for lbl, kw in tests:
    n, wr, net, wd = test_rule(**kw)
    print(f"{lbl:42s} | Trades={n:2d} | WR={wr:5.1f}% | Net=Rs {net:+9,.2f} ({net/R.START_CAPITAL*100:+5.2f}%) | WorstDay=Rs {wd:+8,.2f}")
