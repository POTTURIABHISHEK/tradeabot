import pandas as pd
from datetime import date, time as dtime
from nse_agent import daily_report as R
from nse_agent.costs import CostModel

NEO = CostModel(brokerage_flat=0.0, brokerage_pct=0.0)
days = [date(int(f.stem[:4]), int(f.stem[4:6]), int(f.stem[6:8]))
        for f in sorted(R.LIVE.glob("*_trades.csv"))
        if not R.market_closed(date(int(f.stem[:4]), int(f.stem[4:6]), int(f.stem[6:8])))]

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
        sub = q[q["sym"] == sym]
        path = list(zip(sub["t"].dt.time.to_list(), sub["ltp"].to_numpy(float)))
        trade_paths.append((d, sym, r["side"], float(r["entry"]), float(r["exit"]), int(r["qty"]), path))

def sim(sl=0.035, be_trig=None, be_lock=0.005, trail=None, tp=None):
    tot = 0.0
    wins = 0
    worst = 0.0
    for d, sym, side_str, entry, ex, qty, path in trade_paths:
        side = 1 if side_str == "LONG" else -1
        out = ex
        stop_px = entry * (1 - sl) if side > 0 else entry * (1 + sl)
        best_mv = 0.0
        for tm, px in path:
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
        gross = side * (out / entry - 1)
        chg = NEO.round_trip(entry, out, qty, "BUY" if side > 0 else "SELL") / (qty * entry)
        pnl = (gross - chg - 0.003) * qty * entry
        tot += pnl
        wins += int(pnl > 0)
        worst = min(worst, pnl)
    return len(trade_paths), wins / len(trade_paths) * 100, tot, worst

tests = [
    ("Base (-3.5% SL only)", dict(sl=0.035)),
    ("SL -3.5% + BE @ +2.0% -> +0.5%", dict(sl=0.035, be_trig=0.020, be_lock=0.005)),
    ("SL -3.5% + BE @ +2.5% -> +0.8%", dict(sl=0.035, be_trig=0.025, be_lock=0.008)),
    ("SL -3.5% + BE @ +3.0% -> +1.0%", dict(sl=0.035, be_trig=0.030, be_lock=0.010)),
    ("SL -3.5% + Trail 2.5%", dict(sl=0.035, trail=0.025)),
    ("SL -3.5% + Trail 3.0%", dict(sl=0.035, trail=0.030)),
    ("SL -3.5% + BE(+2.0->+0.5%) + TP 10%", dict(sl=0.035, be_trig=0.020, be_lock=0.005, tp=0.10)),
]

for lbl, kw in tests:
    n, wr, tot, worst = sim(**kw)
    print(f"{lbl:36s} | Trades={n} | WR={wr:5.1f}% | Net=Rs {tot:+8,.2f} | Worst=Rs {worst:+8,.2f}")
