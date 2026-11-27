"""Forward PAPER account for the short-term swing sleeve. It never sends orders.

    python -m nse_agent.swing_paper run       # after the evening NSE file is out (about 19:50): fills, exits and new signals, one trading day at a time
    python -m nse_agent.swing_paper status

Rule (from component_swing.py, cut-offs from the 2016-21 events, fixed before this test started):
  signal   at a day's close, an F&O stock that FIRST closes within 2% of its 52-week high, with turnover (20-day average) of at least Rs 1 crore, a close under the
           price cut-off, up at least the 60-day cut-off over the previous 60 days, while NIFTY 500 closes above its 200-day average
  entry    the NEXT trading day's open (the signal is written down before that open)
  size     one tenth of the account's current balance per stock (Rs 60,000 plus the result of closed trades, so it shrinks after a loss and grows after a profit), at most 10 open (open + waiting) at once
  exit     the close 20 trading days after the signal day
  cost     0.4% of the money for the round trip
Prices come from NSE's official daily files (market_data/bhav/raw); closes are adjusted for splits and bonuses using NSE's own adjusted previous close. '52-week high' = the highest close of the past 252 trading days, as in the backtest.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("market_data/bhav/raw")
STATE = Path("output/swing_paper.json")
START_CAPITAL, MAXN, HOLD, COST = 60_000.0, 10, 15, 0.004          # each of the 10 slots is one tenth of the account's CURRENT balance; 15-day hold


def _days() -> list[str]:
    out = []
    for f in sorted(RAW.glob("*.csv")):
        d = pd.Timestamp(f"{f.stem[:4]}-{f.stem[4:6]}-{f.stem[6:]}")
        if d.weekday() < 5:                                      # regular sessions only (skip the Sunday Muhurat session)
            out.append(f.stem)
    return out


def _cuts() -> tuple[float, float]:
    return 2000.0, 0.20


def _fo() -> set:
    return set(pd.read_csv("market_data/fo/stock_options_entries.csv", usecols=["symbol"]).symbol.unique())


def current_slot(s: dict) -> float:
    """Money for the next stock: one tenth of the account's balance (Rs 60,000 plus the profit or loss of every CLOSED trade so far)."""
    return (START_CAPITAL + sum(c.get("pnl_rs", 0.0) for c in s.get("closed", []))) / MAXN


def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"last_day": None, "pending": [], "open": [], "closed": [], "log": []}


def save_state(s: dict) -> None:
    STATE.write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")


def _history(stem: str, n: int = 330) -> dict:
    days = [d for d in _days() if d <= stem][-n:]
    fo = _fo()
    parts = []
    for d in days:
        x = pd.read_csv(RAW / f"{d}.csv", usecols=["symbol", "series", "open", "high", "close", "prevclose", "value"])
        x = x[(x.series == "EQ") & x.symbol.isin(fo)].drop_duplicates("symbol")
        x["date"] = d
        parts.append(x)
    df = pd.concat(parts)
    piv = lambda c: df.pivot(index="date", columns="symbol", values=c).sort_index()
    return {"open": piv("open"), "high": piv("high"), "close": piv("close"), "prev": piv("prevclose"), "value": piv("value")}


def signals(stem: str, mkt_up: bool) -> list[dict]:
    if not mkt_up:
        return []
    h = _history(stem)
    C, Hh, P, V = h["close"], h["high"], h["prev"], h["value"]
    ret = (C / P - 1).fillna(0.0)
    adj = (1 + ret).cumprod()                                     # adjusted price index (NSE's adjusted previous close removes splits and bonuses)
    hi = adj.rolling(252, min_periods=150).max()                    # the backtest used the highest CLOSE of the past 252 days
    prox = adj / hi
    ret60 = adj.shift(1) / adj.shift(61) - 1
    turn20 = V.rolling(20, min_periods=15).mean().shift(1)
    pc, rc = _cuts()
    last = prox.index[-1]
    ok = (prox.loc[last] >= 0.98) & (prox.shift(1).loc[last] < 0.98) & (turn20.loc[last] >= 1e7) & (C.loc[last] < pc) & (ret60.loc[last] >= rc)
    return [{"sym": s, "close": float(C.loc[last, s]), "ret60": float(ret60.loc[last, s]), "prox": float(prox.loc[last, s])} for s in ok[ok].index]


def market_up(day: pd.Timestamp) -> tuple[bool, float]:
    n5 = pd.read_csv("market_data/daily_index/NIFTY500.csv", parse_dates=["datetime"], index_col="datetime").sort_index()["close"]
    n5 = n5[~n5.index.duplicated()]
    n5 = n5[n5.index <= day]
    d = float(n5.iloc[-1] / n5.rolling(200).mean().iloc[-1] - 1)
    return d > 0, d


def step(s: dict, stem: str, days: list[str]) -> list[str]:
    msgs = []
    day = pd.Timestamp(f"{stem[:4]}-{stem[4:6]}-{stem[6:]}")
    today = pd.read_csv(RAW / f"{stem}.csv", usecols=["symbol", "series", "open", "close"])
    today = today[today.series == "EQ"].drop_duplicates("symbol").set_index("symbol")
    idx = days.index(stem)
    # 1) fill yesterday's signals at today's open
    still = []
    for p in s["pending"]:
        o = today.open.get(p["sym"])
        if o is not None and np.isfinite(o) and o > 0 and len(s["open"]) < MAXN:
            slot = current_slot(s)
            qty = max(1, int(slot // o))
            s["open"].append({"sym": p["sym"], "signal_day": p["signal_day"], "entry_day": str(day.date()), "entry": float(o), "qty": qty, "slot_rs": round(slot), "exit_after": days[days.index(p["signal_stem"]) + HOLD] if days.index(p["signal_stem"]) + HOLD < len(days) else None,
                              "signal_stem": p["signal_stem"]})
            msgs.append(f"BOUGHT {p['sym']} {qty} @ {o:.2f} (signal {p['signal_day']})")
        elif o is None or not np.isfinite(o):
            msgs.append(f"{p['sym']}: no open price, signal dropped")
    s["pending"] = still
    # 2) exits: the close 20 trading days after the signal day
    keep = []
    for p in s["open"]:
        due = idx >= days.index(p["signal_stem"]) + HOLD
        c = today.close.get(p["sym"])
        if due and c is not None and np.isfinite(c):
            net = (float(c) / p["entry"] - 1) - COST
            s["closed"].append({**p, "exit_day": str(day.date()), "exit": float(c), "net_pct": round(100 * net, 2), "pnl_rs": round(net * p["qty"] * p["entry"], 0)})
            msgs.append(f"SOLD {p['sym']} @ {c:.2f}: {100 * net:+.2f}% after costs")
        else:
            keep.append(p)
    s["open"] = keep
    # 3) new signals at today's close
    up, dist = market_up(day)
    sig = signals(stem, up)
    room = MAXN - len(s["open"])
    for g in sig[:max(0, room)]:
        s["pending"].append({"sym": g["sym"], "signal_day": str(day.date()), "signal_stem": stem, "close": g["close"], "ret60": round(g["ret60"], 3)})
    msgs.append(f"{day.date()}: market {'ABOVE' if up else 'below'} its 200-day average ({100 * dist:+.1f}%); {len(sig)} new signal(s)" + (f": {[g['sym'] for g in sig]}" if sig else ""))
    s["last_day"] = stem
    return msgs


def run() -> int:
    s = load_state()
    days = _days()
    todo = [d for d in days if s["last_day"] is None or d > s["last_day"]]
    if s["last_day"] is None:
        print("no state yet: use `start <YYYYMMDD>` to begin")
        return 1
    for d in todo:
        for m in step(s, d, days):
            print(m)
    save_state(s)
    status(s)
    return 0


def status(s: dict | None = None) -> None:
    s = s or load_state()
    cl = pd.DataFrame(s["closed"])
    print(f"swing paper account: last day {s['last_day']}; waiting to buy at the next open: {len(s['pending'])}; open: {len(s['open'])}; closed: {len(cl)}"
          + (f"; closed P&L Rs {cl.pnl_rs.sum():+,.0f}" if len(cl) else ""))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "start":
        st = load_state()
        st["last_day"] = sys.argv[2]
        save_state(st)
        print("started after", sys.argv[2])
    elif cmd == "run":
        sys.exit(run())
    else:
        status()
