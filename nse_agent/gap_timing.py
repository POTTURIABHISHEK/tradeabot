"""When to get in and out of a gap-fade trade, tested on 15-minute candles (about 200 liquid stocks, Jul 2022 to Oct 2026).

    python -m nse_agent.gap_timing

Events: stock gaps 4% to under 20% at the 09:15 open against the previous day's last close. Fade it (short a gap-up, buy a gap-down). Cost 0.45% round trip.
Variants (all on the same events): ENTRY at the 09:15 open | 09:30 open | 09:45 open | 09:30 open only if the first 15 minutes already moved toward filling the gap;
EXIT at 10:15 / 11:15 / 12:15 / 13:15 / 14:15 / 15:15; and intraday STOPS of 3% / 5% / 8% against the entry (checked candle by candle on high and low,
filled at the stop price, 0.1% extra slippage), otherwise out at 15:15. Train = before 2024-07-01, test = after. Read-only research.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

DEEP = Path("market_data") / "deep"
SPLIT = pd.Timestamp("2024-07-01")
COST = 0.0045
TIMES = ["09:15", "09:30", "09:45", "10:00", "10:15", "10:30", "10:45", "11:00", "11:15", "11:30", "11:45", "12:00", "12:15", "12:30", "12:45", "13:00",
         "13:15", "13:30", "13:45", "14:00", "14:15", "14:30", "14:45", "15:00"]


def collect():
    ev = []
    for p in sorted(DEEP.glob("*.csv")):
        if p.stem == "NIFTY":
            continue
        try:
            d = pd.read_csv(p, parse_dates=["datetime"])
            d = d[d.volume >= 0]
            d["date"] = d.datetime.dt.normalize()
            d["t"] = d.datetime.dt.strftime("%H:%M")
            d = d[(d.t >= "09:15") & (d.t <= "15:00")]
            lastc = d.groupby("date").close.last()
            prevc = lastc.shift(1)
            for date, g in d.groupby("date"):
                pc = prevc.get(date)
                if not (pc and pc > 0):
                    continue
                g = g.set_index("t")
                if "09:15" not in g.index or "15:00" not in g.index:
                    continue
                o = float(g.loc["09:15", "open"])
                gap = o / pc - 1
                if not (0.04 <= abs(gap) < 0.20):
                    continue
                path = g.reindex(TIMES)
                ev.append(dict(sym=p.stem, date=date, gap=gap, o=path.open.to_numpy(float), h=path.high.to_numpy(float), l=path.low.to_numpy(float), c=path.close.to_numpy(float)))
        except Exception:
            pass
    return ev


def trade(e, entry_i, exit_i, stop=None, confirm=False):
    side = -1 if e["gap"] > 0 else 1                         # fade
    if confirm and not (side * (e["c"][0] - e["o"][0]) > 0):  # first candle must have moved toward filling the gap
        return None
    px = e["o"][entry_i]
    if not np.isfinite(px) or px <= 0:
        return None
    if stop:
        for k in range(entry_i, exit_i + 1):
            hi, lo = e["h"][k], e["l"][k]
            if side < 0 and np.isfinite(hi) and hi >= px * (1 + stop):
                return -stop - 0.001 - COST
            if side > 0 and np.isfinite(lo) and lo <= px * (1 - stop):
                return -stop - 0.001 - COST
    x = e["c"][exit_i]
    if not np.isfinite(x):
        return None
    return side * (x / px - 1) - COST


def main() -> int:
    ev = collect()
    print(f"gap events (4-20%) in the 15-minute data: {len(ev):,}; train {sum(1 for e in ev if e['date'] < SPLIT):,}, test {sum(1 for e in ev if e['date'] >= SPLIT):,}")
    T = {t: i for i, t in enumerate(TIMES)}
    last = T["15:00"]

    def show(name, fn):
        a = [x for e in ev if e["date"] < SPLIT for x in [fn(e)] if x is not None]
        b = [x for e in ev if e["date"] >= SPLIT for x in [fn(e)] if x is not None]
        if len(a) < 100 or len(b) < 100:
            print(f"  {name:48s} too few")
            return
        print(f"  {name:48s} train n={len(a):4d} {100 * np.mean(a):+6.2f}% win {100 * np.mean(np.array(a) > 0):3.0f}% | TEST n={len(b):4d} {100 * np.mean(b):+6.2f}% win {100 * np.mean(np.array(b) > 0):3.0f}% (harsh {100 * (np.mean(b) - 0.003):+6.2f}%)")
    print("\nEXIT TIME (enter at the 09:15 open)")
    for t in ("10:15", "11:15", "12:15", "13:15", "14:15", "15:00"):
        show(f"exit at {'15:15' if t == '15:00' else t}", lambda e, t=t: trade(e, 0, T[t] - 1 if t != "15:00" else last))
    print("\nENTRY TIME (exit 15:15)")
    show("enter 09:15 (now)", lambda e: trade(e, 0, last))
    show("enter 09:30 open", lambda e: trade(e, T["09:30"], last))
    show("enter 09:45 open", lambda e: trade(e, T["09:45"], last))
    show("enter 09:30 only if the first 15 min moved toward fill", lambda e: trade(e, T["09:30"], last, confirm=True))
    show("enter 09:15 only if the first 15 min moved toward fill", lambda e: trade(e, 0, last, confirm=True) if (-1 if e['gap'] > 0 else 1) * (e['c'][0] - e['o'][0]) > 0 else None)
    print("\nINTRADAY STOPS (enter 09:15, otherwise out at 15:15)")
    for s in (0.03, 0.05, 0.08):
        show(f"stop {s:.0%}", lambda e, s=s: trade(e, 0, last, stop=s))
    return 0

if __name__ == "__main__":
    sys.exit(main())
