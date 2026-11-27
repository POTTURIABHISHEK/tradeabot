"""Same-day trading with a bigger account (Rs 2-3 lakh): do the cheaper costs open up an edge?

 A) stocks, Rs 1.5 lakh per trade (flat brokerage matters less): hurdle ~0.15% instead of ~0.21%
 B) the index (NIFTYBEES 15-minute as a stand-in for NIFTY) traded as a FUTURE: one lot fits in Rs 3 lakh of margin;
    round-trip cost + slippage taken as 0.05% of notional (STT 0.0125% on the sell, exchange/stamp/brokerage tiny).
Same 28 + 72 fixed variants as before; TUNING to 2023-12-31, TEST 2024 onward; a variant must be positive net in both.

    python -m nse_agent.intraday_capital
"""
from __future__ import annotations

import itertools
from pathlib import Path

from . import intraday_scan as X
from . import intraday_scan2 as Y

FUT_COST = 0.0005


def variants():
    for stop_kind, m, vmin, align in itertools.product(("mid", "opp"), (None, 1.5, 3.0), (1.0, 2.0), (False, True)):
        yield f"ORB {stop_kind} tgt={m} vol>={vmin} aligned={align}", lambda S, a=(stop_kind, m, vmin, align): X.orb_trades(S, *a)
    for g, f in itertools.product((0.008, 0.015), (True, False)):
        yield f"FADE gap>={100 * g:.1f}% fill={f}", lambda S, a=(g, f): X.fade_trades(S, *a)
    for ent, thr, vmin, mode, stop in itertools.product((4, 10, 16), (0.5, 1.0, 1.5), (1.0, 2.0), ("follow", "fade"), (None, 1.0)):
        yield f"{mode} @{ent} move>={thr} vol>={vmin} stop={stop}", lambda S, a=(ent, thr, vmin, mode, stop): Y.move_trades(S, *a)


def scan(stocks, label, show_all=False):
    both, total, best = [], 0, None
    for name, fn in variants():
        rows = [r for S in stocks for r in fn(S)]
        a = X.summarize([r for r in rows if r[0] < X.SPLIT])
        b = X.summarize([r for r in rows if r[0] >= X.SPLIT])
        if a["n"] < 30 or b["n"] < 30:
            continue
        total += 1
        if show_all:
            print(f"  {name:44s} tune n={a['n']:<5d}{a['gross']:>7.3f}{a['net']:>7.3f} | test n={b['n']:<5d}{b['gross']:>7.3f}{b['net']:>7.3f} t={b['t']:.1f}", flush=True)
        if a["net"] > 0 and b["net"] > 0:
            both.append((name, a, b))
        if best is None or b["net"] > best[2]["net"]:
            best = (name, a, b)
    print(f"{label}: variants tested {total}; positive net after costs in BOTH periods: {len(both)}")
    for n, a, b in both:
        print(f"    {n}: tune {a['net']:+.3f}% (n={a['n']}, t={a['t']:.1f})  test {b['net']:+.3f}% (n={b['n']}, t={b['t']:.1f})")
    print(f"    best test net of all: {best[0]} -> {best[2]['net']:+.3f}% per trade (gross {best[2]['gross']:+.3f}%), tune {best[1]['net']:+.3f}%\n")


def main() -> int:
    allst = X.load(Path("market_data"))
    stocks = [S for S in allst if S["sym"] != "NIFTY"]
    index = [S for S in allst if S["sym"] == "NIFTY"]
    X.NOTIONAL = 150_000.0
    print(f"A) {len(stocks)} stocks at Rs {X.NOTIONAL:,.0f} per trade (real charges + 0.05% slippage each way)")
    scan(stocks, "A stocks, bigger size")
    orig = X.net_return
    def fut_net(entry, gross, side):
        return gross - FUT_COST
    X.net_return = Y.net_return = fut_net
    print(f"B) NIFTY index future proxy, cost {100 * FUT_COST:.2f}% per round trip, {len(index[0]['dates'])} days")
    scan(index, "B index future", show_all=False)
    X.net_return = Y.net_return = orig
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
