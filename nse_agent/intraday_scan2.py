"""Intraday round 2: after a BIG move so far today, continue it or fade it, entered at 10:15 / 11:45 / 13:15, flat at 15:15.

'Big' is measured in daily ATR units so each stock is judged against its own normal range. Costs are the same as
intraday_scan (real charges on Rs 30,000 + 0.05% slippage each way). TUNING = to 2023-12-31, TEST = 2024 onward.
Total trials so far: 28 (round 1) + 72 (this round) = 100, so a result needs t above 3 in BOTH periods to count.

    python -m nse_agent.intraday_scan2
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from .intraday_scan import SPLIT, load, net_return, simulate, summarize


def move_trades(S: dict, ent: int, thr: float, vmin: float, mode: str, stop_atr: float | None) -> list[tuple]:
    rows = []
    for d in range(20, len(S["dates"])):
        atr = S["atr"][d]
        if not np.isfinite(atr) or not atr > 0 or not (S["vrel"][d] >= vmin):
            continue
        O, C = S["O"][d], S["C"][d]
        mv = (C[ent - 1] - O[0]) / atr                                # move so far today, in daily-ATR units
        if abs(mv) < thr:
            continue
        side = (1 if mv > 0 else -1) * (1 if mode == "follow" else -1)
        entry = O[ent]
        stop = entry - side * stop_atr * atr if stop_atr else (entry * 0.5 if side > 0 else entry * 1.5)
        r = simulate(S, d, side, ent, stop, None)
        if r:
            n = net_return(entry, r[0], side)
            if n is not None:
                rows.append((S["dates"][d], S["sym"], side, r[0], n, n / r[1]))
    return rows


def main() -> int:
    stocks = load(Path("market_data"))
    print(f"{len(stocks)} stocks. Net % per trade after real costs + slippage (about 0.22% hurdle).\n")
    print(f"{'variant':46s}{'| TUNING n':>11s}{'gross%':>8s}{'net%':>7s}{'t':>6s}{'| TEST n':>9s}{'gross%':>8s}{'net%':>7s}{'t':>6s}")
    keep = []
    for ent, thr, vmin, mode, stop in itertools.product((4, 10, 16), (0.5, 1.0, 1.5), (1.0, 2.0), ("follow", "fade"), (None, 1.0)):
        rows = [r for S in stocks for r in move_trades(S, ent, thr, vmin, mode, stop)]
        a, b = summarize([r for r in rows if r[0] < SPLIT]), summarize([r for r in rows if r[0] >= SPLIT])
        name = f"{mode} enter@{9 + (15 + 15 * ent) // 60}:{(15 + 15 * ent) % 60:02d} move>={thr} vol>={vmin} stop={stop}"
        print(f"{name:46s}{a['n']:>11d}{a['gross']:>8.3f}{a['net']:>7.3f}{a['t']:>6.1f}{b['n']:>9d}{b['gross']:>8.3f}{b['net']:>7.3f}{b['t']:>6.1f}", flush=True)
        if a["n"] >= 200 and b["n"] >= 200:
            keep.append((name, a, b))
    ok = [k for k in keep if k[1]["t"] > 3 and k[2]["t"] > 3]
    print(f"\nVariants with net t > 3 in BOTH tuning and test: {len(ok)} of {len(keep)}")
    for k in ok:
        print("  ", k[0], f"tuning {k[1]['net']:+.3f}%  test {k[2]['net']:+.3f}%")
    pos = [k for k in keep if k[1]["net"] > 0 and k[2]["net"] > 0]
    print(f"Variants positive net in both periods (any t): {len(pos)} of {len(keep)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
