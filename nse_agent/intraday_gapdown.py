"""Stress test of the one lead the wide data found: stocks that open 3%+ lower tend to bounce by the close.

Long only. Entry at the open of the 09:15 / 09:30 / 09:45 bar (the 09:15 print is not really obtainable, so 09:30 and
09:45 are the honest cases), exit at the 15:15 open or at a stop. Costs: real intraday charges on Rs 30,000 plus slippage
each way of 0.1% / 0.25% / 0.5% (gap-down stocks have wide spreads). Looked at by year, by gap size, and for concentration.

    python -m nse_agent.intraday_gapdown
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import intraday_scan as X
from .costs import DEFAULT_COSTS

LO, HI = -0.12, -0.03            # gap range: more than 12% down is more likely a corporate action or a real disaster


def trades(stocks, entry_bar: int, stop: float | None):
    rows = []
    for S in stocks:
        if S["sym"] == "NIFTY":
            continue
        for d in range(20, len(S["dates"])):
            pc = S["pc"][d]
            if not pc > 0:
                continue
            O = S["O"][d]
            gap = O[0] / pc - 1
            if not (LO <= gap <= HI) or O[0] < 20:
                continue
            entry = O[entry_bar]
            r = X.simulate(S, d, 1, entry_bar, entry * (1 - stop) if stop else entry * 0.2, None)
            if r is None:
                continue
            qty = int(30000 // entry)
            if qty < 1:
                continue
            ex = entry * (1 + r[0])
            chg = DEFAULT_COSTS.round_trip(entry, ex, qty, "BUY") / (qty * entry)
            rows.append((S["dates"][d], S["sym"], gap, r[0], chg))
    return pd.DataFrame(rows, columns=["date", "sym", "gap", "gross", "chg"])


def line(tag: str, d: pd.DataFrame, slip: float) -> None:
    net = d.gross - d.chg - 2 * slip
    t = net.mean() / (net.std(ddof=1) / np.sqrt(len(net))) if len(net) > 2 else np.nan
    print(f"  {tag:34s} n={len(d):<5d} gross mean {100 * d.gross.mean():+.2f}% median {100 * d.gross.median():+.2f}%   "
          f"NET mean {100 * net.mean():+.2f}% median {100 * net.median():+.2f}% win {100 * (net > 0).mean():.0f}% t={t:.1f}")


def main() -> int:
    stocks = X.load(Path("market_data"))
    print(f"{len(stocks)} stocks. Long stocks gapping {100 * LO:.0f}% to {100 * HI:.0f}% (vs previous close), flat at 15:15.\n")
    base = {}
    for entry_bar, name in ((0, "09:15 open (optimistic, not obtainable)"), (1, "09:30 open"), (2, "09:45 open")):
        for stop in (None, 0.03):
            base[(entry_bar, stop)] = trades(stocks, entry_bar, stop)
    print("ENTRY TIME x SLIPPAGE (each way), no stop vs 3% stop")
    for (eb, stop), d in base.items():
        for slip in (0.001, 0.0025, 0.005):
            line(f"entry bar {eb} stop {stop} slip {100 * slip:.2f}%", d, slip)
    d = base[(1, None)]
    print("\nBY YEAR (entry 09:30, no stop, slippage 0.25% each way)")
    for y, g in d.groupby(d.date.dt.year):
        line(str(y), g, 0.0025)
    print("\nBY GAP SIZE (entry 09:30, slippage 0.25%)")
    for lo, hi in ((-0.05, -0.03), (-0.08, -0.05), (-0.12, -0.08)):
        line(f"gap {100 * lo:.0f}% to {100 * hi:.0f}%", d[(d.gap >= lo) & (d.gap < hi)], 0.0025)
    print("\nCONCENTRATION (entry 09:30, slippage 0.25%)")
    net = (d.gross - d.chg - 0.005)
    by = net.groupby(d.sym).agg(["sum", "count"]).sort_values("sum", ascending=False)
    print(f"  {d.sym.nunique()} different stocks; top 5 stocks supply {100 * by['sum'].head(5).sum() / net.sum():.0f}% of the total: "
          f"{[(s, int(c)) for s, c in zip(by.index[:5], by['count'][:5])]}")
    rest = d[~d.sym.isin(by.index[:5])]
    line("without the top-5 stocks", rest, 0.0025)
    print("\nFIRST vs SECOND HALF of the test years, same rule (stability)")
    line("2022-07..2023-12", d[d.date < "2024-01-01"], 0.0025)
    line("2024-01..2025-06", d[(d.date >= "2024-01-01") & (d.date < "2025-07-01")], 0.0025)
    line("2025-07..2026-10", d[d.date >= "2025-07-01"], 0.0025)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
