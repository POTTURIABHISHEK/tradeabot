"""Can stops make losing trades small and rare? Per-stock stop from the buy price, breakeven lock after a gain,
and a portfolio breaker. Reports trade-level losses (how often, how big) and the account-level result.

Lump sum Rs 60,000 from many starts in the tuning period (to 2022-12-30), market-weak -> NIFTYBEES protection ON for all
variants (the current live rule), 50% delisting loss. Every variant printed.

    python -m nse_agent.rotation_stops_bt
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import rotation_v2_bt as V
from .rotation_risk_bt import stats
from .rotation_sip_bt import START_IDX, prepare

BASE = dict(sig="m252 near-high", k=10, buffer=2, riskoff="etf")
VARIANTS = {
    "current live rule (no stops)": {},
    "stop 8% from buy": dict(istop=0.08),
    "stop 10% from buy": dict(istop=0.10),
    "stop 8% + breakeven after +8%, trail 15%": dict(istop=0.08, be_after=0.08, trail=0.15),
    "stop 10% + breakeven after +10%, trail 15%": dict(istop=0.10, be_after=0.10, trail=0.15),
    "stop 10% + breakeven after +10%, trail 10%": dict(istop=0.10, be_after=0.10, trail=0.10),
    "breaker: account -10% from high": dict(cb=0.10),
    "stop 10% + BE + breaker 10%": dict(istop=0.10, be_after=0.10, trail=0.15, cb=0.10),
}


def main() -> int:
    D = prepare(Path("market_data"))
    V.add_signals(D)
    dates = D["P"]["cf"].index
    end = int(np.searchsorted(dates, pd.Timestamp(V.TUNE_END), side="right") - 1)
    starts = [i for i in range(START_IDX, end, 126) if (dates[end] - dates[i]).days >= 365 * 1.5]
    print(f"{len(starts)} lump-sum starts {dates[starts[0]].date()}..{dates[starts[-1]].date()} to {dates[end].date()}\n")
    print(f"{'variant':46s}{'trades':>7s}{'losing':>8s}{'avg loss':>9s}{'worst':>7s}{'avg win':>8s}{'med fall':>9s}{'worst start':>12s}{'money x':>8s}")
    for name, kw in VARIANTS.items():
        R = [V.run(D, s, end, per15=0.0, **{**BASE, **kw}) for s in starts]
        tr = np.array([x for r in R for x in r["trades"]])
        st = np.array([stats(r["nav"]) for r in R])
        lose = tr[tr < 0]
        print(f"{name:46s}{len(tr):>7d}{100 * (tr < 0).mean():>7.0f}%{100 * lose.mean():>8.1f}%{100 * tr.min():>6.0f}%{100 * tr[tr > 0].mean():>7.1f}%"
              f"{np.median(st[:, 0]):>8.0f}%{st[:, 0].min():>11.0f}%{np.median(st[:, 3]):>8.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
