"""Loss-reduction study for the near-high top-10 rotation: what protection costs and what it buys.

Lump sum Rs 60,000 from many start dates in the TUNING period (to 2022-12-30; it contains the 2018 small-cap fall,
COVID 2020 and 2022). For each variant: worst peak-to-trough fall, share of 6-month windows that lose money,
final multiple of the money, and the same figures for NIFTYBEES. 50% delisting loss. Every variant printed.

    python -m nse_agent.rotation_risk_bt
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import rotation_v2_bt as V
from .rotation_sip_bt import START_IDX, prepare

BASE = dict(sig="m252 near-high", k=10, buffer=2)
VARIANTS = {
    "A baseline (no protection)": {},
    "B market weak -> cash": dict(riskoff="cash"),
    "C market weak -> NIFTYBEES": dict(riskoff="etf"),
    "D stock stop 15% from peak": dict(dstop=0.15),
    "E stock stop 20% from peak": dict(dstop=0.20),
    "F stock stop 25% from peak": dict(dstop=0.25),
    "G 70% stocks / 30% NIFTYBEES": dict(stock_frac=0.7, park=True),
    "H 50% stocks / 50% NIFTYBEES": dict(stock_frac=0.5, park=True),
    "I market weak -> cash + stop 20%": dict(riskoff="cash", dstop=0.20),
    "J 70/30 + market weak -> cash": dict(stock_frac=0.7, park=True, riskoff="cash"),
    "K 70/30 + cash filter + stop 20%": dict(stock_frac=0.7, park=True, riskoff="cash", dstop=0.20),
}


def stats(nav: np.ndarray) -> tuple[float, float, float, float]:
    peak = np.maximum.accumulate(nav)
    dd = (nav / peak - 1).min()
    w = nav[126:] / nav[:-126] - 1
    y = nav[252:] / nav[:-252] - 1
    return 100 * dd, 100 * (w < 0).mean(), 100 * y.min(), nav[-1] / nav[0]


def main() -> int:
    D = prepare(Path("market_data"))
    V.add_signals(D)
    dates = D["P"]["cf"].index
    end = int(np.searchsorted(dates, pd.Timestamp(V.TUNE_END), side="right") - 1)
    starts = [i for i in range(START_IDX, end, 126) if (dates[end] - dates[i]).days >= 365 * 1.5]
    print(f"{len(starts)} lump-sum starts {dates[starts[0]].date()}..{dates[starts[-1]].date()}, all ending {dates[end].date()}; medians over starts\n")
    print(f"{'variant':36s}{'worst fall':>11s}{'6m loss freq':>13s}{'worst 1y':>10s}{'money x':>9s}")
    etf = np.array([stats(V.run(D, s, end, per15=0.0, rule="etf")["nav"]) for s in starts])
    print(f"{'NIFTYBEES (reference)':36s}{np.median(etf[:, 0]):>10.0f}%{np.median(etf[:, 1]):>12.0f}%{np.median(etf[:, 2]):>9.0f}%{np.median(etf[:, 3]):>9.2f}", flush=True)
    for name, kw in VARIANTS.items():
        r = np.array([stats(V.run(D, s, end, per15=0.0, **{**BASE, **kw})["nav"]) for s in starts])
        print(f"{name:36s}{np.median(r[:, 0]):>10.0f}%{np.median(r[:, 1]):>12.0f}%{np.median(r[:, 2]):>9.0f}%{np.median(r[:, 3]):>9.2f}"
              f"   (worst start fall {r[:, 0].min():.0f}%)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
