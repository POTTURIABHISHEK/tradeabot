"""Stress test of the rotation versions: harsher costs and delisting losses. All results printed.

    python -m nse_agent.rotation_stress_bt
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import rotation_v2_bt as V
from .rotation_sip_bt import START_IDX, prepare

CONFIGS = {"v1 12m top10": dict(sig="m252", k=10, buffer=2), "near-high top10": dict(sig="m252 near-high", k=10, buffer=2),
           "near-high top8": dict(sig="m252 near-high", k=8, buffer=3), "v2 near-high top5": dict(sig="m252 near-high", k=5, buffer=3)}
STRESS = {"normal (50% delisting loss)": (1.0, 0.5), "slippage x2": (2.0, 0.5),
          "delisted = total loss": (1.0, 1.0), "slippage x2 + total loss": (2.0, 1.0)}


def main() -> int:
    D = prepare(Path("market_data"))
    V.add_signals(D)
    dates = D["P"]["cf"].index
    full = len(dates) - 1
    starts = [i for i in range(START_IDX, full, 63) if (dates[-1] - dates[i]).days >= 365 * 2]
    late = [s for s in starts if dates[s] >= pd.Timestamp("2023-01-01")]
    base_slip, base_small = V.SLIP, V.SLIP_SMALL
    print(f"{len(starts)} starts (2+ years), {len(late)} from 2023. Edge = XIRR points over NIFTYBEES with the same deposits.\n")
    print(f"{'condition':30s}{'version':20s}{'all: beats':>11s}{'mean':>7s}{'worst':>7s}{'| 2023+: beats':>15s}{'mean':>7s}{'worst':>7s}")
    for sname, (mult, hc) in STRESS.items():
        V.SLIP, V.SLIP_SMALL = base_slip * mult, base_small * mult
        etf = {s: V.run(D, s, full, rule="etf", haircut=hc)["xirr"] for s in starts}
        for cname, cfg in CONFIGS.items():
            e = {s: 100 * (V.run(D, s, full, haircut=hc, **cfg)["xirr"] - etf[s]) for s in starts}
            a, b = np.array(list(e.values())), np.array([e[s] for s in late])
            print(f"{sname:30s}{cname:20s}{100 * (a > 0).mean():>10.0f}%{a.mean():>+7.1f}{a.min():>+7.1f}{100 * (b > 0).mean():>14.0f}%{b.mean():>+7.1f}{b.min():>+7.1f}", flush=True)
    V.SLIP, V.SLIP_SMALL = base_slip, base_small
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
