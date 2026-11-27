"""Second step of the loss-reduction study: the best protections on 2023+ starts, normal and harsh conditions.

    python -m nse_agent.rotation_risk_final
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import rotation_v2_bt as V
from .rotation_risk_bt import BASE, stats
from .rotation_sip_bt import START_IDX, prepare

PICK = {"A baseline": {}, "B market weak -> cash": dict(riskoff="cash"), "C market weak -> NIFTYBEES": dict(riskoff="etf"),
        "J 70/30 + market weak -> cash": dict(stock_frac=0.7, park=True, riskoff="cash")}


def main() -> int:
    D = prepare(Path("market_data"))
    V.add_signals(D)
    dates = D["P"]["cf"].index
    full = len(dates) - 1
    starts = [i for i in range(START_IDX, full, 84) if dates[i] >= pd.Timestamp("2023-01-01") and (dates[-1] - dates[i]).days >= 365]
    allst = [i for i in range(START_IDX, full, 126) if (dates[-1] - dates[i]).days >= 365 * 1.5]
    sl, sm = V.SLIP, V.SLIP_SMALL
    for cname, mult, hc in (("normal costs", 1.0, 0.5), ("harsh: 2x slippage, delisted = total loss", 2.0, 1.0)):
        V.SLIP, V.SLIP_SMALL = sl * mult, sm * mult
        for tag, st in (("2023+ starts", starts), ("all starts", allst)):
            print(f"\n=== {cname} | {tag} ({len(st)} lump-sum starts to {dates[-1].date()}) ===")
            print(f"{'variant':34s}{'med fall':>9s}{'worst fall':>11s}{'6m loss':>9s}{'worst 1y':>10s}{'money x med':>12s}{'money x worst':>14s}")
            e = np.array([stats(V.run(D, s, full, per15=0.0, haircut=hc, rule="etf")["nav"]) for s in st])
            print(f"{'NIFTYBEES':34s}{np.median(e[:, 0]):>8.0f}%{e[:, 0].min():>10.0f}%{np.median(e[:, 1]):>8.0f}%{np.median(e[:, 2]):>9.0f}%{np.median(e[:, 3]):>12.2f}{e[:, 3].min():>14.2f}", flush=True)
            for name, kw in PICK.items():
                r = np.array([stats(V.run(D, s, full, per15=0.0, haircut=hc, **{**BASE, **kw})["nav"]) for s in st])
                print(f"{name:34s}{np.median(r[:, 0]):>8.0f}%{r[:, 0].min():>10.0f}%{np.median(r[:, 1]):>8.0f}%{np.median(r[:, 2]):>9.0f}%{np.median(r[:, 3]):>12.2f}{r[:, 3].min():>14.2f}", flush=True)
    V.SLIP, V.SLIP_SMALL = sl, sm
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
