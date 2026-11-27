"""What the near-high top-10 rotation would have made in rupees: rolling windows and SIP runs, normal and harsh costs.

    python -m nse_agent.rotation_expect
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import rotation_v2_bt as V
from .rotation_sip_bt import START_IDX, prepare

CFG = dict(sig="m252 near-high", k=10, buffer=2)
COND = {"normal costs": (1.0, 0.5), "harsh (2x slippage, delisted = total loss)": (2.0, 1.0)}


def main() -> int:
    D = prepare(Path("market_data"))
    V.add_signals(D)
    dates = D["P"]["cf"].index
    full = len(dates) - 1
    sl, sm = V.SLIP, V.SLIP_SMALL
    for cname, (mult, hc) in COND.items():
        V.SLIP, V.SLIP_SMALL = sl * mult, sm * mult
        rot = V.run(D, START_IDX, full, per15=0.0, haircut=hc, **CFG)["nav"]
        etf = V.run(D, START_IDX, full, per15=0.0, haircut=hc, rule="etf")["nav"]
        print(f"\n=== {cname} ===\nLUMP SUM Rs 60,000, every rolling window from {dates[START_IDX].date()} ({len(rot)} days, windows overlap)")
        print(f"{'window':>9s}{'':>10s}{'worst':>9s}{'10th pct':>10s}{'median':>9s}{'90th pct':>10s}{'best':>9s}{'lost money':>12s}")
        for label, w in (("6 months", 126), ("1 year", 252), ("2 years", 504)):
            for nm, v in (("rotation", rot), ("NIFTYBEES", etf)):
                r = v[w:] / v[:-w] - 1
                q = lambda p: 60000 * np.percentile(r, p)
                print(f"{label:>9s}{nm:>10s}{60000 * r.min():>+9,.0f}{q(10):>+10,.0f}{q(50):>+9,.0f}{q(90):>+10,.0f}{60000 * r.max():>+9,.0f}{100 * (r < 0).mean():>11.0f}%")
        d = (rot[126:] / rot[:-126] - 1)
        print(f"  6-month gain of +50% or more: {100 * (d >= .5).mean():.0f}% of windows; +100%: {100 * (d >= 1).mean():.1f}%")
        print("SIP Rs 60,000 + Rs 5,000 per 15 days, every start (2+ years): yearly return (XIRR) and rupees gained")
        starts = [i for i in range(START_IDX, full, 126) if (dates[-1] - dates[i]).days >= 365 * 2]
        rows = []
        for s in starts:
            a = V.run(D, s, full, haircut=hc, **CFG)
            b = V.run(D, s, full, haircut=hc, rule="etf")
            rows.append((a["xirr"] * 100, b["xirr"] * 100, a["final"] - a["put_in"], b["final"] - b["put_in"], a["put_in"]))
        r = np.array(rows)
        print(f"  starts {dates[starts[0]].date()}..{dates[starts[-1]].date()} ({len(starts)})")
        print(f"  rotation yearly return: worst {r[:, 0].min():+.0f}%  median {np.median(r[:, 0]):+.0f}%  best {r[:, 0].max():+.0f}%")
        print(f"  NIFTYBEES yearly return: worst {r[:, 1].min():+.0f}%  median {np.median(r[:, 1]):+.0f}%  best {r[:, 1].max():+.0f}%")
        print(f"  rupees gained on money put in (median start): rotation {np.median(r[:, 2]):+,.0f} vs NIFTYBEES {np.median(r[:, 3]):+,.0f}; "
              f"worst start: rotation {r[:, 2].min():+,.0f} vs {r[r[:, 2].argmin(), 3]:+,.0f}")
    V.SLIP, V.SLIP_SMALL = sl, sm
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
