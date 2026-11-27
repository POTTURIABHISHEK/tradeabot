"""Does a bigger account (Rs 2-3 lakh) improve the rotation? SIP scales with capital (Rs 5,000 per 15 days per Rs 60,000).

Tuning starts use data to 2022-12-30; test starts are from 2023 (read once). 50% loss if a held stock stops trading.

    python -m nse_agent.rotation_capital_bt 300000
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .rotation_sip_bt import START_IDX, prepare
from .rotation_v2_bt import TUNE_END, add_signals, run

CONFIGS = [("m252", 10, 2), ("m252 near-high", 5, 3), ("m252 near-high", 8, 3), ("m252 near-high", 10, 2),
           ("m252 near-high", 15, 2), ("m252 near-high", 20, 2)]


def main() -> int:
    cap = float(sys.argv[1])
    sip = 5000.0 * cap / 60_000.0
    D = prepare(Path("market_data"))
    add_signals(D)
    dates = D["P"]["cf"].index
    tune_end = int(np.searchsorted(dates, pd.Timestamp(TUNE_END), side="right") - 1)
    full = len(dates) - 1
    tune = [i for i in range(START_IDX, tune_end, 63) if (dates[tune_end] - dates[i]).days >= 365 * 1.5]
    test = [i for i in range(START_IDX, full, 63) if dates[i] >= pd.Timestamp("2023-01-01") and (dates[-1] - dates[i]).days >= 365]
    print(f"Capital Rs {cap:,.0f}, SIP Rs {sip:,.0f} per 15 days. {len(tune)} tuning starts, {len(test)} test starts.", flush=True)
    kw = dict(start_cash=cap, per15=sip)
    etf = {(s, e): run(D, s, e, rule="etf", **kw)["xirr"] for s, e in [(s, tune_end) for s in tune] + [(s, full) for s in test]}
    print(f"{'setting':34s}{'| tune beats':>13s}{'mean':>7s}{'low':>6s}{'| test beats':>14s}{'mean':>7s}{'median':>8s}{'low':>6s}", flush=True)
    for sig, k, b in CONFIGS:
        out = []
        for starts, end in ((tune, tune_end), (test, full)):
            ed, lo = [], []
            for s in starts:
                r = run(D, s, end, sig=sig, k=k, buffer=b, **kw)
                if r["xirr"] is not None and etf[(s, end)] is not None:
                    ed.append(100 * (r["xirr"] - etf[(s, end)]))
                    lo.append(r["low"])
            out.append((100 * np.mean(np.array(ed) > 0), np.mean(ed), np.median(ed), 100 * (np.median(lo) - 1)))
        print(f"{sig + ' k=' + str(k) + ' buf=' + str(b):34s}{out[0][0]:>12.0f}%{out[0][1]:>+7.1f}{out[0][3]:>+5.0f}%"
              f"{out[1][0]:>13.0f}%{out[1][1]:>+7.1f}{out[1][2]:>+8.1f}{out[1][3]:>+5.0f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
