"""Rotation improvement loop #3: structural ideas (universe size, smoother momentum, market-adjusted momentum, windows).

Baseline = near-high, 10 stocks, keep zone 2 (the stress-test winner). Tuning data to 2022-12-30 only, 26 starts,
50% delisting loss; stocks ranked 501+ by traded value pay 0.5% slippage per side. 2023+ was already looked at twice,
so it is read once more at the very end, together with the harsh stress case. Every variant is printed.

    python -m nse_agent.rotation_v4_bt
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import rotation_v2_bt as V
from .rotation_sip_bt import START_IDX, prepare
from .rotation_v3_bt import Eval


def add_signals(D: dict) -> None:
    P = D["P"]
    cf = P["cf"]
    ok = P["trend"] & ~P["jumpbad"] & P["listed"] & P["eq"]
    base = lambda n: ok & (P["rank_turn"] <= n)
    mom = lambda lb, skip=21: cf.shift(skip) / cf.shift(lb) - 1
    m252 = mom(252)
    hi = cf.rolling(252, min_periods=200).max()
    near = cf >= 0.85 * hi
    ret = cf.pct_change(fill_method=None)
    pos = (ret > 0).rolling(252, min_periods=200).mean()
    mk = P["n500"].pct_change()
    beta = ret.rolling(252, min_periods=200).cov(mk).div(mk.rolling(252, min_periods=200).var(), axis=0).clip(0, 2.5)
    resid = m252 - beta.mul(P["n500"].shift(21) / P["n500"].shift(252) - 1, axis=0)
    b5, b7, b10 = base(500) & near, base(750) & near, base(1000) & near
    sig = {
        "nh15": (m252, b5),
        "nh15 smooth (m252 x up-day share)": (m252 * pos, b5 & pos.notna()),
        "nh15 market-adjusted": (resid, b5 & resid.notna()),
        "nh15 skip5": (mom(252, 5), b5),
        "nh15 skip42": (mom(252, 42), b5),
        "nh15 9-month": (mom(189), b5),
        "nh15 top750": (m252, b7),
        "nh15 top1000": (m252, b10),
        "smooth top750": (m252 * pos, b7 & pos.notna()),
        "smooth top1000": (m252 * pos, b10 & pos.notna()),
        "market-adj top750": (resid, b7 & resid.notna()),
        "market-adj top1000": (resid, b10 & resid.notna()),
    }
    D["sig"] = {k: (v.where(e & v.notna()).to_numpy(np.float32), (e & v.notna()).to_numpy(bool)) for k, (v, e) in sig.items()}
    D["regime"] = P["regime_up"].to_numpy(bool)


def main() -> int:
    D = prepare(Path("market_data"))
    add_signals(D)
    print(f"stocks passing top-500 / 750 / 1000 liquidity on the last day: "
          f"{[int(((D['P']['rank_turn'].iloc[-1]) <= n).sum()) for n in (500, 750, 1000)]}", flush=True)
    dates = D["P"]["cf"].index
    tune_end = int(np.searchsorted(dates, pd.Timestamp(V.TUNE_END), side="right") - 1)
    full = len(dates) - 1
    tune = [i for i in range(START_IDX, tune_end, 42) if (dates[tune_end] - dates[i]).days >= 365 * 1.5]
    ev = Eval(D, tune, tune_end)
    best = {"sig": "nh15", "k": 10, "buffer": 2, "every": 15}
    score = lambda r: r["mean"] + 0.02 * r["low"] + 0.05 * min(0.0, r["worst"])        # a bad worst start costs points
    r0 = ev(**best)
    print(f"TUNING to {dates[tune_end].date()}, {len(tune)} starts\nRound 0  baseline: near-high top 10"); V.show(str(best), r0)
    cur = score(r0)
    rounds = [
        ("Round 1  ranking construction (top-500)", [{"sig": s} for s in ("nh15", "nh15 smooth (m252 x up-day share)", "nh15 market-adjusted", "nh15 skip5", "nh15 skip42", "nh15 9-month")]),
        ("Round 2  universe size", None),
        ("Round 3  stocks held / keep zone", [{"k": k, "buffer": b} for k in (7, 10, 12) for b in (2, 3)]),
    ]
    for title, options in rounds:
        if options is None:
            fam = {"nh15": ("nh15", "nh15 top750", "nh15 top1000"),
                   "nh15 smooth (m252 x up-day share)": ("nh15 smooth (m252 x up-day share)", "smooth top750", "smooth top1000"),
                   "nh15 market-adjusted": ("nh15 market-adjusted", "market-adj top750", "market-adj top1000")}.get(best["sig"], ("nh15", "nh15 top750", "nh15 top1000"))
            options = [{"sig": s} for s in fam]
        print(f"\n{title}")
        res = []
        for o in options:
            r = ev(**{**best, **o})
            V.show(str(o), r)
            res.append((score(r), o))
        s, o = max(res, key=lambda x: x[0])
        if s > cur + 0.5:
            best.update(o)
            cur = s
            print(f"  -> adopted {o}")
        else:
            print("  -> no clear gain, keep current")
    print(f"\nFINAL (tuned only on data to {V.TUNE_END}): {best}")
    late = [i for i in range(START_IDX, full, 63) if dates[i] >= pd.Timestamp("2023-01-01") and (dates[-1] - dates[i]).days >= 365]
    whole = [i for i in range(START_IDX, full, 63) if (dates[-1] - dates[i]).days >= 365 * 2]
    sl, sm = V.SLIP, V.SLIP_SMALL
    print("\nTHIRD LOOK at 2023+ and whole period. Edge over NIFTYBEES (points/yr), n=starts")
    for cond, mult, hc in (("normal", 1.0, 0.5), ("slippage x2 + delisted=total loss", 2.0, 1.0)):
        V.SLIP, V.SLIP_SMALL = sl * mult, sm * mult
        for tag, st in (("2023+", late), ("whole", whole)):
            e = Eval(D, st, full)
            kw = lambda cfg: {**cfg, "haircut": hc}
            V.show(f"{cond} | {tag}: near-high top10", e(**kw({"sig": "nh15", "k": 10, "buffer": 2})))
            V.show(f"{cond} | {tag}: v2 top5", e(**kw({"sig": "nh15", "k": 5, "buffer": 3})))
            V.show(f"{cond} | {tag}: loop #3 final", e(**kw(best)))
    V.SLIP, V.SLIP_SMALL = sl, sm
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
