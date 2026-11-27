"""Rotation improvement loop #2 (v2 = near-high, top 5, buffer 3 is the starting point).

Same honest rules: every choice is judged on TUNING data only (prices to 2022-12-30, 50% delisting loss); the 2023+
data was already looked at once (loop #1), so it is read again only at the very end. All variants are printed.

    python -m nse_agent.rotation_v3_bt
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import rotation
from . import rotation_v2_bt as V
from .rotation_sip_bt import START_IDX, prepare


def add_signals(D: dict) -> None:
    P = D["P"]
    cf = P["cf"]
    ok = P["trend"] & ~P["jumpbad"] & P["listed"] & P["eq"]
    base = lambda n: ok & (P["rank_turn"] <= n)
    m = lambda lb: cf.shift(rotation.SKIP) / cf.shift(lb) - 1
    m63, m126, m252 = m(63), m(126), m(252)
    hi = cf.rolling(252, min_periods=200).max()
    near = lambda p: cf >= (1 - p) * hi
    prox = cf / hi
    sig = {
        "nh15": (m252, base(500) & near(.15)),
        "nh10": (m252, base(500) & near(.10)),
        "nh5": (m252, base(500) & near(.05)),
        "m126+252 nh15": ((m126 + m252) / 2, base(500) & near(.15) & m126.notna()),
        "nh15 & m63>0": (m252, base(500) & near(.15) & (m63 > 0)),
        "hi-proximity (m252>0)": (prox, base(500) & (m252 > 0)),
        "nh15 top200": (m252, base(200) & near(.15)),
        "nh15 top300": (m252, base(300) & near(.15)),
    }
    D["sig"] = {k: (v.where(e & v.notna()).to_numpy(np.float32), (e & v.notna()).to_numpy(bool)) for k, (v, e) in sig.items()}
    D["regime"] = P["regime_up"].to_numpy(bool)


class Eval:
    def __init__(self, D, starts, end):
        self.D, self.starts, self.end, self.etf = D, starts, end, {}

    def __call__(self, **kw) -> dict:
        every = kw.get("every", 15)
        edge, low, win = [], [], 0
        for s in self.starts:
            if (s, every) not in self.etf:
                self.etf[(s, every)] = V.run(self.D, s, self.end, rule="etf", sig="nh15", every=every)["xirr"]
            r = V.run(self.D, s, self.end, **kw)
            b = self.etf[(s, every)]
            if r["xirr"] is None or b is None:
                continue
            edge.append(100 * (r["xirr"] - b))
            low.append(r["low"])
            win += r["xirr"] > b
        e = np.array(edge)
        return {"n": len(e), "win": 100 * win / max(1, len(e)), "mean": float(e.mean()), "median": float(np.median(e)),
                "worst": float(e.min()), "low": 100 * (float(np.median(low)) - 1)}


def main() -> int:
    D = prepare(Path("market_data"))
    add_signals(D)
    dates = D["P"]["cf"].index
    tune_end = int(np.searchsorted(dates, pd.Timestamp(V.TUNE_END), side="right") - 1)
    full = len(dates) - 1
    tune = [i for i in range(START_IDX, tune_end, 63) if (dates[tune_end] - dates[i]).days >= 365 * 1.5]
    ev = Eval(D, tune, tune_end)
    best = {"sig": "nh15", "k": 5, "buffer": 3, "every": 15}
    score = lambda r: r["mean"] + 0.02 * r["low"]
    r0 = ev(**best)
    print(f"TUNING to {dates[tune_end].date()}, {len(tune)} starts\nRound 0  starting point (loop #1 result)"); V.show(str(best), r0)
    cur = score(r0)
    rounds = [
        ("Round 1  ranking rule", [{"sig": s} for s in ("nh15", "nh10", "nh5", "m126+252 nh15", "nh15 & m63>0", "hi-proximity (m252>0)")]),
        ("Round 2  tradable universe (thin stocks out)", [{"sig": s} for s in ("nh15", "nh15 top300", "nh15 top200")]),
        ("Round 3  how often to trade", [{"every": e} for e in (15, 30, 45)]),
        ("Round 4  number of stocks / keep zone", [{"k": k, "buffer": b} for k in (5, 7, 10) for b in (2, 3, 4)]),
    ]
    for title, options in rounds:
        print(f"\n{title}")
        res = []
        for o in options:
            if o.get("sig") and best.get("sig") != o["sig"] and o["sig"] in ("nh15 top300", "nh15 top200") and "nh15" not in best["sig"]:
                continue
            r = ev(**{**best, **o})
            V.show(str(o), r)
            res.append((score(r), o))
        s, o = max(res, key=lambda x: x[0])
        if s > cur + 0.3:
            best.update(o)
            cur = s
            print(f"  -> adopted {o}")
        else:
            print("  -> no clear gain, keep current")
    print(f"\nFINAL (tuned only on data to {V.TUNE_END}): {best}")
    late = [i for i in range(START_IDX, full, 63) if dates[i] >= pd.Timestamp("2023-01-01") and (dates[-1] - dates[i]).days >= 365]
    whole = [i for i in range(START_IDX, full, 63) if (dates[-1] - dates[i]).days >= 365 * 2]
    print(f"\nSECOND LOOK at 2023+ ({len(late)} starts) and whole period ({len(whole)} starts); 50% delisting loss, normal costs")
    for tag, st in (("2023+", late), ("whole", whole)):
        e = Eval(D, st, full)
        V.show(f"{tag}: v2 (loop #1)", e(sig="nh15", k=5, buffer=3))
        V.show(f"{tag}: loop #2 final", e(**best))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
