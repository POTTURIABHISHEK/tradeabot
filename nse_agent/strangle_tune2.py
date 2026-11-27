"""Second, wider tuning round for the weekly NIFTY strangle (train 2022-01..2024-06, test 2024-07..2026-11; same costs as the paper account).

    python -m nse_agent.strangle_tune2

All variants are strikes at k x the VIX-implied move (VIX/100 x sqrt(days/365)); a week holds 6 days. Dimensions, every combination listed:
  k        1.25 / 1.5 / 1.75 / 2.0 (how far out)
  trend    multiplier on the side the 20-day trend runs toward: 1.0 (none) / 1.25 / 1.5 / 2.0
  TP       take profit: buy the strangle back at a daily close once 50% / 70% of the credit has been earned (else hold to expiry)
  PUT      the put side placed 0.85x as far as the call side (puts are paid more) - one test
  1-DAY    sell at the close of the day before expiry instead of the whole week (sigma uses 1.5 days)
Read-only research.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .strangle_tune import LOT, SLIP, FEE, STT, SPLIT, load, cycles


def main() -> int:
    o, idx, vix = load()
    ma20 = idx.rolling(20).mean()
    days_all = sorted(o.date.unique())
    cyc = []
    for d0, e in cycles(o):
        if d0 in idx.index and pd.Timestamp(e) in idx.index:
            cyc.append((d0, pd.Timestamp(e)))
    by_exp = {e: o[o.expiry == e] for _, e in cyc}

    def sim(k, tm=1.0, tp=None, pm=1.0, oneday=False):
        out = []
        for d0, e in cyc:
            sub = by_exp[e]
            if oneday:
                prevs = [d for d in days_all if d < e]
                d0 = pd.Timestamp(prevs[-1]) if prevs else None
                if d0 is None or d0 not in idx.index:
                    continue
            entry = sub[sub.date == d0]
            if entry.empty:
                continue
            S, Sx = float(idx.loc[d0]), float(idx.loc[e])
            strikes = np.sort(entry.strike.unique())
            hold = 1.5 if oneday else 6
            sig = float(vix.loc[d0]) / 100 * np.sqrt(hold / 365)
            dc = dp = k * sig
            dp *= pm
            if tm != 1.0:
                if S > float(ma20.loc[d0]):
                    dc *= tm
                else:
                    dp *= tm
            kc, kp = strikes[strikes >= S * (1 + dc)][:1], strikes[strikes <= S * (1 - dp)][-1:]
            if not len(kc) or not len(kp):
                continue
            kc, kp = float(kc[0]), float(kp[0])
            rc, rp = entry[(entry.strike == kc) & (entry.type == "CE")], entry[(entry.strike == kp) & (entry.type == "PE")]
            if rc.empty or rp.empty or rc.volume.iloc[0] <= 0 or rp.volume.iloc[0] <= 0 or rc.close.iloc[0] <= 0 or rp.close.iloc[0] <= 0:
                continue
            c0, p0 = float(rc.close.iloc[0]), float(rp.close.iloc[0])
            credit_gross = c0 + p0
            prem = credit_gross - 2 * SLIP
            pnl = None
            if tp:
                for t in sorted(d for d in sub.date.unique() if d0 < d < e):
                    a = sub[(sub.date == t) & (sub.strike == kc) & (sub.type == "CE")]
                    b = sub[(sub.date == t) & (sub.strike == kp) & (sub.type == "PE")]
                    if a.empty or b.empty:
                        continue
                    cost = float(a.close.iloc[0] + b.close.iloc[0])
                    if cost <= (1 - tp) * credit_gross:
                        pnl = prem - cost - 2 * SLIP - 4 * FEE / LOT
                        break
            if pnl is None:
                intr = max(Sx - kc, 0) + max(kp - Sx, 0)
                pnl = prem - intr * (1 + STT) - 2 * FEE / LOT
            out.append((d0, pnl * LOT))
        return pd.DataFrame(out, columns=["d", "rs"])

    variants = []
    for k in (1.25, 1.5, 1.75, 2.0):
        for tm in (1.0, 1.25, 1.5, 2.0):
            variants.append((f"k={k} trend x{tm}", dict(k=k, tm=tm)))
    for tp in (0.5, 0.7):
        variants.append((f"k=1.5 trend x1.5 + TP {int(tp * 100)}%", dict(k=1.5, tm=1.5, tp=tp)))
        variants.append((f"k=1.75 trend x1.5 + TP {int(tp * 100)}%", dict(k=1.75, tm=1.5, tp=tp)))
    variants.append(("k=1.5 trend x1.5 + PUT side 0.85x", dict(k=1.5, tm=1.5, pm=0.85)))
    for k in (1.0, 1.5, 2.0):
        variants.append((f"1-DAY k={k} trend x1.5", dict(k=k, tm=1.5, oneday=True)))
    print(f"{'variant':38s} | TRAIN weeks avg/wk worst | TEST weeks avg/wk win% worst  >10k losses maxfall | test total | whole-period total")
    res = {}
    for name, cfg in variants:
        df = sim(**cfg)
        a, b = df[df.d < SPLIT], df[df.d >= SPLIT]
        if len(a) < 20 or len(b) < 20:
            continue
        cum = b.rs.cumsum()
        res[name] = (a.rs.mean(), a.rs.min(), b.rs.mean(), b.rs.min(), (cum - cum.cummax()).min(), b.rs.sum(), df.rs.sum())
        print(f"{name:38s} | {len(a):4d} {a.rs.mean():+6,.0f} {a.rs.min():+8,.0f} | {len(b):4d} {b.rs.mean():+6,.0f} {100 * (b.rs > 0).mean():4.0f}% {b.rs.min():+8,.0f} {int((b.rs < -10000).sum()):5d} {(cum - cum.cummax()).min():+8,.0f} | {b.rs.sum():+8,.0f} | {df.rs.sum():+9,.0f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
