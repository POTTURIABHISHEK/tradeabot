"""Tune the weekly NIFTY strangle against its real failure (a fast one-way move), with a train/test split.

    python -m nse_agent.strangle_tune

Same trade as the paper account: enter at the close of the first trading day after the previous weekly expiry, hold to expiry (1 lot of 75; 1 point slippage per
leg; Rs 50 a leg; 0.125% STT on anything exercised). Variants, all listed (about 30), judged on 2022-01..2024-06 (train) and 2024-07..2026-10 (test):
  BASE      sell 1.5% away both sides (the paper account)
  SIGMA k   strikes at k x the VIX-implied weekly move (VIX/100 x sqrt(6/365)) instead of a fixed %, k = 1.0 / 1.25 / 1.5 / 2.0
  SKIP r5   no trade when the index moved m% or more over the last 5 trading days (volatility clusters)
  SKIP rv   no trade when 10-day realised volatility is in the top third of the training years
  TREND     the side the trend is running towards is placed 50% further away
  STOP s    exit at the close when the index is s% away from the entry level
  WINGS     iron condor: buy protection 1.5% beyond the short strikes
Read-only research; no orders.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

FO = Path("market_data") / "fo" / "index_options.csv"
LOT, SLIP, FEE, STT = 75, 1.0, 50.0, 0.00125
SPLIT = pd.Timestamp("2024-07-01")


def load():
    parts = []
    for ch in pd.read_csv(FO, parse_dates=["date", "expiry"], chunksize=300_000):
        parts.append(ch[(ch.symbol == "NIFTY") & ((ch.expiry - ch.date).dt.days <= 10)])
    o = pd.concat(parts, ignore_index=True)
    idx = pd.read_csv("market_data/daily_index/NIFTY.csv", parse_dates=["datetime"], index_col="datetime").sort_index()["close"]
    idx = idx[~idx.index.duplicated()]
    vix = pd.read_csv("market_data/daily_index/INDIA_VIX.csv", parse_dates=["datetime"], index_col="datetime").sort_index()["close"]
    return o, idx, vix.reindex(idx.index).ffill()


def cycles(o):
    ex = sorted(o.expiry.unique())
    days = sorted(o.date.unique())
    for p, e in zip(ex[:-1], ex[1:]):
        if (e - p).days <= 9:
            d0 = next((d for d in days if d > p), None)
            if d0 is not None and d0 < e:
                yield pd.Timestamp(d0), pd.Timestamp(e)


def run():
    o, idx, vix = load()
    ma20 = idx.rolling(20).mean()
    r5 = idx / idx.shift(5) - 1
    rv10 = idx.pct_change().rolling(10).std()
    rv_cut = rv10[rv10.index < SPLIT].quantile(2 / 3)                    # top third of the TRAINING years
    sets = {}
    for d0, e in cycles(o):
        if d0 not in idx.index or pd.Timestamp(e) not in idx.index:
            continue
        sub = o[(o.date >= d0) & (o.expiry == e)]
        sets[(d0, e)] = sub
    rows = []
    variants = []
    for x in (0.01, 0.015, 0.02):
        variants.append((f"fixed {x:.1%}", dict(mode="pct", x=x)))
    for k in (1.0, 1.25, 1.5, 2.0):
        variants.append((f"SIGMA k={k}", dict(mode="sig", k=k)))
    for m in (0.02, 0.03):
        variants.append((f"BASE + SKIP r5>={m:.0%}", dict(mode="pct", x=0.015, skip_r5=m)))
        variants.append((f"SIGMA 1.5 + SKIP r5>={m:.0%}", dict(mode="sig", k=1.5, skip_r5=m)))
    variants.append(("BASE + SKIP high realised vol", dict(mode="pct", x=0.015, skip_rv=True)))
    variants.append(("SIGMA 1.5 + SKIP high realised vol", dict(mode="sig", k=1.5, skip_rv=True)))
    variants.append(("SIGMA 1.5 + SKIP r5>=3% or high vol", dict(mode="sig", k=1.5, skip_r5=0.03, skip_rv=True)))
    variants.append(("BASE + TREND side 50% further", dict(mode="pct", x=0.015, trend=True)))
    variants.append(("SIGMA 1.5 + TREND side 50% further", dict(mode="sig", k=1.5, trend=True)))
    for s in (0.025, 0.03, 0.04):
        variants.append((f"BASE + STOP index {s:.1%}", dict(mode="pct", x=0.015, stop=s)))
    variants.append(("SIGMA 1.5 + STOP index 3%", dict(mode="sig", k=1.5, stop=0.03)))
    variants.append(("BASE iron condor, wings +1.5%", dict(mode="pct", x=0.015, wings=0.015)))
    variants.append(("SIGMA 1.5 iron condor, wings +1.5%", dict(mode="sig", k=1.5, wings=0.015)))
    variants.append(("SIGMA 1.5 + SKIP r5>=3% + TREND + STOP 3%", dict(mode="sig", k=1.5, skip_r5=0.03, trend=True, stop=0.03)))
    results = {n: [] for n, _ in variants}
    for (d0, e), sub in sets.items():
        S, Sx = float(idx.loc[d0]), float(idx.loc[pd.Timestamp(e)])
        entry = sub[sub.date == d0]
        strikes = np.sort(entry.strike.unique())
        v = float(vix.loc[d0])
        sigma = v / 100 * np.sqrt(6 / 365)
        for name, cfg in variants:
            if cfg.get("skip_r5") and abs(float(r5.loc[d0])) >= cfg["skip_r5"]:
                continue
            if cfg.get("skip_rv") and float(rv10.loc[d0]) >= rv_cut:
                continue
            dc = dp = cfg["x"] if cfg["mode"] == "pct" else cfg["k"] * sigma
            if cfg.get("trend"):
                up = S > float(ma20.loc[d0])
                if up:
                    dc *= 1.5
                else:
                    dp *= 1.5
            kc = strikes[strikes >= S * (1 + dc)][:1]
            kp = strikes[strikes <= S * (1 - dp)][-1:]
            if not len(kc) or not len(kp):
                continue
            kc, kp = float(kc[0]), float(kp[0])
            legs = [(kc, "CE", -1), (kp, "PE", -1)]
            if cfg.get("wings"):
                wc, wp = strikes[strikes >= kc * (1 + cfg["wings"])][:1], strikes[strikes <= kp * (1 - cfg["wings"])][-1:]
                if not len(wc) or not len(wp):
                    continue
                legs += [(float(wc[0]), "CE", +1), (float(wp[0]), "PE", +1)]
            ok, pts, px0 = True, 0.0, {}
            for k_, t_, side in legs:
                r = entry[(entry.strike == k_) & (entry.type == t_)]
                if r.empty or r.volume.iloc[0] <= 0 or r.close.iloc[0] <= 0:
                    ok = False
                    break
                px0[(k_, t_)] = float(r.close.iloc[0])
            if not ok:
                continue
            nleg_tx = len(legs)
            exit_day, exit_val = None, None
            if cfg.get("stop"):
                for t in sorted(d for d in sub.date.unique() if d0 < d < e):
                    if abs(float(idx.loc[t]) / S - 1) >= cfg["stop"]:
                        val = 0.0
                        good = True
                        for k_, t_, side in legs:
                            r = sub[(sub.date == t) & (sub.strike == k_) & (sub.type == t_)]
                            if r.empty:
                                good = False
                                break
                            val += side * float(r.close.iloc[0])            # cash from closing: pay to buy back what we sold (side -1), receive for what we bought (side +1)
                        if good:
                            exit_day, exit_val = t, val
                        break
            # P&L in points: sold legs bring premium, bought legs cost premium
            prem = sum((px0[(k_, t_)] - SLIP) if side < 0 else -(px0[(k_, t_)] + SLIP) for k_, t_, side in legs)
            if exit_day is not None:
                pnl = prem + exit_val - SLIP * nleg_tx
                fees = FEE * nleg_tx * 2 / LOT
            else:
                settle = 0.0
                for k_, t_, side in legs:
                    fin = max(Sx - k_, 0) if t_ == "CE" else max(k_ - Sx, 0)
                    settle += side * fin * (1 + (STT if side < 0 else 0))
                pnl = prem + settle
                fees = FEE * nleg_tx / LOT
            results[name].append((d0, (pnl - fees) * LOT))
    return results


def main() -> int:
    res = run()
    print(f"{'variant':44s} | {'TRAIN 2022-24H1: weeks avg/wk worst':38s} | {'TEST 2024H2-26: weeks avg/wk win worst  >20k losses  maxDD':62s} | total test")
    for name, rows in res.items():
        df = pd.DataFrame(rows, columns=["d", "rs"])
        a, b = df[df.d < SPLIT], df[df.d >= SPLIT]
        if len(a) < 20 or len(b) < 20:
            print(f"{name:44s} too few weeks")
            continue
        cum = b.rs.cumsum()
        print(f"{name:44s} | {len(a):4d} {a.rs.mean():+8,.0f} {a.rs.min():+9,.0f}              | {len(b):4d} {b.rs.mean():+7,.0f} {100 * (b.rs > 0).mean():4.0f}% {b.rs.min():+9,.0f} {int((b.rs < -20000).sum()):5d}   {(cum - cum.cummax()).min():+9,.0f} | {b.rs.sum():+9,.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
