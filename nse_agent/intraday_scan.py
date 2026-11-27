"""Same-day (intraday) edge scan, built from scratch on the deep 15-minute archive (53 stocks, 2022-07 to 2026-10).

The earlier intraday walk-forward had NO edge before costs (gross about -Rs 188 on 109 trades), so tuning could
not rescue it. This scan measures the edge directly, before any portfolio logic:
  * ORB   opening-range breakout: the first 30 minutes set the range; first close beyond it (until 12:00) is
          followed, long or short; stop at range mid or opposite side; optional target; flat at 15:15.
  * FADE  gap fade: a gap above 0.8%/1.5% that the first 30 minutes did not extend is faded back toward the previous
          close; stop beyond the opening range extreme; flat at 15:15.
Costs per trade: the real intraday charges on a Rs 30,000 position plus 0.05% slippage each way.
All variants are fixed in advance and ALL are printed. TUNING = trades up to 2023-12-31, TEST = 2024 onward.

    python -m nse_agent.intraday_scan
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from .costs import DEFAULT_COSTS

NOTIONAL = 30_000.0
SLIP = 0.0005                                     # each way
SPLIT = pd.Timestamp("2024-01-01")
BARS = 25                                         # 09:15 .. 15:15


def load(root: Path) -> list[dict]:
    out = []
    for p in sorted((root / "deep").glob("*.csv")):
        df = pd.read_csv(p, parse_dates=["datetime"]).drop_duplicates("datetime")
        df = df[(df.datetime.dt.time >= pd.Timestamp("09:15").time()) & (df.datetime.dt.time <= pd.Timestamp("15:15").time())]
        g = df.groupby(df.datetime.dt.date)
        full = g.size() == BARS
        if full.sum() < 400:
            continue
        days = full.index[full.values]
        d = df[df.datetime.dt.date.isin(set(days))].sort_values("datetime")
        a = lambda c: d[c].to_numpy(float).reshape(-1, BARS)
        O, H, L, C, V = a("open"), a("high"), a("low"), a("close"), a("volume")
        dts = pd.to_datetime(list(days))
        pc = np.r_[np.nan, C[:-1, -1]]
        tr = np.maximum(H.max(1) - L.min(1), np.maximum(abs(H.max(1) - pc), abs(L.min(1) - pc)))
        atr = pd.Series(tr).rolling(14).mean().shift(1).to_numpy()
        v30 = V[:, :2].sum(1)
        vrel = v30 / pd.Series(v30).rolling(20).mean().shift(1).to_numpy()
        out.append({"sym": p.stem, "dates": dts, "O": O, "H": H, "L": L, "C": C, "pc": pc, "atr": atr, "vrel": vrel})
    return out


def simulate(S: dict, d: int, side: int, ent: int, stop: float, target: float | None) -> tuple[float, float] | None:
    """Enter at the open of bar `ent`; returns (gross return, risk fraction) with exit at stop/target/15:15 open."""
    O, H, L = S["O"][d], S["H"][d], S["L"][d]
    entry = O[ent]
    dist = side * (entry - stop)
    if not dist > 0:
        return None
    ex = O[24]
    for k in range(ent, 24):
        if side > 0:
            if L[k] <= stop:
                ex = min(stop, O[k]) if k > ent else stop
                break
            if target is not None and H[k] >= target:
                ex = target
                break
        else:
            if H[k] >= stop:
                ex = max(stop, O[k]) if k > ent else stop
                break
            if target is not None and L[k] <= target:
                ex = target
                break
    return side * (ex - entry) / entry, dist / entry


def net_return(entry: float, gross: float, side: int) -> float | None:
    qty = int(NOTIONAL // entry)
    if qty < 1:
        return None
    ex = entry * (1 + side * gross)
    cost = DEFAULT_COSTS.round_trip(entry, ex, qty, "BUY" if side > 0 else "SELL")
    return gross - 2 * SLIP - cost / (qty * entry)


def orb_trades(S: dict, stop_kind: str, m: float | None, vmin: float, align: bool) -> list[tuple]:
    rows = []
    for d in range(20, len(S["dates"])):
        if not (S["vrel"][d] >= vmin) or not np.isfinite(S["atr"][d]):
            continue
        H, L, C, O = S["H"][d], S["L"][d], S["C"][d], S["O"][d]
        orh, orl = H[:2].max(), L[:2].min()
        gap = O[0] / S["pc"][d] - 1 if S["pc"][d] > 0 else 0.0
        for j in range(2, 11):
            side = 1 if C[j] > orh else (-1 if C[j] < orl else 0)
            if not side:
                continue
            if align and side * gap <= 0:
                break
            stop = orl if (side > 0 and stop_kind == "opp") else orh if (side < 0 and stop_kind == "opp") else (orh + orl) / 2
            entry = O[j + 1]
            dist = side * (entry - stop)
            target = entry + side * m * dist if (m and dist > 0) else None
            r = simulate(S, d, side, j + 1, stop, target)
            if r:
                n = net_return(entry, r[0], side)
                if n is not None:
                    rows.append((S["dates"][d], S["sym"], side, r[0], n, n / r[1]))
            break
    return rows


def fade_trades(S: dict, gmin: float, tgt_fill: bool) -> list[tuple]:
    rows = []
    for d in range(20, len(S["dates"])):
        pc = S["pc"][d]
        if not pc > 0:
            continue
        O, H, L, C = S["O"][d], S["H"][d], S["L"][d], S["C"][d]
        gap = O[0] / pc - 1
        if abs(gap) < gmin:
            continue
        side = -1 if gap > 0 else 1                                  # fade the gap
        if side < 0 and C[1] > O[0] * 1.002 or side > 0 and C[1] < O[0] * 0.998:
            continue                                                  # first 30 min extended the gap: stay out
        stop = H[:2].max() if side < 0 else L[:2].min()
        target = pc if tgt_fill else None
        r = simulate(S, d, side, 2, stop, target)
        if r:
            n = net_return(O[2], r[0], side)
            if n is not None:
                rows.append((S["dates"][d], S["sym"], side, r[0], n, n / r[1]))
    return rows


def summarize(rows: list[tuple]) -> dict:
    if not rows:
        return {"n": 0, "gross": np.nan, "net": np.nan, "win": np.nan, "t": np.nan, "R": np.nan}
    a = np.array([(r[3], r[4], r[5]) for r in rows])
    net = a[:, 1]
    t = net.mean() / (net.std(ddof=1) / np.sqrt(len(net))) if len(net) > 2 and net.std() > 0 else np.nan
    return {"n": len(net), "gross": 100 * a[:, 0].mean(), "net": 100 * net.mean(), "win": 100 * (net > 0).mean(), "t": t, "R": a[:, 2].mean()}


def main() -> int:
    stocks = load(Path("market_data"))
    print(f"{len(stocks)} stocks; costs = real intraday charges on Rs {NOTIONAL:,.0f} + {100 * SLIP:.2f}% slippage each way\n")
    configs = []
    for stop_kind, m, vmin, align in itertools.product(("mid", "opp"), (None, 1.5, 3.0), (1.0, 2.0), (False, True)):
        configs.append((f"ORB stop={stop_kind} tgt={m} vol>={vmin} gap-aligned={align}", lambda S, a=(stop_kind, m, vmin, align): orb_trades(S, *a)))
    for g, f in itertools.product((0.008, 0.015), (True, False)):
        configs.append((f"FADE gap>={100 * g:.1f}% target={'gap fill' if f else '15:15'}", lambda S, a=(g, f): fade_trades(S, *a)))
    print(f"{'variant':52s}{'| TUNING n':>11s}{'gross%':>8s}{'net%':>7s}{'win%':>6s}{'t':>6s}{'| TEST n':>9s}{'gross%':>8s}{'net%':>7s}{'win%':>6s}{'t':>6s}")
    best = None
    for name, fn in configs:
        rows = [r for S in stocks for r in fn(S)]
        tune = summarize([r for r in rows if r[0] < SPLIT])
        test = summarize([r for r in rows if r[0] >= SPLIT])
        print(f"{name:52s}{tune['n']:>11d}{tune['gross']:>8.3f}{tune['net']:>7.3f}{tune['win']:>6.0f}{tune['t']:>6.1f}"
              f"{test['n']:>9d}{test['gross']:>8.3f}{test['net']:>7.3f}{test['win']:>6.0f}{test['t']:>6.1f}", flush=True)
        if tune["n"] >= 300 and (best is None or tune["net"] > best[1]):
            best = (name, tune["net"], test)
    print(f"\nBest on TUNING data only: {best[0]}  (tuning net {best[1]:+.3f}% per trade)")
    print(f"  its untouched TEST result: n={best[2]['n']}, net {best[2]['net']:+.3f}% per trade, win {best[2]['win']:.0f}%, t={best[2]['t']:.1f}")
    print("Costs are about 0.25% per trade, so a variant needs a clearly positive NET figure in BOTH columns.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
