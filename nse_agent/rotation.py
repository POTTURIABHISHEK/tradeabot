"""Low-turnover momentum rotation (interday), simulated on daily candles with full delivery charges.

Rules (all fixed before running):
  * Universe: the TOP_N most liquid stocks each day, judged from data up to the PREVIOUS day.
  * Once a month (last trading day) rank by return from t-lookback to t-21 (skip the latest month).
    Eligible = above its 200-day average, no >35% one-day jump in the last year (corporate-action guard).
  * Hold the top K, equal weight. A held name stays while its rank is within 2K (cuts turnover).
  * Optional regime: if NIFTY 500 is below its 200-day average, hold cash.
  * Trades happen at the NEXT day's open, paying delivery charges and slippage on every order.

    python -m nse_agent.rotation              # grid, walk-forward, benchmarks

Prices are Yahoo split-adjusted (not dividend-adjusted) for the strategy and its benchmarks alike.
One-day moves beyond 35% are treated as unadjusted corporate actions and removed from the price
series. The stock list is what is listed TODAY, so survivorship bias remains.
"""
from __future__ import annotations

import itertools
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .costs import DELIVERY_COSTS
from .swing_v2 import load_universe

SKIP = 21
GRID = {"lookback": (126, 252), "k": (10, 20), "regime": (0, 1), "top_n": (200, 500)}
SLIPPAGE = 0.001                 # 0.10% each side, a conservative figure for the broader universe
BUFFER = 2.0
FIRST_TEST_YEAR = 2020
MIN_TRAIN_YEARS = 2


# ------------------------------------------------------------------ data
def get_panel(root: Path, refresh: bool = False) -> dict:
    cache = root.parent / "output" / "_rotation_panel.pkl"
    if cache.exists() and not refresh:
        return pickle.loads(cache.read_bytes())
    stocks = load_universe(root)
    o = pd.DataFrame({s: d["open"] for s, d in stocks.items()})
    c = pd.DataFrame({s: d["close"] for s, d in stocks.items()})
    v = pd.DataFrame({s: d["volume"] for s, d in stocks.items()})
    cal = c.index.union(o.index)
    o, c, v = o.reindex(cal), c.reindex(cal), v.reindex(cal)
    n500 = pd.read_csv(root / "daily_index" / "NIFTY500.csv", parse_dates=["datetime"], index_col="datetime")["close"]
    panel = {"open": o, "close": c, "volume": v, "n500": n500.reindex(cal, method="ffill")}
    cache.parent.mkdir(exist_ok=True)
    cache.write_bytes(pickle.dumps(panel))
    return panel


def prepare(panel: dict) -> dict:
    """Clean prices (remove >35% one-day jumps) and build the matrices every config shares."""
    keep = panel["close"].index >= "2016-01-01"     # earlier years have too few listed names for a rotation
    o, c, v = panel["open"][keep], panel["close"][keep], panel["volume"][keep]
    panel = {**panel, "n500": panel["n500"][keep]}
    cf = c.ffill(limit=5)
    ret = cf / cf.shift(1) - 1
    jump = ret.abs() > 0.35
    factor = (1 / (1 + ret)).where(jump, 1.0).fillna(1.0).cumprod()    # price continuity across the jump
    cf, of = cf * factor, o.ffill(limit=5) * factor
    turn = (c * v).rolling(20, min_periods=15).mean().shift(1)
    liquid = (turn >= 1e8) & (c.ffill(limit=5) >= 20)
    rank_turn = turn.where(liquid).rank(axis=1, ascending=False)
    jumpbad = jump.rolling(260, min_periods=1).max().astype(bool)
    trend = cf > cf.rolling(200).mean()
    n500 = panel["n500"]
    return {"cf": cf, "of": of, "rank_turn": rank_turn, "jumpbad": jumpbad, "trend": trend,
            "n500": n500, "regime_up": (n500 > n500.rolling(200).mean()), "listed": c.notna()}


# ------------------------------------------------------------------ simulation
def simulate(P: dict, lookback: int, k: int, regime: int, top_n: int, capital: float = 60_000.0,
             start_idx: int = 300) -> dict:
    cf, of = P["cf"], P["of"]
    dates, syms = cf.index, cf.columns
    cfa, ofa = cf.to_numpy(float), of.to_numpy(float)
    mom = (cf.shift(SKIP) / cf.shift(lookback) - 1)
    elig = (P["rank_turn"] <= top_n) & P["trend"] & ~P["jumpbad"] & P["listed"] & mom.notna()
    mom_a, elig_a = mom.where(elig).to_numpy(float), elig.to_numpy(bool)
    reg_a = P["regime_up"].reindex(dates).fillna(False).to_numpy(bool)
    month = dates.to_period("M")
    is_rebal = np.r_[month[1:] != month[:-1], False]          # last trading day of the month
    costs_model = DELIVERY_COSTS

    n = len(syms)
    shares = np.zeros(n)
    cash = capital
    nav = np.full(len(dates), np.nan)
    pending = None
    traded, cost_paid, held_hist = 0.0, 0.0, []
    for t in range(len(dates)):
        if pending is not None:                               # execute at today's open
            target = pending
            pending = None
            px_o = np.where(np.isfinite(ofa[t]), ofa[t], cfa[t - 1])
            px_o = np.where(np.isfinite(px_o), px_o, 0.0)
            nav_open = cash + float(np.nansum(shares * px_o))
            tv = np.zeros(n)
            if target.size:
                tv[target] = nav_open / k
            diff = tv / np.where(px_o > 0, px_o, np.inf) - shares
            for i in np.flatnonzero((np.abs(diff) * px_o > 1.0) & (px_o > 0)):
                qty = abs(diff[i])
                buy = diff[i] > 0
                price = px_o[i] * (1 + SLIPPAGE if buy else 1 - SLIPPAGE)
                fee = costs_model.order_cost(price, qty, is_buy=buy)
                if buy:
                    cash -= price * qty + fee
                else:
                    cash += price * qty - fee
                shares[i] += diff[i]
                traded += price * qty
                cost_paid += fee + abs(price - px_o[i]) * qty
            shares[np.abs(shares) < 1e-9] = 0.0
        px_c = cfa[t]
        mark = np.where(np.isfinite(px_c), px_c, 0.0)
        nav[t] = cash + float(np.sum(shares * mark))
        if t >= start_idx and is_rebal[t]:
            if regime and not reg_a[t]:
                pending = np.array([], dtype=int)
            else:
                held = np.flatnonzero(shares > 0)
                cand = np.flatnonzero(elig_a[t])
                order = cand[np.argsort(-mom_a[t][cand])]
                rank = {int(i): r for r, i in enumerate(order)}
                keep = [i for i in held if rank.get(int(i), 10**9) < BUFFER * k]
                keep = sorted(keep, key=lambda i: rank[int(i)])[:k]
                fill = [int(i) for i in order if int(i) not in set(keep)][: k - len(keep)]
                pending = np.array(list(keep) + fill, dtype=int)
            held_hist.append(len(pending))
    s = pd.Series(nav, index=dates)
    s = s[s.index >= dates[start_idx]]
    return {"nav": s, "turnover_value": traded, "costs": cost_paid, "avg_names": float(np.mean(held_hist)) if held_hist else 0}


# ------------------------------------------------------------------ statistics
def stats(nav: pd.Series, traded: float = 0.0, costs: float = 0.0) -> dict:
    r = nav.pct_change().dropna()
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-9)
    dd = (nav / nav.cummax() - 1).min()
    avg = float(nav.mean())
    return {"cagr_pct": round(100 * ((nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1), 1),
            "vol_pct": round(100 * float(r.std() * math.sqrt(252)), 1),
            "sharpe": round(float(r.mean() / r.std() * math.sqrt(252)), 2) if r.std() > 0 else None,
            "max_dd_pct": round(100 * float(dd), 1),
            "turnover_x_per_yr": round(traded / avg / years, 1) if avg else None,
            "costs_pct_per_yr": round(100 * costs / avg / years, 2) if avg else None}


def sharpe(r: pd.Series) -> float:
    return float(r.mean() / r.std()) if len(r) > 20 and r.std() > 0 else -9.0


def main() -> int:
    root = Path("market_data")
    out = Path("output")
    P = prepare(get_panel(root))
    print("prices ready:", P["cf"].shape, flush=True)

    runs, rows = {}, []
    for combo in itertools.product(*GRID.values()):
        cfg = dict(zip(GRID, combo))
        res = simulate(P, **cfg)
        runs[combo] = res
        rows.append({**cfg, **stats(res["nav"], res["turnover_value"], res["costs"]), "avg_names": round(res["avg_names"], 1)})
        print(cfg, rows[-1]["cagr_pct"], "% CAGR, DD", rows[-1]["max_dd_pct"], flush=True)
    grid = pd.DataFrame(rows)
    grid.to_csv(out / "rotation_grid.csv", index=False)

    start = next(iter(runs.values()))["nav"].index[0]
    n500 = P["n500"][P["n500"].index >= start].dropna()
    ret_all = P["cf"].pct_change()
    ew = ret_all.where(P["rank_turn"].shift(1) <= 500).mean(axis=1)          # equal weight, frictionless
    ew = ew[ew.index >= start].fillna(0)
    ew_nav = (1 + ew).cumprod()

    daily = {k: v["nav"].pct_change().fillna(0) for k, v in runs.items()}
    years = sorted({d.year for d in next(iter(daily.values())).index if d.year >= FIRST_TEST_YEAR})
    picked, table = [], []
    for y in years:
        best, best_s = None, -9e9
        for combo, r in daily.items():
            train = r[r.index < f"{y}-01-01"]
            if len(train) < 252 * MIN_TRAIN_YEARS:
                continue
            sc = sharpe(train)
            if sc > best_s:
                best, best_s = combo, sc
        if best is None:
            continue
        r_y = daily[best][daily[best].index.year == y]
        picked.append(r_y)
        every = [float((1 + r[r.index.year == y]).prod() - 1) for r in daily.values()]
        table.append({"year": y, "chosen": dict(zip(GRID, best)), "oos_return_pct": round(100 * float((1 + r_y).prod() - 1), 1),
                      "mean_all_configs_pct": round(100 * float(np.mean(every)), 1),
                      "nifty500_pct": round(100 * float(n500[n500.index.year == y].iloc[-1] / n500[n500.index.year == y].iloc[0] - 1), 1),
                      "equal_weight_pct": round(100 * float((1 + ew[ew.index.year == y]).prod() - 1), 1)})
    oos = pd.concat(picked)
    oos_nav = (1 + oos).cumprod()
    lo = oos.index[0]
    summary = {
        "walk_forward_years": table,
        "oos_strategy": stats(oos_nav),
        "oos_nifty500": stats(n500[n500.index >= lo] / n500[n500.index >= lo].iloc[0]),
        "oos_equal_weight_universe": stats(ew_nav[ew_nav.index >= lo] / ew_nav[ew_nav.index >= lo].iloc[0]),
        "mean_config_oos_cagr_pct": round(float(np.mean([stats((1 + r[r.index >= lo]).cumprod())["cagr_pct"]
                                                         for r in daily.values()])), 1),
    }
    # cost sensitivity: the best-Sharpe full-sample config at a larger account
    top = grid.sort_values("sharpe", ascending=False).iloc[0]
    cfg = {k: int(top[k]) for k in GRID}
    for cap in (60_000.0, 500_000.0):
        res = simulate(P, capital=cap, **cfg)
        summary[f"best_full_sample_{int(cap)}"] = {"config": cfg, **stats(res["nav"], res["turnover_value"], res["costs"])}
    print(json.dumps(summary, indent=2, default=str))
    (out / "rotation_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
