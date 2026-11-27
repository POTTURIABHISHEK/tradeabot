"""Interday (swing) momentum research v2: broad universe, regime filter, anchored walk-forward.

Changes from swing_walkforward.py:
  * Universe = every symbol in market_data/daily_all, filtered each day by liquidity
    known BEFORE that day (20-day average turnover, price floor). No index-membership list.
  * Regime filter from NIFTY 500 (above its 200-day average) and breadth (share of liquid
    stocks above their 50-day average).
  * Up to 10 positions, so the capital is actually used.
  * Grid fixed before running; walk-forward picks each year's setting from earlier years only.

    python -m nse_agent.swing_v2 --quick     # one setting, prints stats and timing
    python -m nse_agent.swing_v2             # full walk-forward

Caveat that remains: the symbol list is what is listed TODAY, so stocks delisted in
the past are missing (survivorship). The liquidity filter limits, but does not remove, this.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .indicators import ta
from .strategy import COLUMNS
from .portfolio import Portfolio
from .swing import run_swing
from .swing_research import RESEARCH_CONFIG

CONFIG_V2 = replace(
    RESEARCH_CONFIG,
    max_positions=10, max_daily_trades=3, one_per_sector=False,
    max_position_value=12_000.0,
    min_daily_turnover=100_000_000.0,        # Rs 10 crore/day, known before the signal day
)
MIN_PRICE = 20.0
TOP_N = 500                                  # trade only the N most liquid names each day

GRID = {
    "hi_len": (50, 100),
    "rank_min": (0.7, 0.8, 0.9),
    "atr_mult": (3.0, 4.0),
    "regime": (0, 1, 2),                     # 0 none, 1 NIFTY500 > 200EMA, 2 = 1 and breadth > 40%
}
FIRST_TEST_YEAR = 2020
MIN_TRAIN_TRADES = 40


def load_universe(data_dir: Path) -> dict[str, pd.DataFrame]:
    out = {}
    read = lambda p: pd.read_csv(p, parse_dates=["datetime"], index_col="datetime").sort_index()
    for p in sorted((data_dir / "daily_all").glob("*.csv")):
        if p.stem in ("NIFTY", "INDIA_VIX") or p.stem.endswith("_SECTOR"):
            continue
        try:
            d = read(p)
        except Exception:
            continue
        d = d[d["volume"] > 0]
        if len(d) < 300:
            continue
        if (d["close"] * d["volume"]).rolling(20).mean().max() < 100_000_000:
            continue                          # never liquid enough to matter
        out[p.stem] = d
    return out


def build_features(stocks: dict[str, pd.DataFrame], nifty500: pd.Series) -> dict:
    feats = {}
    for s, d in stocks.items():
        c = d["close"].to_numpy(float)
        h, l = d["high"].to_numpy(float), d["low"].to_numpy(float)
        f = pd.DataFrame(index=d.index)
        f["close"] = c
        f["ema200"] = ta.ema(c, 200)
        f["atr"] = ta.atr(h, l, c, 14)
        f["ret126"] = pd.Series(c, index=d.index).pct_change(126)
        f["turnover"] = (d["close"] * d["volume"]).rolling(20, min_periods=15).mean().shift(1)
        f["above50"] = (pd.Series(c, index=d.index) > pd.Series(c, index=d.index).rolling(50).mean()).astype(float)
        jump = (d["close"].pct_change().abs() > 0.35).to_numpy()
        near = np.zeros(len(d), bool)
        for j in np.flatnonzero(jump):
            near[max(0, j - 15): j + 61] = True
        f["near_jump"] = near
        for n in GRID["hi_len"]:
            f[f"hi{n}"] = pd.Series(c, index=d.index).rolling(n).max().to_numpy()
        feats[s] = f
    liquid = pd.DataFrame({s: (f["turnover"] >= CONFIG_V2.min_daily_turnover) & (f["close"] >= MIN_PRICE)
                           for s, f in feats.items()})
    turn = pd.DataFrame({s: f["turnover"] for s, f in feats.items()}).where(liquid)
    in_top = turn.rank(axis=1, ascending=False) <= TOP_N
    rank = pd.DataFrame({s: f["ret126"] for s, f in feats.items()}).where(in_top).rank(axis=1, pct=True)
    breadth = pd.DataFrame({s: f["above50"] for s, f in feats.items()}).where(in_top).mean(axis=1)
    n_up = pd.Series(nifty500.to_numpy() > ta.ema(nifty500.to_numpy(float), 200), index=nifty500.index)
    return {"f": feats, "rank": rank, "in_top": in_top,
            "regime": {0: None, 1: n_up, 2: n_up & (breadth.reindex(n_up.index, method="ffill") > 0.40)}}


def candidates(F: dict, hi_len: int, rank_min: float, atr_mult: float, regime: int) -> pd.DataFrame:
    rows = []
    reg = F["regime"][regime]
    for s, f in F["f"].items():
        c = f["close"].to_numpy()
        hi = f[f"hi{hi_len}"].to_numpy()
        new_high = (c >= hi) & (np.r_[np.nan, c[:-1]] < np.r_[np.nan, hi[:-1]])
        rk = F["rank"][s].reindex(f.index).to_numpy()
        top = F["in_top"][s].reindex(f.index).fillna(False).to_numpy(bool)
        ok_reg = np.ones(len(f), bool) if reg is None else reg.reindex(f.index, method="ffill").fillna(False).to_numpy(bool)
        sig = new_high & (c > f["ema200"].to_numpy()) & (rk >= rank_min) & top & ok_reg & ~f["near_jump"].to_numpy()
        atr = f["atr"].to_numpy()
        for i in np.flatnonzero(sig):
            sd = atr_mult * atr[i]
            if np.isfinite(sd) and sd > 0:
                rows.append({"time": f.index[i], "symbol": s, "sector": "", "side": "BUY", "trigger": "MOM",
                             "score": float(rk[i] * 100), "entry": float(c[i]), "stop_dist": float(sd),
                             "atr": float(atr[i]), "size_factor": 1.0, "reason": "OK", "tf2h": np.nan,
                             "tf30": np.nan, "sector_state": np.nan, "day_dir": np.nan, "mode": ""})
    return pd.DataFrame(rows, columns=COLUMNS)


def _fast_portfolio(stocks: dict, calendar: pd.DatetimeIndex, cands: pd.DataFrame, config) -> Portfolio:
    """Same replay as backtest.run_portfolio, but each day only the symbols that matter
    (open order, open position, new signal) are looked up, instead of all ~1,700."""
    pf = Portfolio(config)
    cands = cands.sort_values(["time", "score"], ascending=[True, False]).copy()
    cands["time"] = pd.DatetimeIndex(cands["time"]).tz_localize("Asia/Kolkata")
    by_time = {t: g.to_dict("records") for t, g in cands.groupby("time")}
    arr = {}
    for s, d in stocks.items():
        ix = pd.DatetimeIndex(d.index).tz_localize("Asia/Kolkata").asi8
        arr[s] = (ix, d[["open", "high", "low", "close"]].to_numpy(float))
    # calendar = every day any stock traded (as the original replay does), so special sessions count
    days = pd.DatetimeIndex(np.unique(np.concatenate([ix for ix, _ in arr.values()])), tz="UTC").tz_convert("Asia/Kolkata")
    first = cands["time"].min()
    for ts in days[days >= first]:
        today = by_time.get(ts, [])
        need = set(pf.positions) | set(pf.orders) | {c["symbol"] for c in today}
        bars = {}
        key = ts.value
        for s in need:
            ix, vals = arr[s]
            i = ix.searchsorted(key)
            if i < len(ix) and ix[i] == key:
                bars[s] = tuple(vals[i])
        pf.on_bar(ts, bars, today)
    return pf


def simulate(stocks, nifty, cands, config=CONFIG_V2) -> pd.DataFrame:
    pf = _fast_portfolio(stocks, nifty.index, cands, config)
    t = pf.trades_frame()
    if not t.empty:
        t["opened_d"] = pd.to_datetime(t["opened"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        t["year"] = t["opened_d"].dt.year
    return t


def stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"trades": 0}
    eq = t.sort_values("opened_d")["net_pnl"].cumsum()
    return {"trades": len(t), "net": round(float(t["net_pnl"].sum())),
            "before_charges": round(float((t["net_pnl"] + t["costs"]).sum())),
            "win_pct": round(100 * float((t["net_pnl"] > 0).mean()), 1),
            "avg_r": round(float(t["r_multiple"].mean()), 3), "max_dd": round(float((eq - eq.cummax()).min())),
            "avg_days": round(float((pd.to_datetime(t["closed"], utc=True) - pd.to_datetime(t["opened"], utc=True))
                                    .dt.days.mean()), 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="market_data")
    ap.add_argument("--out", default="output")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    root = Path(a.data)
    t0 = time.time()
    nifty = pd.read_csv(root / "daily_all" / "NIFTY.csv", parse_dates=["datetime"], index_col="datetime").sort_index() \
        if (root / "daily_all" / "NIFTY.csv").exists() else \
        pd.read_csv(root / "daily" / "NIFTY.csv", parse_dates=["datetime"], index_col="datetime").sort_index()
    n500 = pd.read_csv(root / "daily_index" / "NIFTY500.csv", parse_dates=["datetime"], index_col="datetime")["close"]
    stocks = load_universe(root)
    print(f"{len(stocks)} liquid-enough symbols loaded ({time.time() - t0:.0f}s)", flush=True)
    F = build_features(stocks, n500)
    print(f"features built ({time.time() - t0:.0f}s)", flush=True)

    if a.quick:
        p = dict(hi_len=50, rank_min=0.8, atr_mult=4.0, regime=1)
        c = candidates(F, **p)
        t = simulate(stocks, nifty, c)
        print(p, len(c), "signals", stats(t), f"({time.time() - t0:.0f}s)")
        return 0

    keys, trades = list(GRID), {}
    for combo in itertools.product(*GRID.values()):
        c = candidates(F, **dict(zip(keys, combo)))
        if c.empty:
            continue
        t = simulate(stocks, nifty, c)
        if t.empty:
            continue
        trades[combo] = t
        print("done", dict(zip(keys, combo)), stats(t), flush=True)

    years = sorted({y for t in trades.values() for y in t["year"].unique() if y >= FIRST_TEST_YEAR})
    rows, picked = [], []
    for y in years:
        best, best_net = None, -np.inf
        for combo, t in trades.items():
            train = t[t["year"] < y]
            if len(train) >= MIN_TRAIN_TRADES and train["net_pnl"].sum() > best_net:
                best, best_net = combo, float(train["net_pnl"].sum())
        if best is None:
            continue
        test = trades[best][trades[best]["year"] == y]
        every = [t[t["year"] == y]["net_pnl"].sum() for t in trades.values()]
        rows.append({"year": y, "chosen": dict(zip(keys, best)), "train_net": round(best_net),
                     "oos_trades": len(test), "oos_net": round(float(test["net_pnl"].sum())),
                     "oos_avg_r": round(float(test["r_multiple"].mean()), 3) if len(test) else None,
                     "all_configs_mean_net": round(float(np.mean(every))),
                     "configs_positive_pct": round(100 * float(np.mean(np.array(every) > 0)))})
        picked.append(test)
    oos = pd.concat(picked)
    n = n500[n500.index >= f"{years[0]}-01-01"]
    summary = {"years": rows, "oos": stats(oos),
               "mean_config_oos_net": round(float(np.mean([t[t["year"] >= years[0]]["net_pnl"].sum()
                                                          for t in trades.values()]))),
               "configs": len(trades),
               "nifty500_buy_hold_pct": round(100 * float(n.iloc[-1] / n.iloc[0] - 1), 1)}
    oos.to_csv(Path(a.out) / "swing_v2_oos_trades.csv", index=False)
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
