"""Anchored walk-forward for the interday momentum-breakout family (daily candles).

The grid below is fixed BEFORE running. For each test year Y (2020 onward) the
configuration with the best net P&L on trades opened before Y is chosen, and only
Y's trades from that configuration count. The concatenated out-of-sample years are
the verdict. Also printed: the average and the share of positive configurations, so
you can see whether picking the "best" one adds anything over a random pick.

    python -m nse_agent.swing_walkforward

Each configuration is simulated once over the full history and its trades are
sliced by opening year; monthly/weekly loss pauses carry across years, which is a
small simplification.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .indicators import ta
from .strategy import COLUMNS
from .swing import load_daily, run_swing
from .swing_research import RESEARCH_CONFIG, features

GRID = {
    "hi_len": (50, 100),            # new N-day closing high
    "rank_min": (0.7, 0.8, 0.9),    # top share of the universe by 6-month return
    "atr_mult": (2.5, 3.0, 4.0),    # trailing-stop distance in ATR
    "v14": (False, True),           # also require V14 agreement (S3 style)
}
FIRST_TEST_YEAR = 2020
MIN_TRAIN_TRADES = 40


def _signals(feats: dict, nifty: pd.DataFrame, sector_of: dict, config, hi_len: int, rank_min: float,
             atr_mult: float, v14: bool) -> pd.DataFrame:
    ret = pd.DataFrame({s: f["ret126"] for s, f in feats.items()})
    rank = ret.rank(axis=1, pct=True)
    n_close = nifty["close"]
    n_up = pd.Series(n_close.to_numpy() > ta.ema(n_close.to_numpy(float), 200), index=n_close.index)
    rows = []
    for s, f in feats.items():
        c = f["close"].to_numpy()
        hi = pd.Series(c, index=f.index).rolling(hi_len).max().to_numpy()
        new_high = (c >= hi) & (np.r_[np.nan, c[:-1]] < np.r_[np.nan, hi[:-1]])
        nu = n_up.reindex(f.index, method="ffill").fillna(False).to_numpy()
        rk = rank[s].reindex(f.index).to_numpy()
        sig = new_high & (c > f["ema200"].to_numpy()) & (rk >= rank_min) & nu
        if v14:
            sig &= f["v14_ok"].to_numpy()
        base_ok = ~f["near_jump"].to_numpy() & (f["turnover"].to_numpy() >= config.min_daily_turnover)
        atr = f["atr"].to_numpy()
        for i in np.flatnonzero(sig):
            sd = atr_mult * atr[i]
            if not np.isfinite(sd) or sd <= 0:
                continue
            rows.append({"time": f.index[i], "symbol": s, "sector": sector_of.get(s, ""), "side": "BUY",
                         "trigger": "MOM", "score": float(rk[i] * 100), "entry": float(c[i]), "stop_dist": float(sd),
                         "atr": float(atr[i]), "size_factor": 1.0,
                         "reason": "OK" if base_ok[i] else "Filtered (liquidity / bad data)",
                         "tf2h": np.nan, "tf30": np.nan, "sector_state": np.nan, "day_dir": np.nan, "mode": ""})
    return pd.DataFrame(rows, columns=COLUMNS)


def run(universe_file="nse_agent/universe_nifty200.json", data_dir="market_data", config=RESEARCH_CONFIG,
        out_dir="output") -> dict:
    u = json.loads(Path(universe_file).read_text(encoding="utf-8"))
    syms = [k for k in u if not k.startswith("__")]
    nifty, stocks = load_daily(data_dir, syms)
    sector_of = {s: u[s].get("sector", "") for s in syms}
    feats = {s: features(s, d, nifty) for s, d in stocks.items() if len(d[d["volume"] > 0]) >= 300}
    print(f"features ready for {len(feats)} stocks", flush=True)

    keys = list(GRID)
    trades_by_cfg: dict[tuple, pd.DataFrame] = {}
    for combo in itertools.product(*GRID.values()):
        params = dict(zip(keys, combo))
        cands = _signals(feats, nifty, sector_of, config, **params)
        if cands.empty:
            continue
        pf, _ = run_swing(stocks, nifty, sector_of, config=config, cands=cands)
        t = pf.trades_frame()
        if t.empty:
            continue
        t["opened_d"] = pd.to_datetime(t["opened"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        t["year"] = t["opened_d"].dt.year
        trades_by_cfg[combo] = t
        print("done", params, len(t), "trades, net", round(float(t["net_pnl"].sum())), flush=True)

    years = sorted({y for t in trades_by_cfg.values() for y in t["year"].unique() if y >= FIRST_TEST_YEAR})
    rows, picked = [], []
    for y in years:
        best, best_net = None, -np.inf
        for combo, t in trades_by_cfg.items():
            train = t[t["year"] < y]
            if len(train) < MIN_TRAIN_TRADES:
                continue
            net = float(train["net_pnl"].sum())
            if net > best_net:
                best, best_net = combo, net
        if best is None:
            continue
        test = trades_by_cfg[best][trades_by_cfg[best]["year"] == y]
        all_year = [t[t["year"] == y]["net_pnl"].sum() for t in trades_by_cfg.values()]
        rows.append({"year": y, "chosen": dict(zip(keys, best)), "train_net": round(best_net),
                     "oos_trades": len(test), "oos_net": round(float(test["net_pnl"].sum())),
                     "oos_avg_r": round(float(test["r_multiple"].mean()), 3) if len(test) else None,
                     "all_configs_mean_net": round(float(np.mean(all_year))),
                     "configs_positive_pct": round(100 * float(np.mean(np.array(all_year) > 0)), 0)})
        picked.append(test)
    oos = pd.concat(picked) if picked else pd.DataFrame()
    summary = {
        "years": rows,
        "oos_total_net": round(float(oos["net_pnl"].sum())) if len(oos) else 0,
        "oos_trades": int(len(oos)),
        "oos_avg_r": round(float(oos["r_multiple"].mean()), 3) if len(oos) else None,
        "oos_win_pct": round(100 * float((oos["net_pnl"] > 0).mean()), 1) if len(oos) else None,
        "oos_before_charges": round(float((oos["net_pnl"] + oos["costs"]).sum())) if len(oos) else 0,
        "mean_config_oos_total_net": round(float(np.mean([t[t["year"] >= years[0]]["net_pnl"].sum()
                                                          for t in trades_by_cfg.values()]))) if years else 0,
        "configs_tested": len(trades_by_cfg),
    }
    if len(oos):
        eq = oos.sort_values("opened_d")["net_pnl"].cumsum()
        summary["oos_max_drawdown"] = round(float((eq - eq.cummax()).min()))
        oos.to_csv(Path(out_dir) / "swing_walkforward_oos_trades.csv", index=False)
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=str))
