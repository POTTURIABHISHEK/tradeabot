"""Opening-range engine (intraday): trade the first clean break of the morning range.

Why: the diagnosis (diagnose_intraday.py) found the only intraday edge above the
cost line in the first trading hour. This engine trades only that.

15-minute version (60 days):
  range   high / low of 09:15 and 09:30 candles (first 30 minutes)
  entry   first 15m candle closing beyond the range, at 09:45-10:15,
          volume above the normal level for that time of day
  stop    other side of the range (skip if < 0.3% or > 1.5% of price)
  exit    stop, or square-off at 15:15. No fixed target.

1-hour version (1 year, independent check):
  range   the 09:15-10:15 hourly candle; entry on the 10:15 candle closing beyond it.

    python -m nse_agent.opening_engine
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import _half_stats, metrics, run_portfolio
from .config import DEFAULT_CONFIG, AgentConfig
from .hourly import clean_volume_start
from .market_context import trend_state
from .marketdata import bad_days, daily_turnover, load_market_data
from .strategy import COLUMNS
from .timeframes import hhmm, to_india

OPEN_CONFIG_15 = replace(
    DEFAULT_CONFIG,
    use_targets=False, trail_from_entry=False, time_stop_bars=0,
    squareoff_bar="15:00", first_entry_time="09:45", last_entry_time="10:15",
    min_size_factor=1.0, use_news=False,
)
OPEN_CONFIG_60 = replace(OPEN_CONFIG_15, squareoff_bar="14:15", first_entry_time="10:15",
                         last_entry_time="10:15")


def _tod_rvol(df: pd.DataFrame, days: int = 20) -> np.ndarray:
    """Volume vs the average of the same candle time over the previous `days` sessions."""
    t = hhmm(df.index)
    vol = pd.Series(df["volume"].to_numpy(float), index=df.index)
    avg = vol.groupby(t).transform(lambda x: x.shift(1).rolling(days, min_periods=5).mean())
    with np.errstate(divide="ignore", invalid="ignore"):
        return (vol / avg).to_numpy()


def _daily_state(bars: pd.DataFrame, index: pd.DatetimeIndex) -> np.ndarray:
    b = to_india(bars)
    d = b.index.normalize()
    daily = b.groupby(d).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                             close=("close", "last"), volume=("volume", "sum"))
    return trend_state(daily).shift(1).reindex(index.normalize()).to_numpy(float)


def opening_candidates(sym: str, bars: pd.DataFrame, sector: str, config: AgentConfig, *,
                       minutes: int = 15, min_rvol: float = 1.2, daily_bars: pd.DataFrame | None = None,
                       need_daily_agree: bool = False) -> pd.DataFrame:
    df = to_india(bars)
    if len(df) < 200:
        return pd.DataFrame(columns=COLUMNS)
    idx = df.index
    t = hhmm(idx)
    day = idx.normalize()
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    range_end = 930 if minutes == 15 else 915            # last candle that forms the range
    in_range = t <= range_end
    rng_hi = pd.Series(np.where(in_range, h, np.nan), index=idx).groupby(day).transform("max").to_numpy()
    rng_lo = pd.Series(np.where(in_range, l, np.nan), index=idx).groupby(day).transform("min").to_numpy()
    rvol = _tod_rvol(df)
    window = (t > range_end) & (t <= (1000 if minutes == 15 else 1015))   # signal candle closes by 10:15 / 11:15
    up = window & (c > rng_hi)
    dn = window & (c < rng_lo)
    # first break of the day only
    first_up = up & (pd.Series(up, index=idx).groupby(day).cumsum().to_numpy() == 1)
    first_dn = dn & (pd.Series(dn, index=idx).groupby(day).cumsum().to_numpy() == 1)
    bad = bad_days(df, None, min_bars=22 if minutes == 15 else 6)
    turnover = daily_turnover(df).reindex(day).to_numpy()
    dstate = _daily_state(daily_bars if daily_bars is not None else df, idx)
    rows = []
    for i in np.flatnonzero(first_up | first_dn):
        side = 1 if first_up[i] else -1
        stop = c[i] - rng_lo[i] if side > 0 else rng_hi[i] - c[i]
        pct = stop / c[i] * 100
        if day[i] in bad:
            reason = "Bad data on this day"
        elif not np.isfinite(turnover[i]) or turnover[i] < config.min_daily_turnover:
            reason = "Turnover below Rs 5 crore/day"
        elif not np.isfinite(rvol[i]) or rvol[i] < min_rvol:
            reason = "Volume not above normal for this time"
        elif not (0.3 <= pct <= 1.5):
            reason = "Range too tight or too wide"
        elif need_daily_agree and dstate[i] != side:
            reason = "Daily trend does not agree"
        else:
            reason = "OK"
        rows.append({"time": idx[i], "symbol": sym, "sector": sector, "side": "BUY" if side > 0 else "SELL",
                     "trigger": "OPEN_RANGE", "score": float(min(rvol[i], 10) * 10) if np.isfinite(rvol[i]) else 0.0,
                     "entry": float(c[i]), "stop_dist": float(stop), "atr": np.nan, "size_factor": 1.0,
                     "reason": reason, "tf2h": np.nan, "tf30": np.nan, "sector_state": np.nan,
                     "day_dir": np.nan, "mode": ""})
    return pd.DataFrame(rows, columns=COLUMNS)


def evaluate(md, bars: dict, cfg: AgentConfig, minutes: int, need_daily_agree: bool, daily_src: dict | None = None):
    frames = [opening_candidates(s, b, md.sector_of.get(s, ""), cfg, minutes=minutes,
                                 daily_bars=(daily_src or {}).get(s), need_daily_agree=need_daily_agree)
              for s, b in bars.items()]
    cands = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    cands = cands.sort_values(["time", "score"], ascending=[True, False])
    u = pd.Series(sorted(cands["time"].unique()))
    split = u.iloc[len(u) // 2]
    pf = run_portfolio(md, cands, cfg, bars=bars)
    t = pf.trades_frame()
    m = metrics(pf, 1)
    row = {"trades": m["trades"], "win_rate_pct": m.get("win_rate_pct"), "net_pnl": m["net_pnl"],
           "before_charges": round((m.get("net_pnl") or 0) + (m.get("total_costs") or 0), 0),
           "charges": m.get("total_costs"), "avg_r": m.get("avg_r"), "max_drawdown": m.get("max_drawdown")}
    if not t.empty:
        t["opened"] = pd.to_datetime(t["opened"])
        row.update(_half_stats(t, split))
        row["split"] = str(split.date())
        row["exits"] = t["exit_reason"].str.split(" / ").str[-1].value_counts().to_dict()
        row["by_side"] = t.groupby("side")["net_pnl"].sum().round(0).to_dict()
    row["signals_ok"] = int((cands["reason"] == "OK").sum())
    return row, t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="nse_agent/universe_nifty200.json")
    a = ap.parse_args()
    md = load_market_data("market_data", a.universe)
    out = {}
    for label, agree in (("A: plain", False), ("B: daily trend must agree", True)):
        r, t = evaluate(md, md.stocks15, OPEN_CONFIG_15, 15, agree, md.stocks60)
        out[f"15-minute, 60 days - {label}"] = r
        if not t.empty:
            t.to_csv(f"output/opening15_{'plain' if not agree else 'daily'}_trades.csv", index=False)
    clean = {s: clean_volume_start(b) for s, b in md.stocks60.items()}
    clean = {s: b for s, b in clean.items() if len(b) >= 200}
    for label, agree in (("A: plain", False), ("B: daily trend must agree", True)):
        r, t = evaluate(md, clean, OPEN_CONFIG_60, 60, agree, md.stocks60)
        out[f"1-hour, 1 year (independent check) - {label}"] = r
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
