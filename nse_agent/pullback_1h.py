"""Experimental intraday trend-pullback entries on completed 1-hour bars.

Longs buy a pullback into a rising 20-bar EMA that closes back above it.
Shorts sell a pullback into a falling EMA that closes back below it. Both
directions require NIFTY day bias, completed daily/2-hour trend, and sector
trend to agree. This is a research candidate, not a production default.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import AgentConfig
from .engine_1h import daily_bars, day_context_1h, prev_day_value, sector_state_1h
from .indicators import ta
from .market_context import trend_state
from .marketdata import bad_days, daily_turnover
from .strategy import COLUMNS
from .timeframes import align_completed, hhmm, parse_hhmm, resample_nse, to_india


def pullback_candidates_1h(
    symbol: str,
    bars: pd.DataFrame,
    nifty60: pd.DataFrame,
    day_ctx: pd.DataFrame,
    sector: str,
    sector60: pd.DataFrame | None,
    config: AgentConfig,
    *,
    ema_len: int = 20,
    touch_atr: float = 0.15,
    max_stop_atr: float = 2.0,
) -> pd.DataFrame:
    """Create causally known pullback candidates for the shared portfolio simulator."""
    df = to_india(bars)
    if len(df) < max(ema_len * 3, 120):
        return pd.DataFrame(columns=COLUMNS)

    idx = df.index
    close = df["close"].to_numpy(float)
    op = df["open"].to_numpy(float)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    volume = df["volume"].to_numpy(float)
    ema = ta.ema(close, ema_len)
    atr = ta.atr(high, low, close, 14)
    prev_close = np.r_[np.nan, close[:-1]]
    prev_ema = np.r_[np.nan, ema[:-1]]
    ema_slope = ema - np.r_[np.nan, np.nan, ema[:-2]]
    t = hhmm(idx)
    day = idx.normalize()
    new_day = np.r_[True, day[1:] != day[:-1]]

    # Demand a genuine retrace toward the EMA, then a directional close.
    long_setup = (
        ~new_day & (ema_slope > 0) & (prev_close > prev_ema)
        & (low <= ema + touch_atr * atr) & (close > ema) & (close > op)
    )
    short_setup = (
        ~new_day & (ema_slope < 0) & (prev_close < prev_ema)
        & (high >= ema - touch_atr * atr) & (close < ema) & (close < op)
    )

    d_state = prev_day_value(trend_state(daily_bars(df)), idx)
    h2 = resample_nse(df, 120, src_minutes=60)
    h2_state = align_completed(trend_state(h2).rename("state"), 120, idx, 60)["state"].to_numpy()
    sec_state = sector_state_1h(sector60, idx)
    ctx = day_ctx.reindex(idx, method="ffill")
    turnover = daily_turnover(df).reindex(day).to_numpy()
    data_bad = bad_days(df, None, min_bars=6, ignore_zero_volume_times=("09:15", "15:15"))
    first_time, last_time = parse_hhmm(config.first_entry_time), parse_hhmm(config.last_entry_time)

    rows = []
    for i in np.flatnonzero(long_setup | short_setup):
        side = 1 if long_setup[i] else -1
        if (t[i] < max(first_time, int(ctx["wait_until"].iat[i])) or t[i] > last_time
                or day[i] in data_bad or not np.isfinite(turnover[i])
                or turnover[i] < config.min_daily_turnover):
            continue
        if config.use_daytype and (ctx["mode"].iat[i] == "RED" or ctx["day_dir"].iat[i] != side):
            continue
        if config.use_htf_gate and (d_state[i] != side or h2_state[i] != side):
            continue
        if config.use_sector and (not np.isfinite(sec_state[i]) or sec_state[i] != side):
            continue
        stop_dist = close[i] - low[i] if side > 0 else high[i] - close[i]
        if not np.isfinite(stop_dist) or stop_dist < 0.25 * atr[i] or stop_dist > max_stop_atr * atr[i]:
            continue
        if not np.isfinite(volume[i]) or volume[i] <= 0:
            continue
        rows.append({
            "time": idx[i], "symbol": symbol, "sector": sector,
            "side": "BUY" if side > 0 else "SELL",
            "trigger": "EMA_PULLBACK_LONG" if side > 0 else "EMA_PULLBACK_SHORT",
            "score": 85.0, "entry": float(close[i]), "stop_dist": float(stop_dist),
            "atr": float(atr[i]), "size_factor": 1.0, "reason": "OK",
            "tf2h": h2_state[i], "tf30": np.nan, "sector_state": sec_state[i],
            "day_dir": ctx["day_dir"].iat[i], "mode": ctx["mode"].iat[i],
        })
    return pd.DataFrame(rows, columns=COLUMNS)
