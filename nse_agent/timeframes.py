"""Causal aggregation of NSE candles anchored to the 09:15 session start.

2-hour bars start at 09:15, 11:15, 13:15, plus a 15-minute stub at 15:15.
30-minute bars start at 09:15, 09:45, ... 14:45, plus a 15-minute stub at 15:15.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OHLCV = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
SESSION_START_MIN = 9 * 60 + 15     # 09:15
SESSION_END_MIN = 15 * 60 + 30      # 15:30
SESSION_LEN = SESSION_END_MIN - SESSION_START_MIN  # 375 minutes


def to_india(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = pd.DatetimeIndex(out.index)
    idx = idx.tz_localize("Asia/Kolkata") if idx.tz is None else idx.tz_convert("Asia/Kolkata")
    out.index = idx
    return out.sort_index()


_india_index = to_india  # older name


def _minute_of_day(idx: pd.DatetimeIndex) -> np.ndarray:
    return (idx.hour * 60 + idx.minute).to_numpy()


def resample_nse(df: pd.DataFrame, minutes: int, src_minutes: int = 15) -> pd.DataFrame:
    """Aggregate candle-start timestamps into `minutes` bars anchored at 09:15.

    A bar is kept only when every source candle inside it is present, so a
    missing candle never produces a misleading partial bar. The last bar of the
    day is the short session stub (for example 15:15-15:30).
    """
    src = to_india(df)
    if minutes == src_minutes:
        return src
    if minutes % src_minutes:
        raise ValueError(f"{minutes}m bars cannot be built from {src_minutes}m candles")
    mod = _minute_of_day(src.index)
    in_session = (mod >= SESSION_START_MIN) & (mod < SESSION_END_MIN)
    src = src[in_session]
    mod = mod[in_session]
    offset = mod - SESSION_START_MIN
    bucket = offset // minutes
    day = src.index.normalize()
    start = day + pd.to_timedelta(SESSION_START_MIN + bucket * minutes, unit="m")
    grouped = src.groupby(start).agg(OHLCV)
    counts = src["close"].groupby(start).count()
    b = ((_minute_of_day(grouped.index) - SESSION_START_MIN) // minutes)
    window = np.minimum(minutes, SESSION_LEN - b * minutes)
    expected = np.ceil(window / src_minutes).astype(int)
    grouped = grouped[counts.to_numpy() == expected]
    grouped.index.name = df.index.name
    return grouped.dropna(subset=["open", "high", "low", "close"])


def bar_end(index: pd.DatetimeIndex, minutes: int) -> pd.DatetimeIndex:
    """Close time of each bar (the session stub ends at 15:30)."""
    mod = _minute_of_day(index)
    length = np.minimum(minutes, SESSION_END_MIN - mod)
    return index + pd.to_timedelta(length, unit="m")


def align_completed(htf: pd.DataFrame | pd.Series, htf_minutes: int,
                    base_index: pd.DatetimeIndex, base_minutes: int = 15) -> pd.DataFrame:
    """Give each base bar the values of the latest higher-timeframe bar that had
    already CLOSED when the base bar closed. Nothing from an unfinished bar leaks in."""
    frame = htf.to_frame() if isinstance(htf, pd.Series) else htf
    frame = frame.copy()
    frame["_end"] = bar_end(frame.index, htf_minutes)
    frame = frame.sort_values("_end")
    base = pd.DataFrame({"_end": bar_end(base_index, base_minutes)}, index=base_index)
    base["_order"] = np.arange(len(base))
    merged = pd.merge_asof(base.sort_values("_end"), frame, on="_end", direction="backward")
    merged = merged.sort_values("_order")
    merged.index = base_index
    return merged.drop(columns=["_end", "_order"])


def is_market_hours(index: pd.DatetimeIndex) -> pd.Series:
    local = index.tz_convert("Asia/Kolkata") if index.tz is not None else index.tz_localize("Asia/Kolkata")
    minute = local.hour * 60 + local.minute
    return pd.Series((minute >= SESSION_START_MIN) & (minute < SESSION_END_MIN), index=index)


def hhmm(index: pd.DatetimeIndex) -> np.ndarray:
    """Bar start as an integer HHMM, e.g. 915, 1430."""
    return (index.hour * 100 + index.minute).to_numpy()


def parse_hhmm(text: str) -> int:
    h, m = text.split(":")
    return int(h) * 100 + int(m)


__all__ = ["resample_nse", "bar_end", "align_completed", "is_market_hours", "to_india", "hhmm",
           "parse_hhmm"]
