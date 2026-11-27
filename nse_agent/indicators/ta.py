"""Python versions of the TradingView (Pine v5) built-ins used by V14.

Each function follows the formula in the Pine reference manual so values line
up with the chart. Inputs are numpy arrays (or anything array-like); missing
values are NaN, the same way Pine uses `na`.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def shift(x, n: int = 1, fill=np.nan) -> np.ndarray:
    """x[n] in Pine: the value n bars ago."""
    x = arr(x)
    out = np.full_like(x, fill)
    if n == 0:
        return x.copy()
    if n < len(x):
        out[n:] = x[:-n]
    return out


def nz(x, fill: float = 0.0) -> np.ndarray:
    x = arr(x)
    return np.where(np.isnan(x), fill, x)


def change(x, n: int = 1) -> np.ndarray:
    x = arr(x)
    return x - shift(x, n)


def sma(src, n: int) -> np.ndarray:
    return pd.Series(arr(src)).rolling(n, min_periods=n).mean().to_numpy()


def rolling_sum(src, n: int) -> np.ndarray:
    return pd.Series(arr(src)).rolling(n, min_periods=n).sum().to_numpy()


def highest(src, n: int) -> np.ndarray:
    return pd.Series(arr(src)).rolling(n, min_periods=n).max().to_numpy()


def lowest(src, n: int) -> np.ndarray:
    return pd.Series(arr(src)).rolling(n, min_periods=n).min().to_numpy()


def _seeded_ewm(src, n: int, alpha: float) -> np.ndarray:
    """Pine's ema/rma: seeded with an SMA of the first n values, then recursive."""
    src = arr(src)
    seed = sma(src, n)
    out = np.full_like(src, np.nan)
    prev = np.nan
    for i in range(len(src)):
        if np.isnan(prev):
            prev = seed[i]
        else:
            prev = alpha * src[i] + (1.0 - alpha) * prev
        out[i] = prev
    return out


def ema(src, n: int) -> np.ndarray:
    return _seeded_ewm(src, n, 2.0 / (n + 1))


def rma(src, n: int) -> np.ndarray:
    return _seeded_ewm(src, n, 1.0 / n)


def wma(src, n: int) -> np.ndarray:
    src = arr(src)
    out = np.full_like(src, np.nan)
    if n < 1 or len(src) < n:
        return out
    w = np.arange(1, n + 1, dtype=float)
    win = sliding_window_view(src, n)
    out[n - 1:] = win @ w / w.sum()
    return out


def hma(src, n: int) -> np.ndarray:
    """Hull MA exactly as written in V14: wma(2*wma(n/2) - wma(n), round(sqrt(n)))."""
    half = n // 2  # Pine truncates the float length 55/2 = 27.5 to 27
    return wma(2.0 * wma(src, half) - wma(src, n), int(round(math.sqrt(n))))


def stdev_mean_abs(src, n: int) -> np.ndarray:
    """ta.dev: mean absolute deviation from the SMA."""
    src = arr(src)
    out = np.full_like(src, np.nan)
    if len(src) < n:
        return out
    win = sliding_window_view(src, n)
    m = win.mean(axis=1, keepdims=True)
    out[n - 1:] = np.abs(win - m).mean(axis=1)
    return out


def rsi(src, n: int) -> np.ndarray:
    ch = change(src)
    up = rma(np.maximum(ch, 0.0), n)
    dn = rma(np.maximum(-ch, 0.0), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 100.0 - 100.0 / (1.0 + up / dn)
    r = np.where(dn == 0, 100.0, np.where(up == 0, 0.0, r))
    return np.where(np.isnan(up) | np.isnan(dn), np.nan, r)


def mfi(src, volume, n: int) -> np.ndarray:
    src, volume = arr(src), arr(volume)
    ch = change(src)
    # Pine: (change <= 0 ? 0 : src). A NaN change compares false, so it keeps src.
    up_part = np.where(ch <= 0, 0.0, src)
    dn_part = np.where(ch >= 0, 0.0, src)
    upper = rolling_sum(volume * up_part, n)
    lower = rolling_sum(volume * dn_part, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 100.0 - 100.0 / (1.0 + upper / lower)
    return np.where(lower == 0, np.nan, out)  # Pine: x / 0 = na


def cci(src, n: int) -> np.ndarray:
    src = arr(src)
    dev = stdev_mean_abs(src, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (src - sma(src, n)) / (0.015 * dev)
    return np.where(dev == 0, np.nan, out)


def true_range(high, low, close, handle_na: bool = True) -> np.ndarray:
    high, low, close = arr(high), arr(low), arr(close)
    pc = shift(close)
    tr = np.fmax(high - low, np.fmax(np.abs(high - pc), np.abs(low - pc)))
    if handle_na:
        tr = np.where(np.isnan(pc), high - low, tr)
    else:
        tr = np.where(np.isnan(pc), np.nan, tr)
    return tr


def atr(high, low, close, n: int) -> np.ndarray:
    return rma(true_range(high, low, close, True), n)


def _fixnan(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).ffill().to_numpy()


def dmi(high, low, close, di_len: int, adx_len: int):
    """Returns (plus_di, minus_di, adx) like ta.dmi."""
    high, low = arr(high), arr(low)
    up = change(high)
    down = -change(low)
    plus_dm = np.where(np.isnan(up), np.nan, np.where((up > down) & (up > 0), up, 0.0))
    minus_dm = np.where(np.isnan(down), np.nan, np.where((down > up) & (down > 0), down, 0.0))
    trur = rma(true_range(high, low, close, handle_na=False), di_len)
    with np.errstate(divide="ignore", invalid="ignore"):
        plus = _fixnan(100.0 * rma(plus_dm, di_len) / trur)
        minus = _fixnan(100.0 * rma(minus_dm, di_len) / trur)
    s = plus + minus
    adx = 100.0 * rma(np.abs(plus - minus) / np.where(s == 0, 1.0, s), adx_len)
    return plus, minus, adx


def supertrend(high, low, close, factor: float, atr_period: int):
    """Returns (line, direction). direction -1 = uptrend, +1 = downtrend (Pine convention)."""
    high, low, close = arr(high), arr(low), arr(close)
    src = (high + low) / 2.0
    a = atr(high, low, close, atr_period)
    n = len(close)
    upper = src + factor * a
    lower = src - factor * a
    line = np.full(n, np.nan)
    direction = np.full(n, np.nan)
    for i in range(n):
        prev_lower = lower[i - 1] if i > 0 and not np.isnan(lower[i - 1]) else 0.0
        prev_upper = upper[i - 1] if i > 0 and not np.isnan(upper[i - 1]) else 0.0
        pc = close[i - 1] if i > 0 else np.nan
        if not np.isnan(lower[i]):
            if not (lower[i] > prev_lower or pc < prev_lower):
                lower[i] = prev_lower
        if not np.isnan(upper[i]):
            if not (upper[i] < prev_upper or pc > prev_upper):
                upper[i] = prev_upper
        prev_super = line[i - 1] if i > 0 else np.nan
        if i == 0 or np.isnan(a[i - 1]):
            d = 1.0
        elif prev_super == prev_upper:
            d = -1.0 if close[i] > upper[i] else 1.0
        else:
            d = 1.0 if close[i] < lower[i] else -1.0
        direction[i] = d
        line[i] = lower[i] if d == -1.0 else upper[i]
    return line, direction


def _pivot(src, left: int, right: int, is_high: bool) -> np.ndarray:
    """ta.pivothigh / ta.pivotlow: value appears `right` bars after the pivot bar.

    The pivot bar must beat every bar on the left strictly and be at least
    equal to every bar on the right.
    """
    src = arr(src)
    n = len(src)
    out = np.full(n, np.nan)
    for t in range(left + right, n):
        c = t - right
        v = src[c]
        if np.isnan(v):
            continue
        lw = src[c - left:c]
        rw = src[c + 1:t + 1]
        if np.isnan(lw).any() or np.isnan(rw).any():
            continue
        if is_high:
            if (v > lw).all() and (v >= rw).all():
                out[t] = v
        else:
            if (v < lw).all() and (v <= rw).all():
                out[t] = v
    return out


def pivothigh(src, left: int, right: int) -> np.ndarray:
    return _pivot(src, left, right, True)


def pivotlow(src, left: int, right: int) -> np.ndarray:
    return _pivot(src, left, right, False)


def crossover(a, b) -> np.ndarray:
    a, b = arr(a), arr(b)
    return (a > b) & (shift(a) <= shift(b))


def crossunder(a, b) -> np.ndarray:
    a, b = arr(a), arr(b)
    return (a < b) & (shift(a) >= shift(b))


def choppiness(high, low, close, n: int) -> np.ndarray:
    tr_sum = rolling_sum(true_range(high, low, close, True), n)
    rng = highest(high, n) - lowest(low, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        ch = 100.0 * np.log10(tr_sum / rng) / math.log10(n)
    return np.where(rng > 0, ch, 50.0)
