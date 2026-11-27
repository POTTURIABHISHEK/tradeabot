"""Python port of 'AI Lorentzian + Hull + Nadaraya ULTIMATE PRO V14 [NSE Edition]'.

Line-by-line port of AI_Lorentzian_Hull_Nadaraya_V14_NSE.pine. Every bar is
treated as a closed bar (the same as `barstate.isconfirmed`), and nothing looks
at future bars.

Differences from the Pine script, all on purpose:
  * MTF layer: Pine asks TradingView for Weekly/Monthly bars. Here the caller
    passes in the higher-timeframe trend (already restricted to *completed*
    bars), so the intraday engine can use 2H and 30m instead.
  * Sector layer: the caller passes the sector close on the SAME timeframe
    (fixes the daily-close-mixed-with-chart-bars bug). Off by default, as in Pine.
  * Institutional-volume filter: identical to Pine (it never blocks anything).
    Set `fix_inst_filter=True` to make it require a recent institutional bar.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import ta


@dataclass
class V14Params:
    # Layer 1: Lorentzian ML
    k_neighbors: int = 8
    search_depth: int = 150
    ml_threshold: float = 5.0
    # Layer 2: Nadaraya-Watson
    nw_len: int = 150
    nw_h: float = 8.0
    nw_mult: float = 2.0
    # Layer 3: base filters
    use_ema: bool = True
    ema_len: int = 200
    hull_len: int = 55
    use_vol_filter: bool = True
    vol_ma_len: int = 20
    vol_multiplier: float = 1.2
    use_adx_filter: bool = True
    adx_len: int = 14
    adx_threshold: float = 18
    # Layer 4: structure
    struct_len: int = 5
    # Layer 5: ATR stop
    atr_len: int = 14
    atr_mult_sl: float = 2.0
    rr_ratio_1: float = 1.5
    rr_ratio_2: float = 3.0
    # Layer 6: relative strength
    use_rs_filter: bool = True
    rs_len: int = 20
    # Layer 7: supertrend
    use_supertrend: bool = True
    st_factor: float = 3.0
    st_atr_period: int = 10
    # Layer 8: rolling VWAP score
    use_vwap_score: bool = True
    vwap_ma_len: int = 20
    # Layer 8b: parabolic guard
    use_ext_guard: bool = True
    parabolic_bars: int = 3
    parabolic_atr_x: float = 3.0
    grace_bars_bos: int = 15
    grace_bars_choch: int = 20
    grace_bars_signal: int = 6
    # Layer 8c: candle quality
    use_candle_filter: bool = True
    candle_atr_thresh: float = 0.4
    min_hull_streak: int = 2
    min_close_position: float = 0.45
    # Layer 9: MTF
    use_mtf_filter: bool = True
    # Layer 10: institutional volume
    use_inst_filter: bool = True
    inst_vol_mult: float = 2.0
    inst_body_pct: float = 55.0
    fix_inst_filter: bool = False
    # Layer 11: sector
    use_sector: bool = False
    sector_ema_len: int = 20
    # Layer 12: regime
    use_regime_filter: bool = True
    regime_len: int = 14
    chop_threshold: float = 58.0
    require_adx_rising: bool = True
    # Pullback rule (buy only at/below the Nadaraya-Watson centre). Pine default = 0 / on.
    # pullback_tol lets price sit above the centre by this fraction of the half-band
    # (0.25 = a quarter of the way to the upper band; 1.0 = anywhere below the upper band).
    use_pullback: bool = True
    pullback_tol: float = 0.0


def _normalize(val: np.ndarray, n: int) -> np.ndarray:
    lo = ta.lowest(val, n)
    hi = ta.highest(val, n)
    rng = hi - lo
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (val - lo) / rng * 100.0
    return np.where(rng == 0, 50.0, out)


def knn_score(features: np.ndarray, close: np.ndarray, k: int, depth: int) -> np.ndarray:
    """Lorentzian kNN score in [-8, 8]. features: (n, 4) array."""
    n = len(close)
    hist = np.nan_to_num(features, nan=0.0)              # nz(feature[i])
    close_nz = np.nan_to_num(close, nan=0.0)
    lags = np.arange(1, depth + 1)
    t = np.arange(n)[:, None]
    past = t - lags[None, :]                              # index of bar i-ago
    valid_past = past >= 0
    past_c = np.where(valid_past, past, 0)

    dist = np.zeros((n, depth))
    for j in range(features.shape[1]):
        cur = features[:, j][:, None]
        prev = np.where(valid_past, hist[past_c, j], 0.0)
        dist += np.log1p(np.abs(cur - prev))

    # label: close[max(0, i-4)] > close[i] ? 1 : -1  (both relative to the current bar)
    newer = t - np.maximum(0, lags - 4)[None, :]
    newer_c = np.where(newer >= 0, newer, 0)
    c_new = np.where(newer >= 0, close_nz[newer_c], 0.0)
    c_old = np.where(valid_past, close_nz[past_c], 0.0)
    dirs = np.where(c_new > c_old, 1.0, -1.0)

    score = np.full(n, np.nan)
    ok = ~np.isnan(dist).any(axis=1)
    if ok.any():
        d_ok = dist[ok]
        idx = np.argsort(d_ok, axis=1, kind="stable")[:, :k]
        d_k = np.take_along_axis(d_ok, idx, axis=1)
        dir_k = np.take_along_axis(dirs[ok], idx, axis=1)
        w = 1.0 / (1.0 + d_k)
        score[ok] = (dir_k * w).sum(axis=1) / w.sum(axis=1) * 8.0
    return score


def causal_nw(src: np.ndarray, n: int, h: float) -> np.ndarray:
    src_nz = np.nan_to_num(src, nan=0.0)
    w = np.exp(-(np.arange(n) ** 2) / (2.0 * h * h))
    out = np.full(len(src), np.nan)
    # sum over i of src[t-i] * w[i]; bars before the start count as 0 (nz)
    padded = np.concatenate([np.zeros(n - 1), src_nz])
    win = np.lib.stride_tricks.sliding_window_view(padded, n)  # win[t] = src[t-n+1 .. t]
    out[:] = win[:, ::-1] @ w / w.sum()
    return out


def _stars(x: np.ndarray, levels, ascending: bool) -> np.ndarray:
    """Pine-style ternary ladder. levels: list of (threshold, stars) checked in order."""
    out = np.zeros(len(x), dtype=int)
    done = np.zeros(len(x), dtype=bool)
    for thr, s in levels:
        hit = (x >= thr) if ascending else (x <= thr)
        hit &= ~done
        out[hit] = s
        done |= hit
    return out


def compute_v14(
    df: pd.DataFrame,
    bench_close: np.ndarray | None = None,
    htf1_bull: np.ndarray | None = None,
    htf2_bull: np.ndarray | None = None,
    sector_close: np.ndarray | None = None,
    pullback_center: np.ndarray | None = None,
    p: V14Params | None = None,
) -> pd.DataFrame:
    """Run V14 on one symbol.

    df: columns open, high, low, close, volume; tz-aware DatetimeIndex.
    bench_close: NIFTY close aligned to df's bars (same timeframe).
    htf1_bull / htf2_bull: bool arrays, higher-timeframe close > EMA, completed bars only.
    sector_close: sector index close aligned to df's bars (same timeframe).
    """
    p = p or V14Params()
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    v = df["volume"].to_numpy(float)
    n = len(c)

    # ---- 2. features ----
    raw_rsi = ta.rsi(c, 14)
    f_rsi = _normalize(raw_rsi, 100)
    f_mfi = _normalize(ta.mfi(c, v, 14), 100)
    f_cci = _normalize(ta.cci(c, 20), 100)
    _, _, adx_value = ta.dmi(h, l, c, p.adx_len, p.adx_len)
    f_adx = _normalize(adx_value, 100)

    # ---- 3. Lorentzian kNN ----
    feats = np.column_stack([f_rsi, f_mfi, f_cci, f_adx])
    ml_score = knn_score(feats, c, p.k_neighbors, p.search_depth)
    ml_bull = ml_score >= 0  # NaN -> False, same as Pine

    # ---- 4. Nadaraya-Watson ----
    nw_center = causal_nw(c, p.nw_len, p.nw_h)
    nw_mae = ta.sma(np.abs(c - nw_center), p.nw_len) * p.nw_mult
    nw_upper = nw_center + nw_mae
    nw_lower = nw_center - nw_mae

    # ---- 5. Hull, EMA, volume, ATR ----
    ema_filter = ta.ema(c, p.ema_len)
    hull = ta.hma(c, p.hull_len)
    hull_prev = ta.shift(hull)
    hull_green = hull > hull_prev
    hull_red = hull < hull_prev
    # Some hourly providers report the opening 09:15 bar with zero volume even
    # though its OHLC is valid. Treat zero volume as missing in volume baselines
    # so those placeholders do not depress the moving average.
    valid_volume = np.isfinite(v) & (v > 0)
    vol_ma = ta.sma(np.where(valid_volume, v, np.nan), p.vol_ma_len)
    with np.errstate(divide="ignore", invalid="ignore"):
        rvol_ratio = v / vol_ma
    atr_val = ta.atr(h, l, c, p.atr_len)

    # ---- time-of-day relative volume (running average per session slot) ----
    days = df.index.tz_convert("Asia/Kolkata").normalize() if df.index.tz is not None else df.index.normalize()
    day_arr = days.to_numpy()
    vol_sum = np.zeros(60)
    vol_cnt = np.zeros(60)
    rvol_tod = np.full(n, np.nan)
    slot_idx = 0
    for i in range(n):
        new_day = i == 0 or day_arr[i] != day_arr[i - 1]
        slot_idx = 0 if new_day else slot_idx + 1
        s = min(slot_idx, 59)
        avg = vol_sum[s] / vol_cnt[s] if vol_cnt[s] > 0 else vol_ma[i]
        if not valid_volume[i]:
            rvol_tod[i] = 0.0
        elif avg > 0:  # NaN > 0 is False
            rvol_tod[i] = v[i] / avg
        else:
            rvol_tod[i] = rvol_ratio[i]
        if valid_volume[i]:
            vol_sum[s] += v[i]
            vol_cnt[s] += 1

    # ---- Layer 4: market structure ----
    ph = ta.pivothigh(h, p.struct_len, p.struct_len)
    pl = ta.pivotlow(l, p.struct_len, p.struct_len)
    last_sh = np.full(n, np.nan)
    last_sl = np.full(n, np.nan)
    isHH = np.zeros(n, bool); isLH = np.zeros(n, bool)
    isHL = np.zeros(n, bool); isLL = np.zeros(n, bool)
    bull_bos = np.zeros(n, bool); bull_choch = np.zeros(n, bool)
    bear_bos = np.zeros(n, bool); bear_choch = np.zeros(n, bool)
    struct_trend = np.zeros(n, int)
    bars_since_bos = np.zeros(n, int)
    bars_since_choch = np.zeros(n, int)

    lsh = psh = lsl = psl = np.nan
    trend = 0
    bsb = bsc = 999
    prev_lsh = prev_lsl = np.nan
    for i in range(n):
        if not np.isnan(ph[i]):
            psh, lsh = lsh, ph[i]
        if not np.isnan(pl[i]):
            psl, lsl = lsl, pl[i]
        isHH[i] = not np.isnan(ph[i]) and not np.isnan(psh) and ph[i] > psh
        isLH[i] = not np.isnan(ph[i]) and not np.isnan(psh) and ph[i] < psh
        isHL[i] = not np.isnan(pl[i]) and not np.isnan(psl) and pl[i] > psl
        isLL[i] = not np.isnan(pl[i]) and not np.isnan(psl) and pl[i] < psl
        pc = c[i - 1] if i > 0 else np.nan
        broke_up = (not np.isnan(lsh)) and c[i] > lsh and pc <= prev_lsh
        broke_dn = (not np.isnan(lsl)) and c[i] < lsl and pc >= prev_lsl
        if broke_up:
            if trend == -1:
                bull_choch[i] = True
            else:
                bull_bos[i] = True
            trend = 1
        if broke_dn:
            if trend == 1:
                bear_choch[i] = True
            else:
                bear_bos[i] = True
            trend = -1
        bsb = 0 if (bull_bos[i] or bear_bos[i]) else min(bsb + 1, 999)
        bsc = 0 if (bull_choch[i] or bear_choch[i]) else min(bsc + 1, 999)
        last_sh[i], last_sl[i] = lsh, lsl
        struct_trend[i] = trend
        bars_since_bos[i], bars_since_choch[i] = bsb, bsc
        prev_lsh, prev_lsl = lsh, lsl

    st_ = struct_trend
    bull_quiet = ~bull_choch & ~bear_choch & ~bear_bos
    bear_quiet = ~bull_choch & ~bear_choch & ~bull_bos
    struct_stars = np.where(
        ml_bull,
        np.select(
            [(st_ == 1) & (bull_bos | bull_quiet), bull_choch, st_ == -1],
            [np.where(isHH & isHL, 5, 4), 3, 1], 2),
        np.select(
            [(st_ == -1) & (bear_bos | bear_quiet), bear_choch, st_ == 1],
            [np.where(isLL & isLH, 5, 4), 3, 1], 2),
    )

    raw_candidate = (np.abs(ml_score) >= p.ml_threshold) & (struct_stars >= 3)
    bars_since_raw = np.zeros(n, int)
    cnt = 999
    for i in range(n):
        cnt = 0 if raw_candidate[i] else min(cnt + 1, 999)
        bars_since_raw[i] = cnt
    in_bos_grace = bars_since_bos <= p.grace_bars_bos
    in_choch_grace = bars_since_choch <= p.grace_bars_choch
    in_signal_grace = bars_since_raw <= p.grace_bars_signal
    in_breakout_grace = in_bos_grace | in_choch_grace | in_signal_grace

    # ---- Layer 5: ATR stop ----
    sl_dist = atr_val * p.atr_mult_sl

    # ---- Layer 6: relative strength ----
    if bench_close is None:
        rs_diff = np.zeros(n)
    else:
        bc = np.asarray(bench_close, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            stock_roc = (c - ta.shift(c, p.rs_len)) / ta.shift(c, p.rs_len) * 100
            index_roc = (bc - ta.shift(bc, p.rs_len)) / ta.shift(bc, p.rs_len) * 100
        rs_diff = stock_roc - index_roc
    rs_stars = np.where(
        ml_bull,
        _stars(rs_diff, [(5, 5), (2, 4), (0, 3), (-3, 2)], True),
        _stars(rs_diff, [(-5, 5), (-2, 4), (0, 3), (3, 2)], False),
    )
    rs_stars = np.where(rs_stars == 0, 1, rs_stars)
    rs_ok = (~np.full(n, p.use_rs_filter)) | np.where(ml_bull, rs_diff > -5, rs_diff < 5)

    # ---- Layer 7: supertrend ----
    st_line, st_dir = ta.supertrend(h, l, c, p.st_factor, p.st_atr_period)
    st_dir_prev = ta.shift(st_dir)
    st_bull = st_dir < 0
    st_bear = st_dir > 0
    st_stars = np.where(
        ml_bull,
        np.where(st_bull, np.where((st_dir < 0) & (st_dir_prev >= 0), 5, 4), 1),
        np.where(st_bear, np.where((st_dir > 0) & (st_dir_prev <= 0), 5, 4), 1),
    )
    st_ok = (not p.use_supertrend) | np.where(ml_bull, st_bull, st_bear)

    # ---- Layer 8: rolling VWAP ----
    hlc3 = (h + l + c) / 3.0
    rolling_vwap = ta.sma(hlc3, p.vwap_ma_len)
    vwap_dev = (c - rolling_vwap) / rolling_vwap * 100
    abs_dev = np.abs(vwap_dev)
    if p.use_vwap_score:
        vwap_stars = _stars(abs_dev, [(1.5, 5), (4.0, 4), (8.0, 3), (14.0, 2)], False)
        vwap_stars = np.where(vwap_stars == 0, 1, vwap_stars)
    else:
        vwap_stars = np.full(n, 3)

    # ---- Layer 8b: acceleration guard ----
    recent_move = np.abs(c - ta.shift(c, p.parabolic_bars))
    extended_price = p.use_ext_guard & (recent_move > atr_val * p.parabolic_atr_x) & ~in_breakout_grace

    # ---- Layer 8c: candle quality ----
    c_bull = c > o
    c_bear = c < o
    body = np.abs(c - o)
    strong_red = c_bear & (body > atr_val * p.candle_atr_thresh)
    strong_green = c_bull & (body > atr_val * p.candle_atr_thresh)
    rng = h - l
    close_pos = np.where(rng > 0, (c - l) / np.where(rng > 0, rng, 1), 0.5)
    good_close_buy = close_pos >= p.min_close_position
    good_close_sell = close_pos <= (1.0 - p.min_close_position)

    hull_streak = np.zeros(n, int)
    s = 0
    for i in range(n):
        if hull_green[i]:
            s = max(s + 1, 1)
        elif hull_red[i]:
            s = min(s - 1, -1)
        else:
            s = 0
        hull_streak[i] = s
    hull_aligned = (ml_bull & hull_green) | (~ml_bull & hull_red)
    hs_abs = np.abs(hull_streak)
    hull_ok_bull = hull_green & (hull_streak >= p.min_hull_streak)
    hull_ok_bear = hull_red & (hull_streak <= -p.min_hull_streak)
    hull_stars = np.where(
        hull_aligned, np.select([hs_abs >= 10, hs_abs >= 7, hs_abs >= 4, hs_abs >= 2], [5, 4, 3, 2], 1), 0)
    candle_ok_buy = (not p.use_candle_filter) | (~strong_red & good_close_buy)
    candle_ok_sell = (not p.use_candle_filter) | (~strong_green & good_close_sell)

    # ---- Layer 9: MTF ----
    m1 = np.ones(n, bool) if htf1_bull is None else np.asarray(htf1_bull, bool)
    m2 = np.ones(n, bool) if htf2_bull is None else np.asarray(htf2_bull, bool)
    mtf_stars = np.where(
        ml_bull,
        np.select([m1 & m2, m1 | m2], [5, 3], 1),
        np.select([~m1 & ~m2, ~m1 | ~m2], [5, 3], 1),
    )
    mtf_ok = (not p.use_mtf_filter) | np.where(ml_bull, m1 | m2, ~m1 | ~m2)

    # ---- Layer 10: institutional volume ----
    body_pct = np.where(rng > 0, body / np.where(rng > 0, rng, 1) * 100, 0.0)
    big_volume = valid_volume & (v >= vol_ma * p.inst_vol_mult)
    big_body = body_pct >= p.inst_body_pct
    inst_bull = big_volume & big_body & (c > o)
    inst_bear = big_volume & big_body & (c < o)
    recent_inst_bull = pd.Series(inst_bull).rolling(5, min_periods=1).max().to_numpy().astype(bool)
    recent_inst_bear = pd.Series(inst_bear).rolling(5, min_periods=1).max().to_numpy().astype(bool)
    inst_stars = np.where(
        ml_bull,
        np.select([inst_bull, recent_inst_bull, big_volume & (c > o)], [5, 4, 3], 2),
        np.select([inst_bear, recent_inst_bear, big_volume & (c < o)], [5, 4, 3], 2),
    )
    if p.fix_inst_filter:
        inst_ok = (not p.use_inst_filter) | (inst_stars >= 3)
    else:
        inst_ok = (not p.use_inst_filter) | (inst_stars >= 2)  # always True, as in Pine

    # ---- Layer 11: sector ----
    if p.use_sector and sector_close is not None:
        sc = np.asarray(sector_close, float)
        sec_ema = ta.ema(sc, p.sector_ema_len)
        sec_bull = sc > sec_ema
        sec_bear = sc < sec_ema
        sector_stars = np.where(ml_bull, np.where(sec_bull, 5, 1), np.where(sec_bear, 5, 1))
        sector_ok = np.where(ml_bull, sec_bull, sec_bear)
    else:
        sector_stars = np.full(n, 3)
        sector_ok = np.ones(n, bool)

    # ---- Layer 12: regime ----
    chop = ta.choppiness(h, l, c, p.regime_len)
    market_choppy = chop >= p.chop_threshold
    adx_rising = adx_value > ta.shift(adx_value, 3)
    regime_ok = (not p.use_regime_filter) | (~market_choppy & ((not p.require_adx_rising) | adx_rising))
    adx_filter_ok = (not p.use_adx_filter) | (adx_value >= p.adx_threshold)
    vol_filter_ok = (not p.use_vol_filter) | (rvol_tod >= p.vol_multiplier)

    # ---- star ratings ----
    ml_abs = np.abs(ml_score)
    ml_stars = _stars(ml_abs, [(7.0, 5), (5.5, 4), (4.0, 3), (2.5, 2), (1.0, 1)], True)
    adx_stars = _stars(adx_value, [(45, 5), (35, 4), (25, 3), (18, 2), (10, 1)], True)
    vol_stars = _stars(rvol_tod, [(3.0, 5), (2.2, 4), (1.5, 3), (1.0, 2), (0.7, 1)], True)
    rsi_stars = np.where(
        ml_bull,
        _stars(raw_rsi, [(25, 5), (35, 4), (45, 3), (55, 2), (65, 1)], False),
        _stars(raw_rsi, [(75, 5), (65, 4), (55, 3), (45, 2), (35, 1)], True),
    )
    band = nw_upper - nw_lower
    with np.errstate(divide="ignore", invalid="ignore"):
        nw_buy_depth = np.where(band > 0, (nw_lower - c) / band * 100, 0.0)
        nw_sell_depth = np.where(band > 0, (c - nw_upper) / band * 100, 0.0)
    nw_depth = np.where(ml_bull, nw_buy_depth, nw_sell_depth)
    nw_stars = _stars(nw_depth, [(15, 5), (8, 4), (3, 3), (0, 2)], True)
    nw_stars = np.where(nw_stars == 0, 1, nw_stars)

    weighted_total = (
        ml_stars / 5 * 15 + struct_stars / 5 * 13 + adx_stars / 5 * 8 + vol_stars / 5 * 7
        + hull_stars / 5 * 6 + rsi_stars / 5 * 5 + nw_stars / 5 * 5 + rs_stars / 5 * 9
        + st_stars / 5 * 9 + vwap_stars / 5 * 5 + mtf_stars / 5 * 9 + inst_stars / 5 * 4
        + sector_stars / 5 * 5
    )

    # ---- Tier 1: hard disqualifiers ----
    dead_volume = rvol_tod < 0.4
    no_trend = adx_value < 13
    structure_conflict = np.where(ml_bull, bear_choch & (st_ == -1), bull_choch & (st_ == 1))
    sector_conflict = ~sector_ok
    disqualified = (dead_volume | no_trend | extended_price | structure_conflict | sector_conflict
                    | ~adx_filter_ok | ~vol_filter_ok | ~regime_ok)
    disq_reason = np.select(
        [dead_volume, no_trend, ~adx_filter_ok, ~vol_filter_ok, market_choppy & p.use_regime_filter,
         (p.use_regime_filter and p.require_adx_rising) & ~adx_rising, extended_price,
         structure_conflict, sector_conflict],
        ["Illiquid", "No Trend", "ADX Below Threshold", "Volume Filter", "Choppy/Sideways",
         "ADX Not Rising", "Price Acceleration", "Structure Conflict", "Sector Weakness"],
        "OK",
    )

    core = (ml_stars >= 3).astype(int) + (struct_stars >= 3) + (st_stars >= 3)
    bonus = np.select([core == 3, core == 2], [10.0, 5.0], 0.0)
    final_score = np.minimum(weighted_total + bonus, 100.0)

    # ---- signals ----
    # pullback reference: this chart's NW centre, or one passed in (e.g. the 30m centre)
    pc = nw_center if pullback_center is None else np.asarray(pullback_center, float)
    pull_buy = (not p.use_pullback) | (c <= pc + p.pullback_tol * (nw_upper - nw_center))
    pull_sell = (not p.use_pullback) | (c >= pc - p.pullback_tol * (nw_center - nw_lower))
    common = ~disqualified & rs_ok & st_ok & mtf_ok & inst_ok & (final_score >= 45)
    buy = (common & candle_ok_buy & hull_ok_bull & (ml_score >= p.ml_threshold)
           & ((not p.use_ema) | (c > ema_filter)) & pull_buy)
    sell = (common & candle_ok_sell & hull_ok_bear & (ml_score <= -p.ml_threshold)
            & ((not p.use_ema) | (c < ema_filter)) & pull_sell)

    # warm-up: Pine compares na as false, so no signal until every input exists
    warm = ~(np.isnan(ml_score) | np.isnan(nw_mae) | np.isnan(ema_filter) | np.isnan(hull_prev)
             | np.isnan(atr_val) | np.isnan(adx_value) | np.isnan(st_dir) | np.isnan(rvol_tod))
    buy &= warm
    sell &= warm

    verdict = np.where(
        disqualified, "REJECTED",
        np.where(final_score >= 78, np.where(ml_bull, "STRONG BUY", "STRONG SELL"),
                 np.where(final_score >= 62, np.where(ml_bull, "BUY", "SELL"),
                          np.where(final_score >= 48, np.where(ml_bull, "WEAK BUY", "WEAK SELL"), "SKIP"))))

    return pd.DataFrame(
        {
            "open": o, "high": h, "low": l, "close": c, "volume": v,
            "ml_score": ml_score, "nw_center": nw_center, "nw_upper": nw_upper, "nw_lower": nw_lower,
            "ema200": ema_filter, "hull": hull, "hull_streak": hull_streak,
            "atr": atr_val, "adx": adx_value, "rsi": raw_rsi, "rvol_tod": rvol_tod,
            "supertrend": st_line, "st_dir": st_dir, "chop": chop,
            "struct_trend": struct_trend, "last_swing_high": last_sh, "last_swing_low": last_sl,
            "bull_bos": bull_bos, "bear_bos": bear_bos, "bull_choch": bull_choch, "bear_choch": bear_choch,
            "rs_diff": rs_diff, "close_pos": close_pos, "regime_ok": regime_ok,
            "final_score": final_score, "disqualified": disqualified, "disq_reason": disq_reason,
            "verdict": verdict, "buy_signal": buy, "sell_signal": sell,
            "sl_dist": sl_dist, "warm": warm,
        },
        index=df.index,
    )
