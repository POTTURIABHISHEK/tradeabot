"""Section 1 chart engine: turns candles into trade candidates, bar by bar.

For every 15-minute bar of every stock it decides whether there is a setup:
  * 2-hour chart   -> main direction (strong trend state, completed bars only)
  * 30-minute chart-> setup (strong trend state in the same direction)
  * 15-minute chart-> entry trigger, one of:
        V14       the Pine indicator's own BUY / SELL signal
        BREAKOUT  close breaks the last swing high / opening-range high on rising
                  volume (BREAKDOWN for shorts: the blueprint's Breakdown-Short)
Then it applies the stock-level gates (day type, sector, liquidity, bad data,
time window) and records the first gate that blocked it, so every signal is
journaled with its reason. Portfolio rules (money limits, ranking, news) are
applied later in portfolio.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .config import AgentConfig, DEFAULT_CONFIG
from .indicators.v14 import V14Params, causal_nw, compute_v14
from .market_context import htf_states, sector_states, trend_state
from .marketdata import bad_bar_mask, daily_turnover
from .timeframes import align_completed, hhmm, parse_hhmm, resample_nse, to_india


@dataclass(frozen=True)
class StrategyVariant:
    name: str = "adaptive"
    # Adaptive Multi-Regime Strategy:
    # 1. TRENDING_BULL: fires high-momentum swing BREAKOUT (longs)
    # 2. TRENDING_BEAR: fires swing BREAKDOWN (shorts)
    # 3. RANGE_BOUND:   fires PULLBACK mean-reversion reclaims
    # 4. HIGH_VOLATILITY: CASH_PRESERVE (no new trades)
    triggers: tuple = ("BREAKOUT", "BREAKDOWN", "PULLBACK")
    v14: V14Params = field(default_factory=lambda: V14Params(use_sector=False))
    breakout_min_rvol: float = 1.2
    breakout_min_close_pos: float = 0.60
    pullback_tf: int = 15
    htf_mode: str = "daily_2h"
    adaptive_regime: bool = True
    longs_only: bool = True

BASE = StrategyVariant()

# Variants for the on/off comparison (blueprint: every layer earns its place).
VARIANTS = {
    "base":           BASE,
    "breakout_only":  replace(BASE, name="breakout_only", triggers=("BREAKOUT",)),
    "with_v14":       replace(BASE, name="with_v14", triggers=("V14", "BREAKOUT")),
    "htf_2h_30m":     replace(BASE, name="htf_2h_30m", htf_mode="2h_30m"),
    "breakout_loose": replace(BASE, name="breakout_loose", triggers=("BREAKOUT",),
                              breakout_min_rvol=1.0, breakout_min_close_pos=0.55),
}

COLUMNS = ["time", "symbol", "sector", "side", "trigger", "score", "entry", "stop_dist", "atr",
           "size_factor", "reason", "tf2h", "tf30", "sector_state", "day_dir", "mode"]


def _opening_range(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """High/low of the first 30 minutes (09:15 and 09:30 candles), known from the 09:30 close."""
    day = df.index.normalize()
    t = hhmm(df.index)
    first = pd.DataFrame({"h": df["high"].where(t < 945), "l": df["low"].where(t < 945)})
    orh = first["h"].groupby(day).cummax().groupby(day).ffill()
    orl = first["l"].groupby(day).cummin().groupby(day).ffill()
    ready = t >= 930  # the 09:30 bar closes at 09:45: range complete at that close
    return orh.to_numpy(), orl.to_numpy(), ready


def _daily_state(bars: pd.DataFrame, index: pd.DatetimeIndex) -> np.ndarray:
    """Strong daily trend of the last COMPLETED day, for each 15m candle (price only)."""
    b = to_india(bars)
    day = b.index.normalize()
    daily = b.groupby(day).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                               close=("close", "last"), volume=("volume", "sum"))
    state = trend_state(daily).shift(1)            # yesterday's state is known today
    return state.reindex(index.normalize()).to_numpy(float)


def _htf_ok(mode: str, s: int, d: float, h2: float, m30: float) -> bool:
    if mode == "2h_30m":
        return h2 == s and m30 == s
    if mode == "daily_2h":
        return d == s and h2 == s
    return d == s and h2 == s and m30 == s


def stock_candidates(symbol: str, bars15: pd.DataFrame, *, bars60: pd.DataFrame | None,
                     nifty15: pd.DataFrame, day_ctx: pd.DataFrame,
                     sector_name: str = "", sector15: pd.DataFrame | None = None,
                     config: AgentConfig = DEFAULT_CONFIG, variant: StrategyVariant = BASE,
                     return_frame: bool = False, cache: dict | None = None):
    """All setups for one stock. Returns a DataFrame with one row per triggered bar."""
    df = to_india(bars15)
    idx = df.index
    n = len(df)
    if n < 50:
        return (pd.DataFrame(columns=COLUMNS), None) if return_frame else pd.DataFrame(columns=COLUMNS)

    key = (symbol, repr(variant.v14), variant.pullback_tf, n, idx[-1], bars60 is not None)
    if cache is not None and key in cache:
        v, htf, sec_series, day_state = cache[key]
    else:
        htf = htf_states(df, bars60)
        bench = to_india(nifty15)["close"].reindex(idx, method="ffill").to_numpy(float)
        pull_ref = None
        if variant.pullback_tf == 30:
            m30 = resample_nse(df, 30)
            centre = pd.Series(causal_nw(m30["close"].to_numpy(float), variant.v14.nw_len, variant.v14.nw_h),
                               index=m30.index, name="c30")
            pull_ref = align_completed(centre, 30, idx)["c30"].to_numpy(float)
        v = compute_v14(df, bench_close=bench,
                        htf1_bull=htf["bull2h"].fillna(0).astype(bool).to_numpy(),
                        htf2_bull=htf["bull30"].fillna(0).astype(bool).to_numpy(),
                        p=variant.v14, pullback_center=pull_ref)
        day_state = _daily_state(bars60 if bars60 is not None and not bars60.empty else df, idx)
        sec_series = (sector_states(sector15, idx).to_numpy() if sector15 is not None and not sector15.empty
                      else np.full(n, np.nan))
        if cache is not None:
            cache[key] = (v, htf, sec_series, day_state)

    c = v["close"].to_numpy()
    vol = v["volume"].to_numpy()
    prev_vol = np.r_[np.nan, vol[:-1]]
    prev_c = np.r_[np.nan, c[:-1]]
    atr = v["atr"].to_numpy()
    ml = v["ml_score"].to_numpy()
    t = hhmm(idx)
    day = idx.normalize()
    new_day = np.r_[True, day[1:] != day[:-1]]

    # ---- triggers ----
    long_trig = np.zeros(n, bool)
    short_trig = np.zeros(n, bool)
    trig_name = np.full(n, "", dtype=object)
    if "V14" in variant.triggers:
        long_trig |= v["buy_signal"].to_numpy()
        short_trig |= v["sell_signal"].to_numpy()
        trig_name[v["buy_signal"].to_numpy() | v["sell_signal"].to_numpy()] = "V14"
    if "PULLBACK" in variant.triggers:
        # Long engine: buy a confirmed reclaim after a recent pullback to the
        # causal Nadaraya-Watson centre. The higher-timeframe/day/sector gates
        # below decide whether this is a permitted bullish setup.
        nw = v["nw_center"].to_numpy()
        nw_upper = v["nw_upper"].to_numpy()
        band = nw_upper - nw
        touched = (v["low"].to_numpy() <= nw + 0.15 * band) & np.isfinite(nw)
        touched_recently = pd.Series(touched, index=idx).groupby(day).transform(
            lambda x: x.rolling(3, min_periods=1).max()).to_numpy(bool)
        cp = v["close_pos"].to_numpy()
        pull_long = (touched_recently & (c > nw) & (c > prev_c) & (c > v["open"].to_numpy())
                     & (ml > 0) & (cp >= 0.60) & v["warm"].to_numpy()
                     & v["regime_ok"].to_numpy() & (v["adx"].to_numpy() >= variant.v14.adx_threshold)
                     & (v["rvol_tod"].to_numpy() >= max(0.8, variant.breakout_min_rvol))
                     & (vol > prev_vol) & ~long_trig)
        long_trig |= pull_long
        trig_name[pull_long] = "PULLBACK_BUY"

    if "BREAKDOWN" in variant.triggers or "BREAKOUT" in variant.triggers:
        orh, orl, _ = _opening_range(df)
        # range is complete at the 09:30 bar's close; a break is the first close beyond it
        after = (t > 930) & ~new_day
        or_up = after & (c > orh) & (prev_c <= orh)
        or_dn = after & (c < orl) & (prev_c >= orl)
        swing_up = v["bull_bos"].to_numpy() | v["bull_choch"].to_numpy()
        swing_dn = v["bear_bos"].to_numpy() | v["bear_choch"].to_numpy()
        quality = (v["regime_ok"].to_numpy() & (v["adx"].to_numpy() >= variant.v14.adx_threshold)
                   & (v["rvol_tod"].to_numpy() >= variant.breakout_min_rvol) & (vol > prev_vol)
                   & v["warm"].to_numpy())
        cp = v["close_pos"].to_numpy()
        if "BREAKOUT" in variant.triggers:
            b_long = (swing_up | or_up) & quality & (ml > 0) & (cp >= variant.breakout_min_close_pos)
            b_long &= ~long_trig
            trig_name[b_long] = "BREAKOUT"
            long_trig |= b_long
        if "BREAKDOWN" in variant.triggers or "BREAKOUT" in variant.triggers:
            b_short = (swing_dn | or_dn) & quality & (ml < 0) & (cp <= 1 - variant.breakout_min_close_pos)
            b_short &= ~short_trig
            trig_name[b_short] = "BREAKDOWN"
            short_trig |= b_short

    if variant.longs_only:
        short_trig[:] = False
    side = np.where(long_trig, 1, np.where(short_trig, -1, 0))
    both = long_trig & short_trig
    side[both] = 0
    hits = np.flatnonzero(side != 0)

    # ---- stop distance: V14 uses 2 ATR; breakouts use the swing level if 1-3 ATR away ----
    sl = v["sl_dist"].to_numpy().copy()
    swing_low = v["last_swing_low"].to_numpy()
    swing_high = v["last_swing_high"].to_numpy()
    struct_long = c - swing_low
    struct_short = swing_high - c
    for i in hits:
        if trig_name[i] == "PULLBACK_BUY":
            recent_low = float(np.min(df["low"].to_numpy()[max(0, i - 2):i + 1]))
            d = c[i] - recent_low
            sl[i] = d if np.isfinite(d) and 0.5 * atr[i] <= d <= 2.0 * atr[i] else 1.5 * atr[i]
        elif trig_name[i] in ("BREAKOUT", "BREAKDOWN"):
            d = struct_long[i] if side[i] == 1 else struct_short[i]
            if np.isfinite(d) and config.structure_stop_min_atr * atr[i] <= d <= config.structure_stop_max_atr * atr[i]:
                sl[i] = d * 1.02  # just beyond the swing so a wick does not take us out
            else:
                sl[i] = atr[i] * config.stop_atr_multiple

    # ---- gates ----
    tf2h = htf["tf2h"].to_numpy()
    tf30 = htf["tf30"].to_numpy()
    sec = sec_series
    dc = day_ctx.reindex(idx, method="ffill")
    day_dir = dc["day_dir"].to_numpy()
    mode = dc["mode"].to_numpy()
    regime = dc["regime"].to_numpy() if "regime" in dc else np.full(len(dc), "RANGE_BOUND")
    active_strat = dc["active_strategy"].to_numpy() if "active_strategy" in dc else np.full(len(dc), "BREAKOUT_LONG")
    wait_until = dc["wait_until"].to_numpy()
    day_size = dc["size_factor"].to_numpy()
    bad = bad_bar_mask(df, bars60)
    turnover = daily_turnover(df).reindex(day).to_numpy()
    last_entry = parse_hhmm(config.last_entry_time)
    score = v["final_score"].to_numpy()

    rows = []
    for i in hits:
        s = int(side[i])
        reason = "OK"
        size = 1.0
        if score[i] >= config.full_size_score:
            pass
        elif score[i] >= config.half_size_score:
            size *= 0.5
        if bad[i]:
            reason = "Bad data on this day"
        elif not np.isfinite(turnover[i]) or turnover[i] < config.min_daily_turnover:
            reason = "Turnover below Rs 5 crore/day"
        elif t[i] < (wait_until[i] if np.isfinite(wait_until[i]) else 930) or t[i] > last_entry:
            reason = "Outside entry time window"
        elif config.use_daytype and mode[i] == "RED":
            reason = "RED market (VIX / High Volatility)"
        if reason == "OK" and variant.adaptive_regime:
            cur_strat = str(active_strat[i])
            if cur_strat == "CASH_PRESERVE":
                reason = "Market Regime: High Volatility (Cash Preserved)"
            elif cur_strat == "BREAKOUT_LONG" and (s != 1 or trig_name[i] not in ("BREAKOUT", "PULLBACK_BUY", "V14")):
                reason = f"Market Regime is Trending Bull: only Bull setups active (got {trig_name[i]} {side[i]})"
            elif cur_strat == "BREAKDOWN_SHORT" and (s != -1 or trig_name[i] not in ("BREAKDOWN", "V14")):
                reason = f"Market Regime is Trending Bear: only Bear setups active (got {trig_name[i]} {side[i]})"
            elif cur_strat == "MEAN_REVERSION" and trig_name[i] not in ("PULLBACK_BUY", "V14"):
                reason = f"Market Regime is Range-Bound: only Mean Reversion active (got {trig_name[i]})"
        if reason == "OK" and config.use_htf_gate and not _htf_ok(variant.htf_mode, s, day_state[i], tf2h[i], tf30[i]):
            reason = {"2h_30m": "2H/30m not strongly aligned", "daily_2h": "Daily/2H not strongly aligned",
                      "daily_2h_30m": "Daily/2H/30m not strongly aligned"}[variant.htf_mode]
        if reason == "OK" and config.use_sector and np.isfinite(sec[i]) and sec[i] == -s:
            reason = "Sector against trade"
        if reason == "OK" and score[i] < config.half_size_score:
            reason = f"Score below {config.half_size_score:.0f} (log only)"
        if config.use_sector and (not np.isfinite(sec[i]) or sec[i] == 0):
            size *= config.sector_flat_size
        if np.isfinite(day_size[i]):
            size *= day_size[i]
        if reason == "OK" and size < config.min_size_factor:
            reason = "Combined size too small (log only)"
        if not np.isfinite(sl[i]) or sl[i] <= 0:
            reason = "No valid stop"
        rows.append({
            "time": idx[i], "symbol": symbol, "sector": sector_name, "side": "BUY" if s == 1 else "SELL",
            "trigger": trig_name[i], "score": float(score[i]), "entry": float(c[i]),
            "stop_dist": float(sl[i]), "atr": float(atr[i]), "size_factor": float(size), "reason": reason,
            "tf2h": tf2h[i], "tf30": tf30[i], "sector_state": sec[i], "day_dir": day_dir[i], "mode": mode[i], "regime": regime[i], "active_strategy": active_strat[i],
        })
    out = pd.DataFrame(rows, columns=COLUMNS)
    if return_frame:
        frame = v.assign(tf2h=tf2h, tf30=tf30, sector_state=sec, day_dir=day_dir, mode=mode)
        return out, frame
    return out






