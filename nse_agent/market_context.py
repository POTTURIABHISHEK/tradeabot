"""Market-wide and sector context: day type, market mode and trend states.

Everything here works per 15-minute bar using only information available at
that bar's close, so the same code drives the backtest and the live scan.
NIFTY and sector indices have no volume, so nothing here depends on volume.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import AgentConfig, DEFAULT_CONFIG
from .indicators import ta
from .timeframes import align_completed, hhmm, parse_hhmm, resample_nse, to_india


@dataclass(frozen=True)
class Context:
    mode: str          # GREEN / AMBER / RED
    direction: str     # UP / DOWN / MIXED / UNKNOWN
    regime: str        # TRENDING_BULL / TRENDING_BEAR / RANGE_BOUND / HIGH_VOLATILITY
    active_strategy: str # BREAKOUT_LONG / BREAKDOWN_SHORT / MEAN_REVERSION / CASH_PRESERVE
    reason: str


# ---------------------------------------------------------------- trend states
def trend_state(df: pd.DataFrame, *, ema_len: int = 20, hull_len: int = 55,
                adx_min: float = 18.0, need_adx: bool = True) -> pd.Series:
    """+1 strong up, -1 strong down, 0 otherwise.

    Strong up = close above EMA20, Supertrend up, Hull rising and ADX >= 18.
    """
    if df.empty:
        return pd.Series(dtype=float)
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    e = ta.ema(c, ema_len)
    _, st_dir = ta.supertrend(h, l, c, 3.0, 10)
    hull = ta.hma(c, hull_len)
    hull_up = hull > ta.shift(hull)
    hull_dn = hull < ta.shift(hull)
    _, _, adx = ta.dmi(h, l, c, 14, 14)
    strong = adx >= adx_min if need_adx else np.ones(len(c), bool)
    up = (c > e) & (st_dir < 0) & hull_up & strong
    dn = (c < e) & (st_dir > 0) & hull_dn & strong
    state = np.where(up, 1, np.where(dn, -1, 0)).astype(float)
    state[np.isnan(e) | np.isnan(hull) | np.isnan(adx)] = np.nan
    return pd.Series(state, index=df.index)


def light_trend(df: pd.DataFrame, ema_len: int = 20) -> pd.Series:
    """Simpler trend for sector indices: close vs EMA20 plus Supertrend."""
    if df.empty:
        return pd.Series(dtype=float)
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    e = ta.ema(c, ema_len)
    _, st_dir = ta.supertrend(h, l, c, 3.0, 10)
    state = np.where((c > e) & (st_dir < 0), 1, np.where((c < e) & (st_dir > 0), -1, 0)).astype(float)
    state[np.isnan(e)] = np.nan
    return pd.Series(state, index=df.index)


def htf_states(bars15: pd.DataFrame, bars60: pd.DataFrame | None = None) -> pd.DataFrame:
    """2H and 30m strong-trend states mapped onto each 15m bar (completed bars only).

    2H bars come from hourly data when available (two years of history, so the
    indicators are properly warmed up), otherwise from the 15m candles.
    """
    b15 = to_india(bars15)
    if bars60 is not None and not bars60.empty:
        h2 = resample_nse(bars60, 120, src_minutes=60)
    else:
        h2 = resample_nse(b15, 120)
    m30 = resample_nse(b15, 30)
    def bull(df: pd.DataFrame, name: str) -> pd.Series:
        c = df["close"].to_numpy(float)
        e = ta.ema(c, 20)
        return pd.Series(np.where(np.isnan(e), np.nan, (c > e).astype(float)), index=df.index, name=name)

    parts = [
        align_completed(trend_state(h2).rename("tf2h"), 120, b15.index),
        align_completed(trend_state(m30).rename("tf30"), 30, b15.index),
        align_completed(bull(h2, "bull2h"), 120, b15.index),     # V14 MTF layer inputs
        align_completed(bull(m30, "bull30"), 30, b15.index),
    ]
    return pd.concat(parts, axis=1)


def sector_states(sector15: pd.DataFrame, base_index: pd.DatetimeIndex) -> pd.Series:
    """+1 / -1 when the sector index trends the same way on 15m and 30m, else 0."""
    s15 = to_india(sector15)
    t15 = light_trend(s15)
    t30 = align_completed(light_trend(resample_nse(s15, 30)).rename("t30"), 30, s15.index)["t30"]
    both = np.where((t15 == 1) & (t30 == 1), 1, np.where((t15 == -1) & (t30 == -1), -1, 0)).astype(float)
    both[np.isnan(t15.to_numpy()) | np.isnan(t30.to_numpy())] = np.nan
    out = pd.Series(both, index=s15.index)
    return out.reindex(base_index, method="ffill")


# ---------------------------------------------------------------- day type
def day_context(nifty15: pd.DataFrame, nifty60: pd.DataFrame | None = None,
                vix15: pd.DataFrame | None = None, config: AgentConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """Per-15m-bar market label used by the playbook.

    Columns:
      day_dir      +1 rising day (buys only), -1 falling day (shorts only), 0 sideways (no trades)
      mode         GREEN / AMBER / RED
      wait_until   HHMM before which no entries are allowed (gap / event days)
      size_factor  1.0 normally, 0.5 on expiry day
      reason       short text
    """
    n = to_india(nifty15)
    c, h, l = n["close"], n["high"], n["low"]
    day = n.index.normalize()
    hlc3 = (h + l + c) / 3
    twap = hlc3.groupby(day).cumsum() / hlc3.groupby(day).cumcount().add(1)
    e = pd.Series(ta.ema(c.to_numpy(), 20), index=n.index)
    rising = e > e.shift(3)
    falling = e < e.shift(3)
    chop = pd.Series(ta.choppiness(h.to_numpy(), l.to_numpy(), c.to_numpy(), 14), index=n.index)
    choppy = chop >= config.nifty_chop_threshold

    htf = htf_states(n, nifty60)
    s2, s30 = htf["tf2h"], htf["tf30"]
    # Relaxed day classifier: only 3 conditions needed (was 6).
    # The old version required 2H + 30m strong trend simultaneously — that
    # eliminated 94% of days as "sideways". Now we only need:
    #   close > TWAP (intraday momentum) + close > EMA20 (trend) + EMA direction.
    # The 2H/30m alignment is enforced per-stock in strategy.py (htf_gate), not here.
    up = (c > twap) & (c > e) & rising
    dn = (c < twap) & (c < e) & falling
    day_dir = pd.Series(np.where(up, 1, np.where(dn, -1, 0)), index=n.index)

    # gap day: open vs previous session close
    daily = n.groupby(day).agg(open=("open", "first"), close=("close", "last"))
    gap = (daily["open"] / daily["close"].shift(1) - 1) * 100
    gap_today = pd.Series(day.map(gap), index=n.index)
    big_gap = gap_today.abs() >= config.gap_day_pct

    events = {pd.Timestamp(d).date() for d in config.event_dates}
    is_event = pd.Series([d.date() in events for d in day], index=n.index)
    wait_hhmm = parse_hhmm(config.event_wait_until)
    wait_until = np.where(big_gap | is_event, wait_hhmm, parse_hhmm(config.first_entry_time))

    is_expiry = pd.Series(n.index.weekday == config.expiry_weekday, index=n.index)
    size_factor = np.where(is_expiry, config.expiry_size_factor, 1.0)

    # India VIX: high level or a spike vs previous close = RED (no new entries)
    vix_red = pd.Series(False, index=n.index)
    if vix15 is not None and not vix15.empty:
        v = to_india(vix15)["close"]
        vday = v.index.normalize()
        prev_close = pd.Series(vday.map(v.groupby(vday).last().shift(1)), index=v.index)
        spike = (v / prev_close - 1) * 100 >= config.vix_spike_pct
        red = (v >= config.vix_red_level) | spike
        vix_red = red.reindex(n.index, method="ffill").fillna(False).astype(bool)

    # Market Regime Detection
    regime = np.where(
        vix_red.to_numpy(), "HIGH_VOLATILITY",
        np.where(
            choppy.to_numpy(), "RANGE_BOUND",
            np.where(
                (day_dir == 1).to_numpy(), "TRENDING_BULL",
                np.where((day_dir == -1).to_numpy(), "TRENDING_BEAR", "RANGE_BOUND")
            )
        )
    )

    # Strategy Selection by Regime
    active_strat = np.where(
        vix_red.to_numpy(), "CASH_PRESERVE",
        np.where(
            choppy.to_numpy(), "MEAN_REVERSION",
            np.where(
                (day_dir == 1).to_numpy(), "BREAKOUT_LONG",
                np.where((day_dir == -1).to_numpy(), "BREAKDOWN_SHORT", "MEAN_REVERSION")
            )
        )
    )

    mode = np.where(vix_red, "RED", np.where(day_dir == 0, "AMBER", "GREEN"))
    reason = np.select(
        [vix_red.to_numpy(), choppy.to_numpy(), (day_dir == 1).to_numpy(), (day_dir == -1).to_numpy()],
        ["India VIX high or spiking", "NIFTY choppy / sideways", "NIFTY rising day", "NIFTY falling day"],
        "NIFTY mixed / sideways")
    reason = np.where(big_gap, np.char.add(reason.astype(str), " · gap day (wait 30 min)"), reason)
    reason = np.where(is_expiry, np.char.add(reason.astype(str), " · expiry (half size)"), reason)
    return pd.DataFrame({"day_dir": day_dir, "mode": mode, "regime": regime,
                         "active_strategy": active_strat, "wait_until": wait_until,
                         "size_factor": size_factor, "reason": reason}, index=n.index)


# ---------------------------------------------------------------- compatibility helpers
def assess_market(nifty_15m: pd.DataFrame, vix_15m: pd.DataFrame | None = None,
                  nifty_60m: pd.DataFrame | None = None, config: AgentConfig = DEFAULT_CONFIG) -> Context:
    """Market mode at the latest completed bar (used by the dashboard)."""
    if nifty_15m is None or len(nifty_15m) < 60:
        return Context("RED", "UNKNOWN", "UNKNOWN", "CASH_PRESERVE", "Not enough NIFTY history")
    ctx = day_context(nifty_15m, nifty_60m, vix_15m, config).iloc[-1]
    direction = {1: "UP", -1: "DOWN"}.get(int(ctx["day_dir"]), "MIXED")
    regime = str(ctx.get("regime", "RANGE_BOUND"))
    active_strat = str(ctx.get("active_strategy", "MEAN_REVERSION"))
    return Context(str(ctx["mode"]), direction, regime, active_strat, str(ctx["reason"]))


def sector_direction(sector_df: pd.DataFrame | None) -> str:
    if sector_df is None or len(sector_df) < 60:
        return "UNKNOWN"
    s = sector_states(sector_df, to_india(sector_df).index).iloc[-1]
    return "UNKNOWN" if np.isnan(s) else {1: "UP", -1: "DOWN"}.get(int(s), "FLAT")


__all__ = ["Context", "trend_state", "light_trend", "htf_states", "sector_states", "day_context",
           "assess_market", "sector_direction", "hhmm"]
