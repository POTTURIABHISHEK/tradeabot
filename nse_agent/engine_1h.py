"""The intraday chart engine on 1-hour candles (uses all available hourly history).

Same rules as the 15-minute engine (strategy.py), shifted up one timeframe
because the 15-minute archive is short and hourly history extends further back:

  role           15-minute engine         1-hour engine (this file)
  entry trigger  15m V14 / breakout       1H V14 / breakout-breakdown
  setup          30m strong trend         2H strong trend
  direction      2H strong trend          daily strong trend (last completed day)
  opening range  09:15-09:45              09:15-10:15 (first hourly candle)
  India VIX      intraday                 previous day's close (daily data)

Price and volume checks use all available hourly history. Provider zero-volume
placeholders are excluded from volume baselines without dropping their OHLC.

    python -m nse_agent.engine_1h            # base engine + on/off comparison
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import _half_stats, metrics, run_portfolio
from .config import AgentConfig, DEFAULT_CONFIG
from .hourly import clean_volume_start
from .indicators import ta
from .indicators.v14 import V14Params, compute_v14
from .market_context import light_trend, trend_state
from .marketdata import bad_days, daily_turnover, load_market_data
from .strategy import COLUMNS
from .timeframes import align_completed, hhmm, parse_hhmm, resample_nse, to_india

CONFIG_1H = replace(
    DEFAULT_CONFIG,
    first_entry_time="09:15",      # first hourly candle closes 10:15
    last_entry_time="10:15",       # experimental morning-only entry window
    squareoff_bar="14:15",         # exit at the close of the 14:15 candle = 15:15
    use_news=False,
)


# ------------------------------------------------------------------ helpers
def daily_bars(h60: pd.DataFrame) -> pd.DataFrame:
    df = to_india(h60)
    day = df.index.normalize()
    return df.groupby(day).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                               close=("close", "last"), volume=("volume", "sum"))


def prev_day_value(per_day: pd.Series, index: pd.DatetimeIndex) -> np.ndarray:
    """Value of the last COMPLETED day for each intraday candle (yesterday's)."""
    shifted = per_day.shift(1)
    return shifted.reindex(index.normalize()).to_numpy(float)


def day_context_1h(nifty60: pd.DataFrame, vix_daily: pd.DataFrame | None, config: AgentConfig) -> pd.DataFrame:
    n = to_india(nifty60)
    c, h, l = n["close"], n["high"], n["low"]
    day = n.index.normalize()
    hlc3 = (h + l + c) / 3
    twap = hlc3.groupby(day).cumsum() / hlc3.groupby(day).cumcount().add(1)
    e = pd.Series(ta.ema(c.to_numpy(), 20), index=n.index)
    rising, falling = e > e.shift(2), e < e.shift(2)
    choppy = pd.Series(ta.choppiness(h.to_numpy(), l.to_numpy(), c.to_numpy(), 14), index=n.index) \
        >= config.nifty_chop_threshold
    dtrend = pd.Series(prev_day_value(trend_state(daily_bars(n)), n.index), index=n.index).fillna(0)
    up = (c > twap) & (c > e) & rising & ~choppy & (dtrend >= 0)
    dn = (c < twap) & (c < e) & falling & ~choppy & (dtrend <= 0)
    day_dir = pd.Series(np.where(up, 1, np.where(dn, -1, 0)), index=n.index)

    daily = n.groupby(day).agg(open=("open", "first"), close=("close", "last"))
    gap = (daily["open"] / daily["close"].shift(1) - 1) * 100
    big_gap = pd.Series(day.map(gap), index=n.index).abs() >= config.gap_day_pct
    events = {pd.Timestamp(d).date() for d in config.event_dates}
    is_event = pd.Series([d.date() in events for d in day], index=n.index)
    # gap / event day: skip the first hourly candle (wait until 10:15)
    wait_until = np.where(big_gap | is_event, 1015, parse_hhmm(config.first_entry_time))
    size_factor = np.where(n.index.weekday == config.expiry_weekday, config.expiry_size_factor, 1.0)

    vix_red = pd.Series(False, index=n.index)
    if vix_daily is not None and not vix_daily.empty:
        v = vix_daily["close"].copy()
        v.index = pd.DatetimeIndex(v.index).tz_localize(None).normalize()
        red = (v >= config.vix_red_level) | ((v / v.shift(1) - 1) * 100 >= config.vix_spike_pct)
        prev_red = red.shift(1)                       # yesterday's close decides today
        vix_red = pd.Series(prev_red.reindex(day.tz_localize(None)).fillna(False).to_numpy(bool), index=n.index)
    mode = np.where(vix_red, "RED", np.where(day_dir == 0, "AMBER", "GREEN"))
    return pd.DataFrame({"day_dir": day_dir, "mode": mode, "wait_until": wait_until,
                         "size_factor": size_factor}, index=n.index)


def sector_state_1h(sector60: pd.DataFrame | None, index: pd.DatetimeIndex) -> np.ndarray:
    if sector60 is None or sector60.empty:
        return np.full(len(index), np.nan)
    s = to_india(sector60)
    t60 = light_trend(s)
    t2h = align_completed(light_trend(resample_nse(s, 120, src_minutes=60)).rename("t"), 120, s.index, 60)["t"]
    both = np.where((t60 == 1) & (t2h == 1), 1, np.where((t60 == -1) & (t2h == -1), -1, 0)).astype(float)
    both[np.isnan(t60.to_numpy()) | np.isnan(t2h.to_numpy())] = np.nan
    return pd.Series(both, index=s.index).reindex(index, method="ffill").to_numpy()


# ------------------------------------------------------------------ candidates
def candidates_1h(sym: str, full60: pd.DataFrame, nifty60: pd.DataFrame, day_ctx: pd.DataFrame,
                  sector: str, sector60: pd.DataFrame | None, config: AgentConfig,
                  triggers=("V14", "BREAKOUT"), v14: V14Params | None = None,
                  cache: dict | None = None, longs_only: bool = False,
                  breakout_source: str = "both") -> pd.DataFrame:
    v14 = v14 or V14Params(use_sector=False)
    full = to_india(full60)
    df = clean_volume_start(full)
    if len(df) < 400:
        return pd.DataFrame(columns=COLUMNS)
    idx = df.index
    key = (sym, repr(v14))
    if cache is not None and key in cache:
        v, d_state, h2_state, sec = cache[key]
    else:
        d_state = prev_day_value(trend_state(daily_bars(full)), idx)           # daily direction
        h2 = resample_nse(full, 120, src_minutes=60)
        h2_state = align_completed(trend_state(h2).rename("s"), 120, idx, 60)["s"].to_numpy()
        h2_bull = align_completed(pd.Series(h2["close"].to_numpy() > ta.ema(h2["close"].to_numpy(), 20),
                                            index=h2.index, name="b").astype(float), 120, idx, 60)["b"]
        d_bull = prev_day_value(daily_bars(full)["close"] > pd.Series(
            ta.ema(daily_bars(full)["close"].to_numpy(), 20), index=daily_bars(full).index), idx)
        bench = to_india(nifty60)["close"].reindex(idx, method="ffill").to_numpy(float)
        v = compute_v14(df, bench_close=bench, htf1_bull=np.nan_to_num(d_bull).astype(bool),
                        htf2_bull=h2_bull.fillna(0).astype(bool).to_numpy(), p=v14)
        sec = sector_state_1h(sector60, idx)
        if cache is not None:
            cache[key] = (v, d_state, h2_state, sec)

    n = len(v)
    c, vol = v["close"].to_numpy(), v["volume"].to_numpy()
    prev_c, prev_vol = np.r_[np.nan, c[:-1]], np.r_[np.nan, vol[:-1]]
    atr, ml = v["atr"].to_numpy(), v["ml_score"].to_numpy()
    t = hhmm(idx)
    day = idx.normalize()
    new_day = np.r_[True, day[1:] != day[:-1]]

    long_t, short_t = np.zeros(n, bool), np.zeros(n, bool)
    name = np.full(n, "", dtype=object)
    if "V14" in triggers:
        long_t |= v["buy_signal"].to_numpy()
        short_t |= v["sell_signal"].to_numpy()
        name[long_t | short_t] = "V14"
    if "BREAKOUT" in triggers:
        first_h = df["high"].where(t == 915).groupby(day).transform("max").to_numpy()
        first_l = df["low"].where(t == 915).groupby(day).transform("min").to_numpy()
        after = (t > 915) & ~new_day
        or_up = after & (c > first_h) & (prev_c <= first_h)
        or_dn = after & (c < first_l) & (prev_c >= first_l)
        sw_up = v["bull_bos"].to_numpy() | v["bull_choch"].to_numpy()
        sw_dn = v["bear_bos"].to_numpy() | v["bear_choch"].to_numpy()
        q = (v["regime_ok"].to_numpy() & (v["adx"].to_numpy() >= v14.adx_threshold)
             & (v["rvol_tod"].to_numpy() >= 1.0) & (vol > prev_vol) & v["warm"].to_numpy())
        cp = v["close_pos"].to_numpy()
        if breakout_source == "opening_range":
            long_setup, short_setup = or_up, or_dn
        elif breakout_source == "swing_structure":
            long_setup, short_setup = sw_up, sw_dn
        else:
            long_setup, short_setup = sw_up | or_up, sw_dn | or_dn
        bl = long_setup & q & (ml > 0) & (cp >= 0.55) & ~long_t
        bs = short_setup & q & (ml < 0) & (cp <= 0.45) & ~short_t
        name[bl], name[bs] = "BREAKOUT", "BREAKDOWN"
        long_t |= bl
        short_t |= bs
    if longs_only:
        short_t[:] = False
    side = np.where(long_t & ~short_t, 1, np.where(short_t & ~long_t, -1, 0))
    hits = np.flatnonzero(side != 0)

    sl = v["sl_dist"].to_numpy().copy()
    lo_sw, hi_sw = v["last_swing_low"].to_numpy(), v["last_swing_high"].to_numpy()
    for i in hits:
        if name[i] != "V14":
            dist = (c[i] - lo_sw[i]) if side[i] == 1 else (hi_sw[i] - c[i])
            ok = np.isfinite(dist) and config.structure_stop_min_atr * atr[i] <= dist <= config.structure_stop_max_atr * atr[i]
            sl[i] = dist * 1.02 if ok else atr[i] * config.stop_atr_multiple

    dc = day_ctx.reindex(idx, method="ffill")
    bad = bad_days(df, None, min_bars=6, ignore_zero_volume_times=("09:15", "15:15"))
    turnover = daily_turnover(df).reindex(day).to_numpy()
    last_entry = parse_hhmm(config.last_entry_time)
    score = v["final_score"].to_numpy()
    rows = []
    for i in hits:
        s = int(side[i])
        size = 1.0 if score[i] >= config.full_size_score else 0.5
        if day[i] in bad:
            reason = "Bad data on this day"
        elif not np.isfinite(turnover[i]) or turnover[i] < config.min_daily_turnover:
            reason = "Turnover below Rs 5 crore/day"
        elif t[i] < dc["wait_until"].iat[i] or t[i] > last_entry:
            reason = "Outside entry time window"
        elif config.use_daytype and dc["mode"].iat[i] == "RED":
            reason = "RED market (VIX)"
        elif config.use_daytype and dc["day_dir"].iat[i] != s:
            reason = "Day type: " + ("sideways" if dc["day_dir"].iat[i] == 0 else "against trade")
        elif config.use_htf_gate and not (d_state[i] == s and h2_state[i] == s):
            reason = "Daily/2H not strongly aligned"
        elif config.use_sector and np.isfinite(sec[i]) and sec[i] == -s:
            reason = "Sector against trade"
        elif score[i] < config.half_size_score:
            reason = f"Score below {config.half_size_score:.0f} (log only)"
        else:
            reason = "OK"
        if config.use_sector and (not np.isfinite(sec[i]) or sec[i] == 0):
            size *= config.sector_flat_size
        size *= float(dc["size_factor"].iat[i])
        if reason == "OK" and size < config.min_size_factor:
            reason = "Combined size too small (log only)"
        rows.append({"time": idx[i], "symbol": sym, "sector": sector, "side": "BUY" if s == 1 else "SELL",
                     "trigger": name[i], "score": float(score[i]), "entry": float(c[i]), "stop_dist": float(sl[i]),
                     "atr": float(atr[i]), "size_factor": size, "reason": reason, "tf2h": h2_state[i],
                     "tf30": np.nan, "sector_state": sec[i], "day_dir": dc["day_dir"].iat[i],
                     "mode": dc["mode"].iat[i]})
    return pd.DataFrame(rows, columns=COLUMNS)


# ------------------------------------------------------------------ run + compare
ROWS = [
    ("Baseline: both sides, full window", {"last_entry_time": "13:15"}, ("V14", "BREAKOUT"), False, "both"),
    ("Candidate: long-only, morning window", {"last_entry_time": "10:15"}, ("V14", "BREAKOUT"), True, "both"),
    ("Opening-range only, long morning", {"last_entry_time": "10:15"}, ("V14", "BREAKOUT"), True,
     "opening_range"),
    ("Swing-structure only, long morning", {"last_entry_time": "10:15"}, ("V14", "BREAKOUT"), True,
     "swing_structure"),
    ("Without day-type filter", {"use_daytype": False, "last_entry_time": "13:15"},
     ("V14", "BREAKOUT"), False, "both"),
    ("Without daily/2H gate", {"use_htf_gate": False, "last_entry_time": "13:15"},
     ("V14", "BREAKOUT"), False, "both"),
    ("Without sector check", {"use_sector": False, "last_entry_time": "13:15"},
     ("V14", "BREAKOUT"), False, "both"),
    ("Breakout/breakdown only", {"last_entry_time": "13:15"}, ("BREAKOUT",), False, "both"),
    ("V14 signals only", {"last_entry_time": "13:15"}, ("V14",), False, "both"),
]


def run(data_dir="market_data", universe_file="nse_agent/universe.json", out_dir="output") -> pd.DataFrame:
    md = load_market_data(data_dir, universe_file)
    if md.nifty60 is None or not md.stocks60:
        raise FileNotFoundError("Hourly data missing: run a full data fetch (Kotak or Yahoo) first")
    vix_path = Path(data_dir) / "daily" / "INDIA_VIX.csv"
    vix = pd.read_csv(vix_path, parse_dates=["datetime"], index_col="datetime") if vix_path.exists() else None
    sectors60 = {}
    for sec in set(md.sector_of.values()):
        p = Path(data_dir) / "60m" / f"{sec}_SECTOR.csv"
        if p.exists():
            sectors60[sec] = pd.read_csv(p, parse_dates=["datetime"], index_col="datetime")
    clean = {s: clean_volume_start(b) for s, b in md.stocks60.items()}
    cache: dict = {}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    split = None
    for label, overrides, triggers, longs_only, breakout_source in ROWS:
        cfg = replace(CONFIG_1H, **overrides)
        ctx = day_context_1h(md.nifty60, vix, cfg)
        frames = [candidates_1h(s, md.stocks60[s], md.nifty60, ctx, md.sector_of.get(s, ""),
                                sectors60.get(md.sector_of.get(s, "")), cfg, triggers, cache=cache,
                                longs_only=longs_only, breakout_source=breakout_source)
                  for s in md.stocks60]
        cands = pd.concat([f for f in frames if not f.empty], ignore_index=True)
        cands = cands.sort_values(["time", "score"], ascending=[True, False])
        if split is None:
            u = pd.Series(sorted(cands["time"].unique()))
            split = u.iloc[len(u) // 2]
        pf = run_portfolio(md, cands, cfg, bars=clean)
        t = pf.trades_frame()
        days = len({x.normalize() for x in cands["time"]}) if not cands.empty else 1
        first = cands["time"].min()
        tdays = len({x.normalize() for x in to_india(md.nifty60).index if x >= first})
        m = metrics(pf, tdays)
        row = {"variant": label, "signals": len(cands), **{k: m.get(k) for k in (
            "trades", "win_rate_pct", "net_pnl", "total_costs", "avg_r", "profit_factor", "max_drawdown",
            "trades_per_week")}}
        row["pnl_before_costs"] = round((m.get("net_pnl") or 0) + (m.get("total_costs") or 0), 2)
        if not t.empty:
            t["opened"] = pd.to_datetime(t["opened"])
            row.update(_half_stats(t, split))
        rows.append(row)
        if label.startswith("Base"):
            t.to_csv(out / "engine1h_base_trades.csv", index=False)
            pd.DataFrame(pf.log).to_csv(out / "engine1h_base_signals.csv", index=False)
            first_day, last_day = cands["time"].min().date(), cands["time"].max().date()
    table = pd.DataFrame(rows)
    table.attrs["period"] = f"{first_day} to {last_day}, split {split.date()}"
    table.to_csv(out / "engine1h_compare.csv", index=False)
    return table


def main() -> int:
    ap = argparse.ArgumentParser(description="Intraday engine on 1-hour candles")
    ap.add_argument("--data", default="market_data")
    ap.add_argument("--universe", default="nse_agent/universe.json")
    ap.add_argument("--out", default="output")
    a = ap.parse_args()
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    table = run(a.data, a.universe, a.out)
    print("Signals from", table.attrs.get("period"))
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
