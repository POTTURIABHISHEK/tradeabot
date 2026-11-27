"""V14 on 1-hour candles over ~2 years: does the indicator itself have an edge?

V14 runs exactly as on a TradingView 1H chart with the Pine defaults:
Weekly + Monthly trend check (completed bars only), relative strength vs NIFTY,
all 12 layers. Only the money rules and real charges are added.

Intraday only (current build scope): enter on a 1H signal, close by 15:15 the
same day. A swing setup (longs, up to 15 days) is defined but parked for later.

    python -m nse_agent.hourly
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import _half_stats, metrics, run_portfolio
from .config import AgentConfig, DEFAULT_CONFIG
from .indicators import ta
from .indicators.v14 import V14Params, compute_v14
from .marketdata import bad_days, daily_turnover, load_market_data
from .strategy import COLUMNS
from .timeframes import hhmm, parse_hhmm, to_india

HOURLY_INTRADAY = replace(
    DEFAULT_CONFIG,
    first_entry_time="09:15",      # the 09:15 candle closes at 10:15
    last_entry_time="13:15",       # leaves at least one full candle before square-off
    squareoff_bar="14:15",         # exit at the close of the 14:15 candle = 15:15
    use_daytype=False, use_sector=False, use_htf_gate=False, use_news=False,
)
HOURLY_SWING = replace(
    HOURLY_INTRADAY,
    intraday=False,
    last_entry_time="14:15",
    time_stop_bars=10**6,          # no intraday time stop
    max_hold_bars=15 * 7,          # ~15 trading days of 1H candles
    daily_profit_lock=10**9,       # day-profit rules are intraday rules
)


def _completed_period_bull(daily: pd.DataFrame, freq: str, index: pd.DatetimeIndex) -> np.ndarray:
    """Close > EMA20 on the last COMPLETED weekly/monthly bar, for each 1H candle."""
    per = daily.index.tz_localize(None).to_period(freq)
    closes = daily["close"].groupby(per).last()
    e = ta.ema(closes.to_numpy(float), 20)
    bull = pd.Series(np.where(np.isnan(e), np.nan, closes.to_numpy() > e), index=closes.index)
    prev = bull.shift(1)                              # the bar before the current period
    cur = index.tz_localize(None).to_period(freq)
    return prev.reindex(cur).fillna(0).astype(bool).to_numpy()


def clean_volume_start(df: pd.DataFrame) -> pd.DataFrame:
    """Keep full price history; volume baselines ignore provider zero placeholders."""
    df = to_india(df)
    # The zero readings are provider placeholders, not bad OHLC. Preserve
    # their price history; volume baselines explicitly ignore zero readings.
    return df


def hourly_candidates(sym: str, b60: pd.DataFrame, nifty60: pd.DataFrame, sector: str,
                      config: AgentConfig, p: V14Params, longs_only: bool = False) -> pd.DataFrame:
    df = clean_volume_start(b60)
    idx = df.index
    if len(df) < 400:
        return pd.DataFrame(columns=COLUMNS)
    day = idx.normalize()
    daily = df.groupby(day).agg(close=("close", "last"))
    w_bull = _completed_period_bull(daily, "W-FRI", idx)
    m_bull = _completed_period_bull(daily, "M", idx)
    bench = to_india(nifty60)["close"].reindex(idx, method="ffill").to_numpy(float)
    v = compute_v14(df, bench_close=bench, htf1_bull=w_bull, htf2_bull=m_bull, p=p)

    buy = v["buy_signal"].to_numpy()
    sell = np.zeros(len(v), bool) if longs_only else v["sell_signal"].to_numpy()
    hits = np.flatnonzero(buy | sell)
    t = hhmm(idx)
    bad = bad_days(df, None, min_bars=6, ignore_zero_volume_times=("09:15", "15:15"))
    turnover = daily_turnover(df).reindex(day).to_numpy()
    first, last = parse_hhmm(config.first_entry_time), parse_hhmm(config.last_entry_time)
    rows = []
    for i in hits:
        score = float(v["final_score"].iat[i])
        size = 1.0 if score >= config.full_size_score else 0.5
        if day[i] in bad:
            reason = "Bad data on this day"
        elif not np.isfinite(turnover[i]) or turnover[i] < config.min_daily_turnover:
            reason = "Turnover below Rs 5 crore/day"
        elif t[i] < first or t[i] > last:
            reason = "Outside entry time window"
        elif score < config.half_size_score:
            reason = f"Score below {config.half_size_score:.0f} (log only)"
        else:
            reason = "OK"
        rows.append({"time": idx[i], "symbol": sym, "sector": sector, "side": "BUY" if buy[i] else "SELL",
                     "trigger": "V14", "score": score, "entry": float(v["close"].iat[i]),
                     "stop_dist": float(v["sl_dist"].iat[i]), "atr": float(v["atr"].iat[i]),
                     "size_factor": size, "reason": reason, "tf2h": np.nan, "tf30": np.nan,
                     "sector_state": np.nan, "day_dir": np.nan, "mode": ""})
    return pd.DataFrame(rows, columns=COLUMNS)


def run(data_dir="market_data", universe_file="nse_agent/universe.json", out_dir="output") -> pd.DataFrame:
    md = load_market_data(data_dir, universe_file)
    if md.nifty60 is None or not md.stocks60:
        raise FileNotFoundError("Hourly data missing: run the full data fetch first (not the quick refresh)")
    p = V14Params()                                   # Pine defaults, exactly
    # Intraday only for now. The swing (15-day) segment is parked until intraday is proven;
    # HOURLY_SWING above is kept ready for that later step.
    tests = [
        ("Intraday (close by 15:15)", HOURLY_INTRADAY, False),
        ("Intraday, score 78+ only", replace(HOURLY_INTRADAY, half_size_score=78.0), False),
    ]
    rows = []
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for label, cfg, longs_only in tests:
        frames = [hourly_candidates(s, b, md.nifty60, md.sector_of.get(s, ""), cfg, p, longs_only)
                  for s, b in md.stocks60.items()]
        cands = pd.concat([f for f in frames if not f.empty], ignore_index=True) if frames else pd.DataFrame()
        cands = cands.sort_values(["time", "score"], ascending=[True, False]) if not cands.empty else cands
        pf = run_portfolio(md, cands, cfg, bars=md.stocks60)
        trades = pf.trades_frame()
        if not cands.empty:
            first = cands["time"].min()
            days = len({t.normalize() for t in to_india(md.nifty60).index if t >= first})
            times = pd.Series(sorted(cands["time"].unique()))
            split = times.iloc[len(times) // 2]
        else:
            days, split = 1, None
        m = metrics(pf, days)
        row = {"test": label, "v14_signals": len(cands),
               "signals_ok": int((cands["reason"] == "OK").sum()) if not cands.empty else 0,
               **{k: m.get(k) for k in ("trades", "win_rate_pct", "net_pnl", "total_costs", "avg_r",
                                        "profit_factor", "max_drawdown", "trades_per_week")}}
        row["pnl_before_costs"] = round((m.get("net_pnl") or 0) + (m.get("total_costs") or 0), 2)
        if not trades.empty:
            trades["opened"] = pd.to_datetime(trades["opened"])
            row.update(_half_stats(trades, split))
            row["split_date"] = str(split.date())
            tag = label.split(" (")[0].split(",")[0].lower().replace(" ", "_")
            trades.to_csv(out / f"hourly_{tag}_{len(rows)}_trades.csv", index=False)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "hourly_v14_results.csv", index=False)
    meta = {"data_from": str(to_india(md.nifty60).index.min().date()),
            "data_to": str(to_india(md.nifty60).index.max().date()), "stocks": len(md.stocks60)}
    (out / "hourly_v14_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return table


def main() -> int:
    ap = argparse.ArgumentParser(description="Test V14 on 1-hour candles (~2 years)")
    ap.add_argument("--data", default="market_data")
    ap.add_argument("--universe", default="nse_agent/universe.json")
    ap.add_argument("--out", default="output")
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(run(a.data, a.universe, a.out).T.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
