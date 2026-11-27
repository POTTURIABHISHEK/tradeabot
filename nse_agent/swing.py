"""Swing segment (10-15 days): V14 Pullback-Buy on DAILY candles, about 10 years.

V14 runs exactly as on a TradingView daily chart with the Pine defaults:
Weekly + Monthly trend check (completed bars only) and relative strength vs NIFTY.
Long only (cash market shorts cannot be held overnight). Delivery charges.

    python -m nse_agent.swing --fetch     # download ~10 years of daily candles (free, Yahoo)
    python -m nse_agent.swing             # run the swing backtest

Prices are Yahoo daily candles (already adjusted for splits and bonuses).
Caveat: the stock list is TODAY's index members, so stocks that crashed out of
the index in past years are missing (survivorship bias). Results look somewhat
better than reality would have been.
"""
from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import metrics, run_portfolio
from .config import DEFAULT_CONFIG, AgentConfig
from .costs import DELIVERY_COSTS
from .indicators import ta
from .indicators.v14 import V14Params, compute_v14
from .portfolio import Portfolio
from .strategy import COLUMNS

SWING_CONFIG = replace(
    DEFAULT_CONFIG,
    intraday=False,
    costs=DELIVERY_COSTS,
    stop_atr_multiple=2.0,          # V14 default stop: 2 x daily ATR
    structure_stop_max_atr=3.0,
    time_stop_bars=0,
    max_hold_bars=15,               # exit after 15 trading days
    entry_valid_bars=2,             # limit order valid for 2 days, no chasing
    min_size_factor=0.5,            # blueprint Layer I: 78+ full size, 62-78 half size
    daily_profit_lock=10**9,        # day-profit rules are intraday rules
    use_daytype=False, use_htf_gate=False, use_sector=False, use_news=False,
)


# ------------------------------------------------------------------ data
def fetch_daily(universe: dict, data_dir="market_data", period="10y") -> dict:
    import yfinance as yf
    folder = Path(data_dir) / "daily"
    folder.mkdir(parents=True, exist_ok=True)
    names = {"NIFTY": "^NSEI"}
    for sym, meta in universe.items():
        if not sym.startswith("__") and isinstance(meta, dict):
            names[sym] = meta.get("yahoo") or f"{sym}.NS"
    tickers = sorted(set(names.values()))
    got, errors = {}, []
    for i in range(0, len(tickers), 40):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = yf.download(tickers[i:i + 40], period=period, interval="1d", group_by="ticker",
                              progress=False, auto_adjust=False, threads=True)
        for t in tickers[i:i + 40]:
            try:
                d = raw[t][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
            except KeyError:
                continue
            if not d.empty:
                got[t] = d
    today = pd.Timestamp.now(tz="Asia/Kolkata").normalize().tz_localize(None)
    for name, t in names.items():
        d = got.get(t)
        if d is None:
            errors.append(name)
            continue
        d = d.copy()
        d.columns = ["open", "high", "low", "close", "volume"]
        d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
        d.index.name = "datetime"
        d = d[d.index < today]                      # drop today's still-forming candle
        d.to_csv(folder / f"{name}.csv")
    return {"saved": len(names) - len(errors), "missing": errors}


def load_daily(data_dir: str | Path, symbols: list[str]) -> tuple[pd.DataFrame, dict]:
    folder = Path(data_dir) / "daily"
    read = lambda p: pd.read_csv(p, parse_dates=["datetime"], index_col="datetime").sort_index()
    nifty = read(folder / "NIFTY.csv")
    stocks = {s: read(folder / f"{s}.csv") for s in symbols if (folder / f"{s}.csv").exists()}
    return nifty, stocks


# ------------------------------------------------------------------ signals
def _completed_bull(daily: pd.DataFrame, freq: str) -> np.ndarray:
    """Close > EMA20 on the last COMPLETED weekly / monthly bar, for each day."""
    per = daily.index.to_period(freq)
    closes = daily["close"].groupby(per).last()
    e = ta.ema(closes.to_numpy(float), 20)
    bull = pd.Series(np.where(np.isnan(e), np.nan, closes.to_numpy() > e), index=closes.index).shift(1)
    return bull.reindex(per).fillna(0).astype(bool).to_numpy()


def swing_candidates(sym: str, daily: pd.DataFrame, nifty: pd.DataFrame, sector: str,
                     config: AgentConfig, p: V14Params, market_filter: bool = False,
                     entry: str = "signal") -> pd.DataFrame:
    """entry='signal': V14's star BUY label. entry='verdict': first day the dashboard
    VERDICT turns STRONG BUY (score 78+, not rejected, ML bullish)."""
    df = daily[daily["volume"] > 0]
    if len(df) < 300:
        return pd.DataFrame(columns=COLUMNS)
    bench = nifty["close"].reindex(df.index, method="ffill").to_numpy(float)
    v = compute_v14(df, bench_close=bench, htf1_bull=_completed_bull(df, "W-FRI"),
                    htf2_bull=_completed_bull(df, "M"), p=p)
    if entry == "verdict":
        sb = (v["verdict"] == "STRONG BUY").to_numpy()
        buys = np.flatnonzero(sb & ~np.r_[False, sb[:-1]])
    else:
        buys = np.flatnonzero(v["buy_signal"].to_numpy())
    turnover = (df["close"] * df["volume"]).rolling(20, min_periods=10).mean().shift(1).to_numpy()
    n_close = nifty["close"]
    n_trend = (n_close > pd.Series(ta.ema(n_close.to_numpy(float), 50), index=n_close.index)) \
        .reindex(df.index, method="ffill").to_numpy()
    # one-day moves over 35% are often corporate actions (demerger, relisting) that the
    # price feed did not adjust: no new trades from 15 days before to 30 days after
    jump = (df["close"].pct_change().abs() > 0.35).to_numpy()
    near_jump = np.zeros(len(df), bool)
    for j in np.flatnonzero(jump):
        near_jump[max(0, j - 15): j + 31] = True
    rows = []
    for i in buys:
        score = float(v["final_score"].iat[i])
        size = 1.0 if score >= config.full_size_score else 0.5
        if near_jump[i]:
            reason = "Bad data: price jump over 35% nearby"
        elif not np.isfinite(turnover[i]) or turnover[i] < config.min_daily_turnover:
            reason = "Turnover below Rs 5 crore/day"
        elif score < config.half_size_score:
            reason = f"Score below {config.half_size_score:.0f} (log only)"
        elif market_filter and not n_trend[i]:
            reason = "NIFTY below its 50-day average"
        else:
            reason = "OK"
        rows.append({"time": df.index[i], "symbol": sym, "sector": sector, "side": "BUY", "trigger": "V14",
                     "score": score, "entry": float(v["close"].iat[i]), "stop_dist": float(v["sl_dist"].iat[i]),
                     "atr": float(v["atr"].iat[i]), "size_factor": size, "reason": reason, "tf2h": np.nan,
                     "tf30": np.nan, "sector_state": np.nan, "day_dir": np.nan, "mode": ""})
    return pd.DataFrame(rows, columns=COLUMNS)


def run_swing(stocks: dict, nifty: pd.DataFrame, sector_of: dict, config: AgentConfig = SWING_CONFIG,
              p: V14Params | None = None, market_filter: bool = False, cands: pd.DataFrame | None = None,
              entry: str = "signal"):
    p = p or V14Params()
    if cands is None:
        frames = [swing_candidates(s, d, nifty, sector_of.get(s, ""), config, p, market_filter, entry)
                  for s, d in stocks.items()]
        frames = [f for f in frames if not f.empty]
        cands = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    # signal on day D (after the close) -> limit order fills from day D+1
    cands = cands.sort_values(["time", "score"], ascending=[True, False]).copy()
    if not cands.empty:
        cands["time"] = pd.DatetimeIndex(cands["time"]).tz_localize("Asia/Kolkata")
    start = cands["time"].min() if not cands.empty else None
    pf = run_portfolio(None, cands, config, bars=stocks, start=start)
    return pf, cands


def summarise(pf: Portfolio, cands: pd.DataFrame) -> dict:
    t = pf.trades_frame()
    years = max(1e-9, (cands["time"].max() - cands["time"].min()).days / 365.25) if not cands.empty else 1
    m = metrics(pf, int(years * 250))
    m["signals"] = int(len(cands))
    m["pnl_before_costs"] = round((m.get("net_pnl") or 0) + (m.get("total_costs") or 0), 2)
    if not t.empty:
        t["year"] = pd.to_datetime(t["opened"], utc=True).dt.year
        m["by_year"] = t.groupby("year")["net_pnl"].sum().round(0).astype(int).to_dict()
        m["trades_by_year"] = t.groupby("year").size().astype(int).to_dict()
        mid = t["opened"].iloc[len(t) // 2]
        m["early_net"] = round(float(t.loc[t["opened"] < mid, "net_pnl"].sum()), 0)
        m["late_net"] = round(float(t.loc[t["opened"] >= mid, "net_pnl"].sum()), 0)
        m["split"] = str(pd.Timestamp(mid).date())
        m["avg_days_held"] = round(float((pd.to_datetime(t["closed"], utc=True) - pd.to_datetime(t["opened"], utc=True))
                                         .dt.days.mean()), 1)
        m["exits"] = t["exit_reason"].str.split(" / ").str[-1].value_counts().to_dict()
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description="Swing (10-15 day) V14 backtest on daily candles")
    ap.add_argument("--fetch", action="store_true", help="download ~10 years of daily candles first")
    ap.add_argument("--universe", default="nse_agent/universe_nifty200.json")
    ap.add_argument("--data", default="market_data")
    a = ap.parse_args()
    universe = json.loads(Path(a.universe).read_text(encoding="utf-8"))
    if a.fetch:
        print(fetch_daily(universe, a.data))
        return 0
    syms = [k for k in universe if not k.startswith("__")]
    nifty, stocks = load_daily(a.data, syms)
    sector_of = {s: universe[s].get("sector", "") for s in syms}
    pf, cands = run_swing(stocks, nifty, sector_of)
    print(json.dumps(summarise(pf, cands), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
