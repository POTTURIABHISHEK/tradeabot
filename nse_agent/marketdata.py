"""Load everything the agent needs from the market_data folder and check it.

Folder layout (written by the Yahoo or Kotak sync, or uploaded by hand):
  market_data/NIFTY.csv, INDIA_VIX.csv          15-minute index candles
  market_data/<SYMBOL>.csv                      15-minute stock candles
  market_data/<SECTOR>_SECTOR.csv               15-minute sector index candles
  market_data/60m/<same names>.csv              hourly candles (optional, used for 2H history)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_ohlcv
from .timeframes import SESSION_END_MIN, SESSION_LEN, SESSION_START_MIN, bar_end, to_india

RESERVED = {"NIFTY", "INDIA_VIX"}


@dataclass
class MarketData:
    nifty15: pd.DataFrame
    nifty60: pd.DataFrame | None
    vix15: pd.DataFrame | None
    stocks15: dict[str, pd.DataFrame] = field(default_factory=dict)
    stocks60: dict[str, pd.DataFrame] = field(default_factory=dict)
    sectors15: dict[str, pd.DataFrame] = field(default_factory=dict)
    sector_of: dict[str, str] = field(default_factory=dict)
    universe: dict = field(default_factory=dict)
    problems: list[dict] = field(default_factory=list)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = to_india(df)
    mod = df.index.hour * 60 + df.index.minute
    return df[(mod >= SESSION_START_MIN) & (mod < SESSION_END_MIN)]


def _maybe(path: Path) -> pd.DataFrame | None:
    return _clean(load_ohlcv(path)) if path.exists() else None


def load_universe(path: str | Path | None) -> dict:
    if path and Path(path).exists():
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("universe.json must be a JSON object")
        return data
    return {}


def stock_symbols(universe: dict) -> list[str]:
    return [k for k, v in universe.items() if not k.startswith("__") and isinstance(v, dict)]


def load_market_data(data_dir: str | Path, universe_file: str | Path | None = None,
                     symbols: list[str] | None = None) -> MarketData:
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Market data folder does not exist: {root}")
    if not (root / "NIFTY.csv").exists():
        raise FileNotFoundError("NIFTY.csv is missing from the market data folder")
    universe = load_universe(universe_file)
    md = MarketData(nifty15=_clean(load_ohlcv(root / "NIFTY.csv")),
                    nifty60=_maybe(root / "60m" / "NIFTY.csv"),
                    vix15=_maybe(root / "INDIA_VIX.csv"), universe=universe)

    if symbols is None:
        symbols = stock_symbols(universe) or sorted(
            p.stem.upper() for p in root.glob("*.csv")
            if p.stem.upper() not in RESERVED and not p.stem.upper().endswith("_SECTOR"))
    for sym in symbols:
        meta = universe.get(sym, {})
        path = root / f"{sym}.csv"
        if not path.exists():
            md.problems.append({"symbol": sym, "reason": "No 15-minute data file"})
            continue
        if meta.get("asm_gsm") or meta.get("t2t") or meta.get("circuit_locked"):
            md.problems.append({"symbol": sym, "reason": "ASM/GSM, T2T or circuit restriction (universe.json)"})
            continue
        if meta.get("intraday_eligible") is False:
            md.problems.append({"symbol": sym, "reason": "Marked not intraday-eligible (universe.json)"})
            continue
        try:
            md.stocks15[sym] = _clean(load_ohlcv(path))
            h = _maybe(root / "60m" / f"{sym}.csv")
            if h is not None:
                md.stocks60[sym] = h
        except Exception as exc:  # one bad file must not stop the others
            md.problems.append({"symbol": sym, "reason": f"Data error: {exc}"})
            continue
        sector = str(meta.get("sector", "")).upper()
        if sector:
            md.sector_of[sym] = sector
            if sector not in md.sectors15:
                sp = root / f"{sector}_SECTOR.csv"
                if sp.exists():
                    md.sectors15[sector] = _clean(load_ohlcv(sp))
    return md


def bad_days(df15: pd.DataFrame, df60: pd.DataFrame | None = None,
             min_bars: int = 22, spike_pct: float = 10.0, mismatch_pct: float = 1.0,
             ignore_zero_volume_times: tuple[str, ...] = ("15:15",)) -> set:
    """Days whose data should not be traded (Layer A validation).

    * fewer than `min_bars` of the 25 normal 15m candles
    * a single 15m candle moving more than `spike_pct` (bad tick / split)
    * broken candles (high below low, non-positive prices)
    * a candle with ZERO volume, except explicitly allowed provider placeholders
    * 15m day high/low disagreeing with the hourly data by more than `mismatch_pct`
    """
    df = to_india(df15)
    day = df.index.normalize()
    bad = set()
    counts = df["close"].groupby(day).count()
    bad |= set(counts[counts < min_bars].index)
    zero_volume = df["volume"] <= 0
    if ignore_zero_volume_times:
        # Known provider placeholders can have valid OHLC but missing volume.
        # Ignore only explicitly named candle slots; zero volume elsewhere
        # continues to fail closed.
        allowed = df.index.strftime("%H:%M").isin(ignore_zero_volume_times)
        zero_volume &= ~allowed
    broken = ((df["high"] < df["low"]) | (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
              | zero_volume)
    bad |= set(day[broken.to_numpy()])
    ret = (df["close"] / df["close"].shift(1) - 1).abs() * 100
    same_day = pd.Series(day, index=df.index) == pd.Series(day, index=df.index).shift(1)
    bad |= set(day[((ret > spike_pct) & same_day).to_numpy()])
    if df60 is not None and not df60.empty:
        h = to_india(df60)
        hd = h.index.normalize()
        a = df.groupby(day).agg(high=("high", "max"), low=("low", "min"))
        b = h.groupby(hd).agg(high=("high", "max"), low=("low", "min"))
        j = a.join(b, rsuffix="_60", how="inner")
        diff = np.maximum((j["high"] / j["high_60"] - 1).abs(), (j["low"] / j["low_60"] - 1).abs()) * 100
        bad |= set(j.index[diff > mismatch_pct])
    return bad


def bad_bar_mask(df15: pd.DataFrame, df60: pd.DataFrame | None = None,
                 min_bars: int = 22, spike_pct: float = 10.0, mismatch_pct: float = 1.0,
                 ignore_zero_volume_times: tuple[str, ...] = ("15:15",)) -> np.ndarray:
    """Causal version of `bad_days`: True where the data is untrustworthy AS OF that bar's close.

    `bad_days` judges a whole day, so a live scan at 10:00 (a handful of bars) saw
    "fewer than 22 bars" and rejected everything, and a backtest bar was rejected
    because of a spike hours later. Here each rule only uses bars up to the current
    one, and a problem found stays flagged for the rest of that day:
      * missing candles so far in the day (more than 25 - `min_bars` slots missing)
      * broken candle / zero volume / spike so far in the day
      * 15m high/low vs completed hourly bars so far in the day
    """
    df = to_india(df15)
    n = len(df)
    day = df.index.normalize()
    mod = (df.index.hour * 60 + df.index.minute).to_numpy()
    slot = (mod - SESSION_START_MIN) // 15
    seen = df["close"].groupby(day).cumcount().to_numpy() + 1
    flags = (slot + 1 - seen) > (SESSION_LEN // 15 - min_bars)

    zero_volume = (df["volume"] <= 0).to_numpy()
    if ignore_zero_volume_times:
        zero_volume &= ~df.index.strftime("%H:%M").isin(ignore_zero_volume_times)
    broken = ((df["high"] < df["low"]) | (df[["open", "high", "low", "close"]] <= 0).any(axis=1)).to_numpy()
    ret = ((df["close"] / df["close"].shift(1) - 1).abs() * 100).to_numpy()
    same_day = np.r_[False, day[1:] == day[:-1]]
    flags = flags | zero_volume | broken | ((ret > spike_pct) & same_day)

    if df60 is not None and not df60.empty:
        h = to_india(df60)
        hday = h.index.normalize()
        h_end = bar_end(h.index, 60)
        hi60 = h["high"].groupby(hday).cummax()
        lo60 = h["low"].groupby(hday).cummin()
        hi15 = df["high"].groupby(day).cummax()
        lo15 = df["low"].groupby(day).cummin()
        left = pd.DataFrame({"_end": h_end, "day": hday, "hi60": hi60.to_numpy(), "lo60": lo60.to_numpy()}
                            ).sort_values("_end")
        right = pd.DataFrame({"_end": bar_end(df.index, 15), "day": day, "hi15": hi15.to_numpy(),
                              "lo15": lo15.to_numpy()}).sort_values("_end")
        # the 15m running range as of the moment each hourly bar closed
        j = pd.merge_asof(left, right, on="_end", by="day", direction="backward").dropna()
        diff = np.maximum((j["hi15"] / j["hi60"] - 1).abs(), (j["lo15"] / j["lo60"] - 1).abs()) * 100
        first_bad = j.loc[diff > mismatch_pct].groupby("day")["_end"].min()
        if len(first_bad):
            limit = pd.Series(day.map(first_bad), index=df.index)
            flags = flags | (bar_end(df.index, 15).to_series(index=df.index) >= limit).to_numpy()

    # a problem seen earlier in the day stays flagged until the day ends
    return pd.Series(flags, index=df.index).groupby(day).cummax().to_numpy(bool)


def daily_turnover(df15: pd.DataFrame) -> pd.Series:
    """Average turnover of the previous 5 sessions, known before each day starts."""
    df = to_india(df15)
    day = df.index.normalize()
    t = (df["close"] * df["volume"]).groupby(day).sum()
    return t.rolling(5, min_periods=3).mean().shift(1)
