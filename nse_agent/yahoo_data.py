"""Free NSE candles from Yahoo Finance (no account needed).

Limits: 15-minute candles go back about 60 days, hourly candles about 2 years.
Every sync MERGES new candles into the existing CSV files, so running it daily
builds a longer 15-minute history over time.

Yahoo data can be a few minutes late during market hours. It is fine for
research and paper trading; for live orders use the Kotak Neo feed.

    python -m nse_agent.yahoo_data            # 15m + hourly for the whole universe
    python -m nse_agent.yahoo_data --fast     # 15m only (quick intraday refresh)
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import pandas as pd

INDEX_TICKERS = {"NIFTY": "^NSEI", "INDIA_VIX": "^INDIAVIX"}
SECTOR_TICKERS = {
    "BANK": "^NSEBANK", "FIN": "NIFTY_FIN_SERVICE.NS", "IT": "^CNXIT", "PHARMA": "^CNXPHARMA",
    "AUTO": "^CNXAUTO", "FMCG": "^CNXFMCG", "METAL": "^CNXMETAL", "ENERGY": "^CNXENERGY",
    "INFRA": "^CNXINFRA", "CONSUMPTION": "^CNXCONSUM", "REALTY": "^CNXREALTY", "MEDIA": "^CNXMEDIA",
    "PSUBANK": "^CNXPSUBANK", "COMMODITIES": "^CNXCMDT", "SERVICES": "^CNXSERVICE",
}


def _download(tickers: list[str], interval: str, period: str, start: str | None = None) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    # Keep yfinance's SQLite caches inside the writable project workspace.
    # On managed Windows installs, its default LOCALAPPDATA location may be
    # read-only even though the data directory itself is writable.
    cache_dir = Path(__file__).resolve().parent.parent / "output" / "yfinance_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        yf.set_tz_cache_location(str(cache_dir))
    except (AttributeError, OSError):
        pass
    try:
        from yfinance.cache import _CookieDBManager, _TzDBManager
        _CookieDBManager.set_location(str(cache_dir))
        _TzDBManager.set_location(str(cache_dir))
    except (ImportError, AttributeError, OSError):
        pass
    out: dict[str, pd.DataFrame] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        window = {"start": start} if start else {"period": period}
        raw = yf.download(tickers, interval=interval, group_by="ticker", progress=False,
                          auto_adjust=False, threads=True, **window)
    if raw is None or raw.empty:
        return out
    for t in tickers:
        try:
            d = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
        except KeyError:
            continue
        d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
        if d.empty:
            continue
        d.columns = ["open", "high", "low", "close", "volume"]
        idx = pd.DatetimeIndex(d.index)
        idx = idx.tz_localize("Asia/Kolkata") if idx.tz is None else idx.tz_convert("Asia/Kolkata")
        d.index = idx.tz_localize(None)       # saved as India time without offset
        d.index.name = "datetime"
        out[t] = d
    return out


def _merge_save(path: Path, new: pd.DataFrame, minutes: int, prefer_new: bool = False) -> int:
    """Merge with the existing file and drop the candle that is still forming.

    Yahoo updates (prefer_new=False) only ADD candles and never overwrite ones
    already saved, so better broker (Kotak) candles are not replaced by Yahoo's.
    """
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    new = new[new.index + pd.Timedelta(minutes=minutes) <= now]
    if path.exists():
        old = pd.read_csv(path, parse_dates=["datetime"], index_col="datetime")
        new = pd.concat([old, new])
        new = new[~new.index.duplicated(keep="last" if prefer_new else "first")]
    new = new.sort_index()
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path)
    return len(new)


def sync(universe: dict, data_dir: str | Path = "market_data", *, hourly: bool = True) -> dict:
    root = Path(data_dir)
    names: dict[str, str] = dict(INDEX_TICKERS)
    sectors = set()
    for sym, meta in universe.items():
        if sym.startswith("__") or not isinstance(meta, dict):
            continue
        names[sym] = meta.get("yahoo") or f"{sym}.NS"
        if meta.get("sector"):
            sectors.add(str(meta["sector"]).upper())
    custom = universe.get("__sectors__", {})
    for s in sectors:
        ticker = (custom.get(s) or {}).get("yahoo") or SECTOR_TICKERS.get(s)
        if ticker:
            names[f"{s}_SECTOR"] = ticker
    jobs = [("15m", "60d", root, 15)]
    if hourly:
        jobs.append(("60m", "730d", root / "60m", 60))
    updated, errors = [], []
    for interval, period, folder, minutes in jobs:
        tickers = sorted(set(names.values()))
        got = {}
        for i in range(0, len(tickers), 25):
            got.update(_download(tickers[i:i + 25], interval, period))
        for name, ticker in names.items():
            if name == "INDIA_VIX" and interval == "60m":
                continue
            d = got.get(ticker)
            if d is None or d.empty:
                errors.append({"symbol": name, "error": f"No {interval} data from Yahoo for {ticker}"})
                continue
            rows = _merge_save(folder / f"{name}.csv", d, minutes)
            if interval == "15m":
                updated.append({"symbol": name, "rows": rows, "last_bar": str(d.index[-1])})
    if hourly:
        # India VIX by the day (2 years) for the 1-hour engine's market check
        vix = _download([INDEX_TICKERS["INDIA_VIX"]], "1d", "730d").get(INDEX_TICKERS["INDIA_VIX"])
        if vix is not None and not vix.empty:
            _merge_save(root / "daily" / "INDIA_VIX.csv", vix, 1440, prefer_new=True)
        else:
            errors.append({"symbol": "INDIA_VIX", "error": "No daily data from Yahoo"})
        repair_hourly_from_15m(root, [n for n in names if n not in INDEX_TICKERS and not n.endswith("_SECTOR")])
    return {"updated": updated, "errors": errors, "symbols_requested": len(names)}


def repair_hourly_from_15m(root: Path, symbols: list[str]) -> int:
    """Yahoo's hourly candles report zero volume for the 09:15 hour. Wherever we hold
    complete 15-minute candles, rebuild the hourly candle from them instead."""
    from .timeframes import resample_nse
    fixed = 0
    for sym in symbols:
        p15, p60 = root / f"{sym}.csv", root / "60m" / f"{sym}.csv"
        if not (p15.exists() and p60.exists()):
            continue
        b15 = pd.read_csv(p15, parse_dates=["datetime"], index_col="datetime")
        h60 = pd.read_csv(p60, parse_dates=["datetime"], index_col="datetime")
        rebuilt = resample_nse(b15, 60).tz_localize(None) if not b15.empty else b15
        if rebuilt.empty:
            continue
        rebuilt.index.name = "datetime"
        h60 = pd.concat([h60[~h60.index.isin(rebuilt.index)], rebuilt[h60.columns]]).sort_index()
        h60.to_csv(p60)
        fixed += 1
    return fixed


def main() -> int:
    ap = argparse.ArgumentParser(description="Download free NSE candles from Yahoo Finance")
    ap.add_argument("--universe", default="nse_agent/universe.json")
    ap.add_argument("--data", default="market_data")
    ap.add_argument("--fast", action="store_true", help="15-minute candles only")
    a = ap.parse_args()
    universe = json.loads(Path(a.universe).read_text(encoding="utf-8"))
    res = sync(universe, a.data, hourly=not a.fast)
    print(f"Updated {len(res['updated'])} instruments, {len(res['errors'])} problems")
    for e in res["errors"]:
        print("  ", e["symbol"], "-", e["error"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
