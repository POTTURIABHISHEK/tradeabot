"""Keep the daily-candle archive (interday / swing research) current, from free Yahoo data.

    python -m nse_agent.daily_data              # update stocks in daily/ and daily_all/ plus index series
    python -m nse_agent.daily_data --indices    # only the index series (full history)

Stocks: only the last few days are downloaded and merged. Yahoo restates old prices
after a split or bonus, so if the overlapping days disagree with what is saved, that
symbol's whole history is re-downloaded instead of leaving a price jump in the file.
Index series (regime filters) go to market_data/daily_index/ with ~10 years of history.
Today's still-forming candle is never saved.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .yahoo_data import SECTOR_TICKERS, _download

INDEX_SERIES = {
    "NIFTY": "^NSEI", "NIFTY500": "^CRSLDX", "NIFTYMIDCAP": "^NSMIDCP", "INDIA_VIX": "^INDIAVIX",
    **{f"{k}_SECTOR": v for k, v in SECTOR_TICKERS.items() if k != "FIN"},
    "FIN_SECTOR": "^CNXFIN",
}
OVERLAP_DAYS = 7
SPLIT_TOLERANCE = 0.005        # saved vs fresh close differing by more than 0.5% = restated history
BATCH = 100


def _read(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["datetime"], index_col="datetime").sort_index()


def _clean(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d.index = pd.DatetimeIndex(d.index).normalize()
    d.index.name = "datetime"
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    today = now.normalize().tz_localize(None)
    if now.hour >= 16:                    # the market closed at 15:30: today's daily bar is final, so keep it (before 16:00 it may still be a partial bar)
        today = today + pd.Timedelta(days=1)
    d = d[d.index < today]
    return d[~d.index.duplicated(keep="last")].sort_index()


def _ticker_map(universe_file: Path | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if universe_file and universe_file.exists():
        for sym, meta in json.loads(universe_file.read_text(encoding="utf-8")).items():
            if not sym.startswith("__") and isinstance(meta, dict) and meta.get("yahoo"):
                out[sym] = meta["yahoo"]
    return out


def update_folder(folder: Path, tickers: dict[str, str]) -> dict:
    """Incrementally update every <name>.csv in `folder` that has a ticker."""
    names = [n for n in sorted(p.stem for p in folder.glob("*.csv")) if n in tickers and not n.startswith("_")]
    saved = {n: _read(folder / f"{n}.csv") for n in names}
    last = [d.index.max() for d in saved.values() if d is not None and len(d)]
    if not last:
        return {"updated": 0, "refetched": [], "missing": []}
    start = (min(last) - pd.Timedelta(days=OVERLAP_DAYS)).strftime("%Y-%m-%d")
    fresh: dict[str, pd.DataFrame] = {}
    for i in range(0, len(names), BATCH):
        chunk = {tickers[n]: n for n in names[i:i + BATCH]}
        for t, d in _download(list(chunk), "1d", "", start=start).items():
            fresh[chunk[t]] = _clean(d)
    updated, refetch, missing = 0, [], []
    for n in names:
        old, new = saved[n], fresh.get(n)
        if new is None or new.empty:
            missing.append(n)
            continue
        both = old.index.intersection(new.index)
        if len(both) and (old.loc[both, "close"] / new.loc[both, "close"] - 1).abs().max() > SPLIT_TOLERANCE:
            refetch.append(n)
            continue
        merged = pd.concat([old[~old.index.isin(new.index)], new]).sort_index()
        if len(merged) != len(old) or not merged.tail(1).equals(old.tail(1)):
            updated += 1
        merged.to_csv(folder / f"{n}.csv")
    for n in refetch:                     # restated history: take everything fresh
        d = _download([tickers[n]], "1d", "10y").get(tickers[n])
        if d is not None and not d.empty:
            _clean(d).to_csv(folder / f"{n}.csv")
            updated += 1
    return {"updated": updated, "refetched": refetch, "missing": missing}


ETFS = {"NIFTYBEES": "NIFTYBEES.NS", "JUNIORBEES": "JUNIORBEES.NS", "MID150BEES": "MID150BEES.NS",
        "GOLDBEES": "GOLDBEES.NS", "LIQUIDBEES": "LIQUIDBEES.NS", "BANKBEES": "BANKBEES.NS"}


def drop_spikes(d: pd.DataFrame, tol: float = 0.30) -> pd.DataFrame:
    """Remove isolated one-day price glitches (close more than `tol` away from the median of its 5-day neighbourhood).
    A real crash that stays down is kept, because the neighbourhood median moves with it."""
    med = d["close"].rolling(5, center=True, min_periods=3).median()
    return d[((d["close"] / med - 1).abs() <= tol)]


def fetch_etfs(data_dir: Path) -> dict:
    """Core holdings for the investing system: index, gold and liquid ETFs, ~10 years of daily candles."""
    folder = data_dir / "daily_etf"
    folder.mkdir(parents=True, exist_ok=True)
    got = _download(list(ETFS.values()), "1d", "10y")
    saved, missing = [], []
    for name, t in ETFS.items():
        d = got.get(t)
        if d is None or d.empty:
            missing.append(name)
            continue
        clean = _clean(d)
        kept = drop_spikes(clean)
        kept.to_csv(folder / f"{name}.csv")
        saved.append(name if len(kept) == len(clean) else f"{name} (dropped {len(clean) - len(kept)} glitch rows)")
    return {"saved": saved, "missing": missing}


def fetch_indices(data_dir: Path) -> dict:
    folder = data_dir / "daily_index"
    folder.mkdir(parents=True, exist_ok=True)
    got = _download(list(INDEX_SERIES.values()), "1d", "10y")
    saved, missing = [], []
    for name, t in INDEX_SERIES.items():
        d = got.get(t)
        if d is None or d.empty:
            missing.append(name)
            continue
        _clean(d).to_csv(folder / f"{name}.csv")
        saved.append(name)
    return {"saved": saved, "missing": missing}


def main() -> int:
    ap = argparse.ArgumentParser(description="Update the daily-candle archive from Yahoo")
    ap.add_argument("--data", default="market_data")
    ap.add_argument("--universe", default="nse_agent/universe_all_nse.json")
    ap.add_argument("--indices", action="store_true", help="only (re)download the index series")
    ap.add_argument("--etfs", action="store_true", help="only (re)download the core ETFs for the investing system")
    a = ap.parse_args()
    root = Path(a.data)
    if a.etfs:
        print("etfs:", fetch_etfs(root))
        return 0
    print("indices:", fetch_indices(root), flush=True)
    if a.indices:
        return 0
    tickers = _ticker_map(Path(a.universe))
    for folder in ("daily", "daily_all"):
        names = {p.stem for p in (root / folder).glob("*.csv")}
        tmap = {n: tickers.get(n, f"{n}.NS") for n in names}
        tmap.update({"NIFTY": "^NSEI", "INDIA_VIX": "^INDIAVIX"})
        res = update_folder(root / folder, tmap)
        print(folder, {"updated": res["updated"], "refetched": res["refetched"],
                       "missing": len(res["missing"]), "missing_sample": res["missing"][:10]}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
