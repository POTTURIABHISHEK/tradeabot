"""Download daily candles for EVERY NSE-listed stock, full history (free, Yahoo).

    python -m nse_agent.download_all            # resumable: skips stocks already saved today
    python -m nse_agent.download_all --refresh  # re-download everything

Input : market_data/nse_all_equities.csv  (NSE's official EQUITY_L.csv list)
Output: market_data/daily_all/<SYMBOL>.csv  (datetime, open, high, low, close, volume)
        market_data/daily_all/_index.csv     (symbol, series, listing date, rows, first, last, status)

Prices are Yahoo's split/bonus-adjusted closes (not dividend-adjusted).
Only currently listed stocks are available; delisted companies are not.
Downloads go in small batches so a low-memory PC copes.
"""
from __future__ import annotations

import argparse
import gc
import time
import warnings
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path("market_data")
OUT = ROOT / "daily_all"


def load_list() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "nse_all_equities.csv")
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"SYMBOL": "symbol", "SERIES": "series", "DATE OF LISTING": "listed",
                            "NAME OF COMPANY": "name"})
    df["symbol"] = df["symbol"].str.strip()
    df["series"] = df["series"].str.strip()
    return df[["symbol", "name", "series", "listed"]]


def _save(sym: str, d: pd.DataFrame) -> tuple[int, str, str]:
    d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
    if d.empty:
        return 0, "", ""
    d.columns = ["open", "high", "low", "close", "volume"]
    d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
    d.index.name = "datetime"
    d = d[d.index < pd.Timestamp(date.today())]          # drop today's still-forming candle
    d = d[~d.index.duplicated(keep="last")]
    if d.empty:
        return 0, "", ""
    d.to_csv(OUT / f"{sym}.csv")
    return len(d), str(d.index.min().date()), str(d.index.max().date())


def run(refresh: bool = False, batch: int = 25, pause: float = 1.0) -> pd.DataFrame:
    import yfinance as yf
    OUT.mkdir(parents=True, exist_ok=True)
    lst = load_list()
    idx_path = OUT / "_index.csv"
    done = pd.read_csv(idx_path) if idx_path.exists() else pd.DataFrame(
        columns=["symbol", "series", "listed", "rows", "first", "last", "status", "updated"])
    today = date.today().isoformat()
    fresh = set(done.loc[(done["updated"] == today) & (done["status"] == "ok"), "symbol"]) if not refresh else set()
    todo = [s for s in lst["symbol"] if s not in fresh]
    print(f"{len(lst)} NSE stocks, {len(fresh)} already saved today, {len(todo)} to download")
    meta = lst.set_index("symbol")
    records = {r.symbol: r._asdict() for r in done.itertuples(index=False)}
    t0 = time.time()
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        tickers = [f"{s}.NS" for s in chunk]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                raw = yf.download(tickers, period="max", interval="1d", group_by="ticker", progress=False,
                                  auto_adjust=False, threads=True)
            except Exception as exc:                     # network hiccup: mark and continue
                raw = None
                print("  batch failed:", exc)
        for s, t in zip(chunk, tickers):
            rows, first, last, status = 0, "", "", "no data"
            try:
                if raw is not None and not raw.empty:
                    d = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                    rows, first, last = _save(s, d)
                    status = "ok" if rows else "no data"
            except KeyError:
                pass
            records[s] = {"symbol": s, "series": meta.at[s, "series"], "listed": meta.at[s, "listed"],
                          "rows": rows, "first": first, "last": last, "status": status, "updated": today}
        del raw
        gc.collect()
        pd.DataFrame(records.values()).to_csv(idx_path, index=False)   # progress saved after every batch
        n = min(i + batch, len(todo))
        if n % 250 < batch or n == len(todo):
            print(f"  {n}/{len(todo)} done, {time.time() - t0:.0f}s")
        time.sleep(pause)
    res = pd.DataFrame(records.values())
    res.to_csv(idx_path, index=False)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Download daily history for every NSE stock")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    res = run(refresh=a.refresh)
    ok = res[res["status"] == "ok"]
    print(f"\nSaved {len(ok)} of {len(res)} stocks. Missing: {len(res) - len(ok)}")
    if len(ok):
        print("history from", ok["first"].min(), "to", ok["last"].max(),
              f"| median {int(ok['rows'].median())} days per stock | total {int(ok['rows'].sum()):,} daily candles")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
