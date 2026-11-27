"""Download NSE's official daily equity files (bhavcopy), INCLUDING stocks that later delisted. Free, resumable.

    python -m nse_agent.bhav_download --from 2016-01-01        # fetch every missing trading day up to today
    python -m nse_agent.bhav_download --from 2026-10-01 --workers 2

Each trading day is saved as market_data/bhav/raw/YYYYMMDD.csv (equity series EQ, BE, BZ only, one common column
layout). Non-trading days are remembered in market_data/bhav/holidays.txt. A failed day (timeout, blocked) is left
missing and retried on the next run. NSE changed the file format on 2024-07-08; both formats are handled. Weekends are tried too: Diwali Muhurat
and special Saturday sessions exist, and the next day's previous close refers to them.

The files carry NSE's own adjusted previous close, which is what bhav_panel uses to chain prices across splits
and bonuses (no price-jump guessing).
"""
from __future__ import annotations

import argparse
import io
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

BASE = "https://nsearchives.nseindia.com/content"
NEW_FORMAT_FROM = date(2024, 7, 8)
SERIES = {"EQ", "BE", "BZ"}
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
      "Referer": "https://www.nseindia.com/"}
OLD_COLS = {"SYMBOL": "symbol", "SERIES": "series", "OPEN": "open", "HIGH": "high", "LOW": "low", "CLOSE": "close",
            "PREVCLOSE": "prevclose", "TOTTRDQTY": "qty", "TOTTRDVAL": "value", "ISIN": "isin"}
NEW_COLS = {"TckrSymb": "symbol", "SctySrs": "series", "OpnPric": "open", "HghPric": "high", "LwPric": "low",
            "ClsPric": "close", "PrvsClsgPric": "prevclose", "TtlTradgVol": "qty", "TtlTrfVal": "value", "ISIN": "isin"}
OUT_COLS = ["symbol", "series", "isin", "open", "high", "low", "close", "prevclose", "qty", "value"]
_LOCK = threading.Lock()


def urls(d: date) -> list[tuple[str, dict]]:
    old = (f"{BASE}/historical/EQUITIES/{d:%Y}/{d:%b}".replace(d.strftime("%b"), d.strftime("%b").upper())
           + f"/cm{d:%d}{d.strftime('%b').upper()}{d:%Y}bhav.csv.zip", OLD_COLS)
    new = (f"{BASE}/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip", NEW_COLS)
    return [new, old] if d >= NEW_FORMAT_FROM else [old, new]


def fetch_day(d: date, session: requests.Session) -> pd.DataFrame | None | str:
    """DataFrame = trading day; 'holiday' = both formats say 404; None = could not tell (retry later)."""
    not_found = 0
    for url, cols in urls(d):
        for attempt in range(4):
            try:
                r = session.get(url, headers=UA, timeout=30)
            except requests.RequestException:
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code == 404:
                not_found += 1
                break
            if r.status_code != 200:
                time.sleep(3 * (attempt + 1))
                continue
            try:
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    raw = pd.read_csv(z.open(z.namelist()[0]), usecols=lambda c: c in cols)
            except Exception:
                time.sleep(2)
                continue
            df = raw.rename(columns=cols)
            df["symbol"] = df["symbol"].astype(str).str.strip()
            df["series"] = df["series"].astype(str).str.strip()
            df = df[df["series"].isin(SERIES)]
            for c in ("open", "high", "low", "close", "prevclose", "qty", "value"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
            return df[OUT_COLS].dropna(subset=["close"])
    return "holiday" if not_found == 2 else None


def run(start: date, end: date, root: Path, workers: int) -> dict:
    raw = root / "bhav" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    hol_file = root / "bhav" / "holidays.txt"
    holidays = set(hol_file.read_text().split()) if hol_file.exists() else set()
    todo, d = [], start
    while d <= end:
        if not (raw / f"{d:%Y%m%d}.csv").exists() and d.isoformat() not in holidays:
            todo.append(d)
        d += timedelta(days=1)
    stats = {"todo": len(todo), "saved": 0, "holiday": 0, "failed": []}
    session = requests.Session()
    t0 = time.time()

    def work(d: date) -> None:
        res = fetch_day(d, session)
        with _LOCK:
            if isinstance(res, pd.DataFrame):
                res.to_csv(raw / f"{d:%Y%m%d}.csv", index=False)
                stats["saved"] += 1
            elif res == "holiday":
                holidays.add(d.isoformat())
                stats["holiday"] += 1
            else:
                stats["failed"].append(d.isoformat())
            done = stats["saved"] + stats["holiday"] + len(stats["failed"])
            if done % 100 == 0:
                hol_file.write_text("\n".join(sorted(holidays)))
                print(f"{done}/{stats['todo']} days  ({time.time() - t0:.0f}s)  failed so far {len(stats['failed'])}", flush=True)
        time.sleep(0.3)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(work, todo))
    hol_file.write_text("\n".join(sorted(holidays)))
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="2016-01-01")
    ap.add_argument("--to", dest="end", default=None)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    end = datetime.strptime(a.end, "%Y-%m-%d").date() if a.end else date.today()
    s = run(datetime.strptime(a.start, "%Y-%m-%d").date(), end, Path("market_data"), a.workers)
    print(f"Done: {s['saved']} trading days saved, {s['holiday']} holidays, {len(s['failed'])} failed (rerun to retry). "
          f"{s['failed'][:10]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
