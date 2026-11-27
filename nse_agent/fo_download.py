"""Download NSE's official daily futures-and-options file and keep only NIFTY and BANKNIFTY index options (free, resumable).

    python -m nse_agent.fo_download --from 2022-01-03

One row per option contract per day (open, high, low, close, settlement price, open interest, volume) goes to
market_data/fo/index_options.csv. These are END-OF-DAY numbers: there is no intraday option price in them, and the bid-ask spread is not
in them either, so any test built on them must add its own trading-cost allowance. NSE changed the file format on 2024-07-08; both are read.
"""
from __future__ import annotations

import argparse
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

BASE = "https://nsearchives.nseindia.com/content"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
      "Referer": "https://www.nseindia.com/"}
OUT = Path("market_data") / "fo"
FILE = OUT / "index_options.csv"
DONE = OUT / "days_done.txt"
SYMS = {"NIFTY", "BANKNIFTY"}
COLS = ["date", "symbol", "expiry", "strike", "type", "open", "high", "low", "close", "settle", "underlying", "oi", "volume"]


def url_for(d: date) -> str:
    if d >= date(2024, 7, 8):
        return f"{BASE}/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    return f"{BASE}/historical/DERIVATIVES/{d:%Y}/{d.strftime('%b').upper()}/fo{d:%d}{d.strftime('%b').upper()}{d:%Y}bhav.csv.zip"


def parse(raw: bytes, d: date) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(raw))
    df = pd.read_csv(z.open(z.namelist()[0]))
    if "TckrSymb" in df.columns:                                           # new format
        df = df[(df.TckrSymb.isin(SYMS)) & (df.FinInstrmTp == "IDO")]
        o = pd.DataFrame({"symbol": df.TckrSymb, "expiry": df.XpryDt, "strike": df.StrkPric, "type": df.OptnTp, "open": df.OpnPric,
                          "high": df.HghPric, "low": df.LwPric, "close": df.ClsPric, "settle": df.SttlmPric,
                          "underlying": df.UndrlygPric, "oi": df.OpnIntrst, "volume": df.TtlTradgVol})
    else:                                                                  # old format
        df = df[(df.SYMBOL.isin(SYMS)) & (df.INSTRUMENT == "OPTIDX")]
        o = pd.DataFrame({"symbol": df.SYMBOL, "expiry": pd.to_datetime(df.EXPIRY_DT, format="%d-%b-%Y").dt.strftime("%Y-%m-%d"),
                          "strike": df.STRIKE_PR, "type": df.OPTION_TYP, "open": df.OPEN, "high": df.HIGH, "low": df.LOW, "close": df.CLOSE,
                          "settle": df.SETTLE_PR, "underlying": float("nan"), "oi": df.OPEN_INT, "volume": df.CONTRACTS})
    o.insert(0, "date", d.isoformat())
    return o[COLS]


def fetch(d: date, session: requests.Session):
    for attempt in range(3):
        try:
            r = session.get(url_for(d), headers=UA, timeout=40)
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 404:
            return "holiday"
        if r.status_code == 200:
            return parse(r.content, d)
        time.sleep(2 * (attempt + 1))
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="2022-01-03")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    done = set(DONE.read_text().split()) if DONE.exists() else set()
    days, d = [], date.fromisoformat(a.start)
    while d <= date.today():
        if d.weekday() < 5 and d.isoformat() not in done:
            days.append(d)
        d += timedelta(days=1)
    print(f"{len(days)} days to fetch", flush=True)
    sess = requests.Session()
    n_ok = 0

    def work(day):
        time.sleep(0.4)
        return day, fetch(day, sess)
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (day, res) in enumerate(ex.map(work, days), 1):
            if isinstance(res, pd.DataFrame):
                res.to_csv(FILE, mode="a", header=not FILE.exists(), index=False)
                n_ok += 1
            if res is not None:
                with open(DONE, "a") as f:
                    f.write(day.isoformat() + "\n")
            if i % 50 == 0:
                print(f"{i}/{len(days)} days, {n_ok} trading days saved", flush=True)
    print(f"done: {n_ok} trading days saved to {FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
