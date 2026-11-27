"""Download NSE's daily F&O file and keep STOCK option rows for stocks that GAPPED 4%+ that day (for buying an option instead of the stock).

    python -m nse_agent.fo_gap_download --from 2022-01-03

For each trading day: equity gap = open / prevclose - 1 from NSE's equity file; for stocks gapping 4-20% keep the nearest-expiry option rows with 2+ days left whose
strike is within 8% of the equity open. Output: market_data/fo/gap_options.csv (end-of-day open/high/low/close per contract).
"""
from __future__ import annotations
import argparse, io, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
import pandas as pd, requests
from nse_agent.fo_download import url_for, UA

OUT = Path("market_data") / "fo"
FILE = OUT / "gap_options.csv"
DONE = OUT / "gap_days_done.txt"
RAW = Path("market_data") / "bhav" / "raw"


def parse(raw: bytes, d: date):
    eq = pd.read_csv(RAW / f"{d:%Y%m%d}.csv", usecols=["symbol", "series", "open", "close", "prevclose"])
    eq = eq[(eq.series == "EQ") & (eq.prevclose > 0) & (eq.open > 0)].drop_duplicates("symbol").set_index("symbol")
    eq["gap"] = eq.open / eq.prevclose - 1
    g = eq[(eq.gap.abs() >= 0.04) & (eq.gap.abs() < 0.20)]
    if g.empty:
        return pd.DataFrame()
    z = zipfile.ZipFile(io.BytesIO(raw))
    df = pd.read_csv(z.open(z.namelist()[0]))
    if "TckrSymb" in df.columns:
        df = df[df.FinInstrmTp == "STO"]
        o = pd.DataFrame({"symbol": df.TckrSymb, "expiry": pd.to_datetime(df.XpryDt), "strike": df.StrkPric, "type": df.OptnTp, "open": df.OpnPric, "high": df.HghPric,
                          "low": df.LwPric, "close": df.ClsPric, "oi": df.OpnIntrst, "volume": df.TtlTradgVol})
    else:
        df = df[df.INSTRUMENT == "OPTSTK"]
        o = pd.DataFrame({"symbol": df.SYMBOL, "expiry": pd.to_datetime(df.EXPIRY_DT, format="%d-%b-%Y"), "strike": df.STRIKE_PR, "type": df.OPTION_TYP,
                          "open": df.OPEN, "high": df.HIGH, "low": df.LOW, "close": df.CLOSE, "oi": df.OPEN_INT, "volume": df.CONTRACTS})
    o = o[o.symbol.isin(g.index)].copy()
    if o.empty:
        return pd.DataFrame()
    o["eq_open"] = o.symbol.map(g.open); o["eq_close"] = o.symbol.map(g.close); o["gap"] = o.symbol.map(g.gap)
    o = o[(o.expiry - pd.Timestamp(d)).dt.days >= 2]
    near = o.groupby("symbol").expiry.transform("min")
    o = o[(o.expiry == near) & ((o.strike / o.eq_open - 1).abs() <= 0.08)]
    o.insert(0, "date", d.isoformat())
    return o


def fetch(d, s):
    for a in range(3):
        try:
            r = s.get(url_for(d), headers=UA, timeout=60)
        except requests.RequestException:
            time.sleep(2 * (a + 1)); continue
        if r.status_code == 404:
            return "holiday"
        if r.status_code == 200:
            return parse(r.content, d)
        time.sleep(2 * (a + 1))
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--from", dest="start", default="2022-01-03"); ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    done = set(DONE.read_text().split()) if DONE.exists() else set()
    days, d = [], date.fromisoformat(a.start)
    while d <= date.today():
        if d.weekday() < 5 and d.isoformat() not in done and (RAW / f"{d:%Y%m%d}.csv").exists():
            days.append(d)
        d += timedelta(days=1)
    print(len(days), "days", flush=True)
    s = requests.Session(); n = 0

    def work(day):
        time.sleep(0.4); return day, fetch(day, s)
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (day, res) in enumerate(ex.map(work, days), 1):
            if isinstance(res, pd.DataFrame) and len(res):
                res.to_csv(FILE, mode="a", header=not FILE.exists(), index=False); n += 1
            if res is not None:
                open(DONE, "a").write(day.isoformat() + "\n")
            if i % 50 == 0:
                print(f"{i}/{len(days)}, {n} days with rows", flush=True)
    print("done", n)


if __name__ == "__main__":
    main()
