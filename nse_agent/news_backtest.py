"""Point-in-time test: does the overnight market news (RSS) predict the next morning's direction?

    python -m nse_agent.news_backtest [--from 2026-07-01]

For each trading day D it keeps only headlines PUBLISHED between the previous trading day's close (15:30 IST) and 09:00 IST on D,
i.e. what you could have read before the open. Each headline is scored with a fixed word list (no AI, nothing tuned), the day's
news score is the average, and the call is UP / DOWN / no call. The calls are then compared with what NIFTYBEES really did.

Why only recent months: free news sources give exact publish times only for recent items. Older items carry date-only
timestamps, which cannot prove a headline came before the open, so using them would leak the result into the test.
Cached in output/news_cache/. Read-only.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd

IST = timezone(timedelta(hours=5, minutes=30))
CACHE = Path("output") / "news_cache"
QUERIES = ['Sensex OR Nifty OR "Indian shares" OR "Indian stocks"', '"Wall Street" OR "Asian markets" OR "US stocks" OR "crude oil" OR "Fed"']

POS = ("rally rallies surge surges soar soars jump jumps gain gains gained rise rises rose higher up climbs climb rebound rebounds recovery "
       "upbeat bullish optimism hopes hope inflows beat beats strong boost boosts advance advances record high green buying positive").split()
NEG = ("fall falls fell slump slumps plunge plunges crash crashes tumble tumbles lower drop drops dropped decline declines selloff "
       "bearish outflows weak fears fear worries worry war tariff tariffs slide slides retreat retreats losses loss pressure concern concerns "
       "red negative sinks sink slips slip sell-off").split()
POSR = re.compile(r"\b(" + "|".join(map(re.escape, POS)) + r")\b", re.I)
NEGR = re.compile(r"\b(" + "|".join(map(re.escape, NEG)) + r")\b", re.I)


def score_title(t: str) -> float:
    p, n = len(POSR.findall(t)), len(NEGR.findall(t))
    return 0.0 if p + n == 0 else (p - n) / (p + n)


def fetch(day_from: date, day_to: date) -> list[tuple[datetime, str]]:
    """Headlines Google News lists between two calendar dates (cached). Returns (published time in IST, title)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{day_from}_{day_to}.json"
    if f.exists():
        raw = json.loads(f.read_text(encoding="utf-8"))
    else:
        raw = []
        for q in QUERIES:
            url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
                {"q": f"{q} after:{day_from} before:{day_to}", "hl": "en-IN", "gl": "IN", "ceid": "IN:en"})
            for attempt in range(3):
                try:
                    x = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30).read()
                    for it in ET.fromstring(x).findall(".//item"):
                        raw.append([it.findtext("pubDate"), it.findtext("title")])
                    break
                except Exception:
                    time.sleep(3)
            time.sleep(1)
        f.write_text(json.dumps(raw), encoding="utf-8")
    out = []
    for pub, title in raw:
        try:
            out.append((parsedate_to_datetime(pub).astimezone(IST), title or ""))
        except Exception:
            pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="2026-07-01")
    a = ap.parse_args()
    etf = pd.read_csv("market_data/daily_etf/NIFTYBEES.csv", parse_dates=["datetime"], index_col="datetime").sort_index()
    etf = etf[~etf.index.duplicated()]
    etf["gap"] = etf["open"] / etf["close"].shift(1) - 1
    etf["intraday"] = etf["close"] / etf["open"] - 1
    days = [d for d in etf.index if d >= pd.Timestamp(a.start)]
    rows = []
    for d in days:
        i = etf.index.get_loc(d)
        prev = etf.index[i - 1]
        lo = datetime.combine(prev.date(), datetime.min.time(), IST).replace(hour=15, minute=30)
        hi = datetime.combine(d.date(), datetime.min.time(), IST).replace(hour=9, minute=0)
        items = [(t, s) for t, s in fetch(prev.date(), d.date() + timedelta(days=1)) if lo <= t < hi]
        titles = list(dict.fromkeys(s for _, s in items))
        sc = [score_title(s) for s in titles]
        rows.append({"date": d.date(), "n": len(titles), "score": sum(sc) / len(sc) if sc else 0.0,
                     "gap": etf.loc[d, "gap"], "intraday": etf.loc[d, "intraday"]})
    r = pd.DataFrame(rows)
    r.to_csv("output/news_backtest_days.csv", index=False)
    r = r[r.n >= 3]
    print(f"trading days {len(days)} from {a.start}; days with at least 3 overnight headlines: {len(r)} (median {r.n.median():.0f} headlines)")
    for band in (0.0, 0.05, 0.10):
        c = r[r.score.abs() > band]
        if c.empty:
            continue
        up = c.score > 0
        for target in ("gap", "intraday"):
            hit = ((up & (c[target] > 0)) | (~up & (c[target] < 0))).mean()
            base = max((c[target] > 0).mean(), (c[target] < 0).mean())
            print(f"score beyond +-{band:.2f}: {len(c)} calls, right on next-open {'gap' if target == 'gap' else 'open-to-close move'}: "
                  f"{100 * hit:.1f}%   (always guessing the more common direction: {100 * base:.1f}%)")
    print("market up on the open-gap in", f"{100 * (r.gap > 0).mean():.1f}% of these days;", "up open-to-close in", f"{100 * (r.intraday > 0).mean():.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
