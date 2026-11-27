"""Forward news recorder: collect market headlines (RSS), make a morning direction call BEFORE the open, and score it afterwards.

Nothing here looks at the future. Every headline is stored with the time this program first saw it, the morning call is written
before 09:10 IST and never rewritten, and the scoreboard only compares a call with what the market did after it.

    python -m nse_agent.news_recorder collect     # fetch the feeds, store new headlines (any time)
    python -m nse_agent.news_recorder morning     # run ~08:45: collect, refresh the chart data, write today's call
    python -m nse_agent.news_recorder evening     # run ~19:15: collect, refresh the chart data, score every unscored call
    python -m nse_agent.news_recorder board       # print the scoreboard

The call (fixed rules, nothing tuned):
  news score   mean of each overnight headline's score (fixed word list, no AI), headlines published since yesterday's 15:30 close
               and first seen before 09:00; at least 3 headlines or there is no news call
  news signal  news score / 0.25 limited to -1..+1
  chart signal +1 if NIFTYBEES closed above its 20-day average, else -1
  combined     0.65 x chart + 0.35 x news   (the user's 65/35 split). Sign = direction. It is STRONG when chart and news agree
               (|combined| = 0.65 + 0.35 x |news signal|) and WEAK when they disagree.
The scoreboard shows, over real days: how often chart-only, news-only and combined were right about the open gap and about the
open-to-close move, and how STRONG calls compare with WEAK ones. Until about 30 days exist it proves nothing.
"""
from __future__ import annotations

import csv
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, datetime, time as dtime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd

from .news_backtest import IST, score_title

OUT = Path("output") / "news"
LEDGER, CALLS, BOARD = OUT / "headlines.csv", OUT / "calls.csv", OUT / "scoreboard.csv"
FEEDS = {
    "ET Markets": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "ET Stocks": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "Mint": "https://www.livemint.com/rss/markets",
    "Business Standard": "https://www.business-standard.com/rss/markets-106.rss",
    "BusinessLine": "https://www.thehindubusinessline.com/markets/feeder/default.rss",
    "NDTV Profit": "https://feeds.feedburner.com/ndtvprofit-latest",
    "Google India markets": "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": 'Sensex OR Nifty OR "Indian shares" when:2d', "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}),
    "Google global markets": "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": '"Wall Street" OR "Asian markets" OR "crude oil" OR "Federal Reserve" when:2d', "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}),
}
LEDGER_COLS = ["first_seen", "published", "source", "title", "score"]
CALL_COLS = ["date", "made_at", "n_headlines", "news_score", "news_signal", "chart_signal", "combined", "direction", "confidence"]
BOARD_COLS = ["date", "direction", "confidence", "chart_signal", "news_signal", "gap", "intraday",
              "combined_gap_hit", "combined_day_hit", "chart_gap_hit", "chart_day_hit", "news_gap_hit", "news_day_hit"]


def _now() -> datetime:
    return datetime.now(IST)


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\s-\s[^-]{2,40}$", "", t or "")).strip().lower()      # drop the " - Publisher" tail Google adds


# ------------------------------------------------------------------ collect
def collect() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    seen = set()
    if LEDGER.exists():
        seen = {_norm(t) for t in pd.read_csv(LEDGER, usecols=["title"])["title"].astype(str)}
    stamp = _now().isoformat(timespec="seconds")
    rows, failed = [], []
    for name, url in FEEDS.items():
        try:
            x = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30).read()
            for it in ET.fromstring(x).findall(".//item"):
                title = (it.findtext("title") or "").strip()
                try:
                    pub = parsedate_to_datetime(it.findtext("pubDate")).astimezone(IST).isoformat(timespec="seconds")
                except Exception:
                    continue                                  # no usable publish time = cannot be used point-in-time
                k = _norm(title)
                if not k or k in seen:
                    continue
                seen.add(k)
                rows.append([stamp, pub, name, title, round(score_title(title), 3)])
        except Exception as exc:
            failed.append(f"{name}: {str(exc)[:50]}")
        time.sleep(1)
    new_file = not LEDGER.exists()
    with open(LEDGER, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(LEDGER_COLS)
        w.writerows(rows)
    print(f"{stamp}: {len(rows)} new headlines stored." + (f" Feeds failed: {failed}" if failed else ""))
    return len(rows)


def refresh_charts() -> None:
    subprocess.run([sys.executable, "-m", "nse_agent.daily_data", "--etfs"], capture_output=True, text=True)


# ------------------------------------------------------------------ the call
def etf() -> pd.DataFrame:
    d = pd.read_csv("market_data/daily_etf/NIFTYBEES.csv", parse_dates=["datetime"], index_col="datetime").sort_index()
    return d[~d.index.duplicated()]


def make_call(day: date, force: bool = False) -> dict | None:
    cutoff = datetime.combine(day, dtime(9, 0), IST)
    if _now() > datetime.combine(day, dtime(9, 10), IST) and not force:
        print("It is after 09:10, so no call is made for today. A call made after the open would not be a forecast.")
        return None
    if CALLS.exists() and str(day) in set(pd.read_csv(CALLS)["date"].astype(str)):
        print("Today's call already exists and is never rewritten.")
        return None
    c = etf()
    c = c[c.index < pd.Timestamp(day)]
    prev_close = datetime.combine(c.index[-1].date(), dtime(15, 30), IST)
    h = pd.read_csv(LEDGER, parse_dates=["first_seen", "published"]) if LEDGER.exists() else pd.DataFrame(columns=LEDGER_COLS)
    if len(h):
        h["published"] = pd.to_datetime(h["published"], utc=True).dt.tz_convert(IST)
        h["first_seen"] = pd.to_datetime(h["first_seen"], utc=True).dt.tz_convert(IST)
        h = h[(h.published >= prev_close) & (h.published < cutoff) & (h.first_seen < cutoff)]
    n = len(h)
    news = float(h["score"].mean()) if n >= 3 else float("nan")
    nsig = max(-1.0, min(1.0, news / 0.25)) if n >= 3 else 0.0
    close = c["close"]
    chart = 1.0 if close.iloc[-1] > close.rolling(20).mean().iloc[-1] else -1.0
    comb = 0.65 * chart + 0.35 * nsig
    row = {"date": str(day), "made_at": _now().isoformat(timespec="seconds"), "n_headlines": n,
           "news_score": round(news, 3) if n >= 3 else "", "news_signal": round(nsig, 2), "chart_signal": chart,
           "combined": round(comb, 3), "direction": "UP" if comb > 0 else "DOWN",
           "confidence": "STRONG" if n >= 3 and nsig * chart > 0 else ("WEAK" if n >= 3 and nsig * chart < 0 else "CHART ONLY")}
    new_file = not CALLS.exists()
    with open(CALLS, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, CALL_COLS)
        if new_file:
            w.writeheader()
        w.writerow(row)
    print(f"Call for {day}: {row['direction']} ({row['confidence']}); chart {chart:+.0f}, news score "
          f"{row['news_score'] or 'n/a'} from {n} headlines; combined {comb:+.2f}")
    return row


# ------------------------------------------------------------------ scoring
def settle() -> int:
    if not CALLS.exists():
        return 0
    calls = pd.read_csv(CALLS)
    done = set(pd.read_csv(BOARD)["date"].astype(str)) if BOARD.exists() else set()
    e = etf()
    e["gap"] = e["open"] / e["close"].shift(1) - 1
    e["intraday"] = e["close"] / e["open"] - 1
    rows = []
    for _, c in calls.iterrows():
        d = str(c["date"])
        if d in done or pd.Timestamp(d) not in e.index:
            continue
        gap, intra = float(e.loc[pd.Timestamp(d), "gap"]), float(e.loc[pd.Timestamp(d), "intraday"])
        hit = lambda sig, v: "" if sig == 0 else int((sig > 0) == (v > 0))
        ns = float(c["news_signal"]) if str(c["confidence"]) != "CHART ONLY" else 0.0
        rows.append({"date": d, "direction": c["direction"], "confidence": c["confidence"], "chart_signal": c["chart_signal"],
                     "news_signal": c["news_signal"], "gap": round(gap, 5), "intraday": round(intra, 5),
                     "combined_gap_hit": hit(c["combined"], gap), "combined_day_hit": hit(c["combined"], intra),
                     "chart_gap_hit": hit(c["chart_signal"], gap), "chart_day_hit": hit(c["chart_signal"], intra),
                     "news_gap_hit": hit(ns, gap), "news_day_hit": hit(ns, intra)})
    if rows:
        new_file = not BOARD.exists()
        with open(BOARD, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, BOARD_COLS)
            if new_file:
                w.writeheader()
            w.writerows(rows)
    return len(rows)


def board_lines() -> list[str]:
    if not BOARD.exists():
        return ["No scored days yet."]
    b = pd.read_csv(BOARD)
    pct = lambda s: (f"{100 * s.dropna().mean():.0f}% of {len(s.dropna())}" if len(s.dropna()) else "n/a")
    lines = [f"Scored days: {len(b)}",
             f"Open gap  - combined {pct(b.combined_gap_hit)}, chart only {pct(b.chart_gap_hit)}, news only {pct(b.news_gap_hit)}",
             f"Day move  - combined {pct(b.combined_day_hit)}, chart only {pct(b.chart_day_hit)}, news only {pct(b.news_day_hit)}"]
    for conf in ("STRONG", "WEAK"):
        s = b[b.confidence == conf]
        if len(s):
            lines.append(f"{conf} calls ({len(s)}): open gap right {pct(s.combined_gap_hit)}, day move right {pct(s.combined_day_hit)}")
    lines.append("Up on open gap: " + f"{100 * (b.gap > 0).mean():.0f}%, up open-to-close: {100 * (b.intraday > 0).mean():.0f}% (the base rates to beat)")
    return lines


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "collect"
    if cmd == "collect":
        collect()
    elif cmd == "morning":
        collect()
        refresh_charts()
        make_call(date.today(), force="--force" in sys.argv)
    elif cmd == "evening":
        collect()
        refresh_charts()
        print(f"scored {settle()} new day(s)")
    elif cmd == "board":
        print("\n".join(board_lines()))
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
