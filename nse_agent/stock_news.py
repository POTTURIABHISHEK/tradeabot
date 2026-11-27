"""Stock-level news record: did each gapping stock have company news BEFORE the open?

Idea being tested (forward, no hindsight): a gap with real company news tends to keep going, a gap with no news tends to fade.
The gap system fades gaps, so its trades on stocks WITH news may do worse than on stocks WITHOUT news.

    python -m nse_agent.stock_news scan                  # today's gappers (run after 15:36)
    python -m nse_agent.stock_news scan --date 2026-10-30   # backfill a recorded day (flagged 'backfill')
    python -m nse_agent.stock_news summary               # paper trades with news vs without

For every stock that opened 3%+ away from yesterday's close (largest 25), it looks up the company name, searches Google News
for that name, and counts headlines that mention the company AND were published between the previous close (15:30) and 09:15 on
the day, i.e. readable before the open. Written to output/news/stock_news.csv. Name matching is imperfect (a company with a
brand-style headline name can be missed), so "no news" really means "none found". Read-only.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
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
STOCKS = OUT / "stock_news.csv"
NAMES = OUT / "names.json"
LIVE = Path("output") / "live"
COLS = ["date", "sym", "gap", "name", "n_preopen", "n_results", "sample_title", "score", "mode", "scanned_at"]
LISTS = re.compile(r"price band|hitters|stocks to watch|stocks in news|stocks to buy|top gainers|top losers|movers|gainers|losers|stocks in focus|stock market today", re.I)
RESULTS = re.compile(r"\b(q[1-4]\b|results?\b|profit|earnings|revenue|ebitda|net loss|quarter)", re.I)
RULES = ("LONG gap-down, open print, exit 15:15", "SHORT gap-up, open print, exit 15:15")


def company_names(syms: list[str]) -> dict[str, str]:
    cache = json.loads(NAMES.read_text(encoding="utf-8")) if NAMES.exists() else {}
    todo = [s for s in syms if s not in cache]
    if todo:
        import warnings
        import yfinance as yf
        warnings.filterwarnings("ignore")
        for s in todo:
            try:
                info = yf.Ticker(s + ".NS").info
                cache[s] = info.get("longName") or info.get("shortName") or s
            except Exception:
                cache[s] = s
        OUT.mkdir(parents=True, exist_ok=True)
        NAMES.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return {s: cache.get(s, s) for s in syms}


def core(name: str) -> str:
    """The distinctive part of a company name, e.g. 'Thermax Limited' -> 'thermax'."""
    n = re.sub(r"\b(limited|ltd\.?|inc\.?|corporation|corp\.?|india|industries|company|co\.?)\b", " ", name, flags=re.I)
    n = re.sub(r"[^A-Za-z0-9& ]", " ", n)
    return re.sub(r"\s+", " ", n).strip().lower()


def headlines_for(name: str, sym: str, day: date) -> list[tuple[datetime, str]]:
    q = f'"{core(name)}" OR "{name}"' if core(name) else sym
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": f"{q} after:{day - timedelta(days=4)} before:{day + timedelta(days=1)}", "hl": "en-IN", "gl": "IN", "ceid": "IN:en"})
    out = []
    for attempt in range(2):
        try:
            x = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30).read()
            for it in ET.fromstring(x).findall(".//item"):
                try:
                    out.append((parsedate_to_datetime(it.findtext("pubDate")).astimezone(IST), (it.findtext("title") or "").strip()))
                except Exception:
                    pass
            break
        except Exception:
            time.sleep(2)
    return out


def scan(day: date) -> int:
    f = LIVE / f"{day:%Y%m%d}_quotes.csv"
    if not f.exists():
        print("no recorded quotes for", day)
        return 0
    q = pd.read_csv(f, usecols=["ts", "sym", "open", "prev"])
    q["t"] = pd.to_datetime(day.isoformat() + " " + q["ts"])
    q = q[(q.t.dt.time >= dtime(9, 15)) & (q.open > 0) & (q.prev > 0) & (q.sym != "NIFTYBEES")].sort_values("t").groupby("sym").first()
    q["gap"] = q.open / q.prev - 1
    g = q[q.gap.abs() >= 0.03]
    g = g.reindex(g.gap.abs().sort_values(ascending=False).index).head(25)
    done = set()
    if STOCKS.exists():
        d = pd.read_csv(STOCKS)
        done = set(zip(d["date"].astype(str), d["sym"]))
    names = company_names(list(g.index))
    prev_close = datetime.combine(day - timedelta(days=3 if day.weekday() == 0 else 1), dtime(15, 30), IST)
    cutoff = datetime.combine(day, dtime(9, 15), IST)
    mode = "live" if day == date.today() else "backfill"
    rows = []
    for sym, r in g.iterrows():
        if (str(day), sym) in done:
            continue
        c = core(names[sym])
        hits = [(t, s) for t, s in headlines_for(names[sym], sym, day) if prev_close <= t < cutoff and c and c.split()[0] in s.lower()]
        titles = list(dict.fromkeys(s for _, s in hits if not LISTS.search(s)))      # list headlines describe the move, not its cause
        sc = [score_title(s) for s in titles]
        rows.append([str(day), sym, round(float(r.gap), 4), names[sym], len(titles), sum(1 for x in titles if RESULTS.search(x)), titles[0][:140] if titles else "",
                     round(sum(sc) / len(sc), 2) if sc else "", mode, datetime.now(IST).isoformat(timespec="seconds")])
        time.sleep(1)
    new = not STOCKS.exists()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(STOCKS, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(COLS)
        w.writerows(rows)
    print(f"{day}: {len(rows)} gappers checked, {sum(1 for r in rows if r[4] > 0)} had company news before the open")
    return len(rows)


def trades_with_news() -> pd.DataFrame:
    """Every qualifying paper trade (plain 15:15 rule) joined to whether the stock had pre-open news."""
    if not STOCKS.exists():
        return pd.DataFrame()
    n = pd.read_csv(STOCKS)
    frames = [pd.read_csv(p) for p in sorted(LIVE.glob("*_trades.csv"))]
    if not frames:
        return pd.DataFrame()
    t = pd.concat(frames, ignore_index=True)
    t = t[t["case"].isin(RULES)]
    j = t.merge(n[["date", "sym", "n_preopen", "n_results", "score"]], on=["date", "sym"], how="inner")
    j["news"] = j["n_preopen"] > 0
    j["results"] = j["n_results"] > 0
    return j


def summary_lines() -> list[str]:
    j = trades_with_news()
    if j.empty:
        return ["No trades with a news check yet."]
    out = [f"Paper trades with a news check: {len(j)}"]
    for label, g in (("Earnings / results news before the open", j[j.results]), ("Other company news only", j[j.news & ~j.results]),
                     ("No company news found", j[~j.news])):
        out.append(f"{label}: {len(g)} trades" + (f", average net {g['net% normal'].mean():+.2f}%, winners {100 * (g['net% normal'] > 0).mean():.0f}%" if len(g) else ""))
    # Your idea: on STRONG news go WITH the gap instead of fading it. Strong = a results headline whose tone points the same way
    # as the gap (positive tone + gap up, negative tone + gap down). Same trades, opposite side: cost is the same both ways.
    j = j.copy()
    j["cost"] = j["gross%"] - j["net% normal"]
    j["with_net"] = -j["gross%"] - j["cost"]
    gap_dir = j["side"].map({"SHORT": 1, "LONG": -1})                      # we short gap-ups and buy gap-downs
    tone = pd.to_numeric(j["score"], errors="coerce")
    strong = j[j.results & (tone * gap_dir > 0)]
    out.append("")
    out.append("Strong news = results headline pointing the same way as the gap (the idea: follow it, do not fade it)")
    if len(strong):
        out.append(f"Strong-news gaps: {len(strong)} trades. Fading them: average net {strong['net% normal'].mean():+.2f}%, "
                   f"winners {100 * (strong['net% normal'] > 0).mean():.0f}%.  Following them instead: average net {strong['with_net'].mean():+.2f}%, "
                   f"winners {100 * (strong['with_net'] > 0).mean():.0f}%.")
    else:
        out.append("No strong-news gaps recorded yet.")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scan", "summary"])
    ap.add_argument("--date")
    a = ap.parse_args()
    if a.cmd == "scan":
        scan(date.fromisoformat(a.date) if a.date else date.today())
    else:
        print("\n".join(summary_lines()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
