"""One-command evening routine for the live paper test (run after 19:00 IST, when NSE has published the day's file).

    python -m nse_agent.evening_prep

  1. download NSE's official daily file(s) up to today (before 19:00 it only goes up to yesterday: asking NSE for a file
     that is not published yet would wrongly mark the day as a holiday)
  2. rebuild the 500-stock watchlist from the new data (tomorrow's morning list)
  3. after 15:40: re-score today's paper trades with the current rules and cross-check Kotak's open/close against NSE's file
  4. print the paper report and the feed-health numbers
Read-only. Never sends an order.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

from . import kotak_recorder as K

RAW = Path("market_data/bhav/raw")
HOL = Path("market_data/bhav/holidays.txt")


def last_file_date() -> date:
    f = sorted(RAW.glob("*.csv"))[-1].stem
    return date(int(f[:4]), int(f[4:6]), int(f[6:]))


def main() -> int:
    now = datetime.now()
    today = now.date()
    to = today if now.time() >= time(19, 0) else today - timedelta(days=1)
    start = last_file_date() + timedelta(days=1)
    if start <= to:
        print(f"1. downloading NSE files {start} .. {to}")
        r = subprocess.run([sys.executable, "-m", "nse_agent.bhav_download", "--from", start.isoformat(), "--to", to.isoformat()], capture_output=True, text=True)
        print("   " + (r.stdout.strip().splitlines() or ["(no output)"])[-1])
    else:
        print("1. NSE files already up to date")
    if now.time() >= time(19, 0) and today.weekday() < 5 and not (RAW / f"{today:%Y%m%d}.csv").exists():
        if HOL.exists() and today.isoformat() in HOL.read_text().split():
            HOL.write_text("\n".join(d for d in HOL.read_text().split() if d != today.isoformat()))
        print(f"   NOTE: NSE's file for {today} is not available (not published yet, or a market holiday). Try again later.")
    print("2. rebuilding the watchlist:", K.build_watchlist())
    paper = K.LIVE_DIR / f"{today:%Y%m%d}_quotes.csv"
    if now.time() >= time(15, 40) and paper.exists():
        print("3. scoring today's paper trades")
        K.evaluate_day(today)
        raw = RAW / f"{today:%Y%m%d}.csv"
        q = pd.read_csv(paper)
        if raw.exists():
            nse = pd.read_csv(raw).drop_duplicates("symbol").set_index("symbol")
            o = q[q.open > 0].groupby("sym").first()
            c = q.groupby("sym").last()
            j = o.join(nse[["open", "close"]], rsuffix="_nse", how="inner")
            j["open_diff%"] = 100 * (j.open / j.open_nse - 1)
            print(f"   Kotak open vs NSE official open: {len(j)} stocks, median diff {j['open_diff%'].median():+.3f}%, "
                  f"{int((j['open_diff%'].abs() > 0.1).sum())} differ by more than 0.1%")
    else:
        print("3. (paper scoring is done after 15:40)")
    rep = K.LIVE_DIR / f"{today:%Y%m%d}_paper.md"
    met = K.LIVE_DIR / f"{today:%Y%m%d}_feed_metrics.json"
    if met.exists():
        print("4. feed health:", json.loads(met.read_text()))
    if rep.exists():
        print("\n" + rep.read_text(encoding="utf-8"))
    files = sorted(K.LIVE_DIR.glob("*_trades.csv"))
    if files:
        led = pd.concat([pd.read_csv(f) for f in files])
        led["net Rs normal"] = led["net% normal"] / 100 * 60000
        led["net Rs harsh"] = led["net% harsh"] / 100 * 60000
        print(f"\n=== RUNNING LEDGER: {led.date.nunique()} paper day(s), simulated Rs 60,000 per trade ===")
        for title, mask in (("THE SYSTEM (same-day gap-down longs)", led.case.str.startswith("LONG")), ("EXPERIMENT ONLY, not part of the system (gap-up shorts)", ~led.case.str.startswith("LONG"))):
            sub = led[mask]
            print(f"\n  --- {title}: {len(sub)} trade rows, total Rs {sub['net Rs normal'].sum():+,.0f} normal / {sub['net Rs harsh'].sum():+,.0f} harsh (rows repeat across variants) ---")
            if title.startswith("EXPERIMENT"):
                continue
            for case, g in sub.groupby("case"):
                print(f"  {case:52s} trades {len(g):>3d}  avg gross {g['gross%'].mean():+.2f}%  avg net normal {g['net% normal'].mean():+.2f}% / harsh {g['net% harsh'].mean():+.2f}%  "
                      f"total Rs {g['net Rs normal'].sum():+,.0f} / {g['net Rs harsh'].sum():+,.0f}  win {100 * (g['net% normal'] > 0).mean():.0f}%")
        print("  (about 60-100 trades are needed before the long-side average can be trusted; this is a progress count, not a verdict)")
    print("\nrecorder:", (K.LIVE_DIR / "recorder_status.txt").read_text().strip() if (K.LIVE_DIR / "recorder_status.txt").exists() else "no heartbeat file")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
