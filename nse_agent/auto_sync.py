"""Automatic startup data bootstrap and built-in IST market scheduler.

Ensures a fresh deployment (such as AWS EC2 with empty ./market_data and ./output
volumes) automatically downloads its initial market data, builds the live
watchlist, and keeps daily/evening jobs running into local disk without manual
file copying.
"""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
_SYNC_LOCK = threading.Lock()
_STARTED = False


def _now_ist() -> datetime:
    return datetime.now(IST)


def _refresh_caches() -> None:
    try:
        from . import console_data, webapp
        console_data._REGIME_CACHE["t"] = 0.0
        console_data._CACHE["t"] = 0.0
        webapp.reload_tick_state()
    except Exception:
        pass


def bootstrap_missing(data_dir: Path, universe_file: Path) -> None:
    """Populate missing local market_data/ and output/ files on a fresh host."""
    if not _SYNC_LOCK.acquire(blocking=False):
        return
    try:
        today = _now_ist().date()
        data_dir.mkdir(parents=True, exist_ok=True)
        Path("output/live").mkdir(parents=True, exist_ok=True)
        Path("output/news").mkdir(parents=True, exist_ok=True)

        # 1. Indices & ETFs (NIFTY500.csv, NIFTYBEES.csv, etc. used by Swing & Long-term UI)
        if not (data_dir / "daily_index" / "NIFTY500.csv").exists():
            try:
                from . import daily_data
                res = daily_data.fetch_indices(data_dir)
                print(f"[auto_sync] bootstrap indices: {res}", flush=True)
                _refresh_caches()
            except Exception as exc:
                print(f"[auto_sync] bootstrap indices failed: {exc}", flush=True)

        if not (data_dir / "daily_etf" / "NIFTYBEES.csv").exists():
            try:
                from . import daily_data
                res = daily_data.fetch_etfs(data_dir)
                print(f"[auto_sync] bootstrap etfs: {res}", flush=True)
                _refresh_caches()
            except Exception as exc:
                print(f"[auto_sync] bootstrap etfs failed: {exc}", flush=True)

        # 2. 15m / 60m universe candles (ticker strip + regime engine)
        if (not (data_dir / "NIFTY.csv").exists() or not (data_dir / "60m" / "NIFTY.csv").exists()) and universe_file.exists():
            try:
                from . import yahoo_data
                universe = json.loads(universe_file.read_text(encoding="utf-8"))
                res = yahoo_data.sync(universe, data_dir, hourly=True)
                print(f"[auto_sync] bootstrap 15m/60m: updated={len(res.get('updated', []))}, errors={len(res.get('errors', []))}", flush=True)
                _refresh_caches()
            except Exception as exc:
                print(f"[auto_sync] bootstrap 15m/60m failed: {exc}", flush=True)

        # 3. NSE Bhavcopy history (~350 calendar days for 200-DMA & top-500 liquidity rank)
        bhav_raw = data_dir / "bhav" / "raw"
        bhav_files = sorted(bhav_raw.glob("*.csv")) if bhav_raw.exists() else []
        if len(bhav_files) < 20:
            try:
                from . import bhav_download
                start = today - timedelta(days=350)
                res = bhav_download.run(start, today, data_dir, workers=3)
                print(f"[auto_sync] bootstrap bhav: {res}", flush=True)
                _refresh_caches()
            except Exception as exc:
                print(f"[auto_sync] bootstrap bhav failed: {exc}", flush=True)

        # 4. Night-before watchlist for Kotak live recorder
        wl_path = Path("output/live_watchlist.json")
        bhav_files = sorted(bhav_raw.glob("*.csv")) if bhav_raw.exists() else []
        if not wl_path.exists() and len(bhav_files) >= 15 and (data_dir / "daily_index" / "NIFTY500.csv").exists():
            try:
                from . import kotak_recorder
                res = kotak_recorder.build_watchlist(data_dir)
                print(f"[auto_sync] bootstrap watchlist: {res}", flush=True)
            except Exception as exc:
                print(f"[auto_sync] bootstrap watchlist failed: {exc}", flush=True)

        # 5. News headlines
        if not (Path("output") / "news" / "headlines.csv").exists():
            try:
                from . import news_recorder
                n = news_recorder.collect()
                print(f"[auto_sync] bootstrap news headlines: {n}", flush=True)
                _refresh_caches()
            except Exception as exc:
                print(f"[auto_sync] bootstrap news failed: {exc}", flush=True)
    finally:
        _SYNC_LOCK.release()


def _bhav_files(raw_dir: Path) -> list[Path]:
    if not raw_dir.exists():
        return []
    return sorted(f for f in raw_dir.glob("*.csv") if len(f.stem) == 8 and f.stem.isdigit())


def _run_evening_bhav_and_paper(data_dir: Path, today: date) -> None:
    from . import bhav_download, kotak_recorder, strangle_paper, swing_paper
    raw_dir = data_dir / "bhav" / "raw"
    files = _bhav_files(raw_dir)
    if files:
        stem = files[-1].stem
        start = date(int(stem[:4]), int(stem[4:6]), int(stem[6:])) + timedelta(days=1)
    else:
        start = today - timedelta(days=350)
    if start <= today:
        bhav_download.run(start, today, data_dir, workers=2)
    if (raw_dir / f"{today:%Y%m%d}.csv").exists() or files:
        if (data_dir / "daily_index" / "NIFTY500.csv").exists():
            kotak_recorder.build_watchlist(data_dir)
    if (data_dir / "daily_index" / "NIFTY.csv").exists() and (data_dir / "daily_index" / "INDIA_VIX.csv").exists():
        strangle_paper.run_live()
    sw_state = swing_paper.load_state()
    if sw_state.get("last_day"):
        swing_paper.run()


def _scheduler_enabled() -> bool:
    flag = os.environ.get("ABHI_ENABLE_SCHEDULER", "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return True
    if flag in ("0", "false", "no", "off"):
        return False
    return os.name != "nt"


def _loop(data_dir: Path, universe_file: Path) -> None:
    bootstrap_missing(data_dir, universe_file)
    if not _scheduler_enabled():
        return

    done_day: date | None = None
    done_jobs: set[str] = set()
    print("[auto_sync] built-in IST scheduler enabled", flush=True)

    while True:
        try:
            now = _now_ist()
            today = now.date()
            if done_day != today:
                done_day = today
                done_jobs = set()

            if today.weekday() < 5:
                t = now.time()

                if dtime(8, 45) <= t < dtime(9, 10) and "morning_news" not in done_jobs:
                    done_jobs.add("morning_news")
                    try:
                        from . import news_recorder
                        news_recorder.collect()
                        news_recorder.refresh_charts()
                        news_recorder.make_call(today)
                        _refresh_caches()
                    except Exception as exc:
                        print(f"[auto_sync] morning_news error: {exc}", flush=True)

                if t >= dtime(15, 45) and "daily_report" not in done_jobs:
                    done_jobs.add("daily_report")
                    rep_file = Path("output") / f"daily_report_{today}.html"
                    if not rep_file.exists():
                        try:
                            from . import daily_report
                            subj, txt, html = daily_report.build(today)
                            rep_file.parent.mkdir(parents=True, exist_ok=True)
                            rep_file.write_text(html, encoding="utf-8")
                            to = os.environ.get("ABHI_MAIL_TO", "").strip()
                            pw = os.environ.get("GMAIL_APP_PASSWORD", "").replace(" ", "")
                            if to and pw:
                                daily_report.send(subj, txt, html, to)
                                with open(Path("output") / "daily_report.log", "a", encoding="utf-8") as fh:
                                    fh.write(f"{now:%H:%M} emailed: {subj}\n")
                        except Exception as exc:
                            print(f"[auto_sync] daily_report error: {exc}", flush=True)

                if t >= dtime(16, 15) and "yahoo_eod" not in done_jobs and universe_file.exists():
                    done_jobs.add("yahoo_eod")
                    try:
                        from . import yahoo_data
                        universe = json.loads(universe_file.read_text(encoding="utf-8"))
                        yahoo_data.sync(universe, data_dir, hourly=True)
                        _refresh_caches()
                    except Exception as exc:
                        print(f"[auto_sync] yahoo_eod error: {exc}", flush=True)

                if t >= dtime(19, 15) and "evening_news" not in done_jobs:
                    done_jobs.add("evening_news")
                    try:
                        from . import daily_data, news_recorder, stock_news
                        news_recorder.collect()
                        daily_data.fetch_etfs(data_dir)
                        daily_data.fetch_indices(data_dir)
                        news_recorder.settle()
                        if (Path("output") / "live" / f"{today:%Y%m%d}_quotes.csv").exists():
                            stock_news.scan(today)
                        _refresh_caches()
                    except Exception as exc:
                        print(f"[auto_sync] evening_news error: {exc}", flush=True)

                if t >= dtime(19, 35) and "evening_bhav" not in done_jobs:
                    done_jobs.add("evening_bhav")
                    try:
                        with _SYNC_LOCK:
                            _run_evening_bhav_and_paper(data_dir, today)
                        _refresh_caches()
                    except Exception as exc:
                        print(f"[auto_sync] evening_bhav error: {exc}", flush=True)
        except Exception as exc:
            print(f"[auto_sync] scheduler loop error: {exc}", flush=True)

        time.sleep(60)


def start_background_sync(data_dir: Path, universe_file: Path) -> None:
    """Start the one-time bootstrap (and IST scheduler on Linux/AWS) once."""
    global _STARTED
    if _STARTED:
        return
    _STARTED = True
    threading.Thread(
        target=_loop,
        args=(Path(data_dir), Path(universe_file)),
        daemon=True,
        name="abhi-auto-sync",
    ).start()
