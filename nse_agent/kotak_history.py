"""Pull deep 15-minute history from Kotak Neo into market_data (read-only, no orders).

Yahoo only serves ~60 days of 15-minute candles. Kotak's historical API may go back
further; this tool finds out how far (probing NIFTY first) and then fetches the universe.

The consumer key is read from the KOTAK_CONSUMER_KEY environment variable and is never
written to disk. In PowerShell:

    $env:KOTAK_CONSUMER_KEY = "<your key>"
    python -m nse_agent.kotak_history --days 1100            # probe, then fetch the whole universe
    python -m nse_agent.kotak_history --probe                # only report how far back NIFTY goes
    python -m nse_agent.kotak_history --symbols RELIANCE TCS # a few symbols

About one request per second, 30 days per request: 3 years for 52 stocks takes ~35 minutes.
Re-running is safe: new candles are merged and Kotak's version replaces older rows.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

from . import kotak_data
from .yahoo_data import _merge_save


RESUME_ROWS = 20_000      # a file with this many 15-minute rows already holds ~3+ years: do not refetch


def index_history(client, universe: dict, days: int, interval: str = "15min") -> tuple[pd.DataFrame, str]:
    """NIFTY candles: the universe file's token first, then Kotak's own 'Nifty 50' lookup.

    Returns (candles, note). Candles are empty when neither works; the note says why.
    """
    meta = universe.get("__indices__", {}).get("NIFTY", {})
    tokens = [str(meta["token"])] if meta.get("token") else []
    notes = []
    for attempt in range(2):
        try:
            token = tokens[attempt] if attempt < len(tokens) else kotak_data.find_token(client, "Nifty 50", "nse_cm", True)
            df = kotak_data.fetch_history(client, token, interval, days)
            if not df.empty:
                return df, ""
            notes.append(f"token {token}: no candles")
        except Exception as exc:
            notes.append(str(exc)[:120])
    return pd.DataFrame(), "NIFTY index not available from Kotak (" + "; ".join(notes) + ")"


def probe_depth(client, universe: dict, days: int, interval: str = "15min") -> dict:
    """How far back does Kotak go? Tries NIFTY, then RELIANCE if the index lookup fails."""
    df, note = index_history(client, universe, days, interval)
    instrument = "NIFTY"
    if df.empty:
        instrument = "RELIANCE"
        meta = universe.get("RELIANCE", {})
        token = str(meta.get("token") or kotak_data.find_token(client, "RELIANCE"))
        df = kotak_data.fetch_history(client, token, interval, days)
    return {"df": df, "instrument": instrument, "note": note if instrument != "NIFTY" else ""}


def fetch_universe(client, universe: dict, root: Path, days: int, interval: str = "15min",
                   symbols: list[str] | None = None, progress=None) -> dict:
    """Fetch NIFTY and the universe's stocks, merging into `root`. `progress(done, total, text)` is optional."""
    say = progress or (lambda *_: None)
    stocks = [k for k, v in universe.items() if not k.startswith("__") and isinstance(v, dict)]
    if symbols:
        stocks = [s.upper() for s in symbols if s.upper() in universe]
    nifty, nifty_note = index_history(client, universe, days, interval)
    if not nifty.empty:
        _merge_save(root / "NIFTY.csv", nifty, 15, prefer_new=True)
    done, failed, earliest = 0, [], None
    if nifty_note:
        say(0, len(stocks), nifty_note)
        # no index feed: fetch the NIFTY ETF as a deep proxy, kept apart from the real NIFTY.csv
        etf_path = root / "NIFTYBEES.csv"
        if etf_path.exists() and len(pd.read_csv(etf_path, usecols=[0])) >= RESUME_ROWS:
            nifty_note += " NIFTYBEES proxy already deep."
        else:
            try:
                etf = kotak_data.fetch_history(client, str(universe.get("NIFTYBEES", {}).get("token")
                                                           or kotak_data.find_token(client, "NIFTYBEES")),
                                               interval, days)
                if not etf.empty:
                    _merge_save(etf_path, etf, 15, prefer_new=True)
                    nifty_note += f" Saved NIFTYBEES ETF proxy from {etf.index.min().date()}."
            except Exception as exc:
                nifty_note += f" NIFTYBEES proxy failed: {str(exc)[:80]}"
    for n, sym in enumerate(stocks, 1):
        existing = root / f"{sym}.csv"
        if existing.exists() and len(pd.read_csv(existing, usecols=[0])) >= RESUME_ROWS:
            done += 1
            say(n, len(stocks), f"{sym}: already deep, skipped")      # resume after a partial run
            continue
        try:
            meta = universe[sym]
            token = str(meta.get("token") or kotak_data.find_token(client, sym))
            df = kotak_data.fetch_history(client, token, interval, days)
            if df.empty:
                raise RuntimeError("no candles")
            _merge_save(root / f"{sym}.csv", df, 15, prefer_new=True)
            done += 1
            earliest = df.index.min() if earliest is None else min(earliest, df.index.min())
            say(n, len(stocks), f"{sym}: from {df.index.min().date()}")
        except Exception as exc:
            failed.append({"symbol": sym, "error": str(exc)[:120]})
            say(n, len(stocks), f"{sym}: FAILED {str(exc)[:80]}")
    return {"fetched": done, "failed": failed, "earliest": str(earliest) if earliest is not None else None,
            "nifty_from": str(nifty.index.min()) if not nifty.empty else None, "nifty_note": nifty_note}


def main() -> int:
    ap = argparse.ArgumentParser(description="Deep 15-minute history from Kotak Neo")
    ap.add_argument("--universe", default="nse_agent/universe.json")
    ap.add_argument("--data", default="market_data")
    ap.add_argument("--days", type=int, default=1100)
    ap.add_argument("--interval", default="15min")
    ap.add_argument("--probe", action="store_true", help="only report how far back NIFTY goes")
    ap.add_argument("--symbols", nargs="*", help="limit to these symbols (default: the whole universe)")
    a = ap.parse_args()

    key = os.environ.get("KOTAK_CONSUMER_KEY", "").strip()
    if not key:
        print("Set KOTAK_CONSUMER_KEY first (see the top of this file).")
        return 2
    client = kotak_data.create_data_client(key)
    print(kotak_data.check_key(client))

    universe = json.loads(Path(a.universe).read_text(encoding="utf-8"))
    root = Path(a.data)

    probe = probe_depth(client, universe, a.days, a.interval)
    df = probe["df"]
    if df.empty:
        print("Kotak returned no candles at all.", probe["note"])
        return 1
    span = (df.index.max() - df.index.min()).days
    print(f"{probe['instrument']} {a.interval}: {len(df)} candles, {df.index.min()} -> {df.index.max()} ({span} days)")
    if probe["note"]:
        print(probe["note"])
    if span <= 62:
        print("Kotak is not giving more than ~60 days of this interval, so there is no deeper history to fetch here.")
    if a.probe:
        return 0
    res = fetch_universe(client, universe, root, a.days, a.interval, a.symbols,
                         progress=lambda n, total, text: print(f"[{n}/{total}] {text}", flush=True))
    print(f"done: {res['fetched']} symbols, {len(res['failed'])} failed, earliest {res['earliest']}")
    for f in res["failed"]:
        print("  ", f["symbol"], "-", f["error"])
    return 0 if not res["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
