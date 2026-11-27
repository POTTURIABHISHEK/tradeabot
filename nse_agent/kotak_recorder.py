"""Live PAPER test recorder for the same-day gap system. It reads Kotak's live quotes and simulates orders; it never sends one.

Runs as a background thread inside the dashboard process (which holds the Kotak connection in memory only):
  08:55-09:15  pre-open: log every stock already 2%+ off its previous close (does the feed show the indicative price?)
  09:15        one full snapshot of the 500-stock watchlist (the open); candidates = stocks 3%+ away from yesterday's close
  09:15-15:25  candidates polled every 15 s (every 5 s from 15:08), exit prices read near 15:15
  15:33        feed-health metrics and the paper-trade report are written to output/live/

    python -m nse_agent.kotak_recorder watchlist          # build the night-before list from NSE data
    python -m nse_agent.kotak_recorder evaluate 2026-10-29  # re-score a recorded day
"""
from __future__ import annotations

import csv
import json
import threading
import time
from datetime import date, datetime, time as dtime
from pathlib import Path

import numpy as np
import pandas as pd

LIVE_DIR = Path("output") / "live"
STOP_AFTER = date(2026, 12, 7)                 # one month of live paper days from 6 Nov
STATE = {"thread": None, "status": "not started", "errors": 0}
COLS = ["ts", "sym", "ltp", "open", "high", "low", "prev", "lstup", "bid", "bidq", "ask", "askq", "vol"]
_LATEST_LOCK = threading.Lock()
LATEST_QUOTES: dict[str, dict] = {}
LATEST_DAY: date | None = None


def get_latest_quotes() -> dict[str, dict]:
    """Return a shallow copy of today's in-memory live quotes (zero disk I/O)."""
    today = date.today()
    with _LATEST_LOCK:
        if LATEST_DAY != today:
            return {}
        return dict(LATEST_QUOTES)


def heartbeat(text: str) -> None:
    try:
        LIVE_DIR.mkdir(parents=True, exist_ok=True)
        (LIVE_DIR / "recorder_status.txt").write_text(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {text}\n", encoding="utf-8")
    except Exception:
        pass


def build_watchlist(root: Path = Path("market_data")) -> dict:
    """Night-before list: the 500 most liquid NSE stocks with their Kotak token, yesterday's trend and NSE's last close."""
    from . import bhav_panel
    P = bhav_panel.build(root, refresh=True)
    allu = json.loads(Path("nse_agent/universe_all_nse.json").read_text(encoding="utf-8"))
    rk, ok, tr, px = P["rank_turn"].iloc[-1], (P["eq"] & P["listed"]).iloc[-1], P["trend"].iloc[-1], P["cf_val"].iloc[-1]
    rows = []
    for sym in rk[(rk <= 500) & ok].index:
        meta = allu.get(sym)
        if isinstance(meta, dict) and meta.get("token"):
            rows.append({"sym": sym, "token": str(meta["token"]), "rank": int(rk[sym]), "trend_prev": bool(tr[sym]), "nse_prev_close": float(px[sym])})
    if "NIFTYBEES" not in {r["sym"] for r in rows} and isinstance(allu.get("NIFTYBEES"), dict) and allu["NIFTYBEES"].get("token"):
        rows.append({"sym": "NIFTYBEES", "token": str(allu["NIFTYBEES"]["token"]), "rank": 0, "trend_prev": True, "nse_prev_close": float(px["NIFTYBEES"])})
    out = {"data_date": str(P["cf"].index[-1].date()), "built": datetime.now().isoformat(timespec="seconds"), "stocks": rows}
    Path("output/live_watchlist.json").write_text(json.dumps(out), encoding="utf-8")
    return {"stocks": len(rows), "data_date": out["data_date"]}


def _f(x) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _parse(rec: dict, sym: str, now: datetime) -> dict:
    o = rec.get("ohlc") or {}
    d = rec.get("depth") or {}
    b = (d.get("buy") or [{}])[0]
    a = (d.get("sell") or [{}])[0]
    return {"ts": now.strftime("%H:%M:%S.%f")[:-3], "sym": sym, "ltp": _f(rec.get("ltp")), "open": _f(o.get("open")), "high": _f(o.get("high")),
            "low": _f(o.get("low")), "prev": _f(o.get("close")), "lstup": rec.get("lstup_time"), "bid": _f(b.get("price")), "bidq": _f(b.get("quantity")),
            "ask": _f(a.get("price")), "askq": _f(a.get("quantity")), "vol": _f(rec.get("last_volume"))}


class Rec:
    def __init__(self, client):
        self.client = client
        wl = json.loads(Path("output/live_watchlist.json").read_text(encoding="utf-8"))
        self.wl = {r["token"]: r for r in wl["stocks"]}
        self.calls, self.errs, self.secs, self.lags = 0, {}, [], []
        self.day = None

    def call(self, tokens: list[str]) -> list[dict]:
        t0 = time.time()
        try:
            r = self.client.quotes(instrument_tokens=[{"instrument_token": t, "exchange_segment": "nse_cm"} for t in tokens], quote_type="all")
        except Exception as e:
            self.errs[type(e).__name__] = self.errs.get(type(e).__name__, 0) + 1
            time.sleep(2)
            return []
        self.calls += 1
        self.secs.append(time.time() - t0)
        if not isinstance(r, list):
            key = "rate_limited" if "too many" in json.dumps(r).lower() else "fault"
            self.errs[key] = self.errs.get(key, 0) + 1
            time.sleep(2 if key == "rate_limited" else 0.5)
            return []
        return r

    def scan(self, tokens: list[str], writer, keep=None) -> dict:
        """One pass over `tokens`: 45 per call, a pause after every 8 calls (Kotak refuses about the 11th rapid call)."""
        out = {}
        for i in range(0, len(tokens), 45):
            if i and (i // 45) % 8 == 0:
                time.sleep(1.4)
            now = datetime.now()
            for rec in self.call(tokens[i:i + 45]):
                tok = str(rec.get("exchange_token", ""))
                if tok not in self.wl:
                    continue
                row = _parse(rec, self.wl[tok]["sym"], now)
                out[row["sym"]] = row
                if row["ltp"] > 0:
                    c = float(row["ltp"])
                    pc = float(row["prev"]) if pd.notna(row["prev"]) and float(row["prev"]) > 0 else c
                    q_entry = {
                        "cur": c, "prev": pc,
                        "open": float(row["open"]) if pd.notna(row["open"]) and float(row["open"]) > 0 else c,
                        "high": float(row["high"]) if pd.notna(row["high"]) and float(row["high"]) > 0 else c,
                        "low": float(row["low"]) if pd.notna(row["low"]) and float(row["low"]) > 0 else c,
                        "vol": int(float(row["vol"])) if pd.notna(row["vol"]) else 0,
                    }
                    with _LATEST_LOCK:
                        global LATEST_DAY
                        if LATEST_DAY != now.date():
                            LATEST_QUOTES.clear()
                            LATEST_DAY = now.date()
                        LATEST_QUOTES[str(row["sym"]).upper()] = q_entry
                try:
                    self.lags.append(now.timestamp() - float(rec["lstup_time"]))
                except Exception:
                    pass
                if keep is None or keep(row):
                    writer.writerow(row)
        return out

    def metrics(self) -> dict:
        s, lg = np.array(self.secs, float), np.array(self.lags, float)
        return {"calls": self.calls, "errors": self.errs,
                "call_seconds_avg": round(float(s.mean()), 3) if len(s) else None, "call_seconds_max": round(float(s.max()), 3) if len(s) else None,
                "quotes_seen": int(len(lg)), "quote_age_seconds_median": round(float(np.median(lg)), 1) if len(lg) else None,
                "quote_age_over_60s_pct": round(100 * float((lg > 60).mean()), 1) if len(lg) else None}


def day_loop(rec: Rec, today: date) -> None:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    path = LIVE_DIR / f"{today:%Y%m%d}_quotes.csv"
    new = not path.exists()
    tokens = list(rec.wl)
    cand: list[str] = []
    opened = False
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        if new:
            w.writeheader()
        while True:
            now = datetime.now()
            t = now.time()
            if t >= dtime(15, 33):
                break
            STATE["status"] = f"{today} recording, {now:%H:%M:%S}"
            heartbeat(f"{STATE['status']} | calls {rec.calls} errors {rec.errs} candidates {len(cand)}")
            if dtime(8, 55) <= t < dtime(9, 15):                     # pre-open: stocks already 2%+ off the previous close
                rec.scan(tokens, w, keep=lambda r: r["prev"] > 0 and abs(r["ltp"] / r["prev"] - 1) >= 0.02)
                fh.flush()
                time.sleep(1.0)
            elif t >= dtime(9, 15) and not opened:                   # the open: one full snapshot of everything
                snap = rec.scan(tokens, w)
                fh.flush()
                cand = [tk for tk, r in rec.wl.items() if snap.get(r["sym"]) and snap[r["sym"]]["prev"] > 0 and snap[r["sym"]]["open"] > 0
                        and abs(snap[r["sym"]]["open"] / snap[r["sym"]]["prev"] - 1) >= 0.03]
                cand += [tk for tk, r in rec.wl.items() if r["sym"] == "NIFTYBEES" and tk not in cand]
                opened = len(snap) > 0
            elif opened:                                             # candidates only
                rec.scan(cand, w)
                fh.flush()
                time.sleep(5 if dtime(15, 8) <= t <= dtime(15, 25) else 15)
            else:
                time.sleep(20)
    (LIVE_DIR / f"{today:%Y%m%d}_feed_metrics.json").write_text(json.dumps(rec.metrics(), indent=1), encoding="utf-8")
    try:
        evaluate_day(today)
    except Exception as e:
        (LIVE_DIR / f"{today:%Y%m%d}_paper_error.txt").write_text(str(e))


def run(client) -> None:
    try:
        wl_path = Path("output/live_watchlist.json")
        while not wl_path.exists():
            STATE["status"] = "waiting for output/live_watchlist.json"
            heartbeat(STATE["status"])
            try:
                if len(list(Path("market_data/bhav/raw").glob("*.csv"))) >= 15 and Path("market_data/daily_index/NIFTY500.csv").exists():
                    build_watchlist()
                    if wl_path.exists():
                        break
            except Exception:
                pass
            time.sleep(30)
        rec = Rec(client)
        while date.today() <= STOP_AFTER:
            today = date.today()
            if today.weekday() >= 5 or datetime.now().time() >= dtime(15, 33) or (LIVE_DIR / f"{today:%Y%m%d}_paper.md").exists():
                STATE["status"] = f"idle until next trading day ({datetime.now():%H:%M})"
                heartbeat(STATE["status"])
                time.sleep(300)
                continue
            if datetime.now().time() < dtime(8, 50):
                STATE["status"] = f"waiting for 08:55 on {today}"
                heartbeat(STATE["status"])
                time.sleep(30)
                continue
            if rec.day != today:
                rec = Rec(client)                                    # re-read the freshly built watchlist each morning
                rec.day = today
            day_loop(rec, today)
        STATE["status"] = "finished (last day recorded)"
    except Exception as e:
        STATE["status"] = f"STOPPED by error: {str(e)[:200]}"
        STATE["errors"] += 1


def start_recorder(client) -> str:
    th = STATE.get("thread")
    if th is not None and th.is_alive():
        return "already running"
    th = threading.Thread(target=run, args=(client,), daemon=True, name="abhi-live-recorder")
    STATE["thread"] = th
    th.start()
    return "started"


def evaluate_day(today: date) -> None:
    """Paper-trade the day from the recorded quotes with the backtest rules. Orders are simulated only."""
    from .costs import DEFAULT_COSTS
    q = pd.read_csv(LIVE_DIR / f"{today:%Y%m%d}_quotes.csv")
    wl = json.loads(Path("output/live_watchlist.json").read_text(encoding="utf-8"))
    meta = {r["sym"]: r for r in wl["stocks"]}
    q["t"] = pd.to_datetime(today.isoformat() + " " + q["ts"])
    first = q[(q.t.dt.time >= dtime(9, 15)) & (q.open > 0) & (q.prev > 0)].sort_values("t").groupby("sym").first()
    exitp = q[(q.t.dt.time >= dtime(15, 10)) & (q.t.dt.time <= dtime(15, 25)) & (q.ltp > 0)].sort_values("t").groupby("sym").last()
    mk = first.loc["NIFTYBEES"] if "NIFTYBEES" in first.index else None
    mgap = float(mk.open / mk.prev - 1) if mk is not None else 0.0
    first["gap"] = first.open / first.prev - 1
    first["nse_check"] = [(meta[s]["nse_prev_close"] / p - 1) if s in meta and p > 0 else np.nan for s, p in zip(first.index, first.prev)]
    bad = first[first.nse_check.abs() > 0.005]
    L = [f"# Paper test {today}  (simulated orders only)", "",
         f"Market gap proxy (NIFTYBEES): {100 * mgap:+.2f}%. Stocks seen at the open: {len(first)}. With an exit price near 15:15: {len(exitp)}.",
         f"Previous close vs NSE's official file: {len(bad)} of {len(first)} differ by more than 0.5% {list(bad.index[:8])} (corporate action or data mismatch).", ""]

    def trade(sym, side, entry, label):
        if sym not in exitp.index or not entry > 0:
            return None
        ex = float(exitp.loc[sym].ltp)
        qty = max(1, int(60000 // entry))
        gross = side * (ex / entry - 1)
        chg = DEFAULT_COSTS.round_trip(entry, ex, qty, "BUY" if side > 0 else "SELL") / (qty * entry)
        return {"sym": sym, "side": "LONG" if side > 0 else "SHORT", "entry": round(entry, 2), "exit": round(ex, 2), "gross%": round(100 * gross, 2),
                "net% normal": round(100 * (gross - chg - 0.003), 2), "net% harsh": round(100 * (gross - chg - 0.007), 2), "case": label}
    def trade_sl(sym, side, entry, label, stop=0.07, target=0.08):
        """Same trade with the corrected-backtest exits: stop 7% against, target 8% in favour (stop first if both), else the 15:15 price."""
        if sym not in exitp.index or not entry > 0:
            return None
        e = exitp.loc[sym]
        lo, hi = float(e.low), float(e.high)
        if side > 0:
            ex = entry * (1 - stop) if lo <= entry * (1 - stop) else entry * (1 + target) if hi >= entry * (1 + target) else float(e.ltp)
        else:
            ex = entry * (1 + stop) if hi >= entry * (1 + stop) else entry * (1 - target) if lo <= entry * (1 - target) else float(e.ltp)
        qty = max(1, int(60000 // entry))
        gross = side * (ex / entry - 1)
        chg = DEFAULT_COSTS.round_trip(entry, ex, qty, "BUY" if side > 0 else "SELL") / (qty * entry)
        return {"sym": sym, "side": "LONG" if side > 0 else "SHORT", "entry": round(entry, 2), "exit": round(ex, 2), "gross%": round(100 * gross, 2),
                "net% normal": round(100 * (gross - chg - 0.003), 2), "net% harsh": round(100 * (gross - chg - 0.007), 2), "case": label}
    rows = []
    locked = {s for s in exitp.index if float(exitp.loc[s].low) == float(exitp.loc[s].high)}      # one price all day = stuck at its price limit
    for sym, r in first.iterrows():
        m = meta.get(sym)
        if not m or not np.isfinite(r.gap) or sym in locked:
            continue
        if -0.12 <= r.gap < -0.04:                                 # corrected rules: no trend or market filter (they used future information)
            rows += [x for x in (trade(sym, 1, r.open, "LONG gap-down, open print, exit 15:15"), trade(sym, 1, r.ltp, "LONG gap-down, first price after 9:15, exit 15:15"),
                                 trade_sl(sym, 1, r.open, "LONG gap-down, open print, stop 7% / target 8%")) if x]
        if 0.04 <= r.gap < 0.12:
            rows += [x for x in (trade(sym, -1, r.open, "SHORT gap-up, open print, exit 15:15"), trade_sl(sym, -1, r.open, "SHORT gap-up, open print, stop 7% / target 8%")) if x]
    df = pd.DataFrame(rows)
    if len(df):
        df.assign(date=str(today)).to_csv(LIVE_DIR / f"{today:%Y%m%d}_trades.csv", index=False)       # feeds the running ledger
    if locked:
        L.append(f"Skipped (stuck at a price limit all day, not tradable): {sorted(locked)}")
    L += ["## Paper trades (long: gap down 4-12%; short: gap up 4-12%; every qualifying stock listed, the system would take the 3-5 biggest gaps)", ""]
    L += [df.to_string(index=False)] if len(df) else ["no qualifying trades today"]
    if len(df):
        L.append("")
        for case, g in df.groupby("case"):
            L.append(f"{case}: {len(g)} trades, average gross {g['gross%'].mean():+.2f}%, net {g['net% normal'].mean():+.2f}% (normal) / {g['net% harsh'].mean():+.2f}% (harsh)")
    big = first[first.gap.abs() >= 0.03].sort_values("gap")
    L += ["", f"Stocks that opened 3%+ from yesterday's close ({len(big)}): " + ", ".join(f"{s} {100 * g:+.1f}%" for s, g in big.gap.items())]
    (LIVE_DIR / f"{today:%Y%m%d}_paper.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "watchlist":
        print(build_watchlist())
    elif len(sys.argv) > 2 and sys.argv[1] == "evaluate":
        evaluate_day(date.fromisoformat(sys.argv[2]))
