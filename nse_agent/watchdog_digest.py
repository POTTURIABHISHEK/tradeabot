"""Three short "all is fine" messages a day, built from the same files the rest of the system writes.

  morning   about 09:25  market open: dashboard, Kotak, recorder, news call, power
  day       about 15:55  the day is finished: System E result, balance, report email
  evening   about 20:15  evening jobs: NSE file, strangle and swing paper accounts

Each is sent once per trading day, inside its window (a late wake-up still sends it). If a check is failing the message is titled "problems" instead of
"all fine". Called by watchdog.run_pass; `python -m nse_agent.watchdog digest <morning|day|evening> [send]` previews or sends one by hand.
"""
from __future__ import annotations

import json
from datetime import date, datetime, time as dtime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
WINDOWS = {"morning": ("09:25", "12:00"), "day": ("15:55", "19:00"), "evening": ("20:15", "23:00")}


def _t(s: str) -> dtime:
    h, m = map(int, s.split(":"))
    return dtime(h, m)


def due(name: str, state: dict, now: datetime) -> bool:
    a, b = WINDOWS[name]
    sent = state.setdefault("digests", {}).get(str(now.date()), [])
    return _t(a) <= now.time() <= _t(b) and name not in sent


def mark(name: str, state: dict, now: datetime) -> None:
    state["digests"] = {str(now.date()): state.get("digests", {}).get(str(now.date()), []) + [name]}     # keep only today


def _load(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def build(name: str, results: dict) -> tuple[str, str, bool]:
    """(title, body, all_ok). `results` maps check name -> (ok, message) from the watchdog pass."""
    bad = [f"{k}: {m}" for k, (ok, m) in results.items() if not ok]
    today = date.today()
    lines: list[str] = []
    if name == "morning":
        hb = OUT / "live" / "recorder_status.txt"
        lines.append("Dashboard and Kotak: " + results.get("kotak", (True, ""))[1])
        lines.append("Gap recorder: " + (hb.read_text(errors="ignore").strip()[:90] if hb.exists() else "no heartbeat"))
        calls = OUT / "news" / "calls.csv"
        if calls.exists():
            rows = [ln for ln in calls.read_text(errors="ignore").splitlines() if ln.startswith(str(today))]
            if rows:
                p = rows[-1].split(",")
                lines.append(f"Morning news call: {p[7]} ({p[8]}), {p[2]} headlines")
        lines.append("Power: " + results.get("power", (True, ""))[1])
        title = "Morning check: market open, system running" if not bad else "Morning check: PROBLEMS"
    elif name == "day":
        try:
            from . import daily_report as R
            if R.market_closed(today):
                lines.append("The market was closed today (holiday). Nothing was traded.")
                title = "Day finished: market closed today"
            else:
                h = R.history(today)
                t = R.day_trades_e(today, cap=R.cap_before(h, today, "net_e"))
                net = float(t["net_rs"].sum()) if len(t) else 0.0
                bal = float(h["balance_e"].iloc[-1]) if len(h) else R.START_CAPITAL
                lines.append(f"System E: {len(t)} paper trades, today {R.rs(net)}, balance {R.rs(bal, False)}")
                if len(t):
                    lines.append("Trades: " + ", ".join(f"{r.sym} {R.rs(r.net_rs)}" for r in t.itertuples()))
                lines.append("Report email: " + results.get("report_mail", (True, ""))[1])
                title = f"Day finished: System E {R.rs(net)}, balance {R.rs(bal, False)}"
        except Exception as exc:
            lines.append(f"(could not summarise the day: {type(exc).__name__})")
            title = "Day finished"
        if bad:
            title = "Day finished: PROBLEMS"
    else:
        raw = ROOT / "market_data" / "bhav" / "raw" / f"{today:%Y%m%d}.csv"
        lines.append("NSE price file for today: " + ("downloaded" if raw.exists() else "NOT downloaded"))
        for nm, f in (("Strangle v1", OUT / "strangle_paper.json"), ("Strangle v2", OUT / "strangle_paper_v2.json")):
            s = _load(f, {})
            o = s.get("open")
            lines.append(f"{nm}: " + (f"open, sold {o['kp']:.0f}/{o['kc']:.0f}, expires {o['expiry']}" if o else "no open position") + f"; closed cycles {len(s.get('closed', []))}")
        w = _load(OUT / "swing_paper.json", {})
        lines.append(f"Swing: waiting to buy {len(w.get('pending', []))}, open {len(w.get('open', []))}, closed {len(w.get('closed', []))} (last day {w.get('last_day')})")
        title = "Evening jobs done: data downloaded, paper accounts updated" if not bad else "Evening jobs: PROBLEMS"
    if bad:
        lines.append("PROBLEMS: " + "; ".join(bad))
    return title, "\n".join(lines), not bad
