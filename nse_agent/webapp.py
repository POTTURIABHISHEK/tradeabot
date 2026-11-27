"""Loopback-only dashboard for the local NSE paper agent; no broker order routes."""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .agent import scan
from .data import load_ohlcv


ROOT = Path.cwd()
DATA_DIR = ROOT / "market_data"
UNIVERSE_FILE = ROOT / "nse_agent" / "universe.json"
DB_FILE = ROOT / "nse_agent_state.sqlite3"
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
_KOTAK_CLIENT = None
_KOTAK_LOCK = threading.Lock()
_JOB_LOCK = threading.Lock()  # one heavy job (sync/scan/backtest) at a time
_HISTORY = {"state": "idle", "done": 0, "total": 0, "text": "", "result": None}  # deep-history job, polled by the page

# ---- Real market prices (live Kotak quotes when available, else real NSE last close) ----
_TICK_STATE: dict = {}          # sym -> {base, cur, prev, vol, high, low, open}
_TICK_LOADED = False
_TICK_LOCK = threading.Lock()

_PRIORITY_SYMS = [
    "NIFTY", "BANKNIFTY", "RELIANCE", "HDFCBANK", "INFY", "TCS", "ICICIBANK",
    "AXISBANK", "SBIN", "BAJFINANCE", "LT", "BHARTIARTL", "ADANIPORTS",
    "WIPRO", "SUNPHARMA", "TATAMOTORS", "MARUTI", "ASIANPAINT", "ULTRACEMCO",
    "POWERGRID", "NTPC", "ONGC", "COALINDIA", "JSWSTEEL", "HINDALCO",
]

def _load_tick_state() -> None:
    """Load real last-bar OHLCV prices for priority symbols from NSE CSVs."""
    global _TICK_LOADED
    import pandas as pd
    loaded = {}
    for sym in _PRIORITY_SYMS:
        for folder in ("daily_index", "daily", ""):
            base = DATA_DIR / folder if folder else DATA_DIR
            p = base / f"{sym}.csv"
            if not p.exists():
                p = base / f"{sym}_INDEX.csv"
            if not p.exists():
                continue
            try:
                df = pd.read_csv(p, usecols=lambda c: c in ("open", "high", "low", "close", "volume")).dropna(subset=["close"])
                if len(df) >= 2:
                    last, prev = df.iloc[-1], df.iloc[-2]
                    c, pc = float(last["close"]), float(prev["close"])
                    loaded[sym] = {
                        "base": c, "cur": c, "prev": pc,
                        "open": float(last["open"]) if "open" in last else c,
                        "high": float(last["high"]) if "high" in last else c,
                        "low": float(last["low"]) if "low" in last else c,
                        "vol": int(float(last["volume"])) if "volume" in last and pd.notna(last["volume"]) else 0,
                    }
                    break
            except Exception:
                pass
    with _TICK_LOCK:
        _TICK_STATE.update(loaded)
    _TICK_LOADED = True


_CSV_QUOTE_CACHE: dict = {"key": None, "data": {}}


def _live_kotak_quotes() -> dict[str, dict]:
    """Read latest real quotes from in-memory recorder state first, falling back to mtime-cached CSV."""
    try:
        from . import kotak_recorder
        mem = kotak_recorder.get_latest_quotes()
        if mem:
            return mem
    except Exception:
        pass
    from datetime import date as _date
    import pandas as pd
    qfile = Path("output") / "live" / f"{_date.today():%Y%m%d}_quotes.csv"
    if not qfile.exists():
        return {}
    try:
        st = qfile.stat()
        ckey = (str(qfile), st.st_mtime, st.st_size)
        if _CSV_QUOTE_CACHE["key"] == ckey:
            return _CSV_QUOTE_CACHE["data"]
        q = pd.read_csv(qfile)
        if q.empty or "sym" not in q.columns or "ltp" not in q.columns:
            return {}
        last = q[q["ltp"] > 0].groupby("sym").last()
        out = {}
        for sym, r in last.iterrows():
            c = float(r["ltp"])
            pc = float(r["prev"]) if "prev" in r and pd.notna(r["prev"]) and float(r["prev"]) > 0 else c
            out[str(sym).upper()] = {
                "cur": c, "prev": pc,
                "open": float(r["open"]) if "open" in r and pd.notna(r["open"]) and float(r["open"]) > 0 else c,
                "high": float(r["high"]) if "high" in r and pd.notna(r["high"]) and float(r["high"]) > 0 else c,
                "low": float(r["low"]) if "low" in r and pd.notna(r["low"]) and float(r["low"]) > 0 else c,
                "vol": int(float(r["vol"])) if "vol" in r and pd.notna(r["vol"]) else 0,
            }
        _CSV_QUOTE_CACHE["key"] = ckey
        _CSV_QUOTE_CACHE["data"] = out
        return out
    except Exception:
        return {}


_OPT_TOK_CACHE: dict[tuple[str, int, str], str] = {}
_OPT_MARK_CACHE: dict = {"t": 0.0, "data": {}}


def _live_options_mark() -> dict:
    """Live Kotak LTP mark-to-market for open V2 / V3 NIFTY options paper positions (cached 5s)."""
    import time
    now = time.time()
    if now - _OPT_MARK_CACHE["t"] < 5.0 and _OPT_MARK_CACHE["data"]:
        return _OPT_MARK_CACHE["data"]
    with _KOTAK_LOCK:
        client = _KOTAK_CLIENT
    if client is None:
        return _OPT_MARK_CACHE["data"]
    try:
        from datetime import date as _date, datetime as _dt
        import pandas as _pd
        from . import kotak_data, strangle_paper as SP

        states = {}
        needed = set()
        for key, path in (("v2", SP.STATE_V2), ("v3", SP.STATE_V3)):
            st = SP.load_state(path)
            pos = st.get("open")
            if not pos:
                continue
            states[key] = pos
            exp = str(pos["expiry"])
            for k_field, typ in (("kc", "CE"), ("kp", "PE"), ("wc", "CE"), ("wp", "PE")):
                kv = pos.get(k_field)
                if kv is not None:
                    tk = (exp, int(round(float(kv))), typ)
                    if tk not in _OPT_TOK_CACHE:
                        needed.add(tk)
        if needed:
            res = client.search_scrip(exchange_segment="nse_fo", symbol="NIFTY")
            rows = res if isinstance(res, list) else []
            need_map = {(_dt.strptime(tk[0], "%Y-%m-%d").strftime("%d%b%Y").lower(), f"{tk[1]}{tk[2]}"): tk for tk in needed}
            for r in rows:
                if not isinstance(r, dict) or r.get("pSymbolName") != "NIFTY":
                    continue
                exp_s = str(r.get("pExpiryDate", "")).lower()
                trd = str(r.get("pTrdSymbol", ""))
                tok = str(r.get("pSymbol", ""))
                if not (exp_s and trd and tok):
                    continue
                for (e_want, suf), tk in list(need_map.items()):
                    if exp_s == e_want and trd.endswith(suf):
                        _OPT_TOK_CACHE[tk] = tok
                        need_map.pop((e_want, suf), None)
                if not need_map:
                    break
        toks = []
        for pos in states.values():
            exp = str(pos["expiry"])
            for k_field, typ in (("kc", "CE"), ("kp", "PE"), ("wc", "CE"), ("wp", "PE")):
                kv = pos.get(k_field)
                if kv is not None:
                    tk = (exp, int(round(float(kv))), typ)
                    if tk in _OPT_TOK_CACHE:
                        toks.append({"instrument_token": _OPT_TOK_CACHE[tk], "exchange_segment": "nse_fo"})
        if not toks:
            return {}
        resp = client.quotes(instrument_tokens=toks, quote_type="ltp")
        recs = resp if isinstance(resp, list) else (kotak_data._records(resp) if resp else [])
        ltp_by_tok = {}
        for rec in recs:
            t = str(rec.get("exchange_token") or rec.get("instrument_token") or "")
            v = float(rec.get("ltp") or 0)
            if t and v > 0:
                ltp_by_tok[t] = v
        out = {}
        now_str = _dt.now().strftime("%H:%M:%S")
        today_iso = str(_date.today())
        for key, pos in states.items():
            exp = str(pos["expiry"])
            tc = _OPT_TOK_CACHE.get((exp, int(round(float(pos["kc"]))), "CE"))
            tp = _OPT_TOK_CACHE.get((exp, int(round(float(pos["kp"]))), "PE"))
            c_ltp = ltp_by_tok.get(tc or "")
            p_ltp = ltp_by_tok.get(tp or "")
            if c_ltp is None or p_ltp is None:
                continue
            val = c_ltp + p_ltp
            if pos.get("wc") is not None and pos.get("wp") is not None:
                twc = _OPT_TOK_CACHE.get((exp, int(round(float(pos["wc"]))), "CE"))
                twp = _OPT_TOK_CACHE.get((exp, int(round(float(pos["wp"]))), "PE"))
                if twc in ltp_by_tok and twp in ltp_by_tok:
                    val -= (ltp_by_tok[twc] + ltp_by_tok[twp])
            unreal_pts = float(pos["credit"]) - val
            stop_hit = unreal_pts <= -2.0 * float(pos["credit"])
            out[key] = {
                "day": today_iso,
                "time": now_str,
                "value": round(val, 2),
                "unreal_pts": round(unreal_pts, 2),
                "unreal_rs": round(unreal_pts * int(pos["lot"])),
                "c_ltp": round(c_ltp, 2),
                "p_ltp": round(p_ltp, 2),
                "stop_hit": stop_hit,
            }
        _OPT_MARK_CACHE["t"] = now
        _OPT_MARK_CACHE["data"] = out
        return out
    except Exception:
        return _OPT_MARK_CACHE["data"]


def _live_swing_mark() -> dict:
    """Live Kotak LTP mark-to-market for open Swing (15-Day) paper positions."""
    try:
        from . import swing_paper as SP
        st = SP.load_state()
        opens = st.get("open") or []
        if not opens:
            return {"open_pnl": 0, "open": []}
        quotes = _live_kotak_quotes()
        rows, tot = [], 0.0
        for p in opens:
            sym = str(p["sym"]).upper()
            q = quotes.get(sym)
            last = float(q["cur"]) if q and q.get("cur") else float(p.get("last") or p["entry"])
            entry = float(p["entry"])
            qty = int(p["qty"])
            net = (last / entry - 1.0) - SP.COST
            pnl = round(net * qty * entry)
            tot += pnl
            rows.append({"sym": sym, "last": round(last, 2), "net_pct": round(100 * net, 2), "pnl_rs": pnl})
        return {"open_pnl": round(tot), "open": rows}
    except Exception:
        return {}


def _tick_prices(syms: list[str] | None = None) -> list[dict]:
    """Return real market prices (live Kotak quotes if active, else real NSE last close)."""
    global _TICK_LOADED
    if not _TICK_LOADED:
        _load_tick_state()
    live = _live_kotak_quotes()
    with _TICK_LOCK:
        universe = syms or _PRIORITY_SYMS
        result = []
        for sym in universe:
            p = live.get(sym) or _TICK_STATE.get(sym)
            if p is None:
                continue
            cur, prev = p["cur"], p["prev"]
            chg = round(cur - prev, 2)
            chg_pct = round((cur / prev - 1) * 100, 2) if prev else 0.0
            result.append({
                "sym": sym, "price": cur,
                "open": p["open"], "high": p["high"], "low": p["low"],
                "prev": prev, "chg": chg, "chg_pct": chg_pct,
                "vol": p["vol"],
            })
        return result


def _tick_prices_all() -> list[dict]:
    """Return ticks for all loaded symbols (for the full ticker strip)."""
    if not _TICK_LOADED:
        _load_tick_state()
    with _TICK_LOCK:
        syms = list(_TICK_STATE.keys())
    return _tick_prices(syms[:60])  # cap at 60 for the ticker


def _run_history(client, universe, days: int) -> None:
    """Background thread: holds _JOB_LOCK (taken by the caller) until the fetch ends."""
    from . import kotak_history

    def progress(done, total, text):
        _HISTORY.update(done=done, total=total, text=text)

    try:
        _HISTORY["result"] = kotak_history.fetch_universe(client, universe, DATA_DIR, days, progress=progress)
        _HISTORY["state"] = "done"
    except Exception as exc:
        _HISTORY.update(state="error", result={"error": str(exc)[:300]})
    finally:
        _JOB_LOCK.release()

_INVEST = {"state": "idle", "text": ""}  # fortnightly investor check, polled by the page


def _invest_cli(module: str, *args: str) -> tuple[bool, str]:
    """Run an investor CLI in its own process: same code path as the scheduled task, no shared stdout."""
    r = subprocess.run([sys.executable, "-m", f"nse_agent.{module}", *args], cwd=ROOT, capture_output=True, text=True)
    return r.returncode == 0, ((r.stdout or "") + (r.stderr or "")).strip()


def _run_invest_check(args: list[str]) -> None:
    """Background thread: holds _JOB_LOCK (taken by the caller) until the check ends."""
    try:
        ok, out = _invest_cli("invest_agent", "run", *args)
        _INVEST.update(state="done" if ok else "error", text=out[-6000:])
    except Exception as exc:
        _INVEST.update(state="error", text=str(exc)[:300])
    finally:
        _JOB_LOCK.release()


def _last_close(symbol: str) -> float | None:
    import pandas as pd
    for folder in ("daily_etf", "daily_all", "daily"):
        p = DATA_DIR / folder / f"{symbol}.csv"
        if p.exists():
            try:
                return float(pd.read_csv(p, usecols=["close"])["close"].dropna().iloc[-1])
            except (ValueError, IndexError, KeyError):
                continue
    return None


def _latest_text(pattern: str) -> str:
    files = sorted((ROOT / "output").glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1].read_text(encoding="utf-8") if files else ""


def _invest_status() -> dict:
    from datetime import date
    from . import invest_agent as A
    from . import investor as I
    s = I.load_state()
    rows, total = [], float(s["cash"])
    for sym, h in s["holdings"].items():
        px = _last_close(sym) or h["avg_cost"]
        total += h["qty"] * px
        rows.append({"symbol": sym, "qty": h["qty"], "cost": h["avg_cost"], "price": px,
                     "value": h["qty"] * px, "pnl_pct": 100 * (px / h["avg_cost"] - 1)})
    flows = [(date.fromisoformat(f["date"]), f["amount"]) for f in s.get("flows", [])]
    bench_val = A.benchmark_value(flows, DATA_DIR) if flows else None
    due = A.next_due(s)
    return {"cash": s["cash"], "total": total, "put_in": sum(a for _, a in flows), "sip": s.get("sip", 0),
            "holdings": rows, "xirr": A.xirr(flows, total, date.today()) if flows else None,
            "bench_xirr": A.xirr(flows, bench_val, date.today()) if bench_val else None, "bench_value": bench_val,
            "last_check": s.get("last_check"), "next_due": str(due), "due": due <= date.today(),
            "last_review": s["last_review"], "review_due": A.review_due(s), "set_up": bool(flows),
            "job": dict(_INVEST), "plan": _latest_text("invest_plan_*.md"), "review": _latest_text("invest_review_*.md")}


def _invest_action(route: str, payload: dict) -> dict:
    if _INVEST["state"] == "running":
        raise ValueError("The fortnightly check is running; wait for it to finish.")
    def pos(key: str) -> float:
        value = float(payload.get(key, 0))
        if not value > 0:                                   # also rejects NaN
            raise ValueError(f"{key} must be above zero")
        return value

    if route == "/api/invest/deposit":
        ok, out = _invest_cli("invest_agent", "deposit", str(pos("amount")))
    elif route == "/api/invest/record":
        side, sym = payload.get("side"), str(payload.get("symbol", "")).upper()
        if side not in ("buy", "sell") or not re.fullmatch(r"[A-Z0-9&-]{1,20}", sym):
            raise ValueError("Side must be buy or sell and the symbol must look like RELIANCE or M&M")
        ok, out = _invest_cli("investor", "record", side, sym, str(pos("qty")), str(pos("price")))
    else:  # /api/invest/sell-check
        sym = str(payload.get("symbol", "")).upper()
        if not re.fullmatch(r"[A-Z0-9&-]{1,20}", sym):
            raise ValueError("Enter a symbol like RELIANCE")
        extra = ["--override", str(payload["override"])[:200]] if payload.get("override") else []
        ok, out = _invest_cli("investor", "sell-check", sym, *extra)
    if not ok:
        raise ValueError(out[-400:] or "Command failed")
    return {"message": out}


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NSE Paper Agent</title><style>
:root{color-scheme:dark;--bg:#0b1116;--panel:#121c23;--line:#263640;--muted:#99acb5;--text:#e8f0f2;--green:#54dbad;--amber:#f5bd5a;--red:#ff7280;--blue:#7bc7ff}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 80% -10%,#18313c 0,transparent 42%),var(--bg);color:var(--text);font:15px/1.5 Segoe UI,system-ui,sans-serif}main{max-width:1120px;margin:0 auto;padding:34px 22px 70px}header{display:flex;justify-content:space-between;align-items:center;gap:20px;margin-bottom:26px}.eyebrow{color:var(--green);font-size:12px;letter-spacing:.14em;text-transform:uppercase;font-weight:700}h1{font-size:32px;line-height:1.1;margin:5px 0}p{color:var(--muted);margin:7px 0}.badge{border:1px solid #286047;background:#10271f;color:var(--green);padding:7px 11px;border-radius:999px;font-size:12px;font-weight:700;white-space:nowrap}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:20px 0}.card,.panel{background:linear-gradient(145deg,#14212a,#10181e);border:1px solid var(--line);border-radius:14px;padding:18px}.label{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.09em}.value{font-size:25px;font-weight:700;margin-top:5px}.layout{display:grid;grid-template-columns:1fr 1fr;gap:14px}.panel h2{font-size:17px;margin:0 0 5px}.drop{margin:14px 0;border:1px dashed #3b5967;border-radius:10px;padding:20px;text-align:center;background:#0c151b}.drop input{max-width:100%;color:var(--muted)}button{border:0;border-radius:9px;background:var(--green);color:#062119;padding:11px 16px;font-weight:800;cursor:pointer}button.secondary{background:#233540;color:var(--text);border:1px solid #39505d}button:disabled{opacity:.45;cursor:not-allowed}.row{display:flex;gap:9px;align-items:center;flex-wrap:wrap;margin-top:13px}.hint{font-size:12px;color:var(--muted)}.status{padding:10px 12px;background:#0d151a;border:1px solid var(--line);border-radius:9px;margin-top:12px;white-space:pre-wrap;overflow-wrap:anywhere}.tablewrap{overflow:auto;margin-top:10px}table{border-collapse:collapse;width:100%;min-width:700px}th,td{text-align:left;padding:10px;border-bottom:1px solid var(--line)}th{color:var(--muted);font-size:12px;text-transform:uppercase}td.num{text-align:right;font-variant-numeric:tabular-nums}.signal{font-weight:800}.BUY{color:var(--green)}.SELL{color:var(--red)}.WAIT{color:var(--muted)}.filelist{font-size:13px;color:var(--muted);max-height:190px;overflow:auto}.file{display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid #1c2b33}textarea{width:100%;min-height:170px;background:#0b1318;color:var(--text);border:1px solid var(--line);border-radius:9px;padding:11px;font:12px/1.5 ui-monospace,monospace}.wide{grid-column:1/-1}.warning{color:var(--amber)}.footer{margin-top:20px;font-size:12px;color:var(--muted)}@media(max-width:900px){.grid{grid-template-columns:repeat(2,1fr)}}@media(max-width:760px){.grid{grid-template-columns:1fr}.layout{grid-template-columns:1fr}header{align-items:flex-start;flex-direction:column}h1{font-size:27px}}
</style></head><body><main>
<header><div><div class="eyebrow">Local research terminal · NSE</div><h1>Paper Trading Agent</h1><p>Three-timeframe scan · rule-based risk · no live orders</p></div><div class="badge">PAPER ONLY</div></header>
<section class="grid"><div class="card"><div class="label">Market data</div><div class="value" id="dataState">Checking…</div><div class="hint" id="dataHint"></div></div><div class="card"><div class="label">Latest scan</div><div class="value" id="planCount">—</div><div class="hint">approved paper plans · max 3 per scan</div></div><div class="card"><div class="label">Market mode</div><div class="value" id="mode">—</div><div class="hint" id="modeHint">NIFTY context is computed on scan</div></div><div class="card"><div class="label">Paper book</div><div class="value" id="paperBook">₹0 · 0 open</div><div class="hint" id="paperHint">realized net P&L · open positions</div></div></section>
<section class="panel" style="margin-bottom:14px" id="invest"><div class="row" style="justify-content:space-between;margin:0"><div><h2>ABHI Investor</h2><p>Check every 15 days: near-high momentum rotation (top 10 stocks), with sells and buys. Paper only. You place the order in your broker app, then record the fill here.</p></div><div class="badge" id="invBadge">—</div></div>
<div class="grid"><div class="card"><div class="label">Worth now</div><div class="value" id="invTotal">—</div><div class="hint" id="invCash"></div></div><div class="card"><div class="label">Put in</div><div class="value" id="invPutIn">—</div><div class="hint" id="invGain"></div></div><div class="card"><div class="label">Your return</div><div class="value" id="invXirr">—</div><div class="hint">annualised (XIRR)</div></div><div class="card"><div class="label">Same money in NIFTYBEES</div><div class="value" id="invBench">—</div><div class="hint" id="invBenchHint"></div></div></div>
<div class="row"><button id="invRun">Run check now</button><label class="hint" style="display:flex;gap:6px;align-items:center"><input type="checkbox" id="invFetch" checked> download fresh data first</label><span class="hint" id="invNext"></span></div>
<div id="invJob" class="status" style="display:none"></div>
<div class="tablewrap"><table><thead><tr><th>Holding</th><th>Qty</th><th>Avg cost</th><th>Price</th><th>Value</th><th>P&amp;L</th></tr></thead><tbody id="invHold"><tr><td colspan="6" class="hint">Loading…</td></tr></tbody></table></div>
<div class="layout" style="margin-top:14px"><div class="panel"><h2>Record a fill</h2><p>After you trade in your broker app.</p><div class="row"><select id="recSide" style="background:#0b1318;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:10px"><option value="buy">Buy</option><option value="sell">Sell</option></select><input id="recSym" placeholder="Symbol" style="width:110px;background:#0b1318;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:10px"><input id="recQty" type="number" min="0" step="any" placeholder="Qty" style="width:80px;background:#0b1318;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:10px"><input id="recPx" type="number" min="0" step="any" placeholder="Price" style="width:100px;background:#0b1318;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:10px"><button id="recGo">Record</button></div><div id="recOut" class="hint" style="margin-top:9px"></div></div>
<div class="panel"><h2>Add money · Can I sell?</h2><p>Extra deposit, or ask the panic guard before selling.</p><div class="row"><input id="depAmt" type="number" min="0" step="any" placeholder="Amount ₹" style="width:130px;background:#0b1318;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:10px"><button id="depGo">Deposit</button></div><div class="row"><input id="scSym" placeholder="Symbol" style="width:110px;background:#0b1318;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:10px"><input id="scWhy" placeholder="Reason (optional)" style="flex:1;min-width:130px;background:#0b1318;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:10px"><button id="scGo" class="secondary">Sell check</button></div><div id="depOut" class="hint" style="margin-top:9px"></div></div></div>
<div class="layout" style="margin-top:14px"><div class="panel"><h2>Latest buy plan</h2><div id="invPlan" class="status">—</div></div><div class="panel"><h2>Older review (previous logic, no longer used)</h2><div id="invReview" class="status">—</div></div></div></section>
<section class="panel" style="margin-bottom:14px"><div class="row" style="justify-content:space-between;margin:0"><div><h2>Kotak Neo market data</h2><p>Enter your API consumer key here to fetch candles. It is saved encrypted on this PC (readable only by this Windows user) so the dashboard reconnects by itself after a restart. Press Forget to delete it.</p></div><div class="badge" id="kotakBadge">DISCONNECTED</div></div><div class="row"><input id="kotakKey" type="password" autocomplete="off" placeholder="Kotak Neo consumer key" style="flex:1;min-width:240px;background:#0b1318;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:11px"><button id="kotakConnect">Connect data</button><button id="kotakSync" class="secondary" disabled>Fetch 60-day candles</button><button id="kotakDisconnect" class="secondary" disabled>Disconnect</button><button id="kotakForget" class="secondary">Forget saved key</button></div><div class="row"><label class="hint">Deep 15-minute history, days back <input id="histDays" type="number" value="1100" min="30" max="3700" style="width:90px;background:#0b1318;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:8px"></label><button id="histProbe" class="secondary" disabled>Check how far back Kotak goes</button><button id="histFetch" class="secondary" disabled>Fetch deep history</button></div><div id="histStatus" class="hint" style="margin-top:9px"></div><div id="kotakStatus" class="hint" style="margin-top:9px">Read-only historical data access. Optional dependency: `python -m pip install -r nse_agent/requirements-kotak.txt`.</div></section>
<section class="panel" style="margin-bottom:14px"><div class="row" style="justify-content:space-between;margin:0"><div><h2>Free market data (Yahoo Finance)</h2><p>No account needed. Downloads 15-minute candles (last ~60 days) and hourly candles (~2 years) for every stock in the universe, NIFTY, India VIX and sector indices. New candles are merged in, so history grows each day.</p></div></div><div class="row"><button id="yahooSync">Fetch free data</button><button id="yahooFast" class="secondary">Quick refresh (15m only)</button><label class="hint" style="display:flex;gap:6px;align-items:center"><input type="checkbox" id="autoScan"> Auto: refresh + scan every 15 min during market hours</label></div><div id="yahooStatus" class="hint" style="margin-top:9px">Yahoo data can be a few minutes late. Fine for paper trading; use Kotak for live.</div></section><section class="panel" style="margin-bottom:14px"><div class="row" style="justify-content:space-between;margin:0"><div><h2>Backtest (Section 1 chart engine)</h2><p>Replays every 15-minute candle with all money rules and real charges. Compare tests each layer on and off.</p></div></div><div class="row"><button id="btRun">Run backtest</button><button id="btCompare" class="secondary">Compare layers on/off</button></div><div id="btOut" class="status">Not run yet.</div></section><section class="layout"><div class="panel"><h2>1 · Load your candle files</h2><p>Upload CSVs with date, open, high, low, close, volume. Use 15-minute NSE candles.</p><div class="drop"><input id="files" type="file" accept=".csv,.json" multiple></div><div class="row"><button id="upload">Upload selected files</button><button class="secondary" id="refresh">Refresh status</button></div><div class="hint" style="margin-top:12px">Required: NIFTY.csv, one file per stock, each mapped sector index (e.g. NIFTYIT_SECTOR.csv), universe.json and news.json for candidate news review.</div><div id="fileList" class="filelist" style="margin-top:12px"></div></div>
<div class="panel"><h2>2 · Universe and eligibility</h2><p>Map each stock to a sector. Mark ASM/GSM, T2T, circuit lock, and intraday eligibility daily.</p><textarea id="universe" spellcheck="false"></textarea><div class="row"><button id="saveUniverse" class="secondary">Save universe mapping</button></div><div class="hint">Uses the example mapping when the file is first created. Data and configuration stay on this computer.</div></div>
<div class="panel wide"><div class="row" style="justify-content:space-between;margin-top:0"><div><h2>3 · Run a paper scan</h2><p>Requires sufficient history for warm-up and valid sector, news, and benchmark inputs.</p></div><button id="scan">Run scan</button></div><div id="scanStatus" class="status">Ready when required files are loaded.</div><div class="tablewrap"><table><thead><tr><th>Symbol</th><th>Side</th><th>Score</th><th>Entry ref</th><th>Qty</th><th>Stop</th><th>Target 1</th><th>Target 2</th></tr></thead><tbody id="plans"><tr><td colspan="8" class="hint">No scan run yet.</td></tr></tbody></table></div></div>
<div class="panel wide"><h2>Decision log</h2><p>Signals that fail a gate are listed with the reason. A plan is a research record, not a broker order.</p><div class="tablewrap"><table><thead><tr><th>Symbol</th><th>Reason</th></tr></thead><tbody id="rejects"><tr><td colspan="2" class="hint">No scan run yet.</td></tr></tbody></table></div></div></section>
<div class="footer">Risk controls are for paper evaluation. Feeds, fees, fill assumptions and news coverage must be validated before any live trading. This dashboard binds to 127.0.0.1 only.</div></main>
<script>
const $=id=>document.getElementById(id);let lastReport=null;
async function api(path,opts={}){const r=await fetch(path,opts);const d=await r.json();if(!r.ok)throw new Error(d.error||r.statusText);return d}
function esc(v){const d=document.createElement('div');d.textContent=v??'';return d.innerHTML}
async function status(){try{const d=await api('/api/status');$('dataState').textContent=d.ready?'READY':'NEEDS DATA';$('dataState').style.color=d.ready?'var(--green)':'var(--amber)';$('dataHint').textContent=`${d.csv_count} CSV files · ${d.market_data_dir}`;$('fileList').innerHTML=d.files.map(f=>`<div class="file"><span>${esc(f.name)}</span><span>${esc(f.rows)} rows</span></div>`).join('')||'<div class="hint">No files uploaded yet.</div>';if(d.universe)$('universe').value=JSON.stringify(d.universe,null,2);$('scan').disabled=!d.ready;$('paperBook').textContent=`₹${Number(d.paper?.realized_pnl||0).toFixed(0)} · ${d.paper?.open_positions||0} open`;$('paperHint').textContent=`${d.paper?.pending_orders||0} pending limits · net realized P&L`}catch(e){$('dataState').textContent='ERROR';$('dataHint').textContent=e.message}}
async function kotakStatus(){try{const d=await api('/api/kotak/status');$('kotakBadge').textContent=d.connected?'CONNECTED':'DISCONNECTED';$('kotakBadge').style.color=d.connected?'var(--green)':'var(--amber)';$('kotakSync').disabled=!d.connected;$('histProbe').disabled=!d.connected;$('histFetch').disabled=!d.connected;$('kotakDisconnect').disabled=!d.connected;if(!d.sdk_installed)$('kotakStatus').textContent='Kotak SDK not installed. Run: python -m pip install -r nse_agent/requirements-kotak.txt, then restart this app.';else if(d.connected)$('kotakStatus').textContent='Connected for read-only data requests.'+(d.key_saved?' Key is saved on this PC and reconnects by itself.':'')}catch(e){$('kotakStatus').textContent=e.message}}
$('refresh').onclick=status;
$('kotakConnect').onclick=async()=>{const key=$('kotakKey').value;if(!key)return $('kotakStatus').textContent='Enter the consumer key from Kotak Neo Trade API.';$('kotakStatus').textContent='Connecting…';try{const d=await api('/api/kotak/connect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({consumer_key:key})});$('kotakKey').value='';$('kotakStatus').textContent=d.message;await kotakStatus()}catch(e){$('kotakKey').value='';$('kotakStatus').textContent='Connection failed: '+e.message}};
$('kotakForget').onclick=async()=>{try{const d=await api('/api/kotak/forget',{method:'POST'});$('kotakStatus').textContent=d.message;await kotakStatus()}catch(e){$('kotakStatus').textContent=e.message}};
$('kotakDisconnect').onclick=async()=>{try{await api('/api/kotak/disconnect',{method:'POST'});$('kotakStatus').textContent='Disconnected.';await kotakStatus()}catch(e){$('kotakStatus').textContent=e.message}};
$('kotakSync').onclick=async()=>{ $('kotakSync').disabled=true;$('kotakStatus').textContent='Fetching recent completed 15-minute bars…';try{const d=await api('/api/kotak/sync',{method:'POST'});$('kotakStatus').textContent=`Updated ${d.updated.length} instruments; ${d.errors.length} errors. ${d.paused||''} ${d.errors.map(x=>x.symbol+': '+x.error).join(' · ')}`;await status()}catch(e){$('kotakStatus').textContent='Sync failed: '+e.message}finally{await kotakStatus()}};
async function histPoll(){try{const d=await api('/api/kotak/history/status');if(d.state==='running'){$('histStatus').textContent=`Fetching ${d.done}/${d.total} · ${d.text}`;setTimeout(histPoll,3000)}else if(d.state==='done'){const r=d.result;$('histStatus').textContent=`Done: ${r.fetched} symbols, ${r.failed.length} failed. Earliest candle ${r.earliest}.`;$('histFetch').disabled=false;await status()}else if(d.state==='error'){$('histStatus').textContent='Failed: '+d.result.error;$('histFetch').disabled=false}}catch(e){$('histStatus').textContent=e.message}}
$('histProbe').onclick=async()=>{$('histStatus').textContent='Checking with NIFTY…';try{const d=await api('/api/kotak/history',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({probe:true,days:+$('histDays').value})});$('histStatus').textContent=d.candles?`Kotak returned ${d.candles} ${d.instrument} candles from ${d.from} (${d.days_available} days). ${d.note||''}`:'Kotak returned no candles.'}catch(e){$('histStatus').textContent='Check failed: '+e.message}};
$('histFetch').onclick=async()=>{$('histFetch').disabled=true;try{await api('/api/kotak/history',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({days:+$('histDays').value})});histPoll()}catch(e){$('histStatus').textContent='Could not start: '+e.message;$('histFetch').disabled=false}};
$('upload').onclick=async()=>{const fs=[...$('files').files];if(!fs.length)return alert('Select one or more .csv files, plus universe.json/news.json when available.');const form=new FormData();fs.forEach(f=>form.append('files',f));$('scanStatus').textContent='Uploading and validating…';try{const d=await api('/api/upload',{method:'POST',body:form});$('scanStatus').textContent=d.message;await status()}catch(e){$('scanStatus').textContent='Upload failed: '+e.message}};
$('saveUniverse').onclick=async()=>{try{const universe=JSON.parse($('universe').value);const d=await api('/api/universe',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(universe)});$('scanStatus').textContent=d.message;await status()}catch(e){$('scanStatus').textContent='Universe save failed: '+e.message}};
$('scan').onclick=async()=>{ $('scan').disabled=true;$('scanStatus').textContent='Scanning… indicator warm-up can take a few seconds.';try{const d=await api('/api/scan',{method:'POST'});lastReport=d;$('planCount').textContent=d.plans.length;$('mode').textContent=d.market_mode;$('mode').style.color=d.market_mode==='GREEN'?'var(--green)':d.market_mode==='AMBER'?'var(--amber)':'var(--red)';$('modeHint').textContent=d.market_reason;$('scanStatus').textContent=`Completed ${d.completed_at}. Paper plans are journaled in SQLite.`;$('plans').innerHTML=d.plans.map(p=>`<tr><td>${esc(p.symbol)}</td><td class="signal ${esc(p.side)}">${esc(p.side)}</td><td class="num">${Number(p.score).toFixed(1)}</td><td class="num">${Number(p.entry).toFixed(2)}</td><td class="num">${esc(p.quantity)}</td><td class="num">${Number(p.stop).toFixed(2)}</td><td class="num">${Number(p.target_1).toFixed(2)}</td><td class="num">${Number(p.target_2).toFixed(2)}</td></tr>`).join('')||'<tr><td colspan="8" class="hint">No approved plan on this scan.</td></tr>';$('rejects').innerHTML=d.rejected.map(x=>`<tr><td>${esc(x.symbol)}</td><td>${esc(x.reason)}</td></tr>`).join('')||'<tr><td colspan="2" class="hint">No rejected symbols.</td></tr>'}catch(e){$('scanStatus').textContent='Scan failed closed: '+e.message}finally{await status()}};

async function yahoo(fast){$('yahooSync').disabled=$('yahooFast').disabled=true;$('yahooStatus').textContent=fast?'Refreshing 15-minute candles…':'Downloading… this takes 1-3 minutes.';try{const d=await api('/api/yahoo/sync',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({fast})});$('yahooStatus').textContent=`Updated ${d.updated.length} instruments; ${d.errors.length} problems. ${d.errors.map(x=>x.symbol+': '+x.error).join(' · ')}`;await status()}catch(e){$('yahooStatus').textContent='Download failed: '+e.message}finally{$('yahooSync').disabled=$('yahooFast').disabled=false}}
$('yahooSync').onclick=()=>yahoo(false);$('yahooFast').onclick=()=>yahoo(true);
function fmt(o){return Object.entries(o).map(([k,v])=>`${k}: ${typeof v==='object'&&v!==null?JSON.stringify(v):v}`).join('\n')}
$('btRun').onclick=async()=>{$('btRun').disabled=$('btCompare').disabled=true;$('btOut').textContent='Running… about a minute.';try{const d=await api('/api/backtest',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({compare:false})});$('btOut').textContent=fmt(d)+'\n\nFull trade list and every signal are saved in the output folder.'}catch(e){$('btOut').textContent='Backtest failed: '+e.message}finally{$('btRun').disabled=$('btCompare').disabled=false}};
$('btCompare').onclick=async()=>{$('btRun').disabled=$('btCompare').disabled=true;$('btOut').textContent='Running 7 variants… a few minutes.';try{const d=await api('/api/backtest',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({compare:true})});$('btOut').innerHTML='<div class="tablewrap"><table><thead><tr>'+Object.keys(d.rows[0]).map(k=>`<th>${esc(k)}</th>`).join('')+'</tr></thead><tbody>'+d.rows.map(r=>'<tr>'+Object.values(r).map(v=>`<td>${esc(v)}</td>`).join('')+'</tr>').join('')+'</tbody></table></div>'}catch(e){$('btOut').textContent='Compare failed: '+e.message}finally{$('btRun').disabled=$('btCompare').disabled=false}};
let autoTimer=null;function inMarket(){const n=new Date(new Date().toLocaleString('en-US',{timeZone:'Asia/Kolkata'}));const m=n.getHours()*60+n.getMinutes();return n.getDay()>0&&n.getDay()<6&&m>=556&&m<=935}
async function autoTick(){if(!$('autoScan').checked||!inMarket())return;await yahoo(true);$('scan').disabled=false;$('scan').click()}
function scheduleAuto(){clearTimeout(autoTimer);if(!$('autoScan').checked)return;const now=Date.now();const q=15*60*1000;const next=Math.ceil((now-60000)/q)*q+60000;autoTimer=setTimeout(async()=>{await autoTick();scheduleAuto()},Math.max(next-now,5000))}
$('autoScan').onchange=scheduleAuto;
const inr=v=>'₹'+Number(v).toLocaleString('en-IN',{maximumFractionDigits:0});const pc=v=>v==null?'n/a':(v*100).toFixed(1)+'%/yr';
let invTimer=null;
async function invStatus(){try{const d=await api('/api/invest/status');
if(!d.set_up){$('invBadge').textContent='NOT SET UP';$('invHold').innerHTML='<tr><td colspan="6" class="hint">Run: python -m nse_agent.invest_agent setup --cash 60000 --sip 5000</td></tr>';return}
$('invBadge').textContent=d.job.state==='running'?'RUNNING':d.due?'CHECK DUE':'UP TO DATE';$('invBadge').style.color=d.due?'var(--amber)':'var(--green)';
$('invTotal').textContent=inr(d.total);$('invCash').textContent='cash '+inr(d.cash);$('invPutIn').textContent=inr(d.put_in);$('invGain').textContent='gain '+inr(d.total-d.put_in)+' · SIP '+inr(d.sip)+' per check';
$('invXirr').textContent=pc(d.xirr);$('invBench').textContent=pc(d.bench_xirr);$('invBenchHint').textContent=d.bench_value?'would be '+inr(d.bench_value):'';
$('invNext').textContent=`Last check ${d.last_check||'never'} · next due ${d.next_due} · quarterly review ${d.review_due?'due':'not due'}`;
$('invHold').innerHTML=d.holdings.map(h=>`<tr><td>${esc(h.symbol)}</td><td class="num">${esc(h.qty)}</td><td class="num">${h.cost.toFixed(2)}</td><td class="num">${h.price.toFixed(2)}</td><td class="num">${inr(h.value)}</td><td class="num ${h.pnl_pct>=0?'BUY':'SELL'}">${h.pnl_pct.toFixed(1)}%</td></tr>`).join('')||'<tr><td colspan="6" class="hint">No holdings yet. Run the check, place the orders, then record the fills.</td></tr>';
$('invPlan').textContent=d.plan||'No plan yet.';$('invReview').textContent=d.review||'No review yet.';
const j=d.job;$('invJob').style.display=j.state==='idle'?'none':'block';$('invJob').textContent=j.state==='running'?'Check running: refreshing data and building the plan. This takes a few minutes.':(j.state==='error'?'Check failed:\n':'Check finished.\n')+j.text;
$('invRun').disabled=j.state==='running';clearTimeout(invTimer);if(j.state==='running')invTimer=setTimeout(invStatus,4000)}catch(e){$('invBadge').textContent='ERROR';$('invNext').textContent=e.message}}
async function invPost(path,body,out){out.textContent='Working…';try{const d=await api(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});out.textContent=d.message;await invStatus()}catch(e){out.textContent=e.message}}
$('invRun').onclick=async()=>{try{await api('/api/invest/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({force:true,fetch:$('invFetch').checked})});await invStatus()}catch(e){$('invJob').style.display='block';$('invJob').textContent=e.message}};
$('recGo').onclick=()=>invPost('/api/invest/record',{side:$('recSide').value,symbol:$('recSym').value,qty:$('recQty').value,price:$('recPx').value},$('recOut'));
$('depGo').onclick=()=>invPost('/api/invest/deposit',{amount:$('depAmt').value},$('depOut'));
$('scGo').onclick=()=>invPost('/api/invest/sell-check',{symbol:$('scSym').value,override:$('scWhy').value},$('depOut'));
status();kotakStatus();invStatus();
</script></body></html>'''


_SESSIONS: dict[str, float] = {}
_REFRESH_TOKENS: dict[str, float] = {}
_SESSIONS_LOCK = threading.Lock()
_LOGIN_FAILS: dict[str, list[float]] = {}
SESSION_TTL_SECONDS = 15 * 60
REFRESH_TTL_SECONDS = 7 * 24 * 3600

_LOGIN_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ABHI Trading Console · Secure Sign In</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;min-height:100vh;display:grid;place-items:center;background:radial-gradient(circle at 50% 45%,#15120d 0%,#07080b 55%,#020305 100%);color:#f1ebe2;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;overflow:hidden;perspective:1200px}
  .glow{position:fixed;width:540px;height:540px;border-radius:50%;background:radial-gradient(circle,rgba(205,165,117,.14),transparent 68%);pointer-events:none;animation:glowIn 1.8s ease-out forwards}
  @keyframes glowIn{from{opacity:0;transform:scale(.7)}to{opacity:1;transform:scale(1)}}
  .vault{width:min(480px,94vw);display:flex;flex-direction:column;align-items:center;position:relative;z-index:2;transform-style:preserve-3d}
  .crest-top{width:min(520px,92vw);height:auto;opacity:0;animation:topOpen 1.4s cubic-bezier(.22,1,.36,1) forwards;will-change:transform,opacity;backface-visibility:hidden}
  .crest-bot{width:min(300px,64vw);height:auto;opacity:0;animation:botOpen 1.4s cubic-bezier(.22,1,.36,1) forwards;will-change:transform,opacity;backface-visibility:hidden}
  @keyframes topOpen{
    0%{opacity:0;transform:translate3d(0,118px,0) scale(.86)}
    32%{opacity:1;transform:translate3d(0,118px,0) scale(1)}
    100%{opacity:1;transform:translate3d(0,0,0) scale(1)}
  }
  @keyframes botOpen{
    0%{opacity:0;transform:translate3d(0,-118px,0) scale(.86)}
    32%{opacity:1;transform:translate3d(0,-118px,0) scale(1)}
    100%{opacity:1;transform:translate3d(0,0,0) scale(1)}
  }
  .core{width:min(390px,90vw);margin:14px 0;opacity:0;transform-origin:center;animation:cardOpen .7s .75s cubic-bezier(.22,1,.36,1) forwards;will-change:transform,opacity;backface-visibility:hidden}
  @keyframes cardOpen{
    0%{opacity:0;transform:translate3d(0,14px,0) scale(.95)}
    100%{opacity:1;transform:translate3d(0,0,0) scale(1)}
  }
  body.leaving .core{animation:cardClose .28s ease-out forwards}
  body.leaving .crest-top{animation:topClose .82s .05s cubic-bezier(.22,1,.36,1) forwards}
  body.leaving .crest-bot{animation:botClose .68s .18s cubic-bezier(.22,1,.36,1) forwards}
  @keyframes cardClose{to{opacity:0;transform:translate3d(0,0,0) scale(.94)}}
  @keyframes topClose{
    0%{opacity:1;transform:translate3d(0,0,0) scale(1)}
    55%{opacity:1;transform:translate3d(0,24px,0) scale(1.52)}
    100%{opacity:0;transform:translate3d(0,8px,0) scale(1.88)}
  }
  @keyframes botClose{
    0%{opacity:1;transform:translate3d(0,0,0) scale(1)}
    100%{opacity:0;transform:translate3d(0,190px,0) scale(.96)}
  }
  .banner{background:linear-gradient(135deg,rgba(205,165,117,.14),rgba(17,20,28,.94));border:1px solid rgba(205,165,117,.35);border-radius:10px;padding:11px 14px;margin-bottom:10px;display:flex;align-items:center;gap:10px}
  .dot{width:8px;height:8px;border-radius:50%;background:#cda575;flex-shrink:0}
  .banner b{display:block;font-size:13px;letter-spacing:.03em;color:#f8f3eb}.banner span{font-size:11.5px;color:#b8aa96}
  .card{background:rgba(12,14,20,.96);border:1px solid rgba(205,165,117,.28);border-radius:12px;padding:22px;box-shadow:0 24px 60px rgba(0,0,0,.75)}
  h1{margin:0 0 4px;font-size:18px;font-weight:600;letter-spacing:.02em;color:#f8f3eb}
  .sub{margin:0 0 16px;color:#9c8f7d;font-size:12.5px}
  .idle-msg{display:none;background:rgba(245,158,11,.12);border:1px solid rgba(245,158,11,.35);color:#fbbf24;border-radius:8px;padding:8px 10px;font-size:12px;margin-bottom:12px}
  .fld{position:relative;margin-bottom:13px}
  input{width:100%;padding:11px 40px 11px 13px;border-radius:8px;border:1px solid rgba(205,165,117,.28);background:#07080c;color:#f8f3eb;font-size:13.5px;outline:none;transition:border-color .2s,box-shadow .2s}
  input:focus{border-color:#cda575;box-shadow:0 0 0 3px rgba(205,165,117,.16)}
  .eye{position:absolute;right:10px;top:50%;transform:translateY(-50%);background:none;border:0;color:#9c8f7d;cursor:pointer;font-size:14px;padding:4px}
  button.go{width:100%;padding:11px 14px;border:0;border-radius:8px;background:linear-gradient(135deg,#dfbe94,#b88c58);color:#140e06;font-weight:700;font-size:13.5px;letter-spacing:.03em;cursor:pointer;transition:filter .2s,transform .12s}
  button.go:hover{filter:brightness(1.08)}button.go:active{transform:scale(.99)}
  .err{color:#f87171;font-size:12.5px;margin-top:9px;min-height:18px}
  .meta{margin-top:12px;padding-top:10px;border-top:1px solid rgba(205,165,117,.14);display:flex;justify-content:space-between;font-size:11px;color:#8a7d6c}
</style></head>
<body>
<div class="glow"></div>
<div class="vault">
  <img class="crest-top" src="/assets/eagle.png" alt="ABHI Eagle Crest">
  <div class="core">
    <div class="banner"><span class="dot"></span><div><b>ABHI Trading Console</b><span>Welcome back &middot; FIRE Desk</span></div></div>
    <form class="card" id="f">
      <h1>Sign In</h1>
      <p class="sub">Enter your access password to unlock the console.</p>
      <div class="idle-msg" id="idle">Session locked after 5 minutes of inactivity.</div>
      <div class="fld">
        <input id="tok" type="password" autocomplete="current-password" placeholder="Access password" required autofocus>
        <button type="button" class="eye" id="eye" title="Show/Hide">&#128065;</button>
      </div>
      <button type="submit" class="go">Unlock Console</button>
      <div class="err" id="err"></div>
      <div class="meta"><span>Protected Session</span><span>Authorized Access Only</span></div>
    </form>
  </div>
  <img class="crest-bot" src="/assets/crest_bottom.png" alt="">
</div>
<script>
if(new URLSearchParams(location.search).get('reason')==='idle'){document.getElementById('idle').style.display='block';}
document.getElementById('eye').onclick=()=>{const t=document.getElementById('tok');t.type=t.type==='password'?'text':'password';};
document.getElementById('f').onsubmit=async(e)=>{
  e.preventDefault();const err=document.getElementById('err');err.textContent='';
  try{
    const r=await fetch('/api/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({token:document.getElementById('tok').value})});
    const d=await r.json();if(!r.ok)throw new Error(d.error||'Sign-in failed');
    document.body.classList.add('leaving');
    setTimeout(()=>location.replace('/'),890);
  }catch(ex){err.textContent=ex.message;}
};
</script></body></html>"""


def _configured_secret() -> str:
    import os
    env_sec = (os.environ.get("NSE_AGENT_AUTH_TOKEN") or os.environ.get("NSE_AGENT_PASSWORD") or "").strip()
    if env_sec:
        return env_sec
    try:
        from . import secret_store
        return (secret_store.load_auth_secret() or "").strip()
    except Exception:
        return ""


def _new_session() -> tuple[str, str]:
    import secrets
    import time
    sid = secrets.token_urlsafe(32)
    rtok = secrets.token_urlsafe(32)
    now = time.time()
    with _SESSIONS_LOCK:
        for k, exp in list(_SESSIONS.items()):
            if exp <= now:
                _SESSIONS.pop(k, None)
        for k, exp in list(_REFRESH_TOKENS.items()):
            if exp <= now:
                _REFRESH_TOKENS.pop(k, None)
        _SESSIONS[sid] = now + SESSION_TTL_SECONDS
        _REFRESH_TOKENS[rtok] = now + REFRESH_TTL_SECONDS
    return sid, rtok


def _rotate_refresh(rtok: str) -> tuple[str, str] | None:
    import time
    if not rtok:
        return None
    now = time.time()
    with _SESSIONS_LOCK:
        exp = _REFRESH_TOKENS.pop(rtok, None)
        if exp is None or exp <= now:
            return None
    return _new_session()


def _valid_session(sid: str) -> bool:
    import time
    if not sid:
        return False
    now = time.time()
    with _SESSIONS_LOCK:
        exp = _SESSIONS.get(sid)
        if exp is None:
            return False
        if exp <= now:
            _SESSIONS.pop(sid, None)
            return False
        return True


def _drop_session(sid: str, rtok: str = "") -> None:
    with _SESSIONS_LOCK:
        if sid:
            _SESSIONS.pop(sid, None)
        if rtok:
            _REFRESH_TOKENS.pop(rtok, None)


def _parts(content_type: str, body: bytes):
    match = re.search(r"boundary=(?:\"([^\"]+)\"|([^;]+))", content_type)
    if not match:
        raise ValueError("Expected multipart/form-data upload")
    boundary = (match.group(1) or match.group(2)).encode()
    for part in body.split(b"--" + boundary):
        part = part.strip(b"\r\n-")
        if not part or b"\r\n\r\n" not in part:
            continue
        headers, data = part.split(b"\r\n\r\n", 1)
        disp = re.search(rb'filename="([^"]+)"', headers)
        if disp:
            yield Path(disp.group(1).decode("utf-8", "replace")).name, data.rstrip(b"\r\n")


class Handler(BaseHTTPRequestHandler):
    server_version = "NSEPaperAgent/1.0"

    def log_message(self, fmt, *args):
        print(f"[{self.log_date_time_string()}] {self.address_string()} {fmt % args}")

    def _security_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=()")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'")
        if (self.headers.get("X-Forwarded-Proto") or "").lower() == "https":
            self.send_header("Strict-Transport-Security", "max-age=31536000; includeSubDomains")

    def _set_auth_cookies(self, sid: str, rtok: str):
        secure = "; Secure" if (self.headers.get("X-Forwarded-Proto") or "").lower() == "https" else ""
        self.send_header("Set-Cookie", f"nse_session={sid}; HttpOnly; SameSite=Strict; Path=/; Max-Age={SESSION_TTL_SECONDS}{secure}")
        self.send_header("Set-Cookie", f"nse_refresh={rtok}; HttpOnly; SameSite=Strict; Path=/api/auth/refresh; Max-Age={REFRESH_TTL_SECONDS}{secure}")

    def _clear_auth_cookies(self):
        self.send_header("Set-Cookie", "nse_session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0")
        self.send_header("Set-Cookie", "nse_refresh=; HttpOnly; SameSite=Strict; Path=/api/auth/refresh; Max-Age=0")

    def _json(self, obj, status=200):
        data = json.dumps(obj, default=str).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self._security_headers()
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0 or length > MAX_UPLOAD_BYTES:
            raise ValueError("Invalid Content-Length (must be 0..100 MB)")
        return self.rfile.read(length)

    def _cookie(self, name: str) -> str:
        from http.cookies import SimpleCookie
        raw = self.headers.get("Cookie") or ""
        if not raw:
            return ""
        c = SimpleCookie()
        try:
            c.load(raw)
        except Exception:
            return ""
        m = c.get(name)
        return m.value if m else ""

    def _session_cookie(self) -> str:
        return self._cookie("nse_session")

    def _authorized(self):
        import hmac
        token = _configured_secret()
        if not token:
            return True
        if _valid_session(self._session_cookie()):
            return True
        auth = (self.headers.get("Authorization") or "").strip()
        provided = auth[7:].strip() if auth.lower().startswith("bearer ") else (self.headers.get("X-Auth-Token") or "").strip()
        return bool(provided) and hmac.compare_digest(provided, token)

    def _local_post(self):
        host = (self.headers.get("Host") or "").strip()
        if not host or "@" in host:
            return False
        origin = self.headers.get("Origin")
        if _configured_secret():
            if origin is None:
                return True
            parsed = urlparse(origin.strip())
            return parsed.scheme in ("http", "https") and parsed.netloc.lower() == host.lower()
        host_name = host.split(":", 1)[0].lower()
        if host_name not in ("127.0.0.1", "localhost"):
            return False
        if origin is None:
            return True
        parsed = urlparse(origin.strip())
        return parsed.scheme in ("http", "https") and (parsed.hostname or "").lower() in ("127.0.0.1", "localhost")

    def do_GET(self):
        route = urlparse(self.path).path
        asset_files = {
            "/assets/crest_top.png": ("crest_top.png", "image/png"),
            "/assets/crest_bottom.png": ("crest_bottom.png", "image/png"),
            "/assets/eagle.png": ("eagle_login.png", "image/png"),
            "/assets/eagle.jpg": ("eagle_login.jpg", "image/jpeg"),
            "/assets/eagle_body.png": ("eagle_body.png", "image/png"),
            "/assets/eagle_wing_l.png": ("eagle_wing_l.png", "image/png"),
            "/assets/eagle_wing_r.png": ("eagle_wing_r.png", "image/png"),
        }
        if route in asset_files:
            fname, ctype = asset_files[route]
            img_p = Path(__file__).with_name(fname)
            if not img_p.exists():
                self._json({"error": "Not found"}, 404)
                return
            data = img_p.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "public, max-age=86400")
            self._security_headers()
            self.end_headers()
            self.wfile.write(data)
            return
        if route == "/login":
            data = _LOGIN_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self._security_headers()
            self.end_headers()
            self.wfile.write(data)
            return
        if route == "/api/auth/status":
            self._json({"locked": bool(_configured_secret()), "authenticated": self._authorized()})
            return
        if route.startswith("/api/") and not self._authorized():
            self._json({"error": "Unauthorized"}, 401)
            return
        if route in ("/", "/console", "/classic") and _configured_secret() and not self._authorized():
            self.send_response(302)
            self.send_header("Location", "/login")
            self.send_header("Cache-Control", "no-store")
            self._security_headers()
            self.end_headers()
            return
        if route == "/api/live":
            from . import console_data
            cached = (console_data._CACHE.get("data") or {}).get("intraday") or {}
            payload = console_data.live(float(cached.get("plan_cap") or 60_000.0))
            payload["lots_live"] = _live_options_mark()
            payload["swing_live"] = _live_swing_mark()
            self._json(payload)
            return
        if route == "/api/console":
            from . import console_data
            self._json(console_data.snapshot())
            return
        if route == "/api/capital":
            from . import console_data
            self._json(console_data.load_capital())
            return
        if route in ("/", "/console", "/classic"):
            console = Path(__file__).with_name("console.html")
            data = (console.read_text(encoding="utf-8") if (route != "/classic" and console.exists()) else PAGE).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self._security_headers()
            self.end_headers()
            self.wfile.write(data)
            return
        if route == "/api/status":
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            files = []
            for p in sorted(DATA_DIR.iterdir()):
                if p.suffix.lower() != ".csv":
                    continue
                try:
                    df = load_ohlcv(p)
                    files.append({"name": p.name, "rows": len(df)})
                except Exception as exc:
                    files.append({"name": p.name, "rows": f"invalid: {exc}"})
            universe = None
            if UNIVERSE_FILE.exists():
                try:
                    universe = json.loads(UNIVERSE_FILE.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    pass
            paper = {"realized_pnl": 0, "open_positions": 0, "pending_orders": 0}
            if DB_FILE.exists():
                try:
                    with sqlite3.connect(DB_FILE) as db:
                        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                        if "paper_positions" in tables:
                            paper["realized_pnl"] = db.execute("SELECT COALESCE(SUM(realized_pnl),0) FROM paper_positions").fetchone()[0]
                            paper["open_positions"] = db.execute("SELECT count(*) FROM paper_positions WHERE status='OPEN'").fetchone()[0]
                        if "paper_orders" in tables:
                            paper["pending_orders"] = db.execute("SELECT count(*) FROM paper_orders WHERE status='PENDING'").fetchone()[0]
                except sqlite3.Error:
                    pass
            names = {Path(x["name"]).stem.upper() for x in files}
            ready = "NIFTY" in names and UNIVERSE_FILE.exists() and len(names) >= 3
            self._json({"ready": ready, "files": files, "csv_count": len(files),
                        "market_data_dir": str(DATA_DIR), "universe": universe,
                        "state_db": str(DB_FILE), "paper": paper})
            return
        if route == "/api/invest/status":
            self._json(_invest_status())
            return
        if route == "/api/kotak/status":
            import importlib.util
            with _KOTAK_LOCK:
                connected = _KOTAK_CLIENT is not None
            from . import secret_store
            self._json({"connected": connected, "sdk_installed": importlib.util.find_spec("neo_api_client") is not None, "key_saved": secret_store.has_key()})
            return
        if route == "/api/kotak/history/status":
            self._json(dict(_HISTORY))
            return
        if route == "/api/prices":
            # Real NSE prices (live Kotak quotes if active, else real last-close)
            has_live = bool(_live_kotak_quotes())
            self._json({"prices": _tick_prices(_PRIORITY_SYMS), "simulated": False, "live": has_live})
            return
        if route == "/api/prices/all":
            # Full ticker strip for the marquee (real prices, no random jitter)
            has_live = bool(_live_kotak_quotes())
            self._json({"prices": _tick_prices_all(), "simulated": False, "live": has_live})
            return
        self._json({"error": "Not found"}, 404)

    def do_POST(self):
        global _KOTAK_CLIENT
        route = urlparse(self.path).path
        if not self._local_post():
            self._json({"error": "Requests must originate from this app"}, 403)
            return
        if route == "/api/auth/login":
            import hmac
            import time
            ip = self.client_address[0] if self.client_address else "unknown"
            now = time.time()
            fails = [t for t in _LOGIN_FAILS.get(ip, []) if now - t < 60.0]
            _LOGIN_FAILS[ip] = fails
            if len(fails) >= 5:
                self._json({"error": "Too many failed attempts. Wait 60 seconds."}, 429)
                return
            secret = _configured_secret()
            if not secret:
                self._json({"ok": True, "auth_enabled": False})
                return
            try:
                payload = json.loads(self._body().decode("utf-8") or "{}")
            except Exception:
                self._json({"error": "Invalid JSON"}, 400)
                return
            provided = str(payload.get("token") or payload.get("password") or "").strip()
            if not provided or not hmac.compare_digest(provided, secret):
                fails.append(now)
                _LOGIN_FAILS[ip] = fails
                self._json({"error": "Invalid credentials"}, 401)
                return
            _LOGIN_FAILS.pop(ip, None)
            sid, rtok = _new_session()
            data = json.dumps({"ok": True}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self._set_auth_cookies(sid, rtok)
            self._security_headers()
            self.end_headers()
            self.wfile.write(data)
            return
        if route == "/api/auth/refresh":
            self._body()
            if not _configured_secret():
                self._json({"ok": True, "auth_enabled": False})
                return
            rotated = _rotate_refresh(self._cookie("nse_refresh"))
            if not rotated:
                self._json({"error": "Invalid or expired refresh token"}, 401)
                return
            sid, rtok = rotated
            data = json.dumps({"ok": True}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self._set_auth_cookies(sid, rtok)
            self._security_headers()
            self.end_headers()
            self.wfile.write(data)
            return
        if route == "/api/auth/logout":
            self._body()
            _drop_session(self._session_cookie(), self._cookie("nse_refresh"))
            data = json.dumps({"ok": True}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self._clear_auth_cookies()
            self._security_headers()
            self.end_headers()
            self.wfile.write(data)
            return
        if route == "/api/auth/setup":
            if _configured_secret() and not self._authorized():
                self._json({"error": "Unauthorized"}, 401)
                return
            payload = json.loads(self._body().decode("utf-8") or "{}")
            pw = str(payload.get("password") or payload.get("token") or "").strip()
            if len(pw) < 6:
                self._json({"error": "Password must be at least 6 characters"}, 400)
                return
            from . import secret_store
            secret_store.save_auth_secret(pw)
            sid, rtok = _new_session()
            data = json.dumps({"ok": True, "locked": True}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self._set_auth_cookies(sid, rtok)
            self._security_headers()
            self.end_headers()
            self.wfile.write(data)
            return
        if route == "/api/auth/disable":
            if not self._authorized():
                self._json({"error": "Unauthorized"}, 401)
                return
            self._body()
            from . import secret_store
            secret_store.forget_auth_secret()
            _drop_session(self._session_cookie(), self._cookie("nse_refresh"))
            data = json.dumps({"ok": True, "locked": False}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self._clear_auth_cookies()
            self._security_headers()
            self.end_headers()
            self.wfile.write(data)
            return
        if not self._authorized():
            self._json({"error": "Unauthorized"}, 401)
            return
        try:
            if route == "/api/kotak/connect":
                payload = json.loads(self._body().decode("utf-8"))
                import importlib
                from . import kotak_data
                importlib.reload(kotak_data)       # pick up fixes without restarting
                try:
                    client = kotak_data.create_data_client(str(payload.get("consumer_key", "")))
                    # One real read-only candle request: the SDK hides failures in its
                    # return value, so check_key inspects the reply and raises on errors.
                    connect_message = kotak_data.check_key(client)
                except RuntimeError as exc:
                    # strip anything that could echo the key back
                    msg = str(exc).replace(str(payload.get("consumer_key", "")).strip() or "<no-key>", "***")
                    self._json({"error": msg}, 400)
                    return
                except Exception:
                    # Never echo broker exceptions here; they can contain request
                    # details. The consumer key is intentionally not persisted.
                    self._json({"error": "Kotak connection failed. Check the consumer key and network, then retry."}, 400)
                    return
                with _KOTAK_LOCK:
                    _KOTAK_CLIENT = client
                try:                                   # remember the key (Windows-encrypted, this user only) so the dashboard reconnects by itself
                    from . import secret_store
                    secret_store.save_key(str(payload.get("consumer_key", "")))
                    connect_message += " Key saved on this PC; it will reconnect by itself."
                except Exception:
                    connect_message += " (Could not save the key; you will need to enter it again after a restart.)"
                try:                                   # live gap paper test: read-only quotes, simulated orders only
                    from . import kotak_recorder
                    connect_message += f" Gap recorder: {kotak_recorder.start_recorder(client)}."
                except Exception as exc:
                    connect_message += f" Gap recorder not started: {str(exc)[:80]}"
                self._json({"connected": True, "message": connect_message})
                return
            if route == "/api/kotak/forget":
                from . import secret_store
                removed = secret_store.forget_key()
                with _KOTAK_LOCK:
                    client, _KOTAK_CLIENT = _KOTAK_CLIENT, None
                if client is not None and hasattr(client, "logout"):
                    try:
                        client.logout()
                    except Exception:
                        pass
                self._json({"forgotten": removed, "message": "Saved key deleted and disconnected."})
                return
            if route == "/api/kotak/disconnect":
                with _KOTAK_LOCK:
                    client, _KOTAK_CLIENT = _KOTAK_CLIENT, None
                if client is not None and hasattr(client, "logout"):
                    try:
                        client.logout()
                    except Exception:
                        pass
                self._json({"connected": False})
                return
            if route == "/api/kotak/sync":
                with _KOTAK_LOCK:
                    client = _KOTAK_CLIENT
                if client is None:
                    raise ValueError("Connect Kotak first")
                if not UNIVERSE_FILE.exists():
                    raise ValueError("Create/save universe.json with instrument token mappings first")
                universe = json.loads(UNIVERSE_FILE.read_text(encoding="utf-8"))
                import importlib
                from . import kotak_data
                importlib.reload(kotak_data)       # pick up fixes without re-entering the key
                with _JOB_LOCK:
                    result = kotak_data.sync_configured_universe(client, universe, DATA_DIR)
                self._json(result)
                return
            if route == "/api/kotak/history":
                payload = json.loads(self._body().decode("utf-8") or "{}")
                days = max(30, min(int(payload.get("days", 1100)), 3700))
                with _KOTAK_LOCK:
                    client = _KOTAK_CLIENT
                if client is None:
                    raise ValueError("Connect Kotak first")
                universe = json.loads(UNIVERSE_FILE.read_text(encoding="utf-8"))
                import importlib
                from . import kotak_data, kotak_history
                importlib.reload(kotak_data)       # pick up fixes without losing the connection
                importlib.reload(kotak_history)
                if payload.get("probe"):
                    if not _JOB_LOCK.acquire(blocking=False):
                        raise ValueError("Another job is running; wait for it to finish")
                    try:
                        probe = kotak_history.probe_depth(client, universe, days)
                    finally:
                        _JOB_LOCK.release()
                    df = probe["df"]
                    span = (df.index.max() - df.index.min()).days if len(df) else 0
                    self._json({"candles": int(len(df)), "from": str(df.index.min()) if len(df) else None,
                                "days_available": span, "instrument": probe["instrument"], "note": probe["note"]})
                    return
                if not _JOB_LOCK.acquire(blocking=False):
                    raise ValueError("Another job is running; wait for it to finish")
                _HISTORY.update(state="running", done=0, total=0, text="starting", result=None)
                threading.Thread(target=_run_history, args=(client, universe, days), daemon=True).start()
                self._json({"started": True, "days": days})
                return
            if route == "/api/upload":
                body = self._body()
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                saved, problems = [], []
                for name, content in _parts(self.headers.get("Content-Type", ""), body):
                    lower = name.lower()
                    if lower != "news.json" and lower != "universe.json" and not lower.endswith(".csv"):
                        problems.append(f"{name}: only .csv, news.json, and universe.json are accepted")
                        continue
                    target = UNIVERSE_FILE if lower == "universe.json" else DATA_DIR / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if lower.endswith(".csv"):
                        tmp = DATA_DIR / (name + ".uploading")
                        tmp.write_bytes(content)
                        try:
                            load_ohlcv(tmp)
                            tmp.replace(target)
                        except Exception as exc:
                            tmp.unlink(missing_ok=True)
                            problems.append(f"{name}: {exc}")
                            continue
                    else:
                        try:
                            parsed = json.loads(content.decode("utf-8"))
                            if lower == "universe.json" and not isinstance(parsed, dict):
                                raise ValueError("universe JSON must be an object")
                            if lower == "news.json" and not isinstance(parsed.get("items"), list):
                                raise ValueError("news JSON must have an items array")
                            target.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
                        except Exception as exc:
                            problems.append(f"{name}: invalid JSON ({exc})")
                            continue
                    saved.append(name)
                self._json({"saved": saved, "problems": problems,
                            "message": f"Saved {len(saved)} file(s)." + (" Issues: " + "; ".join(problems) if problems else "")})
                return
            if route == "/api/universe":
                data = json.loads(self._body().decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("Universe must be a JSON object keyed by symbol")
                UNIVERSE_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
                self._json({"message": "Universe mapping saved"})
                return
            if route == "/api/capital":
                from . import console_data
                data = json.loads(self._body().decode("utf-8") or "{}")
                if not isinstance(data, dict):
                    raise ValueError("Capital config must be a JSON object")
                self._json(console_data.save_capital(data))
                return
            if route == "/api/capital/adjust":
                from . import console_data
                data = json.loads(self._body().decode("utf-8") or "{}")
                self._json(console_data.adjust_capital(str(data.get("segment", "")), str(data.get("action", "")), float(data.get("amount") or 0), str(data.get("note", ""))))
                return
            if route == "/api/scan":
                with _JOB_LOCK:
                    report = scan(DATA_DIR, state_db=DB_FILE, news_file=DATA_DIR / "news.json",
                                  universe_file=UNIVERSE_FILE)
                self._json(report)
                return
            if route == "/api/yahoo/sync":
                payload = json.loads(self._body().decode("utf-8") or "{}")
                if not UNIVERSE_FILE.exists():
                    raise ValueError("Save universe.json first")
                from .yahoo_data import sync
                universe = json.loads(UNIVERSE_FILE.read_text(encoding="utf-8"))
                with _JOB_LOCK:
                    result = sync(universe, DATA_DIR, hourly=not payload.get("fast"))
                self._json(result)
                return
            if route == "/api/invest/run":
                payload = json.loads(self._body().decode("utf-8") or "{}")
                if not _JOB_LOCK.acquire(blocking=False):
                    raise ValueError("Another job is running; try again when it finishes.")
                _INVEST.update(state="running", text="")
                args = (["--force"] if payload.get("force") else []) + ([] if payload.get("fetch", True) else ["--no-fetch"])
                threading.Thread(target=_run_invest_check, args=(args,), daemon=True).start()
                self._json({"started": True})
                return
            if route in ("/api/invest/deposit", "/api/invest/record", "/api/invest/sell-check"):
                self._json(_invest_action(route, json.loads(self._body().decode("utf-8") or "{}")))
                return
            if route == "/api/backtest":
                payload = json.loads(self._body().decode("utf-8") or "{}")
                from .backtest import compare, run_backtest
                news = DATA_DIR / "news.json"
                news = news if news.exists() else None
                with _JOB_LOCK:
                    if payload.get("compare"):
                        table = compare(DATA_DIR, UNIVERSE_FILE, news_file=news, out_dir=ROOT / "output")
                        result = {"rows": json.loads(table.to_json(orient="records"))}
                    else:
                        result = run_backtest(DATA_DIR, UNIVERSE_FILE, news_file=news, out_dir=ROOT / "output")
                self._json(result)
                return
            self._json({"error": "Not found"}, 404)
        except Exception as exc:
            import os
            msg = "Bad request" if os.environ.get("NSE_AGENT_PROD") else str(exc)
            self._json({"error": msg}, 400)


def auto_connect() -> None:
    """At start-up, if a saved key exists, connect and start the gap recorder without anyone typing anything."""
    import importlib
    import time as _t
    from . import secret_store
    global _KOTAK_CLIENT
    key = secret_store.load_key()
    if not key:
        return
    for attempt in range(1, 6):
        try:
            from . import kotak_data, kotak_recorder
            importlib.reload(kotak_data)
            client = kotak_data.create_data_client(key)
            msg = kotak_data.check_key(client)
            with _KOTAK_LOCK:
                _KOTAK_CLIENT = client
            print(f"Auto-connected to Kotak with the saved key ({msg}). Gap recorder: {kotak_recorder.start_recorder(client)}.", flush=True)
            return
        except Exception as exc:
            print(f"Auto-connect attempt {attempt} failed: {str(exc).replace(key, '***')[:100]}", flush=True)
            _t.sleep(20)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the NSE paper agent dashboard on localhost")
    parser.add_argument("--port", type=int, default=8877)
    parser.add_argument("--host", type=str, default="127.0.0.1",
                        help="Bind address. Use 0.0.0.0 inside Docker (port-mapped by compose).")
    args = parser.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not UNIVERSE_FILE.exists():
        example = Path(__file__).with_name("universe.example.json")
        if example.exists():
            UNIVERSE_FILE.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    threading.Thread(target=auto_connect, daemon=True, name="kotak-auto-connect").start()
    from . import console_data
    threading.Thread(target=console_data.snapshot, daemon=True, name="console-prewarm").start()
    print(f"NSE Paper Agent is running at http://{args.host}:{args.port}")
    print(f"Data folder: {DATA_DIR}")
    print("Press Ctrl+C to stop. Live broker orders are not enabled.")
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
