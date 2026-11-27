"""Numbers for the segment console (one block per segment). Everything is read from files the other tools already write; nothing is traded here.

Heavy parts (the daily-report history, the option-file mark) are computed in a background thread and cached, so the page never waits on them.
"""
from __future__ import annotations

import json
import threading
import time
from datetime import date, datetime, time as dtime
from pathlib import Path

import numpy as np
import pandas as pd

LIVE = Path("output") / "live"
CAPITAL_FILE = Path("output") / "capital_config.json"
DEFAULT_CAPITAL = {
    "intraday_enabled": True,
    "intraday_capital": 60_000,
    "intraday_lev": 2.6,
    "fo_enabled": True,
    "fo_capital": 195_000,
    "swing_enabled": True,
    "swing_capital": 100_000,
    "longterm_enabled": True,
    "longterm_capital": 5_000,
    "history": [],
}
_CACHE: dict = {"t": 0.0, "data": None, "busy": False}


def load_capital() -> dict:
    cfg = dict(DEFAULT_CAPITAL)
    cfg["history"] = []
    if CAPITAL_FILE.exists():
        try:
            raw = json.loads(CAPITAL_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in DEFAULT_CAPITAL.items():
                    if k in raw:
                        if k == "history" and isinstance(raw[k], list):
                            cfg[k] = raw[k][-20:]
                        elif isinstance(v, bool):
                            cfg[k] = bool(raw[k])
                        elif isinstance(v, float):
                            cfg[k] = round(max(0.5, min(float(raw[k]), 5.0)), 2)
                        else:
                            cfg[k] = max(0, int(float(raw[k])))
        except Exception:
            pass
    return cfg


def save_capital(raw: dict) -> dict:
    cur = load_capital()
    for k, v in DEFAULT_CAPITAL.items():
        if k in raw and k != "history":
            if isinstance(v, bool):
                cur[k] = bool(raw[k])
            elif isinstance(v, float):
                cur[k] = round(max(0.5, min(float(raw[k]), 5.0)), 2)
            else:
                cur[k] = max(0, int(float(raw[k])))
    CAPITAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    CAPITAL_FILE.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    if isinstance(_CACHE.get("data"), dict):
        _CACHE["data"]["capital"] = dict(cur)
    _CACHE["t"] = 0.0
    return cur


def adjust_capital(segment: str, action: str, amount: float = 0.0, note: str = "") -> dict:
    """Add funds, withdraw profit, or convert segment(s) to 100% cash."""
    cur = load_capital()
    seg_map = {
        "intraday": ("intraday_capital", "intraday_enabled"),
        "fo": ("fo_capital", "fo_enabled"),
        "swing": ("swing_capital", "swing_enabled"),
        "longterm": ("longterm_capital", "longterm_enabled"),
    }
    amt = max(0, int(round(float(amount or 0))))
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    if action == "to_cash":
        targets = list(seg_map.keys()) if segment == "all" else ([segment] if segment in seg_map else [])
        if not targets:
            raise ValueError("Invalid segment")
        removed = 0
        for s in targets:
            ck, ek = seg_map[s]
            removed += int(cur[ck])
            cur[ck] = 0
            cur[ek] = False
        cur["history"].append({"ts": ts, "segment": segment, "action": "TO_CASH", "amount": removed, "note": (note or "Converted to cash")[:80]})
    else:
        if segment not in seg_map:
            raise ValueError("Select a specific segment for add/withdraw")
        if amt <= 0:
            raise ValueError("Amount must be greater than 0")
        ck, ek = seg_map[segment]
        if action == "add":
            cur[ck] = int(cur[ck]) + amt
            cur[ek] = True
            cur["history"].append({"ts": ts, "segment": segment, "action": "ADD", "amount": amt, "note": (note or "Added funds")[:80]})
        elif action == "withdraw":
            if amt > int(cur[ck]):
                raise ValueError(f"Cannot withdraw Rs {amt:,}; only Rs {int(cur[ck]):,} allocated")
            cur[ck] = int(cur[ck]) - amt
            if cur[ck] == 0:
                cur[ek] = False
            cur["history"].append({"ts": ts, "segment": segment, "action": "WITHDRAW", "amount": amt, "note": (note or "Withdrawn")[:80]})
        else:
            raise ValueError("Invalid action")
    cur["history"] = cur["history"][-20:]
    CAPITAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    CAPITAL_FILE.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    if isinstance(_CACHE.get("data"), dict):
        _CACHE["data"]["capital"] = dict(cur)
    _CACHE["t"] = 0.0
    return cur


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception as exc:                                   # one segment failing must not blank the page
        return {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}


def _age(path: Path):
    return round(time.time() - path.stat().st_mtime) if path.exists() else None


def _eval_plan_h_positions(q: pd.DataFrame, cands: pd.DataFrame, lastp: pd.DataFrame, plan_cap: float, lev: float | None = None) -> tuple[list[dict], list[str], int]:
    """Evaluate Plan H's 4 live paper positions with -3.5% SL, +2.0%->+0.5% BE lock, and 2.5% trail."""
    if not len(cands) or not plan_cap:
        return [], [], 0
    mult = float(lev) if lev is not None else float(load_capital()["intraday_lev"])
    top = cands.head(4)
    unit = (mult * plan_cap / 4) * (top.gap.abs() / 0.06).clip(0.5, 2.0)
    unit = unit * min(1.0, mult * plan_cap / unit.sum())
    q_win = q[(q.t.dt.time >= dtime(9, 15)) & (q.ltp > 0) & q.sym.isin(top.index)].sort_values("t")
    by_sym_px = {s: list(zip(g.t.to_numpy(), g.ltp.to_numpy(float))) for s, g in q_win.groupby("sym")}
    rev_t = None
    nb_q = q[(q.sym == "NIFTYBEES") & (q.t.dt.time >= dtime(9, 15)) & (q.ltp > 0)].sort_values("t")
    if len(nb_q):
        nb_open = float(nb_q.iloc[0]["open"]) if float(nb_q.iloc[0].get("open", 0) or 0) > 0 else float(nb_q.iloc[0]["ltp"])
        if nb_open > 0:
            nb_hit = nb_q[(nb_q.ltp / nb_open - 1.0) <= -0.0075]
            if len(nb_hit):
                rev_t = nb_hit.t.iloc[0].to_datetime64()
    pos, skipped, tot = [], [], 0.0
    for sym, r in top.iterrows():
        entry = float(r.open)
        lastv = float(lastp.ltp.get(sym, entry))
        qty = int(unit[sym] // entry)
        if qty < 1:
            skipped.append(sym)
            continue
        side = -1 if r.gap > 0 else 1
        stop_px = entry * (1 - 0.035) if side > 0 else entry * (1 + 0.035)
        best_mv = 0.0
        exit_px = lastv
        for ts_i, px in by_sym_px.get(sym, ()):
            mv_i = side * (px / entry - 1)
            best_mv = max(best_mv, mv_i)
            if rev_t is not None and side > 0 and ts_i >= rev_t and mv_i < 0:
                exit_px = px
                break
            if best_mv >= 0.020:
                lock_px = entry * (1 + 0.005) if side > 0 else entry * (1 - 0.005)
                stop_px = max(stop_px, lock_px) if side > 0 else min(stop_px, lock_px)
            if best_mv >= 0.025:
                tr_px = entry * (1 + best_mv - 0.025) if side > 0 else entry * (1 - (best_mv - 0.025))
                stop_px = max(stop_px, tr_px) if side > 0 else min(stop_px, tr_px)
            if (side > 0 and px <= stop_px) or (side < 0 and px >= stop_px):
                exit_px = stop_px
                break
        mv = side * (exit_px / entry - 1)
        pnl = (mv - 0.0035) * qty * entry
        tot += pnl
        pos.append({
            "sym": sym, "side": "SHORT" if side < 0 else "BUY", "gap": round(100 * r.gap, 1),
            "qty": qty, "entry": round(entry, 2), "last": round(exit_px, 2),
            "value": round(qty * entry), "move": round(100 * mv, 2), "pnl": round(pnl),
        })
    return pos, skipped, round(tot)


def _select_gappers(first: pd.DataFrame, target_count: int = 4) -> pd.DataFrame:
    """Multi-tier progressive fallback scanner.
    If primary high-conviction tier (>=4.0% gap) has fewer than target_count stocks,
    it falls back to Tier 2 (>=2.5%), and Tier 3 (>=1.5%) until intraday money can be deployed.
    """
    valid = first[(first.open >= 50.0) & (~first.index.str.endswith(("ETF", "BEES", "GOLD", "SILVER")))]
    # Tier 1: Prime Gappers (4% to 20%)
    t1 = valid[(valid.gap.abs() >= 0.04) & (valid.gap.abs() < 0.20)]
    if len(t1) >= target_count:
        return t1.reindex(t1.gap.abs().sort_values(ascending=False).index).head(12)
    # Tier 2: Secondary Gappers (2.5% to 20%)
    t2 = valid[(valid.gap.abs() >= 0.025) & (valid.gap.abs() < 0.20)]
    if len(t2) >= target_count:
        return t2.reindex(t2.gap.abs().sort_values(ascending=False).index).head(12)
    # Tier 3: Moderate Gappers (1.5% to 20%)
    t3 = valid[(valid.gap.abs() >= 0.015) & (valid.gap.abs() < 0.20)]
    return t3.reindex(t3.gap.abs().sort_values(ascending=False).index).head(12)


def intraday() -> dict:
    from . import daily_report as R
    today = date.today()
    hb = LIVE / "recorder_status.txt"
    # Market Regime Assessment
    regime_info = _cached_regime_info()

    out = {"regime_info": regime_info, "recorder": hb.read_text().strip() if hb.exists() else "no heartbeat", "recorder_age_s": _age(hb),
           "market_closed": R.market_closed(today), "today": str(today)}
    f = LIVE / f"{today:%Y%m%d}_quotes.csv"
    gappers = []
    cands = last = None
    if f.exists() and not out["market_closed"]:
        q = pd.read_csv(f, usecols=["ts", "sym", "ltp", "open", "prev"])
        q["t"] = pd.to_datetime(today.isoformat() + " " + q["ts"])
        first = q[(q.t.dt.time >= dtime(9, 15)) & (q.open > 0) & (q.prev > 0)].sort_values("t").groupby("sym").first()
        last = q[q.ltp > 0].sort_values("t").groupby("sym").last()
        first["gap"] = first.open / first.prev - 1
        c = _select_gappers(first, target_count=4)
        cands, lastp = c, last
        for sym, r in c.head(8).iterrows():
            l = float(last.ltp.get(sym, r.open))
            short = r.gap > 0
            gappers.append({"sym": sym, "side": "SHORT" if short else "BUY", "gap": round(100 * r.gap, 1), "open": round(float(r.open), 2), "last": round(l, 2),
                            "move": round(100 * (-(l / r.open - 1) if short else (l / r.open - 1)), 2)})
        tmax = q.t.max() if len(q) else pd.NaT
        if pd.notna(tmax):
            out["quote_time"] = str(tmax.time())[:8]
    out["gappers"] = gappers
    h = R.history(today)
    cfg = load_capital()
    if len(h):
        cap = int(cfg["intraday_capital"])
        if cands is not None and len(cands) and cfg["intraday_enabled"]:
            hc = R.cap_before(h, today, "net_h") if cap == R.START_CAPITAL else float(cap)
            pos, skipped, live_pnl = _eval_plan_h_positions(q, cands, lastp, hc, lev=cfg["intraday_lev"])
            out["positions"] = pos; out["skipped"] = skipped; out["live_pnl"] = live_pnl; out["plan_cap"] = round(hc)
        acc = []
        for key, name, trades in (("e", "E · main rule", "trades_e"), ("f", "F · bigger gaps get more money", "trades_f"), ("g", "G · F + skip price-limit gaps", "trades_g"), ("h", "H · MAIN: F sizing, 4 biggest gaps, 2x size", "trades_h"), ("l", "L · H at 3x size (stretch test)", "trades_l"),
                                  ("", "A · original rule", "trades"), ("b", "B · follow strong news", "trades"), ("c", "C · no results news", "trades_c"),
                                  ("d", "D · gaps 6%+ only", "trades_d")):
            col = "net" + (f"_{key}" if key else "")
            tot = float(h[col].sum())
            acc.append({"name": name, "trades": int(h[trades].sum()), "net": round(tot), "balance": round(cap + tot), "last_day": round(float(h[col].iloc[-1])), "main": key == "h"})
        out["accounts"] = acc
        out["days"] = [{"day": str(r.day), "trades": int(r.trades_h), "net": round(float(r.net_h)), "balance": round(float(r.balance_h)), "net_e": round(float(r.net_e)), "balance_e": round(float(r.balance_e))} for r in h.tail(12).itertuples()]
        out["start_capital"] = cap
    return out


def _num(v, default=0.0):
    """Convert numpy/pandas scalars to finite Python floats (returns default on NaN/Inf)."""
    try:
        f = float(v)
        return f if np.isfinite(f) else default
    except Exception:
        return default


def swing() -> dict:
    n5_path = Path("market_data/daily_index/NIFTY500.csv")
    if n5_path.exists():
        n5 = pd.read_csv(n5_path, parse_dates=["datetime"], index_col="datetime").sort_index()["close"].dropna()
        n5 = n5[~n5.index.duplicated()]
    else:
        n5 = pd.Series(dtype=float)
    if len(n5):
        ma = n5.rolling(200, min_periods=1).mean()
        d = _num((n5.iloc[-1] / ma.iloc[-1] - 1) * 100) if ma.iloc[-1] else 0.0
        mkt_date = str(n5.index[-1].date())
    else:
        d, mkt_date = 0.0, None
    from . import swing_paper as W
    st = W.load_state()
    raws = sorted(W.RAW.glob("*.csv"))
    if raws:
        last_df = pd.read_csv(raws[-1], usecols=["symbol", "series", "close"])
        last = last_df[last_df.series == "EQ"].drop_duplicates("symbol").set_index("symbol").close
    else:
        last = pd.Series(dtype=float)
    openp = []
    for p_ in st["open"]:
        c = float(last.get(p_["sym"], p_["entry"]))
        net = (c / p_["entry"] - 1) - W.COST
        openp.append({"sym": p_["sym"], "entry_day": p_["entry_day"], "entry": round(p_["entry"], 2), "last": round(c, 2), "qty": p_["qty"], "net_pct": round(100 * net, 2), "pnl_rs": round(net * p_["qty"] * p_["entry"])})
    closed = [{"sym": c["sym"], "entry_day": c["entry_day"], "exit_day": c["exit_day"], "net_pct": c["net_pct"], "pnl_rs": c["pnl_rs"]} for c in st["closed"]]
    paper = {"last_day": st["last_day"], "pending": st["pending"], "open": openp, "closed": closed[-15:], "n_closed": len(closed),
             "closed_pnl": round(sum(c["pnl_rs"] for c in st["closed"])), "open_pnl": round(sum(o["pnl_rs"] for o in openp))}
    pc_cut, rc_cut = W._cuts()
    return {"paper": paper, "market_vs_200d": round(d, 1), "market_date": mkt_date, "rule_on": bool(len(n5) and d > 0), "price_cut": round(pc_cut),
            "ret60_cut": round(rc_cut * 100), "hold_days": W.HOLD, "slot": round(W.current_slot(st)), "max_open": 10,
            "history": {"avg_month_pct": 2.0, "worst_month_pct": -6.6, "years": "2022-26"}}


_MARK_CACHE: dict = {}


def _mark(s: dict):
    pos = s["open"]
    fo_p = Path("market_data/fo/index_options.csv")
    if not fo_p.exists():
        return None
    exp_s = str(pos["expiry"])[:10]
    key = (fo_p.stat().st_mtime, pos["entry"], exp_s, pos["kc"], pos["kp"])
    if key in _MARK_CACHE:
        return _MARK_CACHE[key]
    strikes = [pos["kc"], pos["kp"]]
    if pos.get("wc") is not None and pos.get("wp") is not None:
        strikes.extend([pos["wc"], pos["wp"]])
    parts = []
    for ch in pd.read_csv(fo_p, usecols=["date", "symbol", "expiry", "strike", "type", "close"], chunksize=400_000):
        x = ch[(ch.symbol == "NIFTY") & (ch.expiry == exp_s) & (ch.strike.isin(strikes))]
        if len(x):
            parts.append(x)
    best = pd.concat(parts) if parts else pd.DataFrame()
    if best.empty:
        _MARK_CACHE[key] = None
        return None
    best["date"] = pd.to_datetime(best["date"])
    d = best.date.max()
    last = best[best.date == d]
    c, p = last[(last.strike == pos["kc"]) & (last.type == "CE")], last[(last.strike == pos["kp"]) & (last.type == "PE")]
    if c.empty or p.empty:
        _MARK_CACHE[key] = None
        return None
    val = float(c.close.iloc[0] + p.close.iloc[0])
    if pos.get("wc") is not None and pos.get("wp") is not None:
        wc = last[(last.strike == pos["wc"]) & (last.type == "CE")]
        wp = last[(last.strike == pos["wp"]) & (last.type == "PE")]
        if not wc.empty and not wp.empty:
            val -= float(wc.close.iloc[0] + wp.close.iloc[0])
    res = {"day": str(d.date()), "value": round(val, 1), "unreal_pts": round(pos["credit"] - val, 1), "unreal_rs": round((pos["credit"] - val) * pos["lot"])}
    _MARK_CACHE[key] = res
    return res


def _lots_for(path) -> dict:
    from . import strangle_paper as SP
    s = SP.load_state(path)
    t = SP.totals(s)
    clean_totals = {}
    for k, v in t.items():
        if isinstance(v, (np.floating, float)):
            clean_totals[k] = None if not np.isfinite(float(v)) else (round(float(v)) if k.startswith(("pnl", "worst")) else float(v))
        elif isinstance(v, np.integer):
            clean_totals[k] = int(v)
        else:
            clean_totals[k] = v
    out = {"closed": [{"entry": c["entry"], "expiry": c["expiry"], "S": round(c["S"]), "settle": round(c.get("settle_S", 0)), "move": c.get("move_pct"), "pnl_rs": c.get("pnl_rs"),
                       "kc": c.get("kc"), "kp": c.get("kp")} for c in s["closed"]],
           "totals": clean_totals,
           "open": s["open"], "last_day": s.get("last_day")}
    if s["open"]:
        out["mark"] = _mark(s)
    return out


def _replay_summary(csv_path: str, label: str, margin_est: float) -> dict | None:
    p = Path(csv_path)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if df.empty:
        return None
    wr = round(float((df["pnl_rs"] > 0).mean() * 100), 1)
    avg_wk = round(float(df["pnl_rs"].mean()))
    mo_pct = round(avg_wk * 4.33 / margin_est * 100, 2)
    return {
        "name": label,
        "weeks": int(len(df)),
        "win_pct": wr,
        "avg_wk": avg_wk,
        "mo_pct": mo_pct,
        "worst": round(float(df["pnl_rs"].min())),
        "total": round(float(df["pnl_rs"].sum())),
        "margin": round(margin_est),
    }


def _combined_replay_summary(p1: str, p2: str, label: str, margin_est: float) -> dict | None:
    f1, f2 = Path(p1), Path(p2)
    if not (f1.exists() and f2.exists()):
        return None
    df = pd.concat([pd.read_csv(f1), pd.read_csv(f2)], ignore_index=True)
    if df.empty:
        return None
    df["ym"] = pd.to_datetime(df["entry"]).dt.to_period("M")
    mo_pct = round(float((df.groupby("ym")["pnl_rs"].sum() / margin_est * 100).mean()), 2)
    return {
        "name": label,
        "weeks": int(len(df)),
        "win_pct": round(float((df["pnl_rs"] > 0).mean() * 100), 1),
        "avg_wk": round(float(df["pnl_rs"].sum() / max(1, df["ym"].nunique() * 4.33))),
        "mo_pct": mo_pct,
        "worst": round(float(df["pnl_rs"].min())),
        "total": round(float(df["pnl_rs"].sum())),
        "margin": round(margin_est),
    }


def lots() -> dict:
    from . import strangle_paper as SP
    out = _lots_for(SP.STATE)
    out["v2"] = _lots_for(SP.STATE_V2)
    out["v3"] = _lots_for(SP.STATE_V3)
    comp = [
        _combined_replay_summary("output/strangle_replay_v2.csv", "output/strangle_replay_v3.csv", "Combined Adaptive (V2 6D + V3 1D)", 195_000.0),
        _replay_summary("output/strangle_replay_v2.csv", "V2 · 6-Day Strangle (k=2.0, 99% WR)", 195_000.0),
        _replay_summary("output/strangle_replay_v3.csv", "V3 · 1-Day Iron Condor (87.5% WR, 1% wings)", 25_000.0),
    ]
    out["comparison"] = [c for c in comp if c is not None]
    return out


def news() -> dict:
    from . import news_recorder as N, stock_news as SN
    out = {"board": N.board_lines(), "stock_news": SN.summary_lines(), "call": None}
    if N.CALLS.exists():
        c = pd.read_csv(N.CALLS).tail(1)
        out["call"] = None if c.empty else json.loads(c.iloc[0].to_json())
    if N.LEDGER.exists():
        h = pd.read_csv(N.LEDGER, usecols=["first_seen"])
        out["headlines"] = int(len(h))
        out["last_collect"] = str(h.first_seen.iloc[-1])[:19] if len(h) else None
    return out


def data() -> dict:
    def last_date(p, col="datetime"):
        return str(pd.read_csv(p, usecols=[col]).iloc[-1, 0])[:10] if Path(p).exists() else None
    raw = sorted(Path("market_data/bhav/raw").glob("*.csv"))
    return {"daily_etf": last_date("market_data/daily_etf/NIFTYBEES.csv"), "daily_index": last_date("market_data/daily_index/NIFTY.csv"),
            "bhav_last": raw[-1].stem if raw else None, "recorder_age_s": _age(LIVE / "recorder_status.txt")}


def longterm() -> dict:
    """Full detail for the long-term investor account: what was bought and when, current prices, changes, transactions, protection status."""
    import re
    from datetime import date as _d
    from . import investor as I, invest_agent as A
    st = I.load_state()
    today = _d.today()
    rows, total_val, total_inv, day_chg = [], 0.0, 0.0, 0.0
    for sym, h in st["holdings"].items():
        f = Path("market_data/daily_etf") / f"{sym}.csv"
        px = prev = h["avg_cost"]
        pdate, series = None, []
        if f.exists():
            c = pd.read_csv(f, parse_dates=["datetime"], index_col="datetime").sort_index()["close"].dropna()
            c = c[~c.index.duplicated()]
            px, prev, pdate = float(c.iloc[-1]), float(c.iloc[-2]) if len(c) > 1 else float(c.iloc[-1]), str(c.index[-1].date())
            since = c[c.index >= pd.Timestamp(h.get("bought", "2000-01-01"))] if h.get("bought") else c.tail(30)
            series = [round(float(v), 2) for v in since.tail(60)]
            t17 = c.tail(17)
            ch = (t17.pct_change() * 100).dropna().tail(16)
            hist = [{"date": str(i.date()), "close": round(float(t17[i]), 2), "chg": round(_num(ch[i]), 2)} for i in ch.index]
        else:
            hist = []
        inv, val = h["qty"] * h["avg_cost"], h["qty"] * px
        total_val += val
        total_inv += inv
        day_chg += h["qty"] * (px - prev)
        held = (today - _d.fromisoformat(h["bought"])).days if h.get("bought") else None
        rows.append({"sym": sym, "bought": h.get("bought"), "days_held": held, "qty": h["qty"], "avg_cost": h["avg_cost"], "invested": round(inv), "price": round(px, 2),
                     "price_date": pdate, "prev": round(prev, 2), "day_pct": round(100 * (px / prev - 1), 2) if prev else 0.0, "day_rs": round(h["qty"] * (px - prev)), "value": round(val),
                     "pnl_rs": round(val - inv), "pnl_pct": round(100 * (val / inv - 1), 2) if inv else 0.0, "low": min(series) if series else None, "high": max(series) if series else None,
                     "series": series, "history": hist})
    cash = float(st["cash"])
    worth = total_val + cash
    flows = [{"date": f["date"], "amount": f["amount"]} for f in st.get("flows", [])]
    put_in = sum(f["amount"] for f in flows)
    for r in rows:
        r["weight"] = round(100 * r["value"] / worth, 1) if worth else 0
    tx = []
    for line in st.get("log", []):
        m = re.match(r"(\S+)\s+record (buy|sell) (\S+) ([\d.]+) @ ([\d.]+)", line)
        if m:
            tx.append({"when": m.group(1)[:16].replace("T", " "), "type": m.group(2).upper(), "sym": m.group(3), "qty": float(m.group(4)), "price": float(m.group(5)),
                       "amount": round(float(m.group(4)) * float(m.group(5)))})
        elif "setup" in line or "deposit" in line:
            tx.append({"when": line.split()[0][:16].replace("T", " "), "type": "DEPOSIT" if "deposit" in line else "SETUP", "text": line.split(None, 1)[1]})
    n5_path = Path("market_data/daily_index/NIFTY500.csv")
    if n5_path.exists():
        n5 = pd.read_csv(n5_path, parse_dates=["datetime"], index_col="datetime").sort_index()["close"].dropna()
        n5 = n5[~n5.index.duplicated()]
    else:
        n5 = pd.Series(dtype=float)
    if len(n5):
        hi252 = n5.tail(252).max()
        ma200 = n5.rolling(200, min_periods=1).mean().iloc[-1]
        dd12 = _num((n5.iloc[-1] / hi252 - 1) * 100) if hi252 else 0.0
        v200 = _num((n5.iloc[-1] / ma200 - 1) * 100) if ma200 else 0.0
        mkt_info = {"index_date": str(n5.index[-1].date()), "from_12m_high_pct": round(dd12, 1), "vs_200d_pct": round(v200, 1), "stress": dd12 <= -10}
    else:
        mkt_info = {"index_date": None, "from_12m_high_pct": 0.0, "vs_200d_pct": 0.0, "stress": False}
    due = A.next_due(st)
    plan = sorted(Path("output").glob("invest_plan_*.md"), key=lambda p: p.stat().st_mtime)
    return {"worth": round(worth), "invested_cash_in": round(put_in), "cash": round(cash), "holdings_value": round(total_val), "gain_rs": round(worth - put_in),
            "gain_pct": round(100 * (worth / put_in - 1), 2) if put_in else None, "day_rs": round(day_chg), "holdings": rows, "transactions": list(reversed(tx)), "flows": flows,
            "sip": st.get("sip", 0), "last_check": st.get("last_check"), "next_due": str(due), "due": due <= today, "last_review": st.get("last_review"),
            "approved_sells": st.get("approved_sells", []), "cooling": st.get("cooling", {}),
            "market": mkt_info,
            "plan_date": plan[-1].stem.replace("invest_plan_", "") if plan else None, "plan": plan[-1].read_text(encoding="utf-8") if plan else ""}


def health() -> dict:
    """Every watchdog check, so the console can show one clear OK / PROBLEM status."""
    from . import watchdog as W
    rows = []
    for key, fn in W.CHECKS.items():
        try:
            ok, msg = fn()
        except Exception as exc:
            ok, msg = False, f"check failed to run: {type(exc).__name__}"
        rows.append({"key": key, "title": {"internet": "Internet", "dashboard": "Dashboard", "kotak": "Kotak connection", "recorder": "Gap recorder", "report_mail": "Daily report email",
                                           "evening_jobs": "Evening jobs", "news_call": "Morning news call", "power": "Power and memory", "tasks": "Scheduled tasks"}.get(key, key), "ok": bool(ok), "msg": msg})
    st = W.load(W.STATE, {})
    cfg = W.load(W.CONFIG, {})
    return {"checks": rows, "all_ok": all(r["ok"] for r in rows), "last_run": st.get("last_run"), "last_heartbeat": st.get("last_hb"), "gmail_heartbeat": bool(cfg.get("hb_email")),
            "active_alerts": list(st.get("alerts", {}))}


def blend_summary() -> dict:
    """Compute live pledged portfolio stats (GAP 2.6x + 4.5x V2 + 1.5x V3 on same capital; 0.35x size when VIX <= 1Y median)."""
    gm_p = Path("output/growth_monthly.csv")
    v2_p = Path("output/strangle_replay_v2.csv")
    if not (gm_p.exists() and v2_p.exists()):
        return {}
    g = pd.read_csv(gm_p, index_col=0)
    g.index = pd.PeriodIndex(g.index, freq="M")
    v2 = pd.read_csv(v2_p)
    v2["ym"] = pd.to_datetime(v2["entry"]).dt.to_period("M")
    v2["w_pnl"] = v2["pnl_rs"] * v2["primary"].map(lambda p: 1.0 if p else 0.35)
    v2_mo = (v2.groupby("ym")["w_pnl"].sum() / 195_000.0 * 100).reindex(g.index, fill_value=0.0)
    v3_p = Path("output/strangle_replay_v3.csv")
    if v3_p.exists():
        v3 = pd.read_csv(v3_p)
        v3["ym"] = pd.to_datetime(v3["entry"]).dt.to_period("M")
        v3["w_pnl"] = v3["pnl_rs"] * v3["primary"].map(lambda p: 1.0 if p else 0.35)
        v3_mo = (v3.groupby("ym")["w_pnl"].sum() / 195_000.0 * 100).reindex(g.index, fill_value=0.0)
    else:
        v3_mo = 0.0
    s = 1.20 * g["GAP"] + 5.5 * v2_mo + 1.5 * v3_mo
    return {
        "name": "FIRE · Pledged GAP(2.4x) + 5.5x V2 + 1.5x V3 (VIX-scaled)",
        "months": int(len(s)),
        "win_mo_pct": round(float((s > 0).mean() * 100), 1),
        "mean_mo_pct": round(float(s.mean()), 2),
        "annual_pct": round(float(s.mean() * 12)),
        "worst_mo_pct": round(float(s.min()), 2),
        "best_mo_pct": round(float(s.max()), 2),
    }


def _build() -> dict:
    return {"built": datetime.now().strftime("%H:%M:%S"), "capital": load_capital(), "intraday": _safe(intraday), "swing": _safe(swing), "lots": _safe(lots), "long": _safe(longterm), "news": _safe(news), "data": _safe(data), "health": _safe(health), "blend": _safe(blend_summary)}


_REGIME_CACHE: dict = {"t": 0.0, "info": None}


def _cached_regime_info() -> dict:
    now = time.time()
    n15_path = Path("market_data/NIFTY.csv")
    ttl = 60.0 if n15_path.exists() else 10.0
    if _REGIME_CACHE["info"] is not None and (now - _REGIME_CACHE["t"]) < ttl:
        return _REGIME_CACHE["info"]
    from .market_context import assess_market
    from .marketdata import load_ohlcv
    try:
        if not n15_path.exists():
            info = {"mode": "GREEN", "direction": "UP", "regime": "TRENDING_BULL", "active_strategy": "BREAKOUT_LONG", "reason": "Waiting for initial NIFTY 15m data sync"}
        else:
            n15 = load_ohlcv(n15_path).tail(600)
            v15 = load_ohlcv(Path("market_data/INDIA_VIX.csv")).tail(600) if Path("market_data/INDIA_VIX.csv").exists() else None
            n60 = load_ohlcv(Path("market_data/60m/NIFTY.csv")).tail(300) if Path("market_data/60m/NIFTY.csv").exists() else None
            m_ctx = assess_market(n15, v15, n60)
            info = {"mode": m_ctx.mode, "direction": m_ctx.direction, "regime": m_ctx.regime, "active_strategy": m_ctx.active_strategy, "reason": m_ctx.reason}
    except Exception as exc:
        info = {"mode": "GREEN", "direction": "UP", "regime": "TRENDING_BULL", "active_strategy": "BREAKOUT_LONG", "reason": str(exc)}
    _REGIME_CACHE["t"] = now
    _REGIME_CACHE["info"] = info
    return info


_LIVE_CACHE: dict = {"key": None, "data": None}


def live(plan_cap: float) -> dict:
    """Fast part, recomputed only when today's quote file or capital config changes."""
    today = date.today()
    hb = LIVE / "recorder_status.txt"
    regime_info = _cached_regime_info()
    cfg = load_capital()

    out = {"regime_info": regime_info, "recorder": hb.read_text().strip() if hb.exists() else "no heartbeat", "recorder_age_s": _age(hb), "gappers": [], "positions": [], "skipped": [], "live_pnl": 0, "plan_cap": round(plan_cap)}
    f = LIVE / f"{today:%Y%m%d}_quotes.csv"
    if not f.exists():
        return out
    fst = f.stat()
    lkey = (str(f), fst.st_mtime, fst.st_size, round(plan_cap), cfg["intraday_enabled"], cfg["intraday_capital"], cfg["intraday_lev"], regime_info.get("direction"))
    if _LIVE_CACHE["key"] == lkey and _LIVE_CACHE["data"] is not None:
        cached = dict(_LIVE_CACHE["data"])
        cached["recorder"] = out["recorder"]
        cached["recorder_age_s"] = out["recorder_age_s"]
        return cached
    q = pd.read_csv(f, usecols=["ts", "sym", "ltp", "open", "prev"])
    q["t"] = pd.to_datetime(today.isoformat() + " " + q["ts"])
    first = q[(q.t.dt.time >= dtime(9, 15)) & (q.open > 0) & (q.prev > 0)].sort_values("t").groupby("sym").first()
    if first.empty:
        return out
    last = q[q.ltp > 0].sort_values("t").groupby("sym").last()
    first["gap"] = first.open / first.prev - 1
    c = _select_gappers(first, target_count=4)
    for sym, r in c.head(8).iterrows():
        l = float(last.ltp.get(sym, r.open)); short = r.gap > 0
        out["gappers"].append({"sym": sym, "side": "SHORT" if short else "BUY", "gap": round(100 * r.gap, 1), "open": round(float(r.open), 2), "last": round(l, 2),
                               "move": round(100 * (-(l / r.open - 1) if short else (l / r.open - 1)), 2)})
    tmax = q.t.max() if len(q) else pd.NaT
    if pd.notna(tmax):
        out["quote_time"] = str(tmax.time())[:8]
    if len(c) and plan_cap:
        if cfg["intraday_enabled"]:
            eff_cap = plan_cap if int(cfg["intraday_capital"]) == 60_000 else float(cfg["intraday_capital"])
            pos, skipped, live_pnl = _eval_plan_h_positions(q, c, last, eff_cap, lev=cfg["intraday_lev"])
            out["positions"] = pos
            out["skipped"] = skipped
            out["live_pnl"] = live_pnl
    for idx_sym in ("NIFTY", "NIFTYBEES"):
        if idx_sym in first.index and idx_sym in last.index:
            o_px = float(first.loc[idx_sym, "open"])
            l_px = float(last.loc[idx_sym, "ltp"])
            if o_px > 0 and l_px > 0:
                mv_pct = (l_px / o_px - 1.0) * 100.0
                if mv_pct <= -0.75 and out["regime_info"].get("direction") == "UP":
                    out["regime_info"] = {
                        **out["regime_info"],
                        "mode": "AMBER",
                        "direction": "DOWN",
                        "regime": "INTRADAY_REVERSAL_BEAR",
                        "reason": f"Intraday reversal: {idx_sym} {mv_pct:+.2f}% from open (per-trade -3.5% stop & trailing locks active)",
                    }
                break
    _LIVE_CACHE["key"] = lkey
    _LIVE_CACHE["data"] = dict(out)
    return out


_BUILD_LOCK = threading.Lock()


def snapshot(max_age: int = 90) -> dict:
    """Latest cached numbers; recompute in the background when they are older than max_age seconds."""
    now = time.time()
    if _CACHE["data"] is None:
        with _BUILD_LOCK:
            if _CACHE["data"] is None:
                _CACHE["data"] = _build()                      # first call: build once, so the page has something to show
                _CACHE["t"] = time.time()
    elif now - _CACHE["t"] > max_age and not _CACHE["busy"]:
        _CACHE["busy"] = True

        def work():
            try:
                _CACHE["data"] = _build()
                _CACHE["t"] = time.time()
            finally:
                _CACHE["busy"] = False
        threading.Thread(target=work, daemon=True, name="console-refresh").start()
    return _CACHE["data"]

