"""End-of-day email for the live paper test: today's buys and sells, net profit today, total so far, and the account balance.

    python -m nse_agent.daily_report              # build today's report and email it
    python -m nse_agent.daily_report --dry-run    # build it, save output/daily_report_<date>.html, send nothing
    python -m nse_agent.daily_report --date 2026-10-30 --dry-run

Reads only files in output/. Sends nothing to a broker. No AI is involved: every number comes from the recorder's files.
Email goes through Gmail SMTP. The app password comes from the environment, never from this project:

    GMAIL_APP_PASSWORD   the 16-character app password of the sending account
    ABHI_MAIL_FROM       the sending Gmail address (the account that owns that password)
    ABHI_MAIL_TO         optional, default below

Paper account (stated in the email): Rs 60,000 start, the 3 biggest gaps each day, Rs 20,000 per trade (the limits in
config.py), a stop (5% on shorts, 10% on longs), otherwise exit at 15:15, after brokerage, taxes and slippage.
"""
from __future__ import annotations

import argparse
import html as _html
import json
import os
import smtplib
import ssl
import sys
from datetime import date, datetime
from email.message import EmailMessage
from pathlib import Path

import pandas as pd

LIVE = Path("output") / "live"
START_CAPITAL = 60_000.0
PER_TRADE = 20_000.0
MAX_TRADES = 3
STOP_SHORT, STOP_LONG = 0.05, 0.10   # stop-loss by position side, chosen from the 10-year stop test (see output/_stop_grid.log); exit at the stop price + 0.1% extra slippage
RULES = {"LONG": "LONG gap-down, open print, exit 15:15", "SHORT": "SHORT gap-up, open print, exit 15:15"}

GREEN, RED, INK, MUTED, LINE, BG = "#15803d", "#b91c1c", "#0f172a", "#64748b", "#e5e9f0", "#f3f5f9"
FONT = "'Segoe UI',Roboto,Helvetica,Arial,sans-serif"


def _read(p: Path) -> str | None:
    return p.read_text(encoding="utf-8", errors="replace").strip() if p.exists() else None


# ------------------------------------------------------------------ the paper account
def day_trades(day: date, system: str = "A", cap: float = START_CAPITAL) -> pd.DataFrame:
    """The paper trades taken that day: the 3 biggest gaps, Rs 20,000 each, with quantity and rupee result.

    System A fades every gap. System B takes the same trades but follows a STRONG-news gap (a results headline whose tone points the
    same way as the gap) instead of fading it. System C fades only gaps WITHOUT a results headline: it skips results-news gaps and takes
    the 3 biggest of the rest. The columns net_rs / b_net_rs hold the fade result and System B's result for the rows returned."""
    tag = f"{day:%Y%m%d}"
    f = LIVE / f"{tag}_trades.csv"
    if not f.exists():
        return pd.DataFrame()
    t = pd.read_csv(f)
    t = t[t["case"].isin(RULES.values())].copy()
    if t.empty:
        return t
    prev = {}
    q = LIVE / f"{tag}_quotes.csv"
    if q.exists():
        qq = pd.read_csv(q, usecols=["ts", "sym", "prev"])
        prev = qq[qq.prev > 0].groupby("sym").first()["prev"].to_dict()
    t["gap"] = [(e / prev[s] - 1) if s in prev else float("nan") for s, e in zip(t["sym"], t["entry"])]
    t["results"], t["strong"] = False, False
    nf = Path("output") / "news" / "stock_news.csv"
    if nf.exists():
        n = pd.read_csv(nf)
        n = n[n["date"].astype(str) == str(day)].drop_duplicates("sym").set_index("sym")
        if len(n):
            gdir = t["side"].map({"SHORT": 1, "LONG": -1})
            tone = pd.to_numeric(t["sym"].map(n["score"]), errors="coerce")
            t["results"] = (t["sym"].map(n["n_results"]).fillna(0) > 0).astype(bool)
            t["strong"] = (t["results"] & (tone * gdir > 0)).fillna(False).astype(bool)
    if system == "C":
        t = t[~t["results"]]
    if system == "D":                                                     # System D = System A restricted to bigger gaps (6% or more)
        t = t[t["gap"].abs() >= 0.06]
    t = t.reindex(t["gap"].abs().sort_values(ascending=False).index).head(MAX_TRADES)
    t["qty"] = ((cap / MAX_TRADES) // t["entry"]).clip(lower=1).astype(int)          # one third of the account's CURRENT balance per trade
    t["value"] = t["qty"] * t["entry"]
    # 5% stop: the day's high/low from the recorded quotes. A short is stopped if the day's high reached entry x 1.05, a long if the low
    # reached entry x 0.95. The exit is then at the stop price (never better) with 0.1% extra slippage; otherwise the 15:15 result stands.
    hi, lo = {}, {}
    if q.exists():
        qh = pd.read_csv(q, usecols=["sym", "high", "low"])
        qh = qh[(qh.high > 0) & (qh.low > 0)].groupby("sym")
        hi, lo = qh["high"].max().to_dict(), qh["low"].min().to_dict()
    cost = t["gross%"] - t["net% normal"]

    def stopped(entry, side_sign, sym):                                  # side_sign +1 long (10% stop), -1 short (5% stop)
        if side_sign > 0:
            return sym in lo and lo[sym] <= entry * (1 - STOP_LONG)
        return sym in hi and hi[sym] >= entry * (1 + STOP_SHORT)

    def result(row, follow):                                              # net % for the fade (follow=False) or the follow side
        sgn = (1 if row["side"] == "LONG" else -1) * (-1 if follow else 1)
        gross = (-row["gross%"]) if follow else row["gross%"]
        c = row["gross%"] - row["net% normal"]
        if stopped(row["entry"], sgn, row["sym"]):
            return -100 * (STOP_LONG if sgn > 0 else STOP_SHORT) - c - 0.1, True
        return gross - c, False
    fade = [result(r, False) for _, r in t.iterrows()]
    foll = [result(r, True) for _, r in t.iterrows()]
    t["net% normal"] = [x[0] for x in fade]
    t["stopped"] = [x[1] for x in fade]
    t["net_rs"] = t["net% normal"] / 100 * t["value"]
    t["day"] = str(day)
    t["b_net%"] = [f[0] if st else a[0] for a, f, st in zip(fade, foll, t["strong"])]
    t["b_net_rs"] = t["b_net%"] / 100 * t["value"]
    return t


def day_trades_e(day: date, size_by_gap: bool = False, skip_lock: bool = False, cap: float = START_CAPITAL, n: int = 5, lev: float = 1.0) -> pd.DataFrame:
    """System E, the tuned rule: fade gaps of 4% to 20% (both sides), the 5 biggest per day, one fifth of the CURRENT balance each, NO stop, exit 15:15.
    Built straight from the recorded quotes (the recorder's own trade list stops at 12%). Stocks stuck at one price all day are skipped."""
    from datetime import time as dtime
    from .costs import CostModel
    neo_costs = CostModel(brokerage_flat=0.0, brokerage_pct=0.0)
    f = LIVE / f"{day:%Y%m%d}_quotes.csv"
    if not f.exists():
        return pd.DataFrame()
    q = pd.read_csv(f, usecols=["ts", "sym", "ltp", "open", "prev", "high", "low"])
    q["t"] = pd.to_datetime(day.isoformat() + " " + q["ts"])
    q = q.sort_values("t")
    first = q[(q.t.dt.time >= dtime(9, 15)) & (q.open > 0) & (q.prev > 0)].groupby("sym").first()
    ex = q[(q.t.dt.time >= dtime(15, 10)) & (q.t.dt.time <= dtime(15, 25)) & (q.ltp > 0)].groupby("sym").last()
    if first.empty or ex.empty:
        return pd.DataFrame()
    first["gap"] = first.open / first.prev - 1
    min_gap = 0.04
    min_px = 50.0 if lev >= 2.0 else 0.0
    c = first[(first.gap.abs() >= min_gap) & (first.gap.abs() < 0.20) & (first.open >= min_px) & first.index.isin(ex.index) & (~first.index.str.endswith(("ETF", "BEES")))].copy()
    c = c[[(ex.loc[s].low != ex.loc[s].high) for s in c.index]]
    if skip_lock:                                                                  # gaps sitting on a 5% / 10% / 20% price-limit band (knowable at the open)
        ga = c.gap.abs()
        c = c[~(((ga - 0.05).abs() < 0.0015) | ((ga - 0.10).abs() < 0.0015) | ((ga - 0.20).abs() < 0.0015))]
    c = c.reindex(c.gap.abs().sort_values(ascending=False).index).head(n)
    unit = pd.Series(lev * cap / n, index=c.index)                                       # one fifth of the account's CURRENT balance per trade
    if size_by_gap and len(c):                                                     # System F/G: more money on bigger gaps (half to double), never above Rs 60,000
        unit = (lev * cap / n) * (c.gap.abs() / 0.06).clip(0.5, 2.0)
        unit = unit * min(1.0, lev * cap / unit.sum())
    rows = []
    sl_pct = 0.035 if lev >= 2.0 else None
    by_sym_px = {}
    rev_t = None
    if sl_pct is not None and len(c):
        q_win = q[(q.t.dt.time >= dtime(9, 15)) & (q.t.dt.time <= dtime(15, 25)) & (q.ltp > 0) & q.sym.isin(c.index)]
        by_sym_px = {s: list(zip(g.t.to_numpy(), g.ltp.to_numpy(float))) for s, g in q_win.groupby("sym")}
        if "NIFTYBEES" in first.index:
            nb_open = float(first.loc["NIFTYBEES", "open"])
            if nb_open > 0:
                nb_hit = q[(q.sym == "NIFTYBEES") & (q.t.dt.time >= dtime(9, 15)) & (q.t.dt.time <= dtime(15, 25)) & (q.ltp > 0) & ((q.ltp / nb_open - 1) <= -0.0075)]
                if len(nb_hit):
                    rev_t = nb_hit.t.iloc[0].to_datetime64()
    for sym, r in c.iterrows():
        side = -1 if r.gap > 0 else 1                                              # fade: short gap-ups, buy gap-downs
        entry, out = float(r.open), float(ex.loc[sym].ltp)
        stopped = False
        if sl_pct is not None:
            stop_px = entry * (1 - sl_pct) if side > 0 else entry * (1 + sl_pct)
            best_mv = 0.0
            for ts_i, px in by_sym_px.get(sym, ()):
                mv = side * (px / entry - 1)
                best_mv = max(best_mv, mv)
                if rev_t is not None and side > 0 and ts_i >= rev_t and mv < 0:
                    out = px
                    stopped = True
                    break
                if best_mv >= 0.020:
                    lock_px = entry * (1 + 0.005) if side > 0 else entry * (1 - 0.005)
                    stop_px = max(stop_px, lock_px) if side > 0 else min(stop_px, lock_px)
                if best_mv >= 0.025:
                    tr_px = entry * (1 + best_mv - 0.025) if side > 0 else entry * (1 - (best_mv - 0.025))
                    stop_px = max(stop_px, tr_px) if side > 0 else min(stop_px, tr_px)
                if (side > 0 and px <= stop_px) or (side < 0 and px >= stop_px):
                    out = stop_px
                    stopped = True
                    break
        qty = int(unit[sym] // entry)
        if qty < 1:
            continue                                                               # one share costs more than this trade's money: skip, never oversize
        gross = side * (out / entry - 1)
        chg = neo_costs.round_trip(entry, out, qty, "BUY" if side > 0 else "SELL") / (qty * entry)
        net = gross - chg - 0.003
        rows.append({"sym": sym, "side": "LONG" if side > 0 else "SHORT", "gap": r.gap, "entry": entry, "exit": out, "qty": qty, "value": qty * entry,
                     "net% normal": 100 * net, "net_rs": net * qty * entry, "stopped": stopped, "strong": False})
    return pd.DataFrame(rows)


def market_closed(day: date) -> bool:
    """True on a market holiday: the recorder logged quotes but not one stock's price moved (and volume stayed zero) all morning."""
    f = LIVE / f"{day:%Y%m%d}_quotes.csv"
    if not f.exists():
        return False
    q = pd.read_csv(f, usecols=["sym", "ltp"])
    if q.sym.nunique() < 100 or len(q) < 100 * 15:
        return False
    return int((q.groupby("sym").ltp.nunique() > 1).sum()) == 0


def history(upto: date) -> pd.DataFrame:
    """One row per recorded day for every paper account. Each account compounds: a day's trades use that account's balance at the start of the day."""
    rows = []
    bal = {k: START_CAPITAL for k in "ABCDEFGHL"}
    for f in sorted(LIVE.glob("*_trades.csv")):
        d = date(int(f.stem[:4]), int(f.stem[4:6]), int(f.stem[6:8]))
        if d <= upto and not market_closed(d):
            t = day_trades(d, "A", cap=bal["A"])
            tb = day_trades(d, "A", cap=bal["B"])
            tc = day_trades(d, "C", cap=bal["C"])
            td_ = day_trades(d, "D", cap=bal["D"])
            te_ = day_trades_e(d, cap=bal["E"])
            tf_ = day_trades_e(d, size_by_gap=True, cap=bal["F"])
            tg_ = day_trades_e(d, size_by_gap=True, skip_lock=True, cap=bal["G"])
            th_ = day_trades_e(d, size_by_gap=True, cap=bal["H"], n=4, lev=2.6)
            tl_ = day_trades_e(d, size_by_gap=True, cap=bal["L"], n=4, lev=3.0)
            net = {"A": float(t["net_rs"].sum()) if len(t) else 0.0, "B": float(tb["b_net_rs"].sum()) if len(tb) else 0.0,
                   "C": float(tc["net_rs"].sum()) if len(tc) else 0.0, "D": float(td_["net_rs"].sum()) if len(td_) else 0.0,
                   "E": float(te_["net_rs"].sum()) if len(te_) else 0.0, "F": float(tf_["net_rs"].sum()) if len(tf_) else 0.0,
                   "G": float(tg_["net_rs"].sum()) if len(tg_) else 0.0,
                   "H": float(th_["net_rs"].sum()) if len(th_) else 0.0, "L": float(tl_["net_rs"].sum()) if len(tl_) else 0.0}
            rows.append({"day": d, "trades": len(t), "net": net["A"], "net_b": net["B"], "net_c": net["C"], "trades_c": len(tc), "net_d": net["D"], "trades_d": len(td_),
                         "net_e": net["E"], "trades_e": len(te_), "wins_e": int((te_["net_rs"] > 0).sum()) if len(te_) else 0,
                         "net_f": net["F"], "trades_f": len(tf_), "net_g": net["G"], "trades_g": len(tg_), "net_h": net["H"], "trades_h": len(th_), "net_l": net["L"], "trades_l": len(tl_),
                         "wins": int((t["net_rs"] > 0).sum()) if len(t) else 0, "cap_e": bal["E"]})
            for k in bal:
                bal[k] += net[k]
    h = pd.DataFrame(rows)
    if len(h):
        h["balance"] = START_CAPITAL + h["net"].cumsum()
        h["balance_b"] = START_CAPITAL + h["net_b"].cumsum()
        h["balance_c"] = START_CAPITAL + h["net_c"].cumsum()
        h["balance_d"] = START_CAPITAL + h["net_d"].cumsum()
        h["balance_e"] = START_CAPITAL + h["net_e"].cumsum()
        h["balance_f"] = START_CAPITAL + h["net_f"].cumsum()
        h["balance_g"] = START_CAPITAL + h["net_g"].cumsum()
        h["balance_h"] = START_CAPITAL + h["net_h"].cumsum()
        h["balance_l"] = START_CAPITAL + h["net_l"].cumsum()
    return h


def cap_before(h: pd.DataFrame, day: date, col: str) -> float:
    """An account's balance at the start of `day` (what that day's trades are sized from)."""
    return START_CAPITAL + (float(h[h["day"] < day][col].sum()) if len(h) else 0.0)


def investor() -> dict | None:
    try:
        s = json.loads(Path("output/invest_state.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    pos = []
    for h, v in s["holdings"].items():
        px, when = v["avg_cost"], "cost"
        p = Path("market_data/daily_etf") / f"{h}.csv"
        if p.exists():
            c = pd.read_csv(p, parse_dates=["datetime"], index_col="datetime")["close"].dropna()
            px, when = float(c.iloc[-1]), f"{c.index[-1]:%d %b}"
        pos.append((h, v["qty"], v["avg_cost"], px, when))
    return {"cash": s["cash"], "pos": pos}


# ------------------------------------------------------------------ formatting
def rs(x: float, sign: bool = True) -> str:
    s = f"{abs(x):,.0f}"
    return ("+" if x > 0 else "-" if x < 0 else "") + "Rs " + s if sign else "Rs " + s


def col(x: float) -> str:
    return GREEN if x > 0 else RED if x < 0 else MUTED


def esc(x) -> str:
    return _html.escape(str(x))


def tile(label: str, value: str, color: str, sub: str = "") -> str:
    return (f'<td width="25%" valign="top" style="padding:0 5px;"><div style="background:#fff;border:1px solid {LINE};'
            f'border-radius:10px;padding:12px 10px;text-align:center;">'
            f'<div style="font-size:10.5px;letter-spacing:.06em;text-transform:uppercase;color:{MUTED};font-family:{FONT};">{label}</div>'
            f'<div style="font-size:19px;font-weight:700;color:{color};margin-top:5px;font-family:{FONT};">{value}</div>'
            f'<div style="font-size:11px;color:{MUTED};margin-top:3px;font-family:{FONT};">{sub}</div></div></td>')


def th(t: str, align: str = "left") -> str:
    return (f'<th align="{align}" style="padding:8px 8px;font-size:10.5px;letter-spacing:.05em;text-transform:uppercase;'
            f'color:{MUTED};border-bottom:2px solid {LINE};font-family:{FONT};font-weight:600;">{t}</th>')


def td(t: str, align: str = "left", color: str = INK, bold: bool = False) -> str:
    return (f'<td align="{align}" style="padding:9px 8px;font-size:13px;color:{color};border-bottom:1px solid {LINE};'
            f'font-family:{FONT};{"font-weight:700;" if bold else ""}">{t}</td>')


def section(title: str, inner: str) -> str:
    return (f'<tr><td style="padding:20px 26px 0;font-family:{FONT};"><div style="font-size:13px;font-weight:700;color:{INK};'
            f'margin-bottom:8px;font-family:{FONT};">{title}</div>{inner}</td></tr>')


def movers(day: date) -> str:
    """Stocks furthest from yesterday's close right now, from the recorder's latest quotes."""
    f = LIVE / f"{day:%Y%m%d}_quotes.csv"
    if not f.exists():
        return ""
    q = pd.read_csv(f, usecols=["ts", "sym", "prev", "ltp"])
    q = q[(q.prev > 0) & (q.ltp > 0) & (q.sym != "NIFTYBEES")].groupby("sym").last()
    q["chg"] = q.ltp / q.prev - 1
    top = q.reindex(q["chg"].abs().sort_values(ascending=False).index).head(8)
    if top.empty:
        return ""
    rows = "".join("<tr>" + td(esc(s), bold=True) + td(f"{r.prev:,.2f}", "right") + td(f"{r.ltp:,.2f}", "right")
                   + td(f"{r.chg * 100:+.1f}%", "right", col(r.chg), True) + "</tr>" for s, r in top.iterrows())
    return section("Biggest movers right now (the recorder is watching these)",
                   '<table width="100%" cellpadding="0" cellspacing="0" role="presentation"><tr>' + th("Stock") + th("Yesterday", "right")
                   + th("Now", "right") + th("Change", "right") + "</tr>" + rows + "</table>")


def news_tags(day: date) -> dict:
    """sym -> 'RESULTS' / 'NEWS' / 'NO NEWS' from the stock-news record (empty if that day was not checked)."""
    f = Path("output") / "news" / "stock_news.csv"
    if not f.exists():
        return {}
    n = pd.read_csv(f)
    n = n[n["date"].astype(str) == str(day)]
    return {r.sym: ("RESULTS" if r.n_results > 0 else "NEWS" if r.n_preopen > 0 else "NO NEWS") for r in n.itertuples()}


def build(day: date) -> tuple[str, str, str]:
    tag = f"{day:%Y%m%d}"
    if market_closed(day):
        subj = f"ABHI Paper Trading {day:%d %b %Y} | MARKET CLOSED today - no trades"
        txt = (f"ABHI Paper Trading - {day:%A %d %b %Y}\n\nThe market was closed today (no stock price moved and volume was zero all day, a holiday). "
               "No trades were taken and nothing is scored. The test carries on at the next trading day.")
        html = (f'<html><body style="margin:0;background:{BG};font-family:{FONT};"><div style="max-width:640px;margin:22px auto;background:#fff;border-radius:14px;padding:26px;">'
                f'<div style="font-size:19px;font-weight:700;color:{INK};">ABHI Paper Trading</div><div style="color:{MUTED};font-size:12.5px;margin-top:3px;">{day:%A, %d %B %Y}</div>'
                f'<div style="margin-top:16px;background:{MUTED};color:#fff;border-radius:8px;padding:12px 14px;font-size:13px;font-weight:600;">Market closed today (holiday): no trades, nothing scored.</div>'
                f'<div style="margin-top:12px;font-size:13px;color:{INK};line-height:1.6;">The recorder ran, but not one stock price moved and volume was zero all day. The test carries on at the next trading day.</div></div></body></html>')
        return subj, txt, html
    paper = _read(LIVE / f"{tag}_paper.md")
    status = _read(LIVE / "recorder_status.txt") or "no recorder heartbeat file"
    err = _read(LIVE / f"{tag}_paper_error.txt")
    ran = paper is not None
    live = (not ran) and day == date.today() and datetime.now().time() < datetime(2000, 1, 1, 15, 33).time()

    from . import strangle_paper as SP, console_data as CD
    cfg = CD.load_capital()
    base_cap = float(cfg["intraday_capital"]) or START_CAPITAL
    lev = float(cfg["intraday_lev"])
    ym = day.strftime("%Y-%m")
    f_today = day_trades_e(day, size_by_gap=True, cap=base_cap, n=4, lev=lev) if cfg["intraday_enabled"] else pd.DataFrame()
    f_today_rs = float(f_today["net_rs"].sum()) if len(f_today) else 0.0
    f_today_cash = float(f_today["value"].sum()) if len(f_today) else 0.0
    f_today_pct = (100.0 * f_today_rs / f_today_cash) if f_today_cash else 0.0
    f_mtd_rs, f_mtd_cash, f_mtd_n, f_mtd_w = 0.0, 0.0, 0, 0
    mtd_days = []
    if cfg["intraday_enabled"]:
        for qf in sorted(LIVE.glob("*_quotes.csv")):
            qd = date(int(qf.stem[:4]), int(qf.stem[4:6]), int(qf.stem[6:8]))
            if qd.strftime("%Y-%m") == ym and qd <= day and not market_closed(qd):
                df_q = day_trades_e(qd, size_by_gap=True, cap=base_cap, n=4, lev=lev)
                d_rs = float(df_q["net_rs"].sum()) if len(df_q) else 0.0
                d_cash = float(df_q["value"].sum()) if len(df_q) else 0.0
                d_n = len(df_q)
                d_w = int((df_q["net_rs"] > 0).sum()) if d_n else 0
                f_mtd_rs += d_rs
                f_mtd_cash += d_cash
                f_mtd_n += d_n
                f_mtd_w += d_w
                mtd_days.append((qd, d_n, d_cash, d_rs))
    f_mtd_pct = 100.0 * f_mtd_rs / base_cap
    f_mtd_wr = (100.0 * f_mtd_w / f_mtd_n) if f_mtd_n else 0.0

    live_lots = {}
    if day == date.today():
        try:
            import urllib.request
            live_lots = json.loads(urllib.request.urlopen("http://127.0.0.1:8877/api/live", timeout=2).read()).get("lots_live") or {}
        except Exception:
            live_lots = {}

    fo_lines, fo_text = [], []
    fo_open_rs, fo_mtd_rs = 0.0, 0.0
    for k_id, label, st_path in (("v2", "V2 Weekly Strangle", SP.STATE_V2), ("v3", "V3 1-Day Iron Condor", SP.STATE_V3)):
        st = SP.load_state(st_path)
        cl = st.get("closed") or []
        cl_mtd = [c for c in cl if str(c.get("expiry", ""))[:7] == ym]
        mtd_rs = sum(float(c.get("pnl_rs", 0)) for c in cl_mtd)
        all_rs = sum(float(c.get("pnl_rs", 0)) for c in cl)
        fo_mtd_rs += mtd_rs
        op = st.get("open")
        op_txt, op_plain = "No open position", "none"
        if op:
            mk = live_lots.get(k_id) or CD._mark(st)
            u_rs = float(mk["unreal_rs"]) if mk else 0.0
            fo_open_rs += u_rs
            op_txt = f"Open {op['kp']:.0f}PE / {op['kc']:.0f}CE (exp {op['expiry']}, credit {op['credit']:.1f} pts) &rarr; <b style=\"color:{col(u_rs)};\">{rs(u_rs)}</b>"
            op_plain = f"Open {op['kp']:.0f}PE/{op['kc']:.0f}CE exp {op['expiry']} -> {rs(u_rs)}"
        fo_lines.append(f"<b>{label}:</b> {op_txt} | {day:%b} closed ({len(cl_mtd)}): <b style=\"color:{col(mtd_rs)};\">{rs(mtd_rs)}</b> | All-time ({len(cl)}): <b style=\"color:{col(all_rs)};\">{rs(all_rs)}</b>")
        fo_text.append(f"  {label}: {op_plain} | {day:%b} closed: {rs(mtd_rs)} | All-time: {rs(all_rs)}")

    subject = (f"ABHI FIRE {day:%d %b %Y} | Update {datetime.now():%H:%M} | {day:%b} MTD {rs(f_mtd_rs)}"
               if live else f"ABHI FIRE {day:%d %b %Y} | Today {rs(f_today_rs)} | {day:%b} MTD {rs(f_mtd_rs)}"
               if ran else f"ABHI FIRE {day:%d %b %Y} | NO REPORT TODAY - recorder did not run")

    # ---- banner
    if live:
        bcol, btxt = "#2563eb", f"Live FIRE update at {datetime.now():%H:%M}: market is open, final report arrives after 15:45"
    elif ran:
        bcol, btxt = (GREEN, "FIRE Strategy · Market closed, today's trades scored") if len(f_today) else (MUTED, "FIRE Strategy · Market closed, no stocks qualified today")
    else:
        bcol, btxt = RED, "The recorder did not produce a report today"
    banner = (f'<tr><td style="padding:16px 26px 0;"><div style="background:{bcol};color:#fff;border-radius:8px;padding:10px 14px;'
              f'font-size:13px;font-weight:600;font-family:{FONT};">{esc(btxt)}</div>')
    if not ran and not live:
        banner += (f'<div style="font-size:12px;color:{MUTED};margin-top:8px;font-family:{FONT};">Recorder status: {esc(status)}'
                   + (f'<br>Error: {esc(err[:300])}' if err else "") + "</div>")
    banner += "</td></tr>"

    # ---- tiles (FIRE ONLY)
    tiles = ('<tr><td style="padding:16px 21px 0;"><table width="100%" cellpadding="0" cellspacing="0" role="presentation"><tr>'
             + tile("FIRE Intraday Today", rs(f_today_rs), col(f_today_rs), f"{f_today_pct:+.2f}% on {rs(f_today_cash, False)} used ({len(f_today)} trades)" if cfg["intraday_enabled"] else "Paused in Allocation")
             + tile(f"FIRE Intraday {day:%b} MTD", rs(f_mtd_rs), col(f_mtd_rs), f"{f_mtd_pct:+.2f}% · {f_mtd_wr:.0f}% WR ({f_mtd_n} trades)")
             + tile("Total Cash Used Today", rs(f_today_cash, False), INK, f"Base {rs(base_cap, False)} · {lev:.1f}x cap {rs(base_cap * lev, False)}")
             + tile("FIRE F&O (V2+V3)", rs(fo_open_rs), col(fo_open_rs), (f"Open MTM | {day:%b} closed {rs(fo_mtd_rs)}") if cfg["fo_enabled"] else "Paused in Allocation")
             + "</tr></table></td></tr>")

    # ---- FIRE traded stocks today
    if len(f_today):
        fire_rows = ""
        for _, r in f_today.iterrows():
            buy = r["side"] == "LONG"
            act = "BUY" if buy else "SELL"
            st_tag = ' <span style="font-size:10px;color:#b91c1c;">(STOPPED)</span>' if r.get("stopped") else ""
            fire_rows += ("<tr>" + td(esc(r["sym"]) + st_tag, bold=True)
                          + td(f'<span style="color:{GREEN if buy else RED};font-weight:700;">{act}</span>')
                          + td(f"{r['gap'] * 100:+.1f}%", "right")
                          + td(f"{int(r['qty'])}", "right")
                          + td(rs(r["value"], False), "right")
                          + td(f"{r['entry']:,.2f}", "right")
                          + td(f"{r['exit']:,.2f}", "right")
                          + td(f"{r['net% normal']:+.2f}%", "right", col(r["net% normal"]))
                          + td(rs(r["net_rs"]), "right", col(r["net_rs"]), True) + "</tr>")
        fire_rows += ("<tr>" + '<td colspan="4" align="right" style="padding:10px 8px;font-size:13px;font-weight:700;">Total Cash Used</td>'
                      + f'<td align="right" style="padding:10px 8px;font-size:13px;font-weight:700;">{rs(f_today_cash, False)}</td>'
                      + '<td colspan="3" align="right" style="padding:10px 8px;font-size:13px;font-weight:700;">Net Today</td>'
                      + f'<td align="right" style="padding:10px 8px;font-size:14px;font-weight:800;color:{col(f_today_rs)};">{rs(f_today_rs)}</td></tr>')
        fire_tbl = ('<table width="100%" cellpadding="0" cellspacing="0" role="presentation"><tr>'
                    + th("Stock") + th("Side") + th("Gap", "right") + th("Qty", "right") + th("Cash Used", "right") + th("In", "right") + th("Out", "right")
                    + th("Net %", "right") + th("Net Rs", "right") + "</tr>" + fire_rows + "</table>")
    else:
        fire_tbl = f'<div style="font-size:13px;color:{MUTED};">No FIRE Intraday stocks triggered today.</div>'

    sections = section("FIRE Intraday · Today's Traded Stocks (2.6x)", fire_tbl)
    sections += section("FIRE F&O Options (V2 Weekly Strangle + V3 1-Day Iron Condor)",
                        f'<div style="font-size:13px;line-height:1.75;color:{INK};font-family:{FONT};">' + "<br>".join(fo_lines) + "</div>")

    if mtd_days:
        drows = ""
        run_bal = START_CAPITAL
        bal_rows = []
        for qd, d_n, d_cash, d_rs in mtd_days:
            run_bal += d_rs
            bal_rows.append((qd, d_n, d_cash, d_rs, run_bal))
        for qd, d_n, d_cash, d_rs, b_v in reversed(bal_rows):
            drows += ("<tr>" + td(f"{qd:%a %d %b}") + td(str(d_n), "right") + td(rs(d_cash, False), "right")
                      + td(rs(d_rs), "right", col(d_rs), True) + td(rs(b_v, False), "right") + "</tr>")
        sections += section(f"FIRE Intraday · {day:%B %Y} Day-by-Day",
                            '<table width="100%" cellpadding="0" cellspacing="0" role="presentation"><tr>'
                            + th("Date") + th("Trades", "right") + th("Cash Used", "right") + th("Net Profit", "right") + th("Running Capital", "right") + "</tr>" + drows + "</table>")

    foot = "FIRE Strategy Paper Report (Intraday 2.6x Gap-Fade + F&O V2/V3). Paper trading only, all brokerage/STT/slippage deducted."
    body = (f'<div style="background:{BG};padding:22px 10px;font-family:{FONT};"><table align="center" width="640" cellpadding="0" '
            f'cellspacing="0" role="presentation" style="max-width:640px;width:100%;background:#fff;border-radius:14px;overflow:hidden;">'
            f'<tr><td bgcolor="#1e293b" style="background-color:#1e293b;padding:20px 26px;"><div style="color:#fff;font-size:19px;font-weight:700;'
            f'font-family:{FONT};">ABHI · FIRE Strategy Report</div><div style="color:#cbd5e1;font-size:12.5px;margin-top:3px;font-family:{FONT};">'
            f'End-of-day results &middot; {day:%A, %d %B %Y}</div></td></tr>'
            + banner + tiles + sections
            + f'<tr><td style="padding:22px 26px 24px;"><div style="border-top:1px solid {LINE};padding-top:12px;color:{MUTED};font-size:11px;'
              f'line-height:1.6;font-family:{FONT};">{esc(foot)}</div></td></tr></table></div>')
    html = (f'<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{esc(subject)}</title></head><body style="margin:0;padding:0;background:{BG};">{body}</body></html>')

    lines = [
        f"ABHI FIRE Strategy Report - {day:%A %d %b %Y}",
        "",
        f"FIRE Intraday Today: {rs(f_today_rs)} ({f_today_pct:+.2f}% on {rs(f_today_cash, False)} cash used, {len(f_today)} trades)",
        f"FIRE Intraday {day:%b %Y} MTD: {rs(f_mtd_rs)} ({f_mtd_pct:+.2f}%, {f_mtd_wr:.0f}% WR, {f_mtd_n} trades)",
        f"FIRE F&O (V2+V3): Open MTM {rs(fo_open_rs)} | {day:%b} Closed {rs(fo_mtd_rs)}",
        "",
        "Traded Stocks Today:",
    ]
    if len(f_today):
        for _, r in f_today.iterrows():
            lines.append(f"  {r['side']} {r['sym']} qty {int(r['qty'])} cash {rs(r['value'], False)} in {r['entry']:,.2f} out {r['exit']:,.2f} ({r['net% normal']:+.2f}%) {rs(r['net_rs'])}")
    else:
        lines.append("  None")
    lines += ["", "F&O Options (V2+V3):", *fo_text]
    text = "\n".join(lines)
    return subject, text, html

    # ---- today's trades
    if len(t):
        rows = ""
        for _, r in t.iterrows():
            buy = r["side"] == "LONG"
            action = "BUY" if buy else "SELL (short)"
            first, second = ("BUY", "SELL") if buy else ("SELL", "BUY")
            tag = tags.get(r["sym"], "") + (" - B FOLLOWS" if r.get("strong") else "") + (" - STOPPED" if r.get("stopped") else "")
            tagh = (f'<br><span style="font-size:10px;color:{MUTED};font-weight:600;">{tag}</span>' if tag else "")
            rows += ("<tr>" + td(esc(r["sym"]) + tagh, bold=True)
                     + td(f'<span style="color:{GREEN if buy else RED};font-weight:700;">{action}</span>')
                     + td(f"{r['gap'] * 100:+.1f}%", "right")
                     + td(f"{int(r['qty'])}", "right")
                     + td(f"{r['entry']:,.2f}", "right") + td(f"{r['exit']:,.2f}", "right")
                     + td(f"{r['net% normal']:+.2f}%", "right", col(r["net% normal"]))
                     + td(rs(r["net_rs"]), "right", col(r["net_rs"]), True) + "</tr>")
        rows += ("<tr>" + f'<td colspan="7" align="right" style="padding:10px 8px;font-size:13px;font-weight:700;font-family:{FONT};">Net today</td>'
                 + f'<td align="right" style="padding:10px 8px;font-size:14px;font-weight:800;color:{col(today_net)};font-family:{FONT};">{rs(today_net)}</td></tr>')
        trades_html = ('<table width="100%" cellpadding="0" cellspacing="0" role="presentation"><tr>'
                       + th("Stock") + th("Action") + th("Gap", "right") + th("Qty", "right") + th("In", "right") + th("Out", "right")
                       + th("Net %", "right") + th("Net Rs", "right") + "</tr>" + rows + "</table>"
                       + f'<div style="font-size:11px;color:{MUTED};margin-top:6px;font-family:{FONT};">Bought or sold at the open and closed at 15:15, with no stop (each trade is one fifth of the current balance, so even a 25% move against it costs about 5% of the account). '
                         f'Net = after brokerage, taxes and slippage.</div>')
    else:
        trades_html = (f'<div style="font-size:13px;color:{MUTED};font-family:{FONT};padding:6px 0;">'
                       f'{"No stock opened 4% to 20% away from yesterday&#39;s close, so nothing was bought or sold." if ran else "No trades were recorded."}</div>')
    sections = section("Today's buys and sells", trades_html)
    if live:
        sections = section("Recorder status", f'<div style="font-size:13px;line-height:1.7;color:{INK};font-family:{FONT};">{esc(status)}<br>'
                           f'No trades are closed yet. Trades are scored at 15:15 and appear in the final report.</div>') + movers(day)

    # ---- FIRE Strategy: Intraday (2.4x) Today + MTD + Traded Stocks, and F&O (V2 + V3)
    fire_text_lines = []
    try:
        from . import strangle_paper as SP, console_data as CD
        ym = day.strftime("%Y-%m")
        f_today = day_trades_e(day, lev=2.4)
        f_today_rs = float(f_today["net_rs"].sum()) if len(f_today) else 0.0
        f_today_pct = 100.0 * f_today_rs / START_CAPITAL
        f_mtd_rs, f_mtd_n, f_mtd_w = 0.0, 0, 0
        for qf in sorted(LIVE.glob("*_quotes.csv")):
            qd = date(int(qf.stem[:4]), int(qf.stem[4:6]), int(qf.stem[6:8]))
            if qd.strftime("%Y-%m") == ym and qd <= day:
                df_q = day_trades_e(qd, lev=2.4)
                if len(df_q):
                    f_mtd_rs += float(df_q["net_rs"].sum())
                    f_mtd_n += len(df_q)
                    f_mtd_w += int((df_q["net_rs"] > 0).sum())
        f_mtd_pct = 100.0 * f_mtd_rs / START_CAPITAL
        f_mtd_wr = (100.0 * f_mtd_w / f_mtd_n) if f_mtd_n else 0.0

        fire_rows = ""
        if len(f_today):
            for _, r in f_today.iterrows():
                buy = r["side"] == "LONG"
                act = "BUY" if buy else "SELL"
                st_tag = ' <span style="font-size:10px;color:#b91c1c;">(STOPPED)</span>' if r.get("stopped") else ""
                fire_rows += ("<tr>" + td(esc(r["sym"]) + st_tag, bold=True)
                              + td(f'<span style="color:{GREEN if buy else RED};font-weight:700;">{act}</span>')
                              + td(f"{r['gap'] * 100:+.1f}%", "right")
                              + td(f"{int(r['qty'])}", "right")
                              + td(f"{r['entry']:,.2f}", "right")
                              + td(f"{r['exit']:,.2f}", "right")
                              + td(f"{r['net% normal']:+.2f}%", "right", col(r["net% normal"]))
                              + td(rs(r["net_rs"]), "right", col(r["net_rs"]), True) + "</tr>")
            fire_tbl = ('<table width="100%" cellpadding="0" cellspacing="0" role="presentation" style="margin-top:8px;"><tr>'
                        + th("Stock") + th("Side") + th("Gap", "right") + th("Qty", "right") + th("In", "right") + th("Out", "right")
                        + th("Net %", "right") + th("Net Rs", "right") + "</tr>" + fire_rows + "</table>")
        else:
            fire_tbl = f'<div style="font-size:12.5px;color:{MUTED};margin-top:6px;">No FIRE Intraday stocks triggered today.</div>'

        fo_lines = []
        fo_open_rs, fo_mtd_rs = 0.0, 0.0
        for label, st_path in (("V2 Weekly Strangle", SP.STATE_V2), ("V3 1-Day Iron Condor", SP.STATE_V3)):
            st = SP.load_state(st_path)
            cl = st.get("closed") or []
            cl_mtd = [c for c in cl if str(c.get("expiry", ""))[:7] == ym]
            mtd_rs = sum(float(c.get("pnl_rs", 0)) for c in cl_mtd)
            all_rs = sum(float(c.get("pnl_rs", 0)) for c in cl)
            fo_mtd_rs += mtd_rs
            op = st.get("open")
            op_txt = "No open position"
            if op:
                mk = CD._mark(st)
                u_rs = float(mk["unreal_rs"]) if mk else 0.0
                fo_open_rs += u_rs
                op_txt = f"Open {op['kp']:.0f}PE / {op['kc']:.0f}CE (exp {op['expiry']}, credit {op['credit']:.1f} pts) &rarr; <b style=\"color:{col(u_rs)};\">{rs(u_rs)}</b>"
            fo_lines.append(f"<b>{label}:</b> {op_txt} | Month closed ({len(cl_mtd)}): <b style=\"color:{col(mtd_rs)};\">{rs(mtd_rs)}</b> | All-time ({len(cl)}): <b style=\"color:{col(all_rs)};\">{rs(all_rs)}</b>")

        fire_head = (
            f'<div style="font-size:13px;line-height:1.7;color:{INK};font-family:{FONT};">'
            f'<b>FIRE Intraday (2.4x):</b> Today <b style="color:{col(f_today_rs)};">{rs(f_today_rs)} ({f_today_pct:+.2f}%)</b> ({len(f_today)} trades) '
            f'| Month ({day:%b %Y}) <b style="color:{col(f_mtd_rs)};">{rs(f_mtd_rs)} ({f_mtd_pct:+.2f}%)</b> ({f_mtd_n} trades, {f_mtd_wr:.0f}% WR)'
            f'</div>'
        )
        fo_html = (
            f'<div style="font-size:12.5px;line-height:1.7;color:{INK};font-family:{FONT};margin-top:10px;padding-top:10px;border-top:1px solid {LINE};">'
            + f'<b>FIRE F&amp;O Options (V2 + V3):</b> Open MTM <b style="color:{col(fo_open_rs)};">{rs(fo_open_rs)}</b> | Month closed <b style="color:{col(fo_mtd_rs)};">{rs(fo_mtd_rs)}</b><br>'
            + "<br>".join(fo_lines)
            + "</div>"
        )
        sections = section(f"FIRE Strategy · Today & {day:%B %Y} MTD (Intraday + F&O)", fire_head + fire_tbl + fo_html) + sections
        fire_text_lines = [
            f"FIRE Intraday (2.4x): Today {rs(f_today_rs)} ({f_today_pct:+.2f}%) | {day:%b %Y} MTD {rs(f_mtd_rs)} ({f_mtd_pct:+.2f}%, {f_mtd_wr:.0f}% WR)",
            f"FIRE F&O (V2+V3): Open MTM {rs(fo_open_rs)} | {day:%b %Y} Closed {rs(fo_mtd_rs)}",
        ]
        for _, r in f_today.iterrows():
            fire_text_lines.append(f"  FIRE {r['side']} {r['sym']} qty {int(r['qty'])} in {r['entry']:,.2f} out {r['exit']:,.2f} {rs(r['net_rs'])}")
    except Exception:
        pass

    # ---- System A (fade every gap) against System B (follow strong-news gaps, fade the rest)
    if len(h):
        tA = day_trades(day, "A", cap=cap_before(h, day, "net"))
        tB = day_trades(day, "A", cap=cap_before(h, day, "net_b"))
        today_a = float(tA["net_rs"].sum()) if len(tA) else 0.0
        tota = float(h["net"].sum())
        tb = float(tB["b_net_rs"].sum()) if len(tB) else 0.0
        tcn = day_trades(day, "C", cap=cap_before(h, day, "net_c"))
        tcv = float(tcn["net_rs"].sum()) if len(tcn) else 0.0
        totb, totc, totd, tote = float(h["net_b"].sum()), float(h["net_c"].sum()), float(h["net_d"].sum()), float(h["net_e"].sum())
        totf, totg = float(h["net_f"].sum()), float(h["net_g"].sum())
        toth, totl = float(h["net_h"].sum()), float(h["net_l"].sum())
        thn = day_trades_e(day, size_by_gap=True, cap=cap_before(h, day, "net_h"), n=4, lev=2.6)
        tln = day_trades_e(day, size_by_gap=True, cap=cap_before(h, day, "net_l"), n=4, lev=3.0)
        thv, tlv = (float(thn["net_rs"].sum()) if len(thn) else 0.0), (float(tln["net_rs"].sum()) if len(tln) else 0.0)
        tfn = day_trades_e(day, size_by_gap=True, cap=cap_before(h, day, "net_f"))
        tgn = day_trades_e(day, size_by_gap=True, skip_lock=True, cap=cap_before(h, day, "net_g"))
        tfv, tgv = (float(tfn["net_rs"].sum()) if len(tfn) else 0.0), (float(tgn["net_rs"].sum()) if len(tgn) else 0.0)
        ten = day_trades_e(day, cap=cap_before(h, day, "net_e"))
        tev = float(ten["net_rs"].sum()) if len(ten) else 0.0
        tdn = day_trades(day, "D", cap=cap_before(h, day, "net_d"))
        tdv = float(tdn["net_rs"].sum()) if len(tdn) else 0.0
        nstrong = int(tA["strong"].sum()) if len(tA) else 0
        rowsab = ""
        for name, today_v, tot_v, nt in (("E: first rule - gaps 4-20%, 5 trades of Rs 12k, no stop", tev, tote, int(h["trades_e"].sum())),
                                         ("F: E, but more money on bigger gaps", tfv, totf, int(h["trades_f"].sum())),
                                         ("G: F, and skip price-limit-locked gaps", tgv, totg, int(h["trades_g"].sum())),
                                         ("H: CHOSEN PLAN - F sizing, 4 biggest gaps, 2x size, no stop", thv, toth, int(h["trades_h"].sum())),
                                         ("L: H at 3x size (stretch test)", tlv, totl, int(h["trades_l"].sum())),
                                         ("A: original - 4-12%, 3 trades of Rs 20k, 5%/10% stops", today_a, tota, int(h["trades"].sum())),
                                         ("B: A, but follow strong-news gaps", tb, totb, int(h["trades"].sum())),
                                         ("C: A, only gaps with no results news", tcv, totc, int(h["trades_c"].sum())),
                                         ("D: A, only gaps of 6% or more", tdv, totd, int(h["trades_d"].sum()))):
            rowsab += ("<tr>" + td(name, bold=True) + td(str(nt), "right") + td(rs(today_v), "right", col(today_v), True)
                       + td(rs(tot_v), "right", col(tot_v), True) + td(rs(START_CAPITAL + tot_v, False), "right") + "</tr>")
        sections += section("Paper accounts, same market days (E is the main rule)",
                            '<table width="100%" cellpadding="0" cellspacing="0" role="presentation"><tr>' + th("System") + th("Trades", "right")
                            + th("Today", "right") + th("So far", "right") + th("Balance", "right") + "</tr>" + rowsab + "</table>"
                            + f'<div style="font-size:11px;color:{MUTED};margin-top:6px;font-family:{FONT};">The main rule is E; A to D are kept for comparison. B trades the same stocks as A but follows the '
                              f'strong-news gaps ({nstrong} today). C trades only gaps with no results headline and D only gaps of 6% or more, so both take fewer trades. '
                              f'Whichever ends ahead on 7 Dec, with enough trades behind it, becomes the rule.</div>')

    # ---- day by day
    if len(h):
        rows = ""
        for _, r in h.iloc[::-1].head(15).iterrows():
            rows += ("<tr>" + td(f"{r['day']:%a %d %b}") + td(str(int(r["trades_e"])), "right")
                     + td(rs(r["net_e"]), "right", col(r["net_e"]), True) + td(rs(r["balance_e"], False), "right") + "</tr>")
        sections += section("Day by day",
                            '<table width="100%" cellpadding="0" cellspacing="0" role="presentation"><tr>' + th("Date") + th("Trades", "right")
                            + th("Net profit", "right") + th("Balance", "right") + "</tr>" + rows + "</table>")

    # ---- investor account
    if inv:
        parts = [f"Cash {rs(inv['cash'], False)}"]
        for sym, qty, cost, px, when in inv["pos"]:
            parts.append(f"{esc(sym)}: {qty:g} shares, bought at {cost:,.2f}, last {px:,.2f} ({when}), "
                         f'<b style="color:{col(px - cost)};">{rs(qty * (px - cost))} ({100 * (px / cost - 1):+.2f}%)</b>')
        sections += section("Long-term paper account (separate)",
                            f'<div style="font-size:13px;line-height:1.7;color:{INK};font-family:{FONT};">' + "<br>".join(parts) + "</div>")

    try:                                                   # forward news test: today's morning call and the running scoreboard
        from . import news_recorder as NR
        parts = []
        if NR.CALLS.exists():
            c = pd.read_csv(NR.CALLS)
            c = c[c["date"].astype(str) == str(day)]
            if len(c):
                r = c.iloc[0]
                parts.append(f"<b>Morning call ({str(r['made_at'])[11:16]}, before the open): {r['direction']} - {r['confidence']}</b><br>"
                             f"Chart {'UP' if r['chart_signal'] > 0 else 'DOWN'}; news score {r['news_score'] if str(r['news_score']) != 'nan' else 'n/a'} "
                             f"from {int(r['n_headlines'])} overnight headlines; combined 65% chart + 35% news = {r['combined']:+.2f}")
            else:
                parts.append("No morning call was made today (the recorder must run before 09:10).")
        parts += [esc(x) for x in NR.board_lines()]
        sections += section("News test (forward record, no hindsight)",
                            f'<div style="font-size:13px;line-height:1.7;color:{INK};font-family:{FONT};">' + "<br>".join(parts) + "</div>")
    except Exception:
        pass

    try:
        from . import stock_news as SN
        sections += section("Company news before the open: does it change the result?",
                            f'<div style="font-size:13px;line-height:1.7;color:{INK};font-family:{FONT};">'
                            + "<br>".join(esc(x) for x in SN.summary_lines())
                            + f'<br><span style="color:{MUTED};font-size:11px;">Tag under each stock: RESULTS = earnings headline, NEWS = other company headline, '
                              f'NO NEWS = none found, all published before 09:15. Small samples; judge after about 30 days.</span></div>')
    except Exception:
        pass

    foot = ("Paper test, not real orders. Main rule (System E): Rs 60,000 start, the 5 biggest gaps each day (4% to 20% from yesterday's close, both directions), "
            "one fifth of the CURRENT balance per trade (it grows after a profit and shrinks after a loss), no stop, exit at 15:15, all costs deducted. A few weeks of days is a small sample, so judge the strategy "
            "after the full month, not on one day. Pass mark for 7 Dec (set in advance): average net per trade above zero after costs over at least 40 trades, "
            "and no single day losing more than Rs 3,000.")
    body = (f'<div style="background:{BG};padding:22px 10px;font-family:{FONT};"><table align="center" width="640" cellpadding="0" '
            f'cellspacing="0" role="presentation" style="max-width:640px;width:100%;background:#fff;border-radius:14px;overflow:hidden;">'
            f'<tr><td bgcolor="#1e293b" style="background-color:#1e293b;padding:20px 26px;"><div style="color:#fff;font-size:19px;font-weight:700;'
            f'font-family:{FONT};">ABHI Paper Trading</div><div style="color:#cbd5e1;font-size:12.5px;margin-top:3px;font-family:{FONT};">'
            f'End-of-day report &middot; {day:%A, %d %B %Y}</div></td></tr>'
            + banner + tiles + sections
            + f'<tr><td style="padding:22px 26px 24px;"><div style="border-top:1px solid {LINE};padding-top:12px;color:{MUTED};font-size:11px;'
              f'line-height:1.6;font-family:{FONT};">{esc(foot)}</div></td></tr></table></div>')
    html = (f'<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{esc(subject)}</title></head><body style="margin:0;padding:0;background:{BG};">{body}</body></html>')

    lines = [f"ABHI Paper Trading - {day:%A %d %b %Y}", "",
             f"Net profit today: {rs(today_net)} ({len(t)} trades)", f"Net profit so far: {rs(total_net)} ({days} days)",
             f"End balance: {rs(balance, False)} (started {rs(START_CAPITAL, False)})", ""]
    for _, r in t.iterrows():
        lines.append(f"  {'BUY ' if r['side'] == 'LONG' else 'SELL'} {r['sym']}  qty {int(r['qty'])}  in {r['entry']:,.2f}  out {r['exit']:,.2f}  {rs(r['net_rs'])}")
    if not ran:
        lines.append(f"The recorder did not produce a report today. Status: {status}")
    if fire_text_lines:
        lines += ["", *fire_text_lines]
    text = "\n".join(lines)
    return subject, text, html


def send(subject: str, text: str, html: str, to: str) -> None:
    pw = os.environ.get("GMAIL_APP_PASSWORD", "").replace(" ", "")
    if not pw:
        raise SystemExit("GMAIL_APP_PASSWORD is not set, so nothing was emailed. The report was saved in output/.")
    sender = os.environ.get("ABHI_MAIL_FROM", to)
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, f"ABHI Paper Trading <{sender}>", to
    msg.set_content(text)
    msg.add_alternative(html, subtype="html")
    ctx = ssl.create_default_context()
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ctx, timeout=60) as s:
            s.login(sender, pw)
            s.send_message(msg)
    except (smtplib.SMTPServerDisconnected, OSError):
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=60) as s:
            s.starttls(context=ctx)
            s.login(sender, pw)
            s.send_message(msg)


def main() -> int:
    ap = argparse.ArgumentParser(description="End-of-day paper test email")
    ap.add_argument("--date", help="YYYY-MM-DD (default today)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    day = date.fromisoformat(a.date) if a.date else date.today()
    subject, text, html = build(day)
    out = Path("output") / f"daily_report_{day}.html"
    out.write_text(html, encoding="utf-8")
    if a.dry_run:
        print(subject, "\nsaved", out)
        return 0
    to = os.environ.get("ABHI_MAIL_TO", "").strip()
    if not to:
        raise SystemExit("ABHI_MAIL_TO is not set in .env, so nothing was emailed. The report was saved in output/.")
    send(subject, text, html, to)
    print(f"{datetime.now():%H:%M} emailed: {subject}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
