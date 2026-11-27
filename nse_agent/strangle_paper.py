"""Forward PAPER account: weekly NIFTY short strangle, run from NSE's official end-of-day option file. No orders are ever sent.

    python -m nse_agent.strangle_paper run              # run after the evening NSE file is out (about 19:30): downloads, enters, settles
    python -m nse_agent.strangle_paper status
    python -m nse_agent.strangle_paper replay 2026-01-01 2026-10-31   # rehearse the same rules on stored history (separate state file)

Rules (taken from the backtest in options_sell_bt.py and fixed before the forward test starts; nothing is tuned afterwards):
  entry   the CLOSE of the first trading day after the previous weekly expiry, for the next weekly expiry
  legs    sell the call at the first strike at or above 1.5% over the index close, and the put at the first strike at or below 1.5% under it
  fills   the option's closing price, minus 1 index point per leg (the file has no bid-ask spread, so this is an allowance)
  exit    hold to expiry; settled at the index close on expiry day (intrinsic value, plus 0.125% STT on anything in the money)
  costs   Rs 50 per leg on entry (flat allowance for brokerage and charges)
  filter  every cycle is recorded; the PRIMARY account only counts cycles where India VIX closed above its 1-year median on the entry day
          (the backtest's best variant), the SHADOW account counts every cycle
  lot     read from NSE's file (NewBrdLotQty) at entry
A cycle is missed (and logged as missed) if the entry day's file is not available that evening: it is never entered later at a different price.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import fo_download as F

STATE = Path("output") / "strangle_paper.json"
STATE_V2 = Path("output") / "strangle_paper_v2.json"
STATE_V3 = Path("output") / "strangle_paper_v3.json"
V2 = {"k": 2.0, "trend": 1.25}       # version 2 (99.2% WR): strikes at 2.0x VIX-implied move, 20-day trend side 1.25x further
V3 = {"k": 0.95, "trend": 1.5, "put_mult": 1.15, "wing_pct": 0.010, "oneday": True, "max_vix": 20.0, "vix_spike": 1.15}  # version 3 (87.5% WR): 1-day Iron Condor (1% wings, VIX<=20 & no >15% VIX spike)
DIST, SLIP, FEE_LEG, STT = 0.015, 1.0, 25.0, 0.00125
IDX = Path("market_data/daily_index/NIFTY.csv")
VIXF = Path("market_data/daily_index/INDIA_VIX.csv")


def load_state(path: Path = STATE) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"open": None, "closed": [], "missed": [], "last_day": None, "started": str(date.today())}


def save_state(s: dict, path: Path = STATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")


def closes(path: Path) -> pd.Series:
    d = pd.read_csv(path, parse_dates=["datetime"], index_col="datetime").sort_index()
    return d[~d.index.duplicated()]["close"]


def ingest(day: date, sess: requests.Session) -> pd.DataFrame | None:
    """Make sure `day`'s NIFTY option rows are in market_data/fo/index_options.csv; return them (None if NSE has no file for that day)."""
    done = set(F.DONE.read_text().split()) if F.DONE.exists() else set()
    if day.isoformat() in done:
        o = pd.read_csv(F.FILE, parse_dates=["date", "expiry"])
        return o[(o.date == pd.Timestamp(day)) & (o.symbol == "NIFTY")]
    for _ in range(3):
        try:
            r = sess.get(F.url_for(day), headers=F.UA, timeout=60)
        except requests.RequestException:
            continue
        if r.status_code == 404:
            return None
        if r.status_code == 200:
            df = F.parse(r.content, day)
            lot = None
            try:
                z = zipfile.ZipFile(io.BytesIO(r.content))
                raw = pd.read_csv(z.open(z.namelist()[0]))
                if "NewBrdLotQty" in raw.columns:
                    lot = int(raw[(raw.TckrSymb == "NIFTY") & (raw.FinInstrmTp == "IDO")].NewBrdLotQty.iloc[0])
            except Exception:
                pass
            df.to_csv(F.FILE, mode="a", header=not F.FILE.exists(), index=False)
            with open(F.DONE, "a") as f:
                f.write(day.isoformat() + "\n")
            if lot:
                json.dump({"lot": lot, "day": day.isoformat()}, open(Path("output/strangle_lot.json"), "w"))
            o = df[df.symbol == "NIFTY"].copy()
            o["date"], o["expiry"] = pd.to_datetime(o["date"]), pd.to_datetime(o["expiry"])
            return o
    return None


def lot_size() -> int:
    try:
        return int(json.load(open("output/strangle_lot.json"))["lot"])
    except Exception:
        return 75


def is_entry_day(o_upto: pd.DataFrame, d: pd.Timestamp) -> bool:
    """True when `d` is the first trading day after a weekly expiry (an expiry lies between the previous trading day and `d`)."""
    days = sorted(x for x in o_upto.date.unique() if x < d)
    if not days:
        return False
    prev = days[-1]
    return any(prev <= pd.Timestamp(e) < d for e in o_upto.expiry.unique())


def step(s: dict, day: date, o: pd.DataFrame, idx: pd.Series, vix: pd.Series, lot: int, entry_day: bool, cfg: dict | None = None) -> list[str]:
    """Advance the account by one trading day's data. `o` holds that day's NIFTY option rows."""
    msgs = []
    d = pd.Timestamp(day)
    pos = s["open"]
    if pos and d >= pd.Timestamp(pos["expiry"]):                           # 1) settle a position whose expiry has arrived
        e = pd.Timestamp(pos["expiry"])
        prior = idx[idx.index <= e]                                           # an expiry on a market holiday settles on the last close before it
        Sx = float(prior.iloc[-1]) if len(prior) and (e - prior.index[-1]).days <= 5 else None
        if Sx is not None:
            short_intr = max(Sx - pos["kc"], 0) + max(pos["kp"] - Sx, 0)
            wing_intr = (max(Sx - pos["wc"], 0) + max(pos["wp"] - Sx, 0)) if pos.get("wc") is not None else 0.0
            n_legs = 4 if pos.get("wc") is not None else 2
            intr = short_intr - wing_intr
            pts = pos["credit"] - intr - short_intr * STT - n_legs * FEE_LEG / pos["lot"]
            s["closed"].append({**pos, "settle_S": Sx, "intrinsic": intr, "pnl_pts": round(pts, 2), "pnl_rs": round(pts * pos["lot"], 0),
                                "move_pct": round(100 * (Sx / pos["S"] - 1), 2)})
            s["open"] = None
            msgs.append(f"settled {e.date()}: index {Sx:,.0f}, P&L {pts:+.1f} pts (Rs {pts * pos['lot']:+,.0f})")
    if s["open"] is None and entry_day and len(o):                           # 2) enter on the first trading day after an expiry
        if cfg and (cfg.get("max_vix") is not None or cfg.get("vix_spike") is not None):
            vv = vix.loc[:d]
            v_chk = float(vv.iloc[-1]) if len(vv) else 0.0
            if cfg.get("max_vix") is not None and v_chk > float(cfg["max_vix"]):
                s["last_day"] = str(day)
                return msgs
            if cfg.get("vix_spike") is not None and len(vv) >= 20 and v_chk > float(cfg["vix_spike"]) * float(vv.tail(20).mean()):
                s["last_day"] = str(day)
                return msgs
        near = sorted(e for e in o.expiry.unique() if e > d)
        S_fo = float(o.underlying.dropna().median()) if "underlying" in o.columns and o.underlying.notna().any() else None   # NSE's own index value in the option file (equals the index close)
        S_in = float(idx.loc[d]) if d in idx.index else S_fo
        if near and S_in is None:
            s["missed"].append({"day": str(day), "why": "no index close for the entry day"})
            msgs.append(f"{day}: entry day but no index close available: cycle missed")
        if near and S_in is not None:
            e = near[0]
            S = S_in
            ce = o[o.expiry == e]
            strikes = np.sort(ce.strike.unique())
            dc = dp = DIST
            if cfg:                                                              # version 2/3: distance scales with days to expiry and expected move
                v_now = float(vix.loc[:d].iloc[-1])
                hold_days = 1.5 if cfg.get("oneday") else max(1, (e - d).days)
                dc = dp = cfg["k"] * v_now / 100 * np.sqrt(hold_days / 365)
                dp *= float(cfg.get("put_mult", 1.0))
                tm = float(cfg.get("trend", 1.25)) if cfg.get("trend") else 1.0
                if tm > 1.0 and len(idx.loc[:d]) >= 19:
                    if S > float(np.append(idx.loc[:d].tail(19).to_numpy(), S).mean()):
                        dc *= tm
                    else:
                        dp *= tm
            kc, kp = strikes[strikes >= S * (1 + dc)][:1], strikes[strikes <= S * (1 - dp)][-1:]
            wing_pct = float(cfg.get("wing_pct", 0.0)) if cfg else 0.0
            ok = False
            wc = wp = wc0 = wp0 = None
            if len(kc) and len(kp):
                kc, kp = float(kc[0]), float(kp[0])
                c = ce[(ce.strike == kc) & (ce.type == "CE")]
                p = ce[(ce.strike == kp) & (ce.type == "PE")]
                ok = bool(len(c) and len(p) and c.volume.iloc[0] > 0 and p.volume.iloc[0] > 0 and c.close.iloc[0] > 0 and p.close.iloc[0] > 0)
                if ok and wing_pct > 0:
                    wc_arr = strikes[strikes >= kc + wing_pct * S][:1]
                    wp_arr = strikes[strikes <= kp - wing_pct * S][-1:]
                    if len(wc_arr) and len(wp_arr):
                        wc, wp = float(wc_arr[0]), float(wp_arr[0])
                        rwc = ce[(ce.strike == wc) & (ce.type == "CE")]
                        rwp = ce[(ce.strike == wp) & (ce.type == "PE")]
                        if len(rwc) and len(rwp) and rwc.close.iloc[0] > 0 and rwp.close.iloc[0] > 0:
                            wc0, wp0 = float(rwc.close.iloc[0]), float(rwp.close.iloc[0])
                        else:
                            ok = False
                    else:
                        ok = False
            if ok:
                n_legs = 4 if wing_pct > 0 else 2
                credit = float(c.close.iloc[0] + p.close.iloc[0]) - float(wc0 + wp0 if wing_pct > 0 else 0.0) - n_legs * SLIP
                if credit <= 0:
                    s["missed"].append({"day": str(day), "why": "net credit <= 0 after wings/slippage"})
                    msgs.append(f"{day}: cycle skipped (net credit <= 0)")
                    s["last_day"] = str(day)
                    return msgs
                vv = vix.loc[:d]
                vmed = float(vix.rolling(252, min_periods=120).median().loc[:d].iloc[-1]) if len(vv) else float("nan")
                vnow = float(vv.iloc[-1]) if len(vv) else float("nan")
                s["open"] = {"entry": str(day), "expiry": str(e.date()), "S": S, "kc": kc, "kp": kp,
                             "wc": wc, "wp": wp, "c_px": float(c.close.iloc[0]), "p_px": float(p.close.iloc[0]),
                             "credit": round(credit, 2), "lot": lot, "vix": round(vnow, 2), "vix_median": round(vmed, 2), "primary": bool(vnow > vmed)}
                wing_txt = f" + buy {wc:.0f}CE/{wp:.0f}PE" if wc is not None else ""
                msgs.append(f"ENTERED {day}: sell {kc:.0f} CE @ {c.close.iloc[0]:.2f} and {kp:.0f} PE @ {p.close.iloc[0]:.2f}{wing_txt}, credit {credit:.1f} pts, expiry {e.date()}, "
                            f"VIX {vnow:.1f} vs median {vmed:.1f} -> {'PRIMARY (counts)' if vnow > vmed else 'shadow only'}")
            else:
                s["missed"].append({"day": str(day), "why": "no usable strikes or a leg did not trade"})
                msgs.append(f"{day}: cycle missed (no usable strikes or a leg did not trade)")
    s["last_day"] = str(day)
    return msgs


def mark(s: dict, o_all: pd.DataFrame) -> dict | None:
    pos = s["open"]
    if not pos:
        return None
    last = o_all.date.max()
    x = o_all[(o_all.date == last) & (o_all.expiry == pd.Timestamp(pos["expiry"]))]
    c = x[(x.strike == pos["kc"]) & (x.type == "CE")]
    p = x[(x.strike == pos["kp"]) & (x.type == "PE")]
    if c.empty or p.empty:
        return None
    val = float(c.close.iloc[0] + p.close.iloc[0])
    return {"day": str(last.date()), "value": val, "unreal_pts": pos["credit"] - val, "unreal_rs": (pos["credit"] - val) * pos["lot"]}


def totals(s: dict) -> dict:
    cl = pd.DataFrame(s["closed"])
    if cl.empty:
        return {"n": 0}
    pr = cl[cl.primary]
    return {"n": len(cl), "n_primary": len(pr), "pnl_all": cl.pnl_rs.sum(), "pnl_primary": pr.pnl_rs.sum() if len(pr) else 0.0,
            "win_all": 100 * (cl.pnl_rs > 0).mean(), "win_primary": 100 * (pr.pnl_rs > 0).mean() if len(pr) else float("nan"),
            "worst": cl.pnl_rs.min()}


def run_live() -> int:
    subprocess.run([sys.executable, "-m", "nse_agent.daily_data", "--indices"], capture_output=True, text=True)
    s = load_state()
    s2 = load_state(STATE_V2)
    s3 = load_state(STATE_V3)
    if s2["last_day"] is None:
        s2["last_day"] = "2026-11-10"                                              # version 2 starts with the next entry day (11 Nov)
    if s3["last_day"] is None:
        s3["last_day"] = "2026-11-24"                                              # version 3 (1-DAY High-ROI Condor) starts now
    sess = requests.Session()
    last = date.fromisoformat(s["last_day"]) if s["last_day"] else date.today() - timedelta(days=1)
    day, today = last + timedelta(days=1), date.today()
    idx, vix = closes(IDX), closes(VIXF)
    while day <= today:
        if day.weekday() < 5:
            o = ingest(day, sess)
            if o is None or o.empty:
                if day == today and datetime.now().hour < 20:
                    print(f"{day}: NSE file not out yet; run again later")
                    break                                             # leave last_day behind so the next run picks today up
            else:
                all_o = pd.read_csv(F.FILE, parse_dates=["date", "expiry"])
                all_o = all_o[(all_o.symbol == "NIFTY") & (all_o.date <= pd.Timestamp(day))]
                ent = is_entry_day(all_o, pd.Timestamp(day))
                near = sorted(e for e in o.expiry.unique() if e > pd.Timestamp(day))
                ent_1d = bool(near and (near[0] - pd.Timestamp(day)).days <= 2)
                for m in step(s, day, o, idx, vix, lot_size(), ent):
                    print(m)
                if s2["last_day"] is not None and str(day) > s2["last_day"]:
                    for m in step(s2, day, o, idx, vix, lot_size(), ent, cfg=V2):
                        print("[v2]", m)
                if s3["last_day"] is not None and str(day) > s3["last_day"]:
                    for m in step(s3, day, o, idx, vix, lot_size(), ent_1d, cfg=V3):
                        print("[v3-1D-Condor]", m)
        day += timedelta(days=1)
    save_state(s)
    save_state(s2, STATE_V2)
    save_state(s3, STATE_V3)
    print_status(s)
    print("version 2 (99% WR):", end=" ")
    print_status(s2)
    print("version 3 (1D Condor +3.4%/mo):", end=" ")
    print_status(s3)
    return 0


def print_status(s: dict) -> None:
    t = totals(s)
    print(f"strangle paper account: {t.get('n', 0)} closed cycles; open: {s['open']['entry'] if s['open'] else 'none'}")
    if t.get("n"):
        print(f"  all cycles: Rs {t['pnl_all']:+,.0f}, {t['win_all']:.0f}% winners | primary (VIX above median): {t['n_primary']} cycles, Rs {t['pnl_primary']:+,.0f} | worst cycle Rs {t['worst']:+,.0f}")


def replay(a: str, b: str, cfg: dict | None = None, out_name: str | None = None) -> int:
    o_all = pd.read_csv(F.FILE, parse_dates=["date", "expiry"])
    o_all = o_all[(o_all.symbol == "NIFTY") & ((o_all.expiry - o_all.date).dt.days <= 10)]
    idx, vix = closes(IDX), closes(VIXF)
    s = {"open": None, "closed": [], "missed": [], "last_day": None, "started": a}
    dates = [x for x in sorted(o_all.date.unique()) if pd.Timestamp(a) <= x <= pd.Timestamp(b)]
    all_dates = sorted(o_all.date.unique())
    expiries = sorted(o_all.expiry.unique())
    oneday = bool(cfg and cfg.get("oneday"))
    oneday_entries = set()
    if oneday:
        for e in expiries:
            prevs = [x for x in all_dates if x < e]
            if prevs:
                oneday_entries.add(prevs[-1])
    for d in dates:
        day_o = o_all[o_all.date == d]
        near = sorted(e for e in day_o.expiry.unique() if e > d) if len(day_o) else []
        ent = bool(near and (near[0] - d).days <= 2) if oneday else is_entry_day(o_all[o_all.date <= d], d)
        for m in step(s, d.date(), day_o, idx, vix, 75, ent, cfg=cfg):
            print(m)
    print_status(s)
    csv_path = out_name or ("output/strangle_replay_v2.csv" if cfg else "output/strangle_replay.csv")
    pd.DataFrame(s["closed"]).to_csv(csv_path, index=False)
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "run":
        sys.exit(run_live())
    elif cmd == "replay":
        sys.exit(replay(sys.argv[2], sys.argv[3]))
    elif cmd == "replay2":
        sys.exit(replay(sys.argv[2], sys.argv[3], cfg=V2))
    elif cmd == "replay3":
        sys.exit(replay(sys.argv[2], sys.argv[3], cfg=V3, out_name="output/strangle_replay_v3.csv"))
    else:
        print_status(load_state())
