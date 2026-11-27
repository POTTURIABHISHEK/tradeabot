"""ABHI Investor agent: the fortnightly routine, running the near-high momentum rotation. Paper only: it never sends orders.

Every 15 days one command does the whole check:
  refresh data -> add the SIP -> rotation plan (sells, then buys for the cash) -> performance (value, XIRR,
  same cash flows into NIFTYBEES) -> one report in output/.

    python -m nse_agent.invest_agent setup --cash 60000 --sip 5000   # first time; SIP is per 15-day check
    python -m nse_agent.invest_agent run                             # do the check if it is due (safe to run daily)
    python -m nse_agent.invest_agent run --force --no-fetch          # run now, skip the data download
    python -m nse_agent.invest_agent deposit 10000                   # extra cash you put in
    python -m nse_agent.invest_agent status                          # when the next check is due

The rules and their backtest are in rotation_live.py. The 15-day cadence is the tested one (trading every 30 or 45 days
backtested clearly worse).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from . import investor as I
from . import rotation_live as R

CHECK_EVERY_DAYS = 15


# ------------------------------------------------------------------ cash flows and returns
def add_flow(s: dict, amount: float, when: date | None = None) -> None:
    s.setdefault("flows", []).append({"date": str(when or date.today()), "amount": float(amount)})


def xirr(flows: list[tuple[date, float]], end_value: float, end: date) -> float | None:
    """Annualised money-weighted return. Deposits positive in `flows`; end_value is what it is worth on `end`."""
    if not flows or end_value <= 0:
        return None
    t0 = min(d for d, _ in flows)
    if (end - t0).days < 30:
        return None                                         # too short to annualise honestly

    def npv(r: float) -> float:
        return sum(-a / (1 + r) ** ((d - t0).days / 365) for d, a in flows) + end_value / (1 + r) ** ((end - t0).days / 365)

    lo, hi = -0.95, 10.0
    if npv(lo) * npv(hi) > 0:
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if npv(lo) * npv(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


def benchmark_value(flows: list[tuple[date, float]], root: Path) -> float | None:
    """What the same deposits would be worth had each one bought NIFTYBEES on its date."""
    path = root / "daily_etf" / f"{I.CFG.core_etf}.csv"
    if not path.exists():
        return None
    c = pd.read_csv(path, parse_dates=["datetime"], index_col="datetime")["close"].sort_index()
    units = 0.0
    for d, a in flows:
        px = c[c.index <= pd.Timestamp(d)]
        if px.empty:
            return None
        units += a / float(px.iloc[-1])
    return units * float(c.iloc[-1])


# ------------------------------------------------------------------ schedule
def next_due(s: dict) -> date:
    last = s.get("last_check")
    return date.today() if not last else date.fromisoformat(last) + timedelta(days=CHECK_EVERY_DAYS)


def review_due(s: dict) -> bool:
    last = s.get("last_review")
    return last is None or (date.today() - date.fromisoformat(last)).days >= I.CFG.review_every_days


def refresh_data() -> bool:
    """Update NSE's official daily files (the rotation's data) and the daily archive (benchmark). A failure is reported,
    never fatal: stale data still plans."""
    ok = True
    raw = sorted((I.ROOT / "bhav" / "raw").glob("*.csv"))
    start = (date.fromisoformat(f"{raw[-1].stem[:4]}-{raw[-1].stem[4:6]}-{raw[-1].stem[6:]}") + timedelta(days=1)) if raw else date(2016, 1, 1)
    for cmd in ([sys.executable, "-m", "nse_agent.bhav_download", "--from", start.isoformat()],
                [sys.executable, "-m", "nse_agent.daily_data"]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            ok = False
            print("WARNING: data refresh failed, using the data already on disk." + chr(10) + (r.stderr or r.stdout)[-500:])
    return ok


# ------------------------------------------------------------------ commands
def cmd_setup(a) -> None:
    s = I.load_state()
    if s["holdings"] or s.get("flows"):
        raise SystemExit("Account already has history. Use `deposit` to add cash and `run` to continue.")
    s["cash"] = float(a.cash)
    s["sip"] = float(a.sip)
    add_flow(s, a.cash)
    I.log(s, f"setup cash {a.cash} sip {a.sip}")
    I.save_state(s)
    print(f"Ready: cash Rs {a.cash:,.0f}, SIP Rs {a.sip:,.0f} added at every {CHECK_EVERY_DAYS}-day check. "
          f"Next: python -m nse_agent.invest_agent run")


def cmd_deposit(a) -> None:
    s = I.load_state()
    s["cash"] += float(a.amount)
    add_flow(s, a.amount)
    I.log(s, f"deposit {a.amount}")
    I.save_state(s)
    print(f"Added Rs {a.amount:,.0f}. Cash now Rs {s['cash']:,.0f}.")


def cmd_status(a) -> None:
    s = I.load_state()
    due = next_due(s)
    print(f"Last check: {s.get('last_check') or 'never'}. Next check due: {due} "
          f"({'DUE NOW' if due <= date.today() else f'in {(due - date.today()).days} days'}).")


def build_report(s: dict, steps: list[str], sig: dict) -> str:
    px = sig["px"]
    total = s["cash"] + sum(v["qty"] * px.get(h, v["avg_cost"]) for h, v in s["holdings"].items())
    flows = [(date.fromisoformat(f["date"]), f["amount"]) for f in s.get("flows", [])]
    put_in = sum(a for _, a in flows)
    mine = xirr(flows, total, date.today())
    bench_val = benchmark_value(flows, I.ROOT)
    bench = xirr(flows, bench_val, date.today()) if bench_val else None
    pct = lambda v: "n/a (under 30 days of history)" if v is None else f"{100 * v:+.1f}% a year"
    lines = [f"# ABHI agent check {date.today()}  (data as of {sig['date']})", "",
             "## Performance", "",
             f"- Put in: Rs {put_in:,.0f}   Worth now: Rs {total:,.0f}   Gain: Rs {total - put_in:+,.0f}",
             f"- Your return (XIRR): {pct(mine)}",
             f"- Same deposits into {I.CFG.core_etf}: {pct(bench)}"
             + (f" (Rs {bench_val:,.0f})" if bench_val else ""), ""]
    lines += ["## Holdings", ""]
    for h, v in s["holdings"].items():
        p = px.get(h, v["avg_cost"])
        lines.append(f"- {h}: {v['qty']:g} x {p:,.2f} = Rs {v['qty'] * p:,.0f} ({100 * (p / v['avg_cost'] - 1):+.1f}%)")
    if not s["holdings"]:
        lines.append("- none yet")
    lines += ["", "## Steps this check", ""] + [f"- {t}" for t in steps]
    return "\n".join(lines)


def watch(s: dict, a) -> None:
    """Daily protection check between 15-day checks: if you hold stocks and the market has turned weak, say so now."""
    if not R.RISK_OFF or not [h for h in s["holdings"] if h != R.ETF]:
        return
    if not a.no_fetch:
        refresh_data()
    sig = R.signal(I.ROOT, refresh=True)
    if sig["regime_up"]:
        print(f"Watch: market strong (data as of {sig['date']}); keep holding.")
        return
    text, plan = R.plan_text(sig, s["holdings"], s["cash"])
    out = Path("output") / f"invest_plan_{date.today()}.md"
    out.write_text("# URGENT: MARKET TURNED WEAK - SELL STOCKS NOW" + chr(10) * 2 + text, encoding="utf-8")
    print(f"WATCH ALERT: market is weak (data as of {sig['date']}). Sell plan written to {out}.")


def cmd_run(a) -> None:
    s = I.load_state()
    if not s.get("flows"):
        raise SystemExit("Run `setup --cash X --sip Y` first (it records your starting cash for the return calculation).")
    due = next_due(s)
    if due > date.today() and not a.force:
        print(f"Not due until {due} ({(due - date.today()).days} days). Use --force to run anyway.")
        watch(s, a)
        return
    steps = []
    if not a.no_fetch:
        steps.append("Data refreshed." if refresh_data() else "Data refresh FAILED: used older data.")
    sip = float(s.get("sip", 0))
    if sip > 0 and s.get("last_check"):                     # the first check uses the setup cash, no extra SIP
        s["cash"] += sip
        add_flow(s, sip)
        steps.append(f"SIP of Rs {sip:,.0f} added. Cash now Rs {s['cash']:,.0f}.")
    I.save_state(s)
    sig = R.signal(I.ROOT, refresh=True)
    text, plan = R.plan_text(sig, s["holdings"], s["cash"])
    plan_file = Path("output") / f"invest_plan_{date.today()}.md"
    plan_file.write_text(text, encoding="utf-8")
    steps.append(f"Rotation plan written ({plan_file.name}): {len(plan['sell'])} sells, {len(plan['buy'])} buys. "
                 f"Place the orders, then `investor record buy|sell SYMBOL QTY PRICE`.")
    s["last_check"] = str(date.today())
    I.log(s, "agent check")
    I.save_state(s)
    text = build_report(s, steps, sig)
    out = Path("output") / f"agent_report_{date.today()}.md"
    out.write_text(text, encoding="utf-8")
    print("\n" + text + f"\n\n(saved to {out}). Next check due {next_due(s)}.")


def main() -> int:
    ap = argparse.ArgumentParser(description="ABHI Investor agent: fortnightly check (paper only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("setup"); p.add_argument("--cash", type=float, required=True)
    p.add_argument("--sip", type=float, default=0.0, help="Rs added at every 15-day check"); p.set_defaults(fn=cmd_setup)
    p = sub.add_parser("deposit"); p.add_argument("amount", type=float); p.set_defaults(fn=cmd_deposit)
    p = sub.add_parser("run"); p.add_argument("--force", action="store_true"); p.add_argument("--no-fetch", action="store_true")
    p.set_defaults(fn=cmd_run)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    a = ap.parse_args()
    a.fn(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
