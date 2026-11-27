"""ABHI Investor: a rule-based investing routine with a panic-sell guard. Paper only: it never sends orders.

You trade by hand in your broker app and tell the system with `record`. The rules come from the
backtests in this project (see output/ and the notes at the bottom of `backtest`):
  * Buy in steady instalments; timing the entry did not beat that (NIFTY 500, 84 start dates).
  * Core = index ETF (default 50%). Satellite = a few large caps (default 6), equal weight.
  * Quarterly review: a satellite stock is replaced only if it is a laggard TWICE IN A ROW
    (bottom quartile of 12-month return among the 100 most liquid stocks AND below its 200-day average).
  * Panic guard: a sale is allowed only if the review approved it. Anything else starts a 7-day cooling-off.
    Selling after a 10-15% fall and buying back later lost to holding in 79-100% of start dates.

    python -m nse_agent.investor init --cash 60000
    python -m nse_agent.investor plan [--refresh]      # what to buy with the cash you have
    python -m nse_agent.investor review [--refresh]    # quarterly: weak stocks and their replacements
    python -m nse_agent.investor record buy|sell SYMBOL QTY PRICE
    python -m nse_agent.investor sell-check SYMBOL [--override "reason"]
    python -m nse_agent.investor status
    python -m nse_agent.investor backtest
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

STATE_FILE = Path(os.environ.get("ABHI_INVEST_STATE", "output/invest_state.json"))
ROOT = Path("market_data")


@dataclass(frozen=True)
class InvestConfig:
    core_etf: str = "NIFTYBEES"
    core_weight: float = 0.5
    n_satellite: int = 6
    top_liquid: int = 100              # satellite stocks come from the N most liquid names
    laggard_quantile: float = 0.25
    reviews_to_replace: int = 2        # laggard on this many reviews in a row before replacing
    review_every_days: int = 85
    cooling_off_days: int = 7
    max_price_vs_slot: float = 1.2     # skip stocks whose one share costs more than 1.2x a satellite slot
    stress_drawdown: float = 0.10      # show the panic-guard note when the index is this far below its high


CFG = InvestConfig()


# ------------------------------------------------------------------ state
def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"cash": 0.0, "holdings": {}, "prev_flags": [], "last_review": None, "approved_sells": [],
            "cooling": {}, "log": []}


def save_state(s: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")


def log(s: dict, text: str) -> None:
    s["log"].append(f"{datetime.now().isoformat(timespec='seconds')}  {text}")


# ------------------------------------------------------------------ market signals (as of the latest day)
def etf_close(root: Path, name: str) -> float:
    d = pd.read_csv(root / "daily_etf" / f"{name}.csv", parse_dates=["datetime"], index_col="datetime")
    return float(d["close"].iloc[-1])


def signals(root: Path = ROOT, refresh: bool = False) -> dict:
    from . import rotation
    P = rotation.prepare(rotation.get_panel(root, refresh=refresh))
    cf = P["cf"]
    # the newest day is often published for only a few stocks; use the latest day most stocks have
    count = P["listed"].sum(axis=1)
    t = int(np.flatnonzero(count.to_numpy() >= 0.6 * float(count.rolling(60).median().iloc[-1]))[-1])
    mom = (cf.shift(21) / cf.shift(252) - 1).iloc[t]
    pool = (P["rank_turn"].iloc[t] <= CFG.top_liquid) & P["listed"].iloc[t] & ~P["jumpbad"].iloc[t] & mom.notna()
    n500 = P["n500"].dropna()
    n500 = n500[n500.index <= cf.index[t]]
    return {"date": cf.index[t].date(), "price": cf.iloc[t], "mom": mom, "trend": P["trend"].iloc[t], "pool": pool,
            "rank": P["rank_turn"].iloc[t],
            "cut": float(np.quantile(mom[pool], CFG.laggard_quantile)) if pool.sum() >= 30 else float("nan"),
            "index_dd": float(n500.iloc[-1] / n500.rolling(252, min_periods=60).max().iloc[-1] - 1),
            "index_last": float(n500.iloc[-1])}


def laggards(sig: dict, held: list[str]) -> set[str]:
    return {s for s in held if s in sig["mom"].index and bool(sig["pool"].get(s, False))
            and sig["mom"][s] <= sig["cut"] and not bool(sig["trend"][s])}


def first_picks(sig: dict, exclude: set[str], slot_value: float) -> list[str]:
    """Starting satellite = the most liquid large caps (what the backtest started with), no momentum chasing."""
    ok = sig["pool"] & (sig["price"] <= CFG.max_price_vs_slot * slot_value)
    return [s for s in sig["rank"][ok].sort_values().index if s not in exclude]


def candidates(sig: dict, exclude: set[str], slot_value: float) -> list[str]:
    """Replacements = the strongest 12-month momentum names above their 200-day average (as backtested)."""
    ok = sig["pool"] & sig["trend"] & (sig["price"] <= CFG.max_price_vs_slot * slot_value)
    names = [s for s in sig["mom"][ok].sort_values(ascending=False).index if s not in exclude]
    return names


# ------------------------------------------------------------------ valuation helpers
def prices_for(state: dict, sig: dict, root: Path) -> dict[str, float]:
    out = {}
    for s in state["holdings"]:
        out[s] = etf_close(root, s) if (root / "daily_etf" / f"{s}.csv").exists() else float(sig["price"].get(s, np.nan))
    return out


def total_value(state: dict, px: dict) -> float:
    return state["cash"] + sum(h["qty"] * px.get(s, h["avg_cost"]) for s, h in state["holdings"].items())


# ------------------------------------------------------------------ commands
def cmd_init(a) -> None:
    s = load_state()
    s["cash"] = float(a.cash)
    log(s, f"init cash {a.cash}")
    save_state(s)
    print(f"Paper account ready: cash Rs {a.cash:,.0f}. Next: python -m nse_agent.investor plan")


def cmd_plan(a) -> None:
    s, sig = load_state(), signals(refresh=a.refresh)
    px = prices_for(s, sig, ROOT)
    core_px = etf_close(ROOT, CFG.core_etf)
    px.setdefault(CFG.core_etf, core_px)
    total = total_value(s, px)
    core_target = CFG.core_weight * total
    sat_target = (1 - CFG.core_weight) * total
    slot = sat_target / CFG.n_satellite
    cash = s["cash"]
    lines = [f"# ABHI Investor plan  (data as of {sig['date']})", "",
             f"Portfolio value Rs {total:,.0f}  |  cash Rs {cash:,.0f}  |  core target Rs {core_target:,.0f}  |  "
             f"satellite slot Rs {slot:,.0f}", ""]
    buys = []
    core_have = s["holdings"].get(CFG.core_etf, {"qty": 0})["qty"] * core_px
    need = max(0.0, min(core_target - core_have, cash))
    q = math.floor(need / core_px)
    if q >= 1:
        buys.append((CFG.core_etf, q, core_px, "core index ETF"))
        cash -= q * core_px
    sat_held = [h for h in s["holdings"] if h != CFG.core_etf]
    free_slots = CFG.n_satellite - len(sat_held)
    if free_slots > 0:
        starting = s["last_review"] is None and not sat_held        # first build: liquid large caps, as backtested
        picks = first_picks if starting else candidates
        for name in picks(sig, set(s["holdings"]), slot)[:free_slots]:
            price = float(sig["price"][name])
            q = math.floor(min(slot, cash) / price)
            if q >= 1:
                why = (f"satellite start: #{int(sig['rank'][name])} by trading value, 12m {sig['mom'][name]:+.0%}" if starting
                       else f"satellite replacement: 12m momentum {sig['mom'][name]:+.0%}, above 200-day")
                buys.append((name, q, price, why))
                cash -= q * price
    lines += ["## Buy", ""]
    if buys:
        lines += ["| Symbol | Qty | Limit near | Amount | Why |", "|---|---|---|---|---|"]
        lines += [f"| {n} | {q} | {p:,.2f} | Rs {q * p:,.0f} | {why} |" for n, q, p, why in buys]
    else:
        lines += ["Nothing to buy with the cash available."]
    lines += ["", f"Cash left after these: Rs {cash:,.0f}.",
              "Place the orders yourself, then record each fill with `record buy SYMBOL QTY PRICE`."]
    lines += guard_note(sig)
    text = "\n".join(lines)
    out = Path("output") / f"invest_plan_{sig['date']}.md"
    out.write_text(text, encoding="utf-8")
    print(text, f"\n\n(saved to {out})")


def guard_note(sig: dict) -> list[str]:
    dd = sig["index_dd"]
    lines = ["", "## Panic guard", "", f"NIFTY 500 is {100 * dd:.1f}% from its 12-month high."]
    if dd <= -CFG.stress_drawdown:
        lines += ["The market is under stress. **Do not sell because of this.** In our backtests, selling after a 10-15% "
                  "fall and buying back 3-6 months later did worse than simply holding in 79% to 100% of start dates, "
                  "by 9 to 26 percentage points on average. Keep the regular plan running. Sales are only allowed "
                  "through the quarterly review."]
    else:
        lines += ["No stress signal. Sales are still only allowed through the quarterly review."]
    return lines


def cmd_review(a) -> None:
    s, sig = load_state(), signals(refresh=a.refresh)
    sat = [h for h in s["holdings"] if h != CFG.core_etf]
    flags = laggards(sig, sat)
    prev = set(s["prev_flags"])
    drop = sorted(flags & prev) if CFG.reviews_to_replace == 2 else sorted(flags)
    px = prices_for(s, sig, ROOT)
    total = total_value(s, {**px, CFG.core_etf: etf_close(ROOT, CFG.core_etf)})
    slot = (1 - CFG.core_weight) * total / CFG.n_satellite
    lines = [f"# Quarterly review  (data as of {sig['date']})", "",
             f"Laggard rule: bottom {int(CFG.laggard_quantile * 100)}% of 12-month return among the {CFG.top_liquid} most "
             f"liquid stocks (cut-off {sig['cut']:+.1%}) AND below the 200-day average.", ""]
    if not sat:
        lines += ["No satellite holdings yet; run `plan` first."]
    for h in sat:
        m = sig["mom"].get(h, float("nan"))
        status = "REPLACE" if h in drop else ("weak now, watch (replace if weak again at the next review)" if h in flags else "keep")
        lines.append(f"- {h}: 12m return {m:+.1%}, above 200-day: {bool(sig['trend'].get(h, False))} -> **{status}**")
    if drop:
        repl = candidates(sig, set(s["holdings"]), slot)[:len(drop)]
        lines += ["", "## Actions", ""]
        for d, r in zip(drop, repl):
            qty = s["holdings"][d]["qty"]
            lines.append(f"- SELL {d} ({qty} shares, near {float(sig['price'][d]):,.2f}) then BUY {r} "
                         f"(about Rs {slot:,.0f}, near {float(sig['price'][r]):,.2f}, 12m {sig['mom'][r]:+.0%})")
    s["approved_sells"] = drop
    s["prev_flags"] = sorted(flags)
    s["last_review"] = str(sig["date"])
    log(s, f"review: flags={sorted(flags)} approved_sells={drop}")
    save_state(s)
    lines += guard_note(sig)
    text = "\n".join(lines)
    (Path("output") / f"invest_review_{sig['date']}.md").write_text(text, encoding="utf-8")
    print(text)


def cmd_record(a) -> None:
    s = load_state()
    sym, qty, price = a.symbol.upper(), float(a.qty), float(a.price)
    h = s["holdings"].get(sym, {"qty": 0.0, "avg_cost": 0.0, "bought": str(date.today())})
    if a.side == "buy":
        cost = qty * price
        if cost > s["cash"] + 1e-6:
            raise SystemExit(f"Not enough cash (have Rs {s['cash']:,.0f}, need Rs {cost:,.0f}). Add cash with init or fix the numbers.")
        h["avg_cost"] = (h["avg_cost"] * h["qty"] + cost) / (h["qty"] + qty)
        h["qty"] += qty
        s["cash"] -= cost
    else:
        if qty > h["qty"] + 1e-9:
            raise SystemExit(f"You only hold {h['qty']} of {sym}.")
        s["cash"] += qty * price
        h["qty"] -= qty
        if sym in s["approved_sells"] and h["qty"] <= 1e-9:
            s["approved_sells"].remove(sym)
    if h["qty"] <= 1e-9:
        s["holdings"].pop(sym, None)
    else:
        s["holdings"][sym] = h
    log(s, f"record {a.side} {sym} {qty} @ {price}")
    save_state(s)
    print(f"Recorded. Cash Rs {s['cash']:,.0f}, holdings: {', '.join(f'{k} x{v['qty']:g}' for k, v in s['holdings'].items()) or 'none'}")


def cmd_sell_check(a) -> None:
    s = load_state()
    sym = a.symbol.upper()
    if sym not in s["holdings"]:
        raise SystemExit(f"You do not hold {sym}.")
    if sym in s["approved_sells"]:
        print(f"ALLOWED: the quarterly review approved selling {sym}.")
        return
    cool = s["cooling"].get(sym)
    if cool and date.today() >= date.fromisoformat(cool["until"]):
        print(f"ALLOWED (cooling-off finished): reason you gave: {cool['reason']}\nIf you still want to sell after reading the panic-guard note in `status`, go ahead.")
        log(s, f"sell-check {sym}: allowed after cooling-off")
        save_state(s)
        return
    if a.override:
        until = date.today() + timedelta(days=CFG.cooling_off_days)
        s["cooling"][sym] = {"until": str(until), "reason": a.override}
        log(s, f"override requested for {sym}: {a.override} (cooling-off until {until})")
        save_state(s)
        print(f"BLOCKED for now. Cooling-off started: ask again on or after {until}. Your reason is saved: {a.override}")
        return
    print(f"BLOCKED: {sym} is not on the review's sell list. The rules say hold. If you have a real reason (for example a "
          f"fraud or governance problem), rerun with --override \"reason\" to start a {CFG.cooling_off_days}-day cooling-off.")
    log(s, f"sell-check {sym}: blocked")
    save_state(s)


def cmd_status(a) -> None:
    s, sig = load_state(), signals(refresh=False)
    px = prices_for(s, sig, ROOT)
    px.setdefault(CFG.core_etf, etf_close(ROOT, CFG.core_etf))
    total = total_value(s, px)
    print(f"Data as of {sig['date']}.  Portfolio Rs {total:,.0f} (cash Rs {s['cash']:,.0f}). Last review: {s['last_review']}")
    for h, v in s["holdings"].items():
        p = px.get(h, v["avg_cost"])
        print(f"  {h:12s} x{v['qty']:g}  cost {v['avg_cost']:,.2f}  now {p:,.2f}  P&L {100 * (p / v['avg_cost'] - 1):+.1f}%")
    print("\n".join(guard_note(sig)))


def cmd_backtest(a) -> None:
    from . import holdings_sim as H
    from . import rotation
    P = rotation.prepare(rotation.get_panel(ROOT))
    cf = P["cf"]
    mom = (cf.shift(21) / cf.shift(252) - 1).to_numpy(float)
    pool = ((P["rank_turn"] <= CFG.top_liquid) & P["listed"] & ~P["jumpbad"]).to_numpy(bool)
    trend = P["trend"].to_numpy(bool)
    n = CFG.n_satellite
    prev = {"f": set()}

    def best(t, excl, k):
        c = [i for i in np.flatnonzero(pool[t] & trend[t] & np.isfinite(mom[t])) if int(i) not in excl]
        return [int(i) for i in sorted(c, key=lambda i: -mom[t][i])[:k]]

    def select(t, held):
        if not len(held):
            return [int(i) for i in np.flatnonzero(pool[t])[np.argsort(P["rank_turn"].to_numpy(float)[t][pool[t]])][:n]]
        idx = np.flatnonzero(pool[t] & np.isfinite(mom[t]))
        cut = np.quantile(mom[t][idx], CFG.laggard_quantile) if len(idx) >= 30 else -9
        flags = {int(i) for i in held if np.isfinite(mom[t][i]) and mom[t][i] <= cut and not trend[t][i]}
        drop = flags & prev["f"]
        prev["f"] = flags
        keep = [int(i) for i in held if int(i) not in drop]
        return keep + best(t, set(keep), n - len(keep))

    res = H.simulate(P, select, every="Q", n_hold=n)
    sat = res["nav"]
    etf = pd.read_csv(ROOT / "daily_etf" / f"{CFG.core_etf}.csv", parse_dates=["datetime"], index_col="datetime")["close"]
    etf = etf[etf.index >= sat.index[0]]
    blend_ret = CFG.core_weight * etf.pct_change().reindex(sat.index).fillna(0) + (1 - CFG.core_weight) * sat.pct_change().fillna(0)
    blend = (1 + blend_ret).cumprod()
    rows = [("Satellite sleeve (rules, after charges)", H.stats(sat, res["traded"], res["fees"])),
            (f"Core + satellite {int(CFG.core_weight * 100)}/{int((1 - CFG.core_weight) * 100)} (daily-rebalanced approx.)", H.stats(blend)),
            (f"{CFG.core_etf} buy and hold", H.stats(etf / etf.iloc[0]))]
    print(f"Backtest {sat.index[0].date()} to {sat.index[-1].date()}, Rs 60,000 sleeve, delivery charges + 0.1% slippage")
    for name, st in rows:
        print(f"  {name:62s} CAGR {st['cagr_pct']:5.1f}%  vol {st['vol_pct']:5.1f}%  Sharpe {st['sharpe']}  max drawdown {st['max_dd_pct']}%")
    print("\nNote: stock list is today's listings (survivorship bias); one 10-year path; whole-share rounding ignored.")


def main() -> int:
    ap = argparse.ArgumentParser(description="ABHI Investor (paper only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("--cash", type=float, required=True); p.set_defaults(fn=cmd_init)
    for name, fn in (("plan", cmd_plan), ("review", cmd_review)):
        p = sub.add_parser(name); p.add_argument("--refresh", action="store_true", help="rebuild the price panel from market_data"); p.set_defaults(fn=fn)
    p = sub.add_parser("record"); p.add_argument("side", choices=["buy", "sell"]); p.add_argument("symbol")
    p.add_argument("qty"); p.add_argument("price"); p.set_defaults(fn=cmd_record)
    p = sub.add_parser("sell-check"); p.add_argument("symbol"); p.add_argument("--override"); p.set_defaults(fn=cmd_sell_check)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    sub.add_parser("backtest").set_defaults(fn=cmd_backtest)
    a = ap.parse_args()
    a.fn(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
