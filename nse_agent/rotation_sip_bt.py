"""Momentum rotation WITH a SIP: does it beat putting the same money in NIFTYBEES, from many start dates?

Rules are the ones in rotation.py (rank by return from t-lookback to t-21; eligible = top-500 liquid, above its
200-day average, no corporate-action jump; hold the top K, a held name stays while its rank is inside 2K), but
run the way the money is really invested: Rs 60,000 at the start plus Rs 5,000 per 15 days, whole shares,
delivery charges + 0.1% slippage, orders fill at the next day's open. New cash buys the most underweight
target names; sells happen only for names that fell out of the keep zone. The settings are a fixed grid and ALL
are reported (nothing is picked after seeing results).

    python -m nse_agent.rotation_sip_bt
"""
from __future__ import annotations

import math
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import investor as I
from . import rotation
from .costs import DELIVERY_COSTS
from .invest_agent import xirr

START_IDX = 300
SLIP = rotation.SLIPPAGE
SLIP_SMALL = 0.0025                          # stocks ranked 201-500 by traded value: wider spreads
BUFFER = rotation.BUFFER
CONFIGS = [(126, 10), (126, 20), (252, 10), (252, 20)]      # (lookback days, names held)
ETF = -1


def prepare(root: Path, source: str = "bhav") -> dict:
    """source 'bhav' = NSE official files incl. delisted stocks (default); 'yahoo' = the old today's-listings panel."""
    if source == "bhav":
        from . import bhav_panel
        P = bhav_panel.build(root)
    else:
        P = rotation.prepare(rotation.get_panel(root))
    cf = P["cf"]
    base = (P["rank_turn"] <= 500) & P["trend"] & ~P["jumpbad"] & P["listed"]
    if "eq" in P:
        base &= P["eq"]
    rules = {}
    for lb in {c[0] for c in CONFIGS}:
        mom = cf.shift(rotation.SKIP) / cf.shift(lb) - 1
        elig = base & mom.notna()
        rules[lb] = (mom.where(elig).to_numpy(float), elig.to_numpy(bool))
    if source == "bhav":
        etf_o, etf_c = P["of"][I.CFG.core_etf].to_numpy(float), P["cf_val"][I.CFG.core_etf].to_numpy(float)
        cfa = P["cf_val"].to_numpy(float)
        last_idx, gone = P["last_idx"].to_numpy(int), P["delisted"].to_numpy(bool)
    else:
        e = pd.read_csv(root / "daily_etf" / f"{I.CFG.core_etf}.csv", parse_dates=["datetime"], index_col="datetime").sort_index()
        e = e[~e.index.duplicated()].reindex(cf.index).ffill()
        etf_o, etf_c, cfa = e["open"].to_numpy(float), e["close"].to_numpy(float), cf.to_numpy(float)
        last_idx, gone = np.full(cf.shape[1], len(cf) - 1), np.zeros(cf.shape[1], bool)
    exits = {}                                   # row -> stocks whose last price was the row before: holders are paid out
    for i in np.flatnonzero(gone):
        exits.setdefault(int(last_idx[i]) + 1, []).append(int(i))
    return {"P": P, "rules": rules, "etf_o": etf_o, "etf_c": etf_c, "cfa": cfa, "ofa": P["of"].to_numpy(float),
            "last_idx": last_idx, "exits": exits, "rank": P["rank_turn"].fillna(1e9).to_numpy(float)}


def run(D: dict, every: int, per15: float, rule: str, lookback: int = 252, k: int = 10,
        start_idx: int = START_IDX, start_cash: float = 60_000.0, haircut: float = 0.0) -> dict:
    dates, cfa, ofa = D["P"]["cf"].index, D["cfa"], D["ofa"]
    contrib = per15 * every / 15
    mom_a, elig_a = D["rules"][lookback]
    cash, etf_sh, sh = start_cash, 0, {}
    flows = [(dates[start_idx].date(), start_cash)]
    put_in, fees, n_orders, pending = start_cash, 0.0, 0, []
    next_check, worst, n_gone, navs = dates[start_idx], 1.0, 0, []

    def open_px(i: int, t: int) -> float:
        if i == ETF:
            v = D["etf_o"][t]
            return float(v if np.isfinite(v) and v > 0 else D["etf_c"][t - 1])
        v = ofa[t, i]
        return float(v if np.isfinite(v) and v > 0 else cfa[t - 1, i])

    for t in range(start_idx, len(dates)):
        for i in D["exits"].get(t, ()):                                  # stock stopped trading: holder is paid out
            if i in sh:
                cash += sh.pop(i) * cfa[t - 1, i] * (1 - haircut)
                n_gone += 1
        pending = [(i, q) for i, q in pending if i == ETF or i in sh or q > 0]
        for i, qty in sorted(pending, key=lambda x: x[1] > 0):          # sells first
            slip = SLIP if i == ETF or D["rank"][t - 1, i] <= 200 else SLIP_SMALL
            base = open_px(i, t)
            if not base > 0:
                continue
            if qty > 0:
                px = base * (1 + slip)
                while qty > 0 and px * qty + DELIVERY_COSTS.order_cost(px, qty, is_buy=True) > cash:
                    qty -= 1
                if qty <= 0:
                    continue
                fee = DELIVERY_COSTS.order_cost(px, qty, is_buy=True)
                cash -= px * qty + fee
            else:
                px = base * (1 - slip)
                fee = DELIVERY_COSTS.order_cost(px, -qty, is_buy=False)
                cash += px * -qty - fee
            fees += fee + abs(px - base) * abs(qty)
            n_orders += 1
            if i == ETF:
                etf_sh += qty
            else:
                sh[i] = sh.get(i, 0) + qty
                if sh[i] <= 0:
                    sh.pop(i)
        pending = []
        px_c = cfa[t]
        if dates[t] >= next_check and t < len(dates) - 1:
            if t > start_idx:
                cash += contrib
                put_in += contrib
                flows.append((dates[t].date(), contrib))
            if rule == "etf":
                q = math.floor(cash / D["etf_c"][t])
                if q >= 1:
                    pending.append((ETF, q))
            else:
                total = cash + sum(q * np.nan_to_num(px_c[i]) for i, q in sh.items())
                cand = np.flatnonzero(elig_a[t])
                order = cand[np.argsort(-mom_a[t][cand])]
                rank = {int(i): r for r, i in enumerate(order)}
                keep = sorted((i for i in sh if rank.get(i, 10**9) < BUFFER * k), key=lambda i: rank[i])[:k]
                drop = [i for i in sh if i not in keep]
                pending += [(i, -sh[i]) for i in drop]
                budget = cash + sum(sh[i] * np.nan_to_num(px_c[i]) for i in drop) * 0.997
                slot = total / k
                targets = list(keep)
                for i in order:
                    if len(targets) >= k:
                        break
                    i = int(i)
                    if i not in targets and np.isfinite(px_c[i]) and 0 < px_c[i] <= slot:
                        targets.append(i)
                want = {}
                while targets:
                    gaps = {i: slot - (sh.get(i, 0) + want.get(i, 0)) * px_c[i] for i in targets}
                    ok = [i for i in targets if px_c[i] * 1.003 <= budget and gaps[i] > 0.5 * px_c[i]]
                    if not ok:
                        break
                    i = max(ok, key=gaps.get)
                    want[i] = want.get(i, 0) + 1
                    budget -= px_c[i] * 1.003
                pending += list(want.items())
            while next_check <= dates[t]:
                next_check += timedelta(days=every)
        nav = cash + etf_sh * D["etf_c"][t] + sum(q * np.nan_to_num(px_c[i]) for i, q in sh.items())
        navs.append(float(nav))
        if (dates[t] - dates[start_idx]).days > 60:
            worst = min(worst, nav / put_in)
    return {"xirr": xirr(flows, float(nav), dates[-1].date()), "fees": fees, "orders": n_orders,
            "worst_ratio": worst, "delisted_held": n_gone, "nav": np.array(navs), "final": float(nav), "put_in": put_in}


TEST_FROM = "2023-01-01"      # starts on or after this date are the untouched group; nothing was tuned on them


def sweep(step: int = 63, min_years: float = 2.0) -> int:
    D = prepare(Path("market_data"))
    dates = D["P"]["cf"].index
    starts = [i for i in range(START_IDX, len(dates), step) if (dates[-1] - dates[i]).days >= 365 * min_years]
    cols = [(lb, k, h) for lb, k in CONFIGS for h in (0.0, 0.5)]
    rows = []
    for s in starts:
        r = run(D, 15, 5000.0, "etf", start_idx=s)
        row = {"start": str(dates[s].date()), "etf": 100 * r["xirr"] if r["xirr"] is not None else np.nan, "etf_low": r["worst_ratio"]}
        for lb, k, h in cols:
            r = run(D, 15, 5000.0, "rot", lb, k, start_idx=s, haircut=h)
            row[f"rot{lb}_{k}_h{h}"] = 100 * r["xirr"] if r["xirr"] is not None else np.nan
            row[f"rot{lb}_{k}_h{h}_low"] = r["worst_ratio"]
            row[f"rot{lb}_{k}_h{h}_gone"] = r["delisted_held"]
        rows.append(row)
        print({k: round(v, 1) for k, v in row.items() if k in ("etf", "rot252_10_h0.0", "rot252_10_h0.5")} | {"start": row["start"]}, flush=True)
    df = pd.DataFrame(rows).dropna(subset=["etf"])
    df.to_csv("output/rotation_sip_sweep.csv", index=False)
    print(f"\nSIP test: Rs 60,000 + Rs 5,000 per 15 days. Edge = XIRR points above NIFTYBEES-only with the same deposits.")
    print(f"'untouched' = starts from {TEST_FROM} (nothing was tuned on them). h = share of value lost when a held stock stops trading.\n")
    print(f"{'setting':20s}{'group':>10s}{'n':>4s}{'beats ETF':>10s}{'mean edge':>10s}{'median':>8s}{'worst':>8s}{'best':>8s}{'low pt':>8s}{'ETF low':>9s}")
    for lb, k, h in cols:
        for name, g in (("early", df[df.start < TEST_FROM]), ("untouched", df[df.start >= TEST_FROM]), ("all", df)):
            if len(g) == 0:
                continue
            c = f"rot{lb}_{k}_h{h}"
            e = g[c] - g["etf"]
            print(f"{lb}d top{k:<2d} h={h:<4}{name:>10s}{len(g):>4d}{100 * (e > 0).mean():>9.0f}%{e.mean():>+10.1f}{e.median():>+8.1f}{e.min():>+8.1f}{e.max():>+8.1f}"
                  f"{100 * (g[c + '_low'].median() - 1):>+7.0f}%{100 * (g['etf_low'].median() - 1):>+8.0f}%")
    # six-month windows, no SIP: how often did a continuously-run strategy double / lose in 6 months?
    print("\n6-month windows (Rs 60,000 lump sum from 2017-03, no SIP, overlapping, 126 trading days):")
    print(f"{'setting':22s}{'windows':>8s}{'doubled':>9s}{'>=+50%':>8s}{'>=+20%':>8s}{'lost':>7s}{'median':>8s}{'worst':>8s}")
    nav = {"NIFTYBEES": run(D, 15, 0.0, "etf")["nav"]}
    for lb, k, h in cols:
        nav[f"rotation {lb}d top{k} h={h}"] = run(D, 15, 0.0, "rot", lb, k, haircut=h)["nav"]
    for name, v in nav.items():
        w = v[126:] / v[:-126] - 1
        print(f"{name:22s}{len(w):>8d}{100 * (w >= 1).mean():>8.1f}%{100 * (w >= .5).mean():>7.1f}%{100 * (w >= .2).mean():>7.1f}%"
              f"{100 * (w < 0).mean():>6.0f}%{100 * np.median(w):>+7.0f}%{100 * w.min():>+7.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(sweep())
