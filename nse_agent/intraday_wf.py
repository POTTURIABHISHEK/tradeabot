"""Intraday walk-forward on the deep Kotak 15-minute archive (about 4 years).

The real NIFTY index has no deep 15-minute feed, so the NIFTY ETF (NIFTYBEES) stands in for it:
every NIFTY rule in the engine (day type, trend states) is scale-free. India VIX and sector
indices have no deep 15-minute data, so the VIX gate and sector checks are off here.

Grid fixed before running; for each test year the configuration with the best net P&L on
earlier years is chosen and only that year's trades count.

    python -m nse_agent.intraday_wf
"""
from __future__ import annotations

import itertools
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import run_portfolio
from .config import DEFAULT_CONFIG
from .market_context import day_context
from .marketdata import load_market_data
from .strategy import BASE, stock_candidates

GRID = {
    "triggers": (("V14", "PULLBACK", "BREAKDOWN"), ("BREAKDOWN",), ("PULLBACK",)),
    "htf_mode": ("2h_30m", "daily_2h"),
    "use_daytype": (True, False),
    "stop_atr": (2.0, 3.0),
}
FIRST_TEST_YEAR = 2024
MIN_TRAIN_TRADES = 30
MIN_ROWS = 20_000                      # a stock needs roughly 3+ years of 15-minute bars to take part
ONLY_BREAKDOWN = "--breakdown" in __import__("sys").argv      # run just the short-side family (8 configs)


def make_deep_dir(root: Path, universe_file: Path) -> tuple[Path, list[str]]:
    deep = root / "deep"
    deep.mkdir(exist_ok=True)
    shutil.copyfile(root / "NIFTYBEES.csv", deep / "NIFTY.csv")
    universe = json.loads(universe_file.read_text(encoding="utf-8"))
    used, dropped = [], 0
    for sym, meta in universe.items():
        if sym.startswith("__") or not isinstance(meta, dict):
            continue
        src = root / f"{sym}.csv"
        if not src.exists():
            continue
        d = pd.read_csv(src)
        if len(d) < MIN_ROWS:
            continue
        # Kotak occasionally reports negative volume (seen on special Saturday sessions); the strict
        # loader would reject the whole stock, so drop just those records in the working copy.
        good = (d["volume"] >= 0) & (d["high"] >= d["low"])
        dropped += int((~good).sum())
        d[good].to_csv(deep / f"{sym}.csv", index=False)
        used.append(sym)
    print(f"dropped {dropped} bad rows (negative volume / high<low) across {len(used)} stocks", flush=True)
    return deep, used


def stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"trades": 0}
    gross_win, gross_loss = t.loc[t.net_pnl > 0, "net_pnl"].sum(), -t.loc[t.net_pnl <= 0, "net_pnl"].sum()
    eq = t.sort_values("opened")["net_pnl"].cumsum()
    return {"trades": len(t), "net": round(float(t["net_pnl"].sum())),
            "before_charges": round(float((t["net_pnl"] + t["costs"]).sum())),
            "win_pct": round(100 * float((t["net_pnl"] > 0).mean()), 1),
            "avg_r": round(float(t["r_multiple"].mean()), 3),
            "profit_factor": round(float(gross_win / gross_loss), 2) if gross_loss > 0 else None,
            "max_dd": round(float((eq - eq.cummax()).min()))}


def main() -> int:
    t0 = time.time()
    root = Path("market_data")
    deep, used = make_deep_dir(root, Path("nse_agent/universe.json"))
    print(f"{len(used)} stocks with deep data", flush=True)
    md = load_market_data(deep, "nse_agent/universe.json", symbols=used)
    print(f"loaded: {len(md.stocks15)} stocks, NIFTY proxy {md.nifty15.index.min()} -> {md.nifty15.index.max()}",
          flush=True)

    keys, runs, all_trades = list(GRID), {}, []
    combos = [c for c in itertools.product(*GRID.values()) if not (ONLY_BREAKDOWN and c[0] != ("BREAKDOWN",))]
    setup = {}
    for combo in combos:
        p = dict(zip(keys, combo))
        setup[combo] = (replace(BASE, name=str(combo), triggers=p["triggers"], htf_mode=p["htf_mode"]),
                        replace(DEFAULT_CONFIG, use_sector=False, use_news=False, use_daytype=p["use_daytype"],
                                stop_atr_multiple=p["stop_atr"]))
    ctx = day_context(md.nifty15, md.nifty60, md.vix15, DEFAULT_CONFIG)
    # one stock at a time across every configuration, so only one stock's indicator table is in memory
    frames: dict = {combo: [] for combo in combos}
    for n, (sym, df) in enumerate(md.stocks15.items(), 1):
        cache: dict = {}
        for combo, (variant, cfg) in setup.items():
            c = stock_candidates(sym, df, bars60=md.stocks60.get(sym), nifty15=md.nifty15, day_ctx=ctx,
                                 sector_name=md.sector_of.get(sym, ""), sector15=None,
                                 config=cfg, variant=variant, cache=cache)
            if not c.empty:
                frames[combo].append(c)
        if n % 10 == 0:
            print(f"candidates built for {n}/{len(md.stocks15)} stocks ({time.time() - t0:.0f}s)", flush=True)
        del cache
    for combo in combos:
        p = dict(zip(keys, combo))
        variant, cfg = setup[combo]
        cands = (pd.concat(frames[combo], ignore_index=True).sort_values(["time", "score"], ascending=[True, False])
                 if frames[combo] else pd.DataFrame())
        pf = run_portfolio(md, cands, cfg)
        t = pf.trades_frame()
        if not t.empty:
            t["opened"] = pd.to_datetime(t["opened"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
            t["year"] = t["opened"].dt.year
        runs[combo] = t
        if not t.empty:
            all_trades.append(t.assign(config=" | ".join(f"{k}={'+'.join(v) if k == 'triggers' else v}" for k, v in p.items())))
        print({**p, "triggers": "+".join(p["triggers"])}, stats(t), f"({time.time() - t0:.0f}s)", flush=True)

    years = sorted({y for t in runs.values() if not t.empty for y in t["year"].unique() if y >= FIRST_TEST_YEAR})
    rows, picked = [], []
    for y in years:
        best, best_net = None, -np.inf
        for combo, t in runs.items():
            train = t[t["year"] < y] if not t.empty else t
            if len(train) >= MIN_TRAIN_TRADES and train["net_pnl"].sum() > best_net:
                best, best_net = combo, float(train["net_pnl"].sum())
        if best is None:
            continue
        test = runs[best][runs[best]["year"] == y]
        every = [float(t[t["year"] == y]["net_pnl"].sum()) if not t.empty else 0.0 for t in runs.values()]
        rows.append({"year": y, "chosen": {k: ("+".join(v) if k == "triggers" else v) for k, v in zip(keys, best)},
                     "train_net": round(best_net), **{f"oos_{k}": v for k, v in stats(test).items()},
                     "mean_all_configs_net": round(float(np.mean(every))),
                     "configs_positive_pct": round(100 * float(np.mean(np.array(every) > 0)))})
        picked.append(test)
    oos = pd.concat(picked) if picked else pd.DataFrame()
    summary = {"years": rows, "oos": stats(oos),
               "mean_config_oos_net": round(float(np.mean([t[t["year"] >= years[0]]["net_pnl"].sum() if not t.empty else 0
                                                          for t in runs.values()]))) if years else 0,
               "configs": len(runs)}
    oos.to_csv(Path("output") / "intraday_wf_oos_trades.csv", index=False)
    if all_trades:       # every configuration's trades, so later analysis needs no re-run
        pd.concat(all_trades).to_csv(Path("output") / ("intraday_wf_breakdown_trades.csv" if ONLY_BREAKDOWN
                                                       else "intraday_wf_all_trades.csv"), index=False)
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
