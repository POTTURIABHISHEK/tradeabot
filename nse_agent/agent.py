"""Live / paper scan: what should be done at the latest completed candle.

Each scan:
  1. loads the latest candles,
  2. builds every setup with the same chart engine as the backtest
     (defaulting to the 1-hour swing-structure long-morning engine when 60m
     data is present, with automatic fallback to 15-minute adaptive mode),
  3. replays the portfolio rules from the paper start date to now (so the paper
     book, daily loss counters and open positions are always consistent),
  4. returns the limit orders to place now, plus why every other stock was skipped.

Nothing here sends orders to a broker. A plan is a paper record.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pandas as pd

from .backtest import build_candidates, run_portfolio
from .config import AgentConfig, DEFAULT_CONFIG
from .engine_1h import candidates_1h, day_context_1h
from .hourly import clean_volume_start
from .market_context import day_context
from .marketdata import load_market_data
from .persistence import Journal
from .strategy import BASE
from .timeframes import to_india


def _build_1h_inputs(md, data_dir: Path, config: AgentConfig):
    """Prepare 1-hour swing-structure long-morning candidates and clean bars."""
    cfg = replace(
        config,
        first_entry_time="09:15",
        last_entry_time="10:15",
        squareoff_bar="14:15",
    )
    vix_path = data_dir / "daily" / "INDIA_VIX.csv"
    vix = pd.read_csv(vix_path, parse_dates=["datetime"], index_col="datetime") if vix_path.exists() else None
    sectors60 = {}
    for sec in set(md.sector_of.values()):
        p = data_dir / "60m" / f"{sec}_SECTOR.csv"
        if p.exists():
            sectors60[sec] = pd.read_csv(p, parse_dates=["datetime"], index_col="datetime")
    clean = {s: clean_volume_start(b) for s, b in md.stocks60.items()}
    ctx = day_context_1h(md.nifty60, vix, cfg)
    cache: dict = {}
    frames = [
        candidates_1h(
            s, md.stocks60[s], md.nifty60, ctx, md.sector_of.get(s, ""),
            sectors60.get(md.sector_of.get(s, "")), cfg, ("V14", "BREAKOUT"),
            cache=cache, longs_only=True, breakout_source="swing_structure",
        )
        for s in md.stocks60
    ]
    non_empty = [f for f in frames if not f.empty]
    cands = (pd.concat(non_empty, ignore_index=True).sort_values(["time", "score"], ascending=[True, False])
             if non_empty else pd.DataFrame())
    return cfg, ctx, cands, clean


def scan(data_dir: str | Path, *, state_db: str | Path = DEFAULT_CONFIG.state_db,
         news_file: str | Path | None = None, universe_file: str | Path | None = None,
         config: AgentConfig = DEFAULT_CONFIG, engine: str = "1h") -> dict:
    data_path = Path(data_dir)
    md = load_market_data(data_path, universe_file)
    use_1h = (engine == "1h") and (md.nifty60 is not None) and bool(md.stocks60)
    if not use_1h and not md.stocks15:
        raise ValueError("No stock data found. Fetch data first.")

    news = news_file if news_file and Path(news_file).exists() else None
    if use_1h:
        run_cfg, ctx, cands, bars_map = _build_1h_inputs(md, data_path, config)
        last_ts = to_india(md.nifty60).index.max()
        stock_frames = md.stocks60
        tf_label = "1-hour"
    else:
        run_cfg = config
        ctx = day_context(md.nifty15, md.nifty60, md.vix15, run_cfg)
        cands = build_candidates(md, run_cfg, BASE)
        bars_map = None
        last_ts = to_india(md.nifty15).index.max()
        stock_frames = md.stocks15
        tf_label = "15-minute"

    journal = Journal(state_db)
    try:
        start = journal.paper_start()
        if start is None:
            # paper trading begins at the candle of the very first scan, never in the past
            start = last_ts.isoformat()
            journal.set_paper_start(start)
        start_ts = pd.Timestamp(start)
        if start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize("Asia/Kolkata")
        pf = run_portfolio(md, cands, run_cfg, news, start=start_ts, bars=bars_map)
        journal.save_book(pf, pf.log)
        book = journal.summary()
    finally:
        journal.close()

    plans = []
    for o in pf.orders.values():
        if o.created != last_ts:
            continue
        side = "BUY" if o.side > 0 else "SELL"
        plans.append({
            "symbol": o.symbol, "side": side, "trigger": o.trigger, "score": round(o.score, 1),
            "entry": round(o.limit, 2), "quantity": o.qty,
            "stop": round(o.limit - o.side * o.stop_dist, 2),
            "target_1": round(o.limit + o.side * o.stop_dist * run_cfg.reward_risk_1, 2),
            "target_2": round(o.limit + o.side * o.stop_dist * run_cfg.reward_risk_2, 2),
            "risk_rs": round(o.qty * o.stop_dist, 2), "bar_time": o.created.isoformat(),
            "status": "PAPER_PLAN", "reason": "Limit order: valid for the next 2 candles, no chasing",
        })
    plans.sort(key=lambda p: -p["score"])

    rejects = list(md.problems)
    decided = set()
    for row in pf.log:
        if row["time"] == last_ts and row["status"] == "REJECTED":
            rejects.append({"symbol": row["symbol"], "reason": f"{row['side']} {row['trigger']}: {row['reason']}"})
            decided.add(row["symbol"])
    planned = {p["symbol"] for p in plans}
    for sym, df in stock_frames.items():
        if sym in decided or sym in planned:
            continue
        if to_india(df).index.max() < last_ts:
            rejects.append({"symbol": sym, "reason": "Data is older than the latest NIFTY candle"})
        else:
            rejects.append({"symbol": sym, "reason": f"No entry trigger on the latest {tf_label} candle"})

    c = ctx.iloc[-1]
    dir_val = int(c["day_dir"]) if pd.notna(c["day_dir"]) else 0
    market_reason = str(c["reason"]) if "reason" in ctx.columns else (
        f"1H Swing-Structure ({'BULL' if dir_val > 0 else 'BEAR' if dir_val < 0 else 'SIDEWAYS'})"
    )
    open_positions = [{"symbol": p.symbol, "side": "BUY" if p.side > 0 else "SELL", "entry": round(p.entry, 2),
                       "qty": p.remaining, "stop": round(p.stop, 2), "target_1": round(p.t1, 2),
                       "target_2": round(p.t2, 2)} for p in pf.positions.values()]
    return {
        "mode": "PAPER_ONLY", "engine": "1H_SWING_STRUCTURE" if use_1h else "15M_ADAPTIVE",
        "latest_candle": last_ts.isoformat(),
        "market_mode": str(c["mode"]), "market_reason": market_reason,
        "plans": plans[: run_cfg.max_positions], "rejected": rejects,
        "open_positions": open_positions, "paper_book": book,
        "completed_at": datetime.now().astimezone().isoformat(),
    }


def run_agent(data_dir: str | Path, *, state_db: str | Path = DEFAULT_CONFIG.state_db,
              news_file: str | Path | None = None, universe_file: str | Path | None = None,
              config: AgentConfig = DEFAULT_CONFIG, engine: str = "1h") -> tuple[list[dict], list[dict]]:
    """Older interface kept for agent_cli: returns (plans, rejected)."""
    r = scan(data_dir, state_db=state_db, news_file=news_file, universe_file=universe_file,
             config=config, engine=engine)
    return r["plans"], r["rejected"]
