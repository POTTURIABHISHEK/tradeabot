"""Backtest the Section 1 chart engine on real NSE candles, after all costs.

    python -m nse_agent.backtest                 # base strategy
    python -m nse_agent.backtest --compare       # every layer on/off, side by side

Results go to the `output` folder: trades, every signal with its decision, and
the 'shadow' result of rejected signals (what would have happened if taken).
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import AgentConfig, DEFAULT_CONFIG
from .market_context import day_context
from .marketdata import MarketData, load_market_data
from .portfolio import Order, Portfolio
from .strategy import BASE, VARIANTS, StrategyVariant, stock_candidates
from .timeframes import to_india


def build_candidates(md: MarketData, config: AgentConfig, variant: StrategyVariant,
                     cache: dict | None = None) -> pd.DataFrame:
    ctx = day_context(md.nifty15, md.nifty60, md.vix15, config)
    frames = []
    for sym, df in md.stocks15.items():
        sector = md.sector_of.get(sym, "")
        c = stock_candidates(sym, df, bars60=md.stocks60.get(sym), nifty15=md.nifty15, day_ctx=ctx,
                             sector_name=sector, sector15=md.sectors15.get(sector),
                             config=config, variant=variant, cache=cache)
        if not c.empty:
            frames.append(c)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["time", "score"], ascending=[True, False])


def run_portfolio(md: MarketData, cands: pd.DataFrame, config: AgentConfig,
                  news_file=None, start: pd.Timestamp | None = None,
                  bars: dict | None = None) -> Portfolio:
    """Replay every candle timestamp through the portfolio rules (15m unless `bars` is given)."""
    pf = Portfolio(config, news_file)
    use_intraday_context = md is not None and bars is None and config.intraday
    market_ctx = (day_context(md.nifty15, md.nifty60, md.vix15, config)
                  if use_intraday_context else None)
    source = md.stocks15 if bars is None else bars
    panel = {s: to_india(d)[["open", "high", "low", "close"]] for s, d in source.items()}
    times = sorted(set().union(*[set(d.index) for d in panel.values()])) if panel else []
    if start is not None:
        times = [t for t in times if t >= start]
    context_at_time = (market_ctx.reindex(pd.DatetimeIndex(times), method="ffill")
                       if market_ctx is not None and times else None)
    by_time = {t: g.to_dict("records") for t, g in cands.groupby("time")} if not cands.empty else {}
    arrays = {s: (d.index, d.to_numpy()) for s, d in panel.items()}
    pos_idx = {s: 0 for s in panel}
    for ts in times:
        bars = {}
        for s, (ix, vals) in arrays.items():
            i = pos_idx[s]
            while i < len(ix) and ix[i] < ts:
                i += 1
            pos_idx[s] = i
            if i < len(ix) and ix[i] == ts:
                bars[s] = tuple(vals[i])
        context = context_at_time.loc[ts] if context_at_time is not None else None
        direction = None if context is None or pd.isna(context["day_dir"]) else int(context["day_dir"])
        mode = "" if context is None else str(context["mode"])
        pf.on_bar(ts, bars, by_time.get(ts, []), market_dir=direction, market_mode=mode)
    return pf


def shadow_results(md: MarketData, log: pd.DataFrame, cands: pd.DataFrame, config: AgentConfig) -> pd.DataFrame:
    """Follow every rejected signal as if it had been taken alone (shadow tracking)."""
    if log.empty or cands.empty:
        return pd.DataFrame()
    rej = log[log["status"] == "REJECTED"].merge(
        cands[["time", "symbol", "entry", "stop_dist", "sector", "side"]], on=["time", "symbol", "side"], how="left")
    out = []
    cfg = replace(config, use_news=False)
    context = day_context(md.nifty15, md.nifty60, md.vix15, cfg) if config.intraday else None
    for r in rej.itertuples():
        if not np.isfinite(r.stop_dist) or r.stop_dist <= 0:
            continue
        df = to_india(md.stocks15[r.symbol])
        day = df[(df.index > r.time) & (df.index.normalize() == r.time.normalize())]
        if day.empty:
            continue
        qty = int(min(math.floor(config.risk_per_trade / r.stop_dist), math.floor(config.max_position_value / r.entry)))
        if qty < 1:
            continue
        pf = Portfolio(cfg)
        pf._roll_calendar(r.time)
        pf.orders[r.symbol] = Order(r.symbol, r.sector or "", 1 if r.side == "BUY" else -1, r.entry, qty,
                                    r.stop_dist, r.score, r.trigger, r.time, cfg.entry_valid_bars, 0)
        for ts, row in day.iterrows():
            ctx = context.reindex(pd.DatetimeIndex([ts]), method="ffill").iloc[0] if context is not None else None
            direction = None if ctx is None or pd.isna(ctx["day_dir"]) else int(ctx["day_dir"])
            mode = "" if ctx is None else str(ctx["mode"])
            pf.on_bar(ts, {r.symbol: (row["open"], row["high"], row["low"], row["close"])}, [],
                      market_dir=direction, market_mode=mode)
            if not pf.orders and not pf.positions:
                break
        if pf.closed:
            p = pf.closed[0]
            out.append({"time": r.time, "symbol": r.symbol, "reason": r.reason,
                        "net_pnl": p.realized, "r_multiple": p.realized / (p.r * p.qty)})
        else:
            out.append({"time": r.time, "symbol": r.symbol, "reason": r.reason, "net_pnl": 0.0,
                        "r_multiple": 0.0})
    return pd.DataFrame(out)


def metrics(pf: Portfolio, trading_days: int) -> dict:
    t = pf.trades_frame()
    eq = pd.Series([e for _, e in pf.equity_curve]) if pf.equity_curve else pd.Series([0.0])
    dd = float((eq - eq.cummax()).min()) if len(eq) else 0.0
    if t.empty:
        return {"trades": 0, "net_pnl": 0.0, "max_drawdown": round(dd, 2), "trading_days": trading_days,
                "trades_per_week": 0.0, "longs": 0, "long_win_rate_pct": None, "long_net_pnl": 0.0,
                "long_costs": 0.0, "shorts": 0, "short_win_rate_pct": None, "short_net_pnl": 0.0,
                "short_costs": 0.0,
                "by_market_regime": {
                    name: {"trades": 0, "win_rate_pct": None, "net_pnl": 0.0,
                           "long": {"trades": 0, "win_rate_pct": None, "net_pnl": 0.0},
                           "short": {"trades": 0, "win_rate_pct": None, "net_pnl": 0.0}}
                    for name in ("bullish", "bearish", "sideways")}}
    wins = t[t["net_pnl"] > 0]
    losses = t[t["net_pnl"] <= 0]
    gross_win, gross_loss = wins["net_pnl"].sum(), -losses["net_pnl"].sum()
    long_trades = t[t["side"] == "BUY"]
    short_trades = t[t["side"] == "SELL"]

    def side_stats(part: pd.DataFrame) -> dict:
        wins = int((part["net_pnl"] > 0).sum())
        return {
            "trades": int(len(part)),
            "win_rate_pct": round(100 * wins / len(part), 1) if len(part) else None,
            "net_pnl": round(float(part["net_pnl"].sum()), 2),
            "total_costs": round(float(part["costs"].sum()), 2),
        }

    long_stats, short_stats = side_stats(long_trades), side_stats(short_trades)
    by_regime = {}
    for direction, name in ((1, "bullish"), (-1, "bearish"), (0, "sideways")):
        regime_trades = t[np.isclose(pd.to_numeric(t["day_dir"], errors="coerce"), direction)]
        regime_wins = int((regime_trades["net_pnl"] > 0).sum())
        by_regime[name] = {
            "trades": int(len(regime_trades)),
            "win_rate_pct": round(100 * regime_wins / len(regime_trades), 1) if len(regime_trades) else None,
            "net_pnl": round(float(regime_trades["net_pnl"].sum()), 2),
            "long": side_stats(regime_trades[regime_trades["side"] == "BUY"]),
            "short": side_stats(regime_trades[regime_trades["side"] == "SELL"]),
        }
    return {
        "trades": int(len(t)),
        "win_rate_pct": round(100 * len(wins) / len(t), 1),
        "avg_win": round(float(wins["net_pnl"].mean()), 2) if len(wins) else 0.0,
        "avg_loss": round(float(losses["net_pnl"].mean()), 2) if len(losses) else 0.0,
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else None,
        "net_pnl": round(float(t["net_pnl"].sum()), 2),
        "profit_per_trade": round(float(t["net_pnl"].mean()), 2),
        "avg_r": round(float(t["r_multiple"].mean()), 3),
        "total_costs": round(float(t["costs"].sum()), 2),
        "max_drawdown": round(dd, 2),
        "trading_days": trading_days,
        "trades_per_week": round(len(t) / max(trading_days / 5, 1e-9), 2),
        "longs": long_stats["trades"], "long_win_rate_pct": long_stats["win_rate_pct"],
        "long_net_pnl": long_stats["net_pnl"], "long_costs": long_stats["total_costs"],
        "shorts": short_stats["trades"], "short_win_rate_pct": short_stats["win_rate_pct"],
        "short_net_pnl": short_stats["net_pnl"], "short_costs": short_stats["total_costs"],
        "by_market_regime": by_regime,
    }


def run_backtest(data_dir="market_data", universe_file="nse_agent/universe.json", *,
                 config: AgentConfig = DEFAULT_CONFIG, variant: StrategyVariant = BASE,
                 news_file=None, out_dir="output", md: MarketData | None = None,
                 cache: dict | None = None, save: bool = True, shadow: bool = True) -> dict:
    md = md or load_market_data(data_dir, universe_file)
    cands = build_candidates(md, config, variant, cache)
    pf = run_portfolio(md, cands, config, news_file)
    days = len({t.normalize() for t in to_india(md.nifty15).index})
    # trading days where indicators were warm enough to produce any decision
    first = cands["time"].min() if not cands.empty else None
    warm_days = len({t.normalize() for t in to_india(md.nifty15).index if first is not None and t >= first})
    res = metrics(pf, warm_days or days)
    log = pd.DataFrame(pf.log)
    trades = pf.trades_frame()
    shadow_df = shadow_results(md, log, cands, config) if shadow else pd.DataFrame()
    res["signals"] = int(len(cands))
    res["data_from"] = str(to_india(md.nifty15).index.min().date())
    res["data_to"] = str(to_india(md.nifty15).index.max().date())
    res["stocks"] = len(md.stocks15)
    if not log.empty:
        rej = log[log["status"] == "REJECTED"]
        res["rejections"] = rej["reason"].value_counts().head(12).to_dict()
    if not shadow_df.empty:
        g = shadow_df.groupby("reason")["r_multiple"].agg(["count", "mean"]).round(3)
        res["shadow_avg_r_by_reason"] = {k: {"count": int(v["count"]), "avg_r": float(v["mean"])}
                                         for k, v in g.iterrows()}
    if save:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        tag = variant.name
        trades.to_csv(out / f"backtest_{tag}_trades.csv", index=False)
        log.to_csv(out / f"backtest_{tag}_signals.csv", index=False)
        if not shadow_df.empty:
            shadow_df.to_csv(out / f"backtest_{tag}_shadow.csv", index=False)
        (out / f"backtest_{tag}_summary.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    return res


COMPARE_ROWS = [
    ("Base (all layers on)", "base", {}),
    ("Without day-type filter", "base", {"use_daytype": False}),
    ("Without 2H/30m gate", "base", {"use_htf_gate": False}),
    ("Without sector check", "base", {"use_sector": False}),
    ("V14 signals only", "v14_only", {}),
    ("Breakout/breakdown only", "breakout_only", {}),
    ("V14 with volume filter 1.0x", "v14_vol_1.0", {}),
]


def compare(data_dir="market_data", universe_file="nse_agent/universe.json", *,
            config: AgentConfig = DEFAULT_CONFIG, news_file=None, out_dir="output") -> pd.DataFrame:
    md = load_market_data(data_dir, universe_file)
    cache: dict = {}
    rows = []
    for label, vname, overrides in COMPARE_ROWS:
        cfg = replace(config, **overrides)
        r = run_backtest(config=cfg, variant=VARIANTS[vname], news_file=news_file, md=md, cache=cache,
                         save=False, shadow=False)
        rows.append({"variant": label, **{k: r.get(k) for k in (
            "trades", "win_rate_pct", "net_pnl", "profit_per_trade", "avg_r", "profit_factor",
            "max_drawdown", "trades_per_week", "total_costs")}})
    table = pd.DataFrame(rows)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(out_dir) / "backtest_compare.csv", index=False)
    return table


VOLUME_LEVELS = [("1.2x (original)", 1.2, True), ("1.0x", 1.0, True), ("0.8x", 0.8, True),
                 ("off", 1.2, False)]


def _half_stats(trades: pd.DataFrame, split: pd.Timestamp) -> dict:
    out = {}
    for name, part in (("early", trades[trades["opened"] < split]), ("late", trades[trades["opened"] >= split])):
        n = len(part)
        out[f"{name}_trades"] = n
        out[f"{name}_net"] = round(float(part["net_pnl"].sum()), 0) if n else 0.0
        out[f"{name}_avg_r"] = round(float(part["r_multiple"].mean()), 3) if n else None
    return out


def volume_sweep(data_dir="market_data", universe_file="nse_agent/universe.json", *,
                 config: AgentConfig = DEFAULT_CONFIG, news_file=None, out_dir="output") -> pd.DataFrame:
    """Loosen V14's relative-volume rule step by step, alone and inside the full strategy.

    The data is split into an early and a late half: a looser setting only
    counts as better if it helps in BOTH halves (otherwise it is noise).
    """
    md = load_market_data(data_dir, universe_file)
    cache: dict = {}
    rows = []
    split = None
    for label, mult, on in VOLUME_LEVELS:
        v14 = replace(BASE.v14, vol_multiplier=mult, use_vol_filter=on)
        for mode, triggers in (("V14 only", ("V14",)), ("V14 + breakout", ("V14", "BREAKOUT"))):
            variant = replace(BASE, name=f"vol_{label}_{mode}", triggers=triggers, v14=v14)
            cands = build_candidates(md, config, variant, cache)
            pf = run_portfolio(md, cands, config, news_file)
            t = pf.trades_frame()
            if split is None and not cands.empty:
                times = pd.Series(sorted(cands["time"].unique()))
                split = times.iloc[len(times) // 2]
            m = metrics(pf, 1)
            v14_raw = int((cands["trigger"] == "V14").sum()) if not cands.empty else 0
            if not t.empty:
                t["opened"] = pd.to_datetime(t["opened"])
            row = {"volume_rule": label, "triggers": mode, "v14_signals": v14_raw,
                   "trades": m["trades"], "win_rate_pct": m.get("win_rate_pct"),
                   "net_pnl": m["net_pnl"], "pnl_before_costs": round(m["net_pnl"] + (m.get("total_costs") or 0), 2),
                   "avg_r": m.get("avg_r"), "profit_factor": m.get("profit_factor")}
            row.update(_half_stats(t, split) if not t.empty else {})
            rows.append(row)
    table = pd.DataFrame(rows)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(out_dir) / "backtest_volume_sweep.csv", index=False)
    return table


PULLBACK_LEVELS = [  # (label, use_pullback, tolerance, timeframe)
    ("at/below centre (original)", True, 0.0, 15),
    ("up to 1/4 band above", True, 0.25, 15),
    ("up to 1/2 band above", True, 0.5, 15),
    ("anywhere below upper band", True, 1.0, 15),
    ("30m centre instead of 15m", True, 0.0, 30),
    ("rule off", False, 0.0, 15),
]


def pullback_sweep(data_dir="market_data", universe_file="nse_agent/universe.json", *,
                   config: AgentConfig = DEFAULT_CONFIG, news_file=None, out_dir="output") -> pd.DataFrame:
    """Loosen V14's pullback rule (close vs Nadaraya-Watson centre), with the early/late check."""
    md = load_market_data(data_dir, universe_file)
    cache: dict = {}
    rows = []
    split = None
    for label, on, tol, tf in PULLBACK_LEVELS:
        v14 = replace(BASE.v14, use_pullback=on, pullback_tol=tol)
        for mode, triggers in (("V14 only", ("V14",)), ("V14 + breakout", ("V14", "BREAKOUT"))):
            variant = replace(BASE, name=f"pull_{label}_{mode}", triggers=triggers, v14=v14, pullback_tf=tf)
            cands = build_candidates(md, config, variant, cache)
            pf = run_portfolio(md, cands, config, news_file)
            t = pf.trades_frame()
            if split is None and not cands.empty:
                times = pd.Series(sorted(cands["time"].unique()))
                split = times.iloc[len(times) // 2]
            m = metrics(pf, 1)
            if not t.empty:
                t["opened"] = pd.to_datetime(t["opened"])
            v14_trades = int((t["trigger"] == "V14").sum()) if not t.empty else 0
            v14_net = round(float(t.loc[t["trigger"] == "V14", "net_pnl"].sum()), 0) if v14_trades else 0.0
            row = {"pullback_rule": label, "triggers": mode,
                   "v14_signals": int((cands["trigger"] == "V14").sum()) if not cands.empty else 0,
                   "v14_trades": v14_trades, "v14_net": v14_net,
                   "trades": m["trades"], "win_rate_pct": m.get("win_rate_pct"), "net_pnl": m["net_pnl"],
                   "pnl_before_costs": round(m["net_pnl"] + (m.get("total_costs") or 0), 2),
                   "avg_r": m.get("avg_r"), "profit_factor": m.get("profit_factor")}
            row.update(_half_stats(t, split) if not t.empty else {})
            rows.append(row)
    table = pd.DataFrame(rows)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(out_dir) / "backtest_pullback_sweep.csv", index=False)
    return table


OPTION_B_ROWS = [
    ("First version: 2H + 30m gate", "2h_30m", {}),
    ("Option B: daily + 2H gate", "daily_2h", {}),
    ("Option B + 30m too", "daily_2h_30m", {}),
    ("Option B without day-type", "daily_2h", {"use_daytype": False}),
    ("Option B without sector check", "daily_2h", {"use_sector": False}),
]


def option_b_compare(data_dir="market_data", universe_file="nse_agent/universe.json", *,
                     config: AgentConfig = DEFAULT_CONFIG, out_dir="output", rows_spec=None) -> pd.DataFrame:
    """15m entries under different bigger-timeframe gates, with the early/late check."""
    md = load_market_data(data_dir, universe_file)
    cache: dict = {}
    rows, split = [], None
    for label, mode, overrides in (rows_spec or OPTION_B_ROWS):
        cfg = replace(config, **overrides)
        variant = replace(BASE, name=label, htf_mode=mode)
        cands = build_candidates(md, cfg, variant, cache)
        if split is None:
            u = pd.Series(sorted(cands["time"].unique()))
            split = u.iloc[len(u) // 2]
        pf = run_portfolio(md, cands, cfg)
        t = pf.trades_frame()
        m = metrics(pf, 1)
        row = {"variant": label, **{k: m.get(k) for k in ("trades", "win_rate_pct", "net_pnl", "total_costs",
                                                          "avg_r", "profit_factor", "max_drawdown")}}
        row["pnl_before_costs"] = round((m.get("net_pnl") or 0) + (m.get("total_costs") or 0), 2)
        if not t.empty:
            t["opened"] = pd.to_datetime(t["opened"])
            row.update(_half_stats(t, split))
            t.to_csv(Path(out_dir) / f"optionb_{mode}_{len(rows)}_trades.csv", index=False)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.attrs["split"] = str(split.date()) if split is not None else ""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(out_dir) / "optionb_compare.csv", index=False)
    return table


def main() -> int:
    ap = argparse.ArgumentParser(description="Backtest the NSE intraday chart engine")
    ap.add_argument("--option-b", action="store_true", help="compare bigger-timeframe gates for 15m entries")
    ap.add_argument("--volume-sweep", action="store_true", help="test looser V14 volume rules")
    ap.add_argument("--pullback-sweep", action="store_true", help="test looser V14 pullback rules")
    ap.add_argument("--data", default="market_data")
    ap.add_argument("--universe", default="nse_agent/universe.json")
    ap.add_argument("--news", default=None, help="optional point-in-time news JSON")
    ap.add_argument("--variant", default="base", choices=sorted(VARIANTS))
    ap.add_argument("--compare", action="store_true", help="test every layer on and off")
    ap.add_argument("--out", default="output")
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    if a.option_b:
        t = option_b_compare(a.data, a.universe, out_dir=a.out)
        print("early/late split at", t.attrs.get("split"))
        print(t.to_string(index=False))
        return 0
    if a.pullback_sweep:
        print(pullback_sweep(a.data, a.universe, news_file=a.news, out_dir=a.out).to_string(index=False))
        return 0
    if a.volume_sweep:
        print(volume_sweep(a.data, a.universe, news_file=a.news, out_dir=a.out).to_string(index=False))
        return 0
    if a.compare:
        print(compare(a.data, a.universe, news_file=a.news, out_dir=a.out).to_string(index=False))
        return 0
    res = run_backtest(a.data, a.universe, variant=VARIANTS[a.variant], news_file=a.news, out_dir=a.out)
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
