"""Swing research with an honest design / test split.

Rules are chosen on the DESIGN years only; the TEST years are used once, for the
verdict. Candidates (fixed before running):

  S1  V14 STRONG BUY verdict, let winners run (trailing stop, no targets, <= 60 days)
  S2  Momentum breakout: new 50-day closing high, top-20% 6-month strength in the
      universe, stock and NIFTY above their 200-day EMA; trailing stop 3 x ATR
  S3  S2 and V14 agrees (score >= 62, ML bullish)

Decision rule (written before the run): the candidate with the best DESIGN-years
net P&L is the one judged; it "works" only if its TEST-years net P&L after full
Kotak delivery charges is positive.

    python -m nse_agent.swing_research
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .indicators import ta
from .indicators.v14 import V14Params, compute_v14
from .strategy import COLUMNS
from .swing import SWING_CONFIG, _completed_bull, load_daily, run_swing

DESIGN_END = pd.Timestamp("2021-12-31")

RESEARCH_CONFIG = replace(
    SWING_CONFIG,
    risk_per_trade=600.0,            # 1% of Rs 60,000 (blueprint: risk ~1% of capital per trade)
    max_daily_loss=1_200.0,          # 2% / 5% / 10% of capital, the blueprint's percentages
    max_weekly_loss=3_000.0,
    max_monthly_loss=6_000.0,
    use_targets=False,               # let winners run
    trail_from_entry=True,
    max_hold_bars=60,
    min_size_factor=0.5,
)


def features(sym: str, df: pd.DataFrame, nifty: pd.DataFrame) -> pd.DataFrame:
    df = df[df["volume"] > 0]
    c = df["close"].to_numpy(float)
    bench = nifty["close"].reindex(df.index, method="ffill").to_numpy(float)
    v = compute_v14(df, bench_close=bench, htf1_bull=_completed_bull(df, "W-FRI"),
                    htf2_bull=_completed_bull(df, "M"), p=V14Params())
    out = pd.DataFrame(index=df.index)
    out["close"] = c
    out["ema200"] = ta.ema(c, 200)
    out["atr"] = ta.atr(df["high"].to_numpy(float), df["low"].to_numpy(float), c, 14)
    out["high50"] = pd.Series(c, index=df.index).rolling(50).max().to_numpy()
    out["ret126"] = pd.Series(c, index=df.index).pct_change(126).to_numpy()
    out["turnover"] = (df["close"] * df["volume"]).rolling(20, min_periods=10).mean().shift(1).to_numpy()
    jump = (df["close"].pct_change().abs() > 0.35).to_numpy()
    near = np.zeros(len(df), bool)
    for j in np.flatnonzero(jump):
        near[max(0, j - 15): j + 61] = True       # no trade whose 60-day window could span the jump
    out["near_jump"] = near
    sb = (v["verdict"] == "STRONG BUY").to_numpy()
    out["v14_strong_buy_new"] = sb & ~np.r_[False, sb[:-1]]
    out["v14_ok"] = (v["final_score"].to_numpy() >= 62) & (v["ml_score"].to_numpy() > 0) & ~v["disqualified"].to_numpy()
    out["v14_score"] = v["final_score"].to_numpy()
    out["v14_sl"] = v["sl_dist"].to_numpy()
    return out


def build(stocks: dict, nifty: pd.DataFrame, sector_of: dict, config, cache: dict) -> dict[str, pd.DataFrame]:
    feats = {}
    for s, d in stocks.items():
        if s not in cache:
            if len(d[d["volume"] > 0]) < 300:
                continue
            cache[s] = features(s, d, nifty)
        feats[s] = cache[s]
    # cross-sectional 6-month strength rank (0-1) per day
    ret = pd.DataFrame({s: f["ret126"] for s, f in feats.items()})
    rank = ret.rank(axis=1, pct=True)
    n_close = nifty["close"]
    n_up = pd.Series(n_close.to_numpy() > ta.ema(n_close.to_numpy(float), 200), index=n_close.index)

    out = {"S1": [], "S2": [], "S3": []}
    for s, f in feats.items():
        nu = n_up.reindex(f.index, method="ffill").fillna(False).to_numpy()
        rk = rank[s].reindex(f.index).to_numpy()
        new_high = (f["close"].to_numpy() >= f["high50"].to_numpy()) & \
                   (np.r_[np.nan, f["close"].to_numpy()[:-1]] < np.r_[np.nan, f["high50"].to_numpy()[:-1]])
        momentum = new_high & (f["close"].to_numpy() > f["ema200"].to_numpy()) & (rk >= 0.8) & nu
        base_ok = ~f["near_jump"].to_numpy() & (f["turnover"].to_numpy() >= config.min_daily_turnover)
        sigs = {
            "S1": f["v14_strong_buy_new"].to_numpy(),
            "S2": momentum,
            "S3": momentum & f["v14_ok"].to_numpy(),
        }
        for name, sig in sigs.items():
            for i in np.flatnonzero(sig):
                sd = f["v14_sl"].iat[i] if name == "S1" else 3.0 * f["atr"].iat[i]
                if not np.isfinite(sd) or sd <= 0:
                    continue
                score = float(f["v14_score"].iat[i]) if name != "S2" else float(rk[i] * 100)
                out[name].append({
                    "time": f.index[i], "symbol": s, "sector": sector_of.get(s, ""), "side": "BUY",
                    "trigger": name, "score": score, "entry": float(f["close"].iat[i]), "stop_dist": float(sd),
                    "atr": float(f["atr"].iat[i]), "size_factor": 1.0,
                    "reason": "OK" if base_ok[i] else "Filtered (liquidity / bad data)",
                    "tf2h": np.nan, "tf30": np.nan, "sector_state": np.nan, "day_dir": np.nan, "mode": ""})
    return {k: pd.DataFrame(v, columns=COLUMNS) for k, v in out.items()}


def period_stats(trades: pd.DataFrame, lo, hi) -> dict:
    t = trades[(trades["opened_d"] >= lo) & (trades["opened_d"] <= hi)]
    n = len(t)
    if not n:
        return {"trades": 0, "net": 0.0, "before_charges": 0.0, "win_pct": None, "avg_r": None}
    return {"trades": n, "net": round(float(t["net_pnl"].sum()), 0),
            "before_charges": round(float((t["net_pnl"] + t["costs"]).sum()), 0),
            "win_pct": round(100 * float((t["net_pnl"] > 0).mean()), 1),
            "avg_r": round(float(t["r_multiple"].mean()), 3),
            "avg_win": round(float(t.loc[t.net_pnl > 0, "net_pnl"].mean()), 0) if (t.net_pnl > 0).any() else None,
            "avg_loss": round(float(t.loc[t.net_pnl <= 0, "net_pnl"].mean()), 0) if (t.net_pnl <= 0).any() else None}


def run(universe_file="nse_agent/universe_nifty200.json", data_dir="market_data", config=RESEARCH_CONFIG,
        names=("S1", "S2", "S3"), out_dir="output") -> dict:
    u = json.loads(Path(universe_file).read_text(encoding="utf-8"))
    syms = [k for k in u if not k.startswith("__")]
    nifty, stocks = load_daily(data_dir, syms)
    sector_of = {s: u[s].get("sector", "") for s in syms}
    cands = build(stocks, nifty, sector_of, config, cache={})
    results = {}
    for name in names:
        pf, c = run_swing(stocks, nifty, sector_of, config=config, cands=cands[name].copy())
        t = pf.trades_frame()
        if t.empty:
            results[name] = {"design": period_stats(pd.DataFrame(columns=["opened_d"]), 0, 0)}
            continue
        t["opened_d"] = pd.to_datetime(t["opened"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        t["year"] = t["opened_d"].dt.year
        t.to_csv(Path(out_dir) / f"swing_research_{name}_trades.csv", index=False)
        results[name] = {
            "signals": int((c["reason"] == "OK").sum()),
            "design": period_stats(t, pd.Timestamp("2000-01-01"), DESIGN_END),
            "test": period_stats(t, DESIGN_END + pd.Timedelta(days=1), pd.Timestamp("2100-01-01")),
            "by_year_net": t.groupby("year")["net_pnl"].sum().round(0).astype(int).to_dict(),
            "exits": t["exit_reason"].str.split(" / ").str[-1].value_counts().to_dict(),
            "avg_days_held": round(float((pd.to_datetime(t["closed"], utc=True) -
                                          pd.to_datetime(t["opened"], utc=True)).dt.days.mean()), 1),
        }
    # NIFTY buy-and-hold for comparison, as % in each period
    n = nifty["close"]
    d = n[n.index <= DESIGN_END]
    te = n[n.index > DESIGN_END]
    results["NIFTY_buy_and_hold_pct"] = {
        "design": round(100 * (d.iloc[-1] / d[d.index >= pd.Timestamp("2017-10-01")].iloc[0] - 1), 1),
        "test": round(100 * (te.iloc[-1] / te.iloc[0] - 1), 1)}
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=str))
