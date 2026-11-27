"""Where and why the intraday engine loses money (diagnosis only, no rule changes).

For every 15-minute signal (passed or blocked) it measures what price did next,
in the trade's direction, as a % of the entry price:
  * after 1, 2 and 4 candles, and at the 15:15 close (no stop, no target)
  * best move (MFE) and worst move (MAE) before the close
and compares it with a random entry at the same moment in the same stock.

    python -m nse_agent.diagnose_intraday [--universe nse_agent/universe_nifty200.json]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .backtest import build_candidates, run_portfolio
from .config import DEFAULT_CONFIG
from .marketdata import load_market_data
from .strategy import BASE
from .timeframes import hhmm, to_india


def forward_paths(md, cands: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sym, g in cands.groupby("symbol"):
        df = to_india(md.stocks15[sym])
        idx = df.index
        pos = {t: i for i, t in enumerate(idx)}
        c, h, l = df["close"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy()
        day = idx.normalize()
        t = hhmm(idx)
        for r in g.itertuples():
            i = pos.get(r.time)
            if i is None:
                continue
            d = 1 if r.side == "BUY" else -1
            # bars after the signal, same day, up to and including the 15:00 candle (square-off 15:15)
            j_end = i
            while j_end + 1 < len(idx) and day[j_end + 1] == day[i] and t[j_end + 1] <= 1500:
                j_end += 1
            if j_end == i:
                continue
            e = c[i]
            seg_h, seg_l = h[i + 1:j_end + 1], l[i + 1:j_end + 1]
            fwd = lambda k: d * (c[min(i + k, j_end)] / e - 1) * 100
            rows.append({
                "time": r.time, "symbol": sym, "side": r.side, "trigger": r.trigger, "score": r.score,
                "reason": r.reason, "hhmm": int(t[i]), "stop_pct": r.stop_dist / e * 100,
                "f1": fwd(1), "f2": fwd(2), "f4": fwd(4), "f_close": fwd(j_end - i),
                "mfe": (seg_h.max() / e - 1) * 100 if d > 0 else (1 - seg_l.min() / e) * 100,
                "mae": (1 - seg_l.min() / e) * 100 if d > 0 else (seg_h.max() / e - 1) * 100,
                "day_dir": r.day_dir, "tf2h": r.tf2h,
            })
    return pd.DataFrame(rows)


def random_baseline(md, times: pd.Series, n_per: int = 3, seed: int = 7) -> pd.DataFrame:
    """Random stock, same candle time, random side: what does 'no edge' look like?"""
    rng = np.random.default_rng(seed)
    syms = list(md.stocks15)
    fake = []
    for t in times:
        for s in rng.choice(syms, n_per, replace=False):
            fake.append({"time": t, "symbol": s, "side": "BUY" if rng.random() < 0.5 else "SELL",
                         "trigger": "RANDOM", "score": 0.0, "reason": "OK", "stop_dist": 1.0,
                         "day_dir": np.nan, "tf2h": np.nan})
    return forward_paths(md, pd.DataFrame(fake))


def summary(df: pd.DataFrame, by=None) -> pd.DataFrame:
    cols = {"n": ("f_close", "size"), "to_close_%": ("f_close", "mean"), "after_1_%": ("f1", "mean"),
            "after_4_%": ("f4", "mean"), "best_%": ("mfe", "mean"), "worst_%": ("mae", "mean"),
            "share_up_%": ("f_close", lambda x: 100 * (x > 0).mean()), "stop_%": ("stop_pct", "mean")}
    g = df.groupby(by).agg(**cols) if by else df.agg({k: v[1] for k, v in cols.items()}).to_frame().T
    if not by:
        g = df.agg(**{k: (v[0], v[1]) for k, v in cols.items()}) if False else pd.DataFrame(
            {k: [df[v[0]].agg(v[1])] for k, v in cols.items()})
    return g.round(3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="nse_agent/universe_nifty200.json")
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    md = load_market_data("market_data", a.universe)
    cfg = DEFAULT_CONFIG
    cands = build_candidates(md, cfg, BASE)
    fp = forward_paths(md, cands)
    print(f"{len(md.stocks15)} stocks, {len(cands)} raw signals, "
          f"{to_india(md.nifty15).index.min().date()} to {to_india(md.nifty15).index.max().date()}")
    cost_pct = 0.07 + 2 * cfg.slippage_pct   # charges ~0.07% of turnover round trip + slippage both sides
    print(f"\nCost to beat per trade (charges + slippage): about {cost_pct:.2f}% of the position\n")

    rb = random_baseline(md, cands["time"].drop_duplicates())
    print("1) DO SIGNALS PREDICT THE MOVE?  (direction-adjusted %, average)")
    print(pd.concat([summary(fp.assign(g="All signals"), "g"),
                     summary(fp[fp.reason == "OK"].assign(g="Signals that pass all filters"), "g"),
                     summary(rb.assign(g="Random entry, same moments"), "g")]).to_string())

    print("\n2) BY TRIGGER AND SIDE (all signals)")
    print(summary(fp, ["trigger", "side"]).to_string())
    print("\n3) BY TIME OF DAY (all signals)")
    fp["slot"] = pd.cut(fp.hhmm, [0, 1029, 1159, 1329, 1459], labels=["09:30-10:15", "10:30-11:45", "12:00-13:15", "13:30-14:30"])
    print(summary(fp, "slot").to_string())
    print("\n4) DO THE FILTERS BLOCK WINNERS OR LOSERS?  (first blocking reason)")
    print(summary(fp, "reason").sort_values("n", ascending=False).head(10).to_string())

    pf = run_portfolio(md, cands, cfg)
    t = pf.trades_frame()
    if not t.empty:
        print(f"\n5) TRADES ACTUALLY TAKEN: {len(t)}, net Rs {t.net_pnl.sum():.0f}, charges Rs {t.costs.sum():.0f}, "
              f"before charges Rs {(t.net_pnl + t.costs).sum():.0f}")
        print("   exits:", t.exit_reason.str.split(' / ').str[-1].value_counts().to_dict())
    fp.to_csv("output/diagnose_intraday_signals.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
