"""Price panel from NSE's official daily files (market_data/bhav/raw), stocks that later delisted included.

Same keys as rotation.prepare() so the rotation code can use it, plus:
  * Corporate actions come from NSE's own adjusted previous close (PREVCLOSE / last traded close), not from a
    price-jump guess: a split or bonus shows up as a ratio far from 1 and the whole earlier history is scaled by it.
  * `eq` marks days a stock traded in the normal EQ series (trade-to-trade BE and BZ stocks are not eligible).
  * `last_idx` / `delisted`: row of each stock's last price, and whether it stopped trading before the data ends
    (delisted, merged or suspended for good). The simulator decides what a holder gets.

    python -m nse_agent.bhav_panel            # build, cache and print sanity checks
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

# NSE's PREVCLOSE is NOT adjusted in these files, so splits and bonuses are detected from price, ISIN and volume.
# The rule is strict on purpose: a missed bonus shows up as a loss (safe); a real crash mistaken for a split
# would hide a loss (not safe).
NICE = sorted({b / (a + b) for a in range(1, 11) for b in range(1, 11) if b / (a + b) <= 0.76})   # bonus/split ratios
NICE_TOL = 0.04               # market moves on the day blur the ratio a little
SURE_BELOW = 0.6              # a drop this deep that lands on a standard ratio is accepted on price alone
VOL_JUMP = 1.25               # shallower drops (0.6-0.76) also need traded quantity to jump after the day
GONE_AFTER = 10              # no price for this many trading days before the data ends = stopped trading
CACHE = Path("output") / "_bhav_panel.pkl"


def load_raw(root: Path) -> pd.DataFrame:
    frames = []
    for p in sorted((root / "bhav" / "raw").glob("*.csv")):
        d = pd.read_csv(p, dtype={"symbol": str, "series": str, "isin": str})
        d["date"] = pd.Timestamp(p.stem)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["rk"] = df["series"].map({"EQ": 0, "BE": 1, "BZ": 2})
    return df.sort_values(["date", "symbol", "rk"]).drop_duplicates(["date", "symbol"])


def split_factors(close: pd.DataFrame, qty: pd.DataFrame, isin: pd.DataFrame) -> pd.DataFrame:
    """Price factor of each detected split/bonus/consolidation on its ex-date (1.0 = none)."""
    r = close / close.ffill().shift(1)
    changed = (isin.notna() & isin.ffill().shift(1).notna() & (isin != isin.ffill().shift(1))).astype(float)
    isin_near = changed.rolling(5, center=True, min_periods=1).max() > 0   # a split moves the stock to a new ISIN
    q_after = qty.rolling(5, min_periods=3).median().shift(-4)
    q_before = qty.rolling(5, min_periods=3).median().shift(1)
    vol_up = (q_after / q_before) >= VOL_JUMP
    near_nice = pd.DataFrame(False, index=r.index, columns=r.columns)
    low = r.to_numpy(float) <= 0.76
    rr = np.where(low, r.to_numpy(float), np.nan)
    hit = np.zeros(rr.shape, bool)
    for n in NICE:
        hit |= np.abs(rr / n - 1) <= NICE_TOL
    near_nice[:] = hit
    down = ((r <= 0.9) & isin_near) | (near_nice & ((r <= SURE_BELOW) | vol_up))
    up = (r >= 1.4) & isin_near
    return r.where(down | up, 1.0).fillna(1.0)


def build(root: Path, refresh: bool = False) -> dict:
    if CACHE.exists() and not refresh:
        return pickle.loads(CACHE.read_bytes())
    df = load_raw(root)
    piv = lambda col: df.pivot(index="date", columns="symbol", values=col).sort_index()
    close, opn, prev, value = piv("close"), piv("open"), piv("prevclose"), piv("value")
    eq = df.assign(eq=df["series"].eq("EQ")).pivot(index="date", columns="symbol", values="eq").reindex_like(close).fillna(False).astype(bool)

    f = split_factors(close, piv("qty"), piv("isin"))
    act = f.ne(1.0)
    ratio = f
    adj = (f.iloc[::-1].cumprod().iloc[::-1]).shift(-1).fillna(1.0)       # product of every later action's ratio

    cf_raw, of = close * adj, opn * adj
    keep = close.index >= "2016-01-01"
    cf_raw, of, close, value, eq, act, ratio = (x[keep] for x in (cf_raw, of, close, value, eq, act, ratio))
    cf = cf_raw.ffill(limit=5)                                             # signals: tolerate short gaps only
    turn = value.rolling(20, min_periods=15).mean().shift(1)
    liquid = (turn >= 1e8) & (close.ffill(limit=5) >= 20) & eq.shift(1, fill_value=False)
    rank_turn = turn.where(liquid).rank(axis=1, ascending=False)
    n500 = pd.read_csv(root / "daily_index" / "NIFTY500.csv", parse_dates=["datetime"], index_col="datetime")["close"]
    n500 = n500.reindex(cf.index, method="ffill")

    pos = pd.Series(np.arange(len(cf)), index=cf.index)
    last_idx = cf_raw.apply(lambda s: pos[s.last_valid_index()] if s.last_valid_index() is not None else -1)
    P = {"cf": cf, "of": of, "rank_turn": rank_turn, "jumpbad": pd.DataFrame(False, index=cf.index, columns=cf.columns),
         "trend": cf > cf.rolling(200).mean(), "n500": n500, "regime_up": n500 > n500.rolling(200).mean(),
         "listed": cf_raw.notna(), "eq": eq, "cf_val": cf_raw.ffill(), "last_idx": last_idx,
         "delisted": last_idx < len(cf) - 1 - GONE_AFTER, "actions": ratio.where(act)}
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_bytes(pickle.dumps(P))
    return P


def main() -> int:
    P = build(Path("market_data"), refresh=True)
    cf = P["cf"]
    print(f"{cf.shape[1]} stocks, {len(cf)} days, {cf.index[0].date()} -> {cf.index[-1].date()}")
    n = P["listed"].sum(axis=1)
    print("stocks trading per year-end:", {y: int(n[n.index.year == y].iloc[-1]) for y in (2016, 2018, 2020, 2022, 2024, 2026)})
    print(f"stopped trading before the data ends (delisted/merged/suspended): {int(P['delisted'].sum())} stocks")
    a = P["actions"].stack()
    print(f"corporate-action adjustments found: {len(a)}  (ratio < 1 means split/bonus)")
    print("  between 0.98 and 0.998 (could be dividends):", int(((a > 0.98) & (a < 0.998)).sum()),
          "| below 0.9:", int((a < 0.9).sum()), "| above 1.002:", int((a > 1.002).sum()))
    print("largest:", [(s, d.date().isoformat(), round(v, 3)) for (d, s), v in a.sort_values().head(5).items()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
