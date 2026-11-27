"""Fine-tune the gap system on 10 years of daily data with a train/test split.

    python -m nse_agent.gap_tune

Every qualifying stock-day (liquid stocks, gap 4% to 20%) is built once: fade the gap (short a gap-up, buy a gap-down), open to 15:15, with a stop
(5% on shorts, 10% on longs, filled at the stop price + 0.1% slippage) and costs (charges + 0.3% slippage; 'harsh' adds 0.4%).
Grid written first (64 combinations, all kept): min gap {4,5,6,8}%, max gap {12,20}%, sides {both, shorts only}, trades per day {3,5},
stop {on, off}. Money is Rs 60,000 split equally over the day's trades. Choose on 2016-2021 only, then read 2022-2026 once. Read-only research.
"""
from __future__ import annotations
import itertools, sys
import numpy as np, pandas as pd
from . import gapdown_opt as G

CAP = 60_000.0
SPLIT = pd.Timestamp("2022-01-01")


def build() -> pd.DataFrame:
    G.CAP = CAP
    D = G.load()
    gap, O, C, H, L, dates = D["gap"], D["O"], D["C"], D["H"], D["L"], D["dates"]
    cost = G.charges_pct(20_000) + 0.003
    ok = D["liq"] & (np.abs(gap) >= 0.04) & (np.abs(gap) < 0.20) & (O > 0) & np.isfinite(C) & np.isfinite(H) & np.isfinite(L)
    tt, ii = np.nonzero(ok)
    g, o, c, h, l = gap[tt, ii], O[tt, ii], C[tt, ii], H[tt, ii], L[tt, ii]
    short = g > 0                                                     # fade: short the gap-ups, buy the gap-downs
    raw = np.where(short, -(c / o - 1), c / o - 1)
    adv = np.where(short, h / o - 1, 1 - l / o)                       # worst move against the position during the day
    fav = np.where(short, 1 - l / o, h / o - 1)                       # best move in our favour during the day
    cp = np.vstack([np.full((1, C.shape[1]), np.nan), C[:-1]])
    tr_ = np.nanmax(np.stack([H.astype(float) - L.astype(float), np.abs(H - cp), np.abs(L - cp)]), axis=0) / cp
    atr = pd.DataFrame(tr_).rolling(14, min_periods=10).mean().shift(1).to_numpy()[tt, ii]
    t1, t2, t6 = np.maximum(tt - 1, 0), np.maximum(tt - 2, 0), np.maximum(tt - 6, 0)
    c1, c2, c6 = C[t1, ii], C[t2, ii], C[t6, ii]
    df = pd.DataFrame({"date": np.asarray(dates)[tt], "gap": g, "short": short, "raw": raw - cost, "adv": adv, "fav": fav, "atr": atr,
                       "prev_ret": c1 / c2 - 1, "ret5": c1 / c6 - 1, "prev_range": (H[t1, ii].astype(float) - L[t1, ii].astype(float)) / c1,
                       "trend": D["trend"][tt, ii].astype(int), "rank": D["rkt"][tt, ii], "mkt_gap": np.nan_to_num(D["mgap"])[tt], "price": o,
                       "dow": pd.DatetimeIndex(np.asarray(dates)[tt]).dayofweek})
    return df.replace([np.inf, -np.inf], np.nan)


def evaluate(T: pd.DataFrame, lo, hi, sides, n, stop, extra=0.0):
    d = T[(T.gap.abs() >= lo) & (T.gap.abs() < hi)]
    if sides == "short":
        d = d[d.short]
    elif sides == "long":
        d = d[~d.short]
    d = d.assign(ag=d.gap.abs()).sort_values(["date", "ag"], ascending=[True, False]).groupby("date").head(n).copy()
    if stop:
        s = np.where(d.short, 0.05, 0.10)
        net = np.where(d.adv >= s, -s - 0.001 - T.attrs["cost"], d.raw)
    else:
        net = d.raw.to_numpy()
    d["rs"] = (net - extra) * (CAP / n)
    return d


def stats(d: pd.DataFrame, a, b):
    day = d[(d.date >= a) & (d.date < b)].groupby("date").rs.sum()
    if len(day) < 50:
        return None
    mo = day.groupby(day.index.to_period("M")).sum() / CAP * 100
    cum = day.cumsum()
    return dict(month=mo.mean(), worst=mo.min(), lose=100 * (mo < 0).mean(), dd=100 * (cum - cum.cummax()).min() / CAP, sh=mo.mean() / mo.std() if mo.std() > 0 else 0, trades=len(d[(d.date >= a) & (d.date < b)]))


def main() -> int:
    T = build()
    T.attrs["cost"] = G.charges_pct(20_000) + 0.003
    print(f"qualifying stock-days: {len(T):,}")
    START, END = pd.Timestamp("2016-01-01"), pd.Timestamp("2100-01-01")
    rows = []
    for lo, hi, sides, n, stop in itertools.product((0.04, 0.05, 0.06, 0.08), (0.12, 0.20), ("both", "short"), (3, 5), (True, False)):
        d = evaluate(T, lo, hi, sides, n, stop)
        dh = evaluate(T, lo, hi, sides, n, stop, extra=0.004)
        a, b, c2 = stats(d, START, SPLIT), stats(d, SPLIT, END), stats(d, pd.Timestamp("2023-01-01"), END)
        bh = stats(dh, SPLIT, END)
        if not (a and b and bh):
            continue
        rows.append(dict(min_gap=lo, max_gap=hi, sides=sides, n=n, stop=stop, tr_month=a["month"], tr_sh=a["sh"], tr_dd=a["dd"], te_month=b["month"], te_worst=b["worst"], te_lose=b["lose"],
                         te_dd=b["dd"], te_sh=b["sh"], te_trades=b["trades"], te_harsh=bh["month"], rec_month=c2["month"] if c2 else np.nan))
    R = pd.DataFrame(rows)
    R.to_csv("output/gap_tune_grid.csv", index=False)
    base = R[(R.min_gap == 0.04) & (R.max_gap == 0.12) & (R.sides == "both") & (R.n == 3) & (R.stop)].iloc[0]
    print("\nCURRENT RULE (4-12%%, both sides, 3 trades, stops):  train %.1f%%/mo | test %.1f%%/mo (worst month %.1f%%, losing months %.0f%%, drawdown %.0f%%) | test with harsh costs %.1f%%/mo" %
          (base.tr_month, base.te_month, base.te_worst, base.te_lose, base.te_dd, base.te_harsh))
    top = R.sort_values("tr_sh", ascending=False).head(8)
    print("\nTop 8 by 2016-21 return-per-risk (monthly mean / monthly std), and what they did on 2022-26 (not used to choose):")
    print(f"{'gap range':>10s} {'sides':>5s} {'n':>2s} {'stop':>5s} | train %/mo  sh | TEST %/mo  worst  losing  dd  harsh%/mo  rec23-26 | trades")
    for _, r in top.iterrows():
        print(f"{r.min_gap:>4.0%}-{r.max_gap:<4.0%} {r.sides:>5s} {int(r.n):>2d} {str(r.stop):>5s} | {r.tr_month:6.1f} {r.tr_sh:5.2f} | {r.te_month:6.1f} {r.te_worst:7.1f} {r.te_lose:5.0f}% {r.te_dd:5.0f} {r.te_harsh:8.1f} {r.rec_month:8.1f} | {int(r.te_trades)}")
    print("\nAcross all", len(R), "combinations: how train rank predicts test (correlation of train and test monthly return): %.2f" % R.tr_month.corr(R.te_month))
    print("share of the 64 that are positive in the test half with harsh costs: %.0f%%" % (100 * (R.te_harsh > 0).mean()))
    return 0

if __name__ == "__main__":
    sys.exit(main())
