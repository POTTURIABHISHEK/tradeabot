"""Walk-forward ranking study (research only): does a model fitted on PAST years pick better gap trades than 'biggest gap first'?

    python -m nse_agent.gap_rank_wf

Each year Y (2019-2026) is ranked by a ridge regression fitted only on years before Y; it predicts a trade's net result from gap, stock range (ATR), prior-day move,
5-day move, trend, liquidity rank, price, market gap, weekday and side. Top n per day by predicted result are traded. Compared with the biggest-gap rule, same money rules.
"""
from __future__ import annotations
import sys
import numpy as np, pandas as pd
from . import gap_tune as GT, gapdown_opt as G, gap_upgrade as U

FEAT = ["ga", "gap", "atr", "prev_ret", "ret5", "prev_range", "trend", "rank", "lp", "mkt_gap", "sh", "ga_atr"] + [f"dow{i}" for i in range(5)]


def prep(T):
    T = T.copy()
    T["ga"] = T.gap.abs(); T["lp"] = np.log(T.price.clip(lower=1)); T["sh"] = T.short.astype(float); T["ga_atr"] = T.ga / T.atr.replace(0, np.nan)
    for i in range(5):
        T[f"dow{i}"] = (T.dow == i).astype(float)
    T = T.replace([np.inf, -np.inf], np.nan).dropna(subset=["atr", "rank", "ga_atr", "prev_ret", "ret5", "prev_range"]).reset_index(drop=True)
    return T


def fit(Tr, lam):
    X = Tr[FEAT].to_numpy(float); mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd; y = Tr.raw.to_numpy(float)
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda D: ((D[FEAT].to_numpy(float) - mu) / sd) @ w


def pick(D, n, score):
    d = D.assign(score=score).sort_values(["date", "score"], ascending=[True, False]).groupby("date").head(n).copy()
    cost = 0.0
    unit = GT.CAP / n
    size = unit * np.clip(d.ga / 0.06, 0.5, 2.0)
    size = size * np.minimum(1.0, GT.CAP / size.groupby(d.date).transform("sum"))
    d["rs"] = d.raw * size
    return d


def main() -> int:
    T = GT.build(); T.attrs["cost"] = G.charges_pct(20_000) + 0.003
    T = prep(T); T = T[T.price <= GT.CAP / 5]
    yrs = sorted(T.date.dt.year.unique())
    print("years", yrs[0], "-", yrs[-1], "trades", len(T))
    for n in (3, 4, 5):
        for lam in (100.0, 5000.0):
            out, base = [], []
            for y in yrs:
                if y < 2019: continue
                tr, te = T[T.date.dt.year < y], T[T.date.dt.year == y]
                m = fit(tr, lam)
                out.append(pick(te, n, m(te))); base.append(pick(te, n, te.ga.to_numpy()))
            M, B = pd.concat(out), pd.concat(base)
            for lab, d in (("model", M), ("biggest-gap", B)):
                s = GT.stats(d, pd.Timestamp("2019-01-01"), pd.Timestamp("2100-01-01")); s2 = GT.stats(d, pd.Timestamp("2023-01-01"), pd.Timestamp("2100-01-01"))
                dh = d.assign(rs=d.rs - 0.004 * (GT.CAP / n))
                h = GT.stats(dh, pd.Timestamp("2019-01-01"), pd.Timestamp("2100-01-01"))
                print(f"n={n} lam={lam:6.0f} {lab:12s} 2019-26 {s['month']:+5.1f}%/mo (harsh {h['month']:+5.1f}) | 2023-26 {s2['month']:+5.1f} | worst {s['worst']:+5.1f} losing {s['lose']:3.0f}% dd {s['dd']:+4.0f}", flush=True)
            if n == 4 and lam == 100.0:
                m = fit(T[T.date.dt.year < 2023], lam); w = dict(zip(FEAT, np.round(m(pd.DataFrame(np.eye(len(FEAT)), columns=FEAT)) - m(pd.DataFrame(np.zeros((1, len(FEAT))), columns=FEAT))[0], 5)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
