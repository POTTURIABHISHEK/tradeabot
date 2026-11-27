"""A zoo of classic stock strategies, all tested the same way: 10 years of daily data, train 2016-21 / test 2022-26, costs deducted.

    python -m nse_agent.strategy_zoo

Each strategy picks up to K=5 stocks a day (the strongest signals among liquid stocks). Swing strategies buy at the close and sell H days later at the
close (delivery costs 0.5% round trip, long only: delivery shorting is not allowed); intraday strategies trade open to close (0.45% round trip).
'harsh' adds 0.3% to every trade. The table shows average net return PER TRADE, win rate, trades per year, and an estimate of the monthly % on capital if
each trade uses CAP/(K*H) (swing) or CAP/K (intraday). A strategy is a SURVIVOR only if it is positive in the training years, in the test years, and in
the test years at harsh costs, with 300+ trades in each half. Every strategy tried is listed, so luck is visible. Read-only research.
"""
from __future__ import annotations
import sys
import numpy as np, pandas as pd
from . import gapdown_opt as G

SPL = pd.Timestamp("2022-01-01")
K = 5


def main() -> int:
    G.CAP = 60_000.0
    D = G.load()
    O, C, H, L, liq, dates = D["O"], D["C"], D["H"].astype(float), D["L"].astype(float), D["liq"], D["dates"]
    T, N = C.shape
    cd, hd, ld = pd.DataFrame(C), pd.DataFrame(H), pd.DataFrame(L)
    sh = lambda a, k: np.vstack([np.full((k, a.shape[1]), np.nan), a[:-k]])
    ma200 = cd.rolling(200, min_periods=150).mean().to_numpy()
    hi20 = hd.rolling(20, min_periods=15).max().shift(1).to_numpy()
    hi252 = hd.rolling(252, min_periods=150).max().to_numpy()
    d1 = cd.diff()
    up, dn = d1.clip(lower=0).rolling(2).mean(), (-d1.clip(upper=0)).rolling(2).mean()
    rsi2 = (100 - 100 / (1 + up / dn.replace(0, np.nan))).to_numpy()
    ret5 = (cd / cd.shift(5) - 1).to_numpy()
    ret1 = (cd / cd.shift(1) - 1).to_numpy()
    rng = (hd - ld).to_numpy()
    nr7 = (pd.DataFrame(rng) <= pd.DataFrame(rng).rolling(7).min()).to_numpy()
    closepos = (C - L) / np.where(rng > 0, rng, np.nan)
    ok0 = liq & (O > 0) & np.isfinite(C)

    def pick(sig, score, h, mode):
        """sig: boolean T x N; returns trade table. swing: entry at close t, exit close t+h. intraday: open->close on day t (signal known before open) ."""
        rows = []
        for t in range(260, T - h - 1):
            idx = np.flatnonzero(sig[t] & ok0[t] & np.isfinite(score[t]))
            if not len(idx):
                continue
            idx = idx[np.argsort(-score[t, idx])][:K]
            for i in idx:
                if mode == "swing":
                    r = C[t + h, i] / C[t, i] - 1
                elif mode == "intraday_long":
                    r = C[t, i] / O[t, i] - 1
                else:
                    r = -(C[t, i] / O[t, i] - 1)
                if np.isfinite(r):
                    rows.append((dates[t], r))
        return pd.DataFrame(rows, columns=["date", "r"])

    def report(name, sig, score, h, mode):
        tr = pick(sig, score, h, mode)
        cost = 0.005 if mode == "swing" else 0.0045
        if len(tr) < 100:
            print(f"{name:52s} too few trades ({len(tr)})")
            return None
        a, b = tr[tr.date < SPL], tr[tr.date >= SPL]
        na, nb = a.r - cost, b.r - cost
        nbh = b.r - cost - 0.003
        yrs = (tr.date.max() - tr.date.min()).days / 365.25
        per = 1.0 / (K * h) if mode == "swing" else 1.0 / K
        month = nb.mean() * (len(b) / ((tr.date.max() - SPL).days / 30.4)) * per * 100
        surv = na.mean() > 0 and nb.mean() > 0 and nbh.mean() > 0 and len(a) >= 300 and len(b) >= 300
        print(f"{name:52s} | n train {len(a):5d} test {len(b):5d} | net/trade train {100 * na.mean():+6.2f}% test {100 * nb.mean():+6.2f}% harsh {100 * nbh.mean():+6.2f}% | win {100 * (nb > 0).mean():3.0f}% | ~{month:+5.1f}%/mo {'  SURVIVOR' if surv else ''}", flush=True)
        return surv

    print(f"{'strategy':52s} | trades | average net per trade | win | rough monthly % of capital\n")
    uptrend = C > ma200
    res = []
    res.append(report("RSI(2) < 10, in uptrend, hold 3d", (rsi2 < 10) & uptrend, -rsi2, 3, "swing"))
    res.append(report("RSI(2) < 10, any trend, hold 3d", (rsi2 < 10), -rsi2, 3, "swing"))
    res.append(report("RSI(2) < 5, in uptrend, hold 5d", (rsi2 < 5) & uptrend, -rsi2, 5, "swing"))
    res.append(report("20-day breakout (close > 20d high), hold 10d", C > hi20, C / hi20, 10, "swing"))
    res.append(report("20-day breakout, in uptrend, hold 5d", (C > hi20) & uptrend, C / hi20, 5, "swing"))
    res.append(report("near 52-week high (within 2%), hold 20d", C >= 0.98 * hi252, C / hi252, 20, "swing"))
    res.append(report("weekly reversal: worst 5-day return, hold 5d", ret5 < -0.08, -ret5, 5, "swing"))
    res.append(report("weekly momentum: best 5-day return, hold 5d", ret5 > 0.10, ret5, 5, "swing"))
    res.append(report("down 5%+ in a day, in uptrend, hold 2d", (ret1 < -0.05) & uptrend, -ret1, 2, "swing"))
    prevH, prevL, prevnr = sh(H, 1), sh(L, 1), sh(nr7.astype(float), 1) > 0
    res.append(report("NR7 day then open ABOVE its high: buy open->close", prevnr & (O > prevH), (O / prevH), 1, "intraday_long"))
    res.append(report("NR7 day then open BELOW its low: short open->close", prevnr & (O < prevL), (prevL / O), 1, "intraday_short"))
    cp1 = sh(closepos, 1)
    res.append(report("closed in top 5% of range: buy next open->close", cp1 >= 0.95, cp1, 1, "intraday_long"))
    res.append(report("closed in bottom 5% of range: buy next open->close", cp1 <= 0.05, -cp1, 1, "intraday_long"))
    res.append(report("closed in top 5% of range: short next open->close", cp1 >= 0.95, cp1, 1, "intraday_short"))
    res.append(report("down 7%+ yesterday, buy today's open->close", sh(ret1, 1) < -0.07, -sh(ret1, 1), 1, "intraday_long"))
    res.append(report("up 7%+ yesterday, short today's open->close", sh(ret1, 1) > 0.07, sh(ret1, 1), 1, "intraday_short"))
    print(f"\nstrategies tried: {sum(1 for r in res if r is not None)}; survivors: {sum(1 for r in res if r)}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
