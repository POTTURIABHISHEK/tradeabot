"""One combined 'growth' strategy built from the best parts: GAP (System G) + SWING (52-week-high sleeve) + OPTS (tuned weekly strangle, version 2).

    python -m nse_agent.growth_strategy

Monthly results of each engine, as % of its own money (GAP: Rs 60,000; SWING: Rs 60,000 in 10 slots; OPTS: 1 lot on an assumed Rs 1.8 lakh margin).
Weights are chosen on the TRAIN months (2022-01..2024-06) by return per unit of risk (mean / standard deviation of monthly return), in 10% steps with at
least 10% in each engine; the rule is then read once on TEST (2024-07..2026-10). Also shown: equal weights, GAP alone, and how Rs 1,00,000 would have grown
if each month's return were reinvested (a simplification: it assumes the same percentage on a larger account, which gets harder as money grows).
Saves the monthly series to output/growth_monthly.csv. Read-only research.
"""
from __future__ import annotations
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd

SPL = pd.Period("2024-07")


def opts_v2_monthly() -> pd.Series:
    c = pd.read_csv("output/strangle_replay_v2.csv", parse_dates=["entry", "expiry"])
    return c.set_index("expiry").pnl_rs.groupby(pd.Grouper(freq="ME")).sum().pipe(lambda s: s.set_axis(s.index.to_period("M"))) / 180000 * 100


def build() -> pd.DataFrame:
    from . import portfolio_combo as PC, gap_tune as GT, gap_ideas as GI, gapdown_opt as G
    T = GT.build(); T.attrs["cost"] = G.charges_pct(20_000) + 0.003; T["ga"] = T.gap.abs()
    day = GI.run(T, skip_lock=True).groupby("date").rs.sum()                         # System G
    gap = day.groupby(day.index.to_period("M")).sum() / GT.CAP * 100
    swing = PC.swing_monthly()
    opts = opts_v2_monthly()
    df = pd.concat([gap.rename("GAP"), swing.rename("SWING"), opts.rename("OPTS")], axis=1)
    return df[df.index >= pd.Period("2022-01")].fillna(0.0)


def stats(m: pd.Series) -> str:
    cum = m.cumsum()
    return (f"avg {m.mean():+5.1f}%/mo | median {m.median():+5.1f}% | best {m.max():+6.1f}% | worst {m.min():+6.1f}% | losing months {100 * (m < 0).mean():3.0f}% | "
            f"maxDD {(cum - cum.cummax()).min():+6.1f}% | Sharpe {m.mean() / m.std():.2f}")


def main() -> int:
    f = Path("output/growth_monthly.csv")
    if f.exists() and "--rebuild" not in sys.argv:
        df = pd.read_csv(f, index_col=0); df.index = pd.PeriodIndex(df.index, freq="M")
        df["OPTS"] = opts_v2_monthly().reindex(df.index).fillna(0.0)                 # always refresh the options leg from the latest replay
    else:
        df = build(); df.to_csv(f)
    tr, te = df[df.index < SPL], df[df.index >= SPL]
    print(f"months: train {len(tr)} (2022-01..2024-06), test {len(te)} (2024-07..2026-11)\n")
    print("Each engine alone, TEST months:")
    for c in df:
        print(f"  {c:6s} {stats(te[c])}")
    best, bs = None, -9
    for wg in range(10, 90, 10):
        for ws in range(10, 100 - wg, 10):
            wo = 100 - wg - ws
            if wo < 10:
                continue
            m = (tr.GAP * wg + tr.SWING * ws + tr.OPTS * wo) / 100
            sh = m.mean() / m.std()
            if sh > bs:
                bs, best = sh, (wg, ws, wo)
    print(f"\nWeights chosen on TRAIN (best return per unit of risk, each engine at least 10%): GAP {best[0]}% / SWING {best[1]}% / OPTS {best[2]}%")
    combos = {"train-chosen weights": best, "equal thirds": (34, 33, 33), "GAP 70 / SWING 10 / OPTS 20": (70, 10, 20), "GAP 60 / SWING 10 / OPTS 30": (60, 10, 30),
              "GAP 80 / SWING 0 / OPTS 20": (80, 0, 20), "GAP 100 (alone)": (100, 0, 0)}
    print("\nTEST months (not used to choose the weights):")
    for name, (wg, ws, wo) in combos.items():
        m = (te.GAP * wg + te.SWING * ws + te.OPTS * wo) / 100
        print(f"  {name:32s} {stats(m)}")
    wg, ws, wo = best
    allm = (df.GAP * wg + df.SWING * ws + df.OPTS * wo) / 100
    print("\nBy year (GROWTH): " + "  ".join(f"{y}: {allm[allm.index.year == y].sum():+.0f}%" for y in range(2022, 2027)))
    for lab, m in (("whole period", allm), ("test months", allm[allm.index >= SPL])):
        eq = 100000 * (1 + m / 100).cumprod()
        yrs = len(m) / 12
        print(f"Rs 1,00,000 reinvested monthly over {lab} ({len(m)} months): ends at Rs {eq.iloc[-1]:,.0f} (about {100 * ((eq.iloc[-1] / 100000) ** (1 / yrs) - 1):.0f}% a year); worst fall from a peak {100 * (eq / eq.cummax() - 1).min():.1f}%")
    print("\ncorrelations:\n" + df.corr().round(2).to_string())
    return 0

if __name__ == "__main__":
    sys.exit(main())
