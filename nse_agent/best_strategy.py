"""Build the 'best' strategy for minimum loss / maximum profit from the proven parts only (research, train 2022-01..2024-06 / test 2024-07..2026-10).

    python -m nse_agent.best_strategy

Part 1  gap leg H: F sizing, 4 biggest gaps a day, skip stocks too dear for one trade, no stop. Loss controls tried on it:
          clip      size per trade between 0.5x and (1.0 | 1.5 | 2.0)x of the base unit
          brake     trade half size while the account is more than 8% below its own best balance (uses only past results)
Part 2  blend with SWING and OPTS (strangle v2) from output/growth_monthly.csv: weights on train by return per unit of risk and by smallest worst month; read once on test.
"""
from __future__ import annotations
import itertools, sys
import numpy as np, pandas as pd
from . import gap_tune as GT, gapdown_opt as G, gap_upgrade as U

SPL = pd.Period("2024-07")


def gap_month(T, n=4, hi=2.0, brake=False):
    d = T[(T.ga >= 0.04) & (T.ga < 0.20) & (T.price <= GT.CAP / n)]
    d = d.sort_values(["date", "ga"], ascending=[True, False]).groupby("date").head(n).copy()
    unit = GT.CAP / n
    d["m"] = np.clip(d.ga / 0.06, 0.5, hi)
    days = []
    bal, peak = GT.CAP, GT.CAP
    for dt, x in d.groupby("date"):
        sz = unit * x.m
        sz = sz * min(1.0, bal / sz.sum())
        scale = 0.5 if (brake and bal < 0.92 * peak) else 1.0
        pnl = float((x.raw * sz).sum()) * scale
        bal += pnl; peak = max(peak, bal)
        days.append((dt, pnl, bal))
    s = pd.DataFrame(days, columns=["date", "pnl", "bal"]).set_index("date")
    # fixed-capital monthly % (same basis as before: % of Rs 60,000), plus balance path for drawdown
    mo = s.pnl.groupby(s.index.to_period("M")).sum() / GT.CAP * 100
    return mo, s.bal


def stats(m):
    return f"{m.mean():+5.1f}%/mo  worst {m.min():+6.1f}  losing {100*(m<0).mean():3.0f}%  sharpe {m.mean()/m.std():4.2f}"


def main() -> int:
    T = GT.build(); T.attrs["cost"] = G.charges_pct(20_000) + 0.003; T["ga"] = T.gap.abs()
    print("PART 1  gap leg, monthly % of Rs 60,000 (shown: train | test; costs normal)")
    best = None
    for lab, kw in (("H base (clip 2.0)", {}), ("clip 1.5", dict(hi=1.5)), ("clip 1.0 (equal money)", dict(hi=1.0)), ("brake only", dict(brake=True)), ("clip 1.5 + brake", dict(hi=1.5, brake=True))):
        mo, bal = gap_month(T, **kw)
        tr, te = mo[mo.index < SPL], mo[mo.index >= SPL]
        dd = ((bal / bal.cummax()) - 1).min() * 100
        print(f"  {lab:26s} train {stats(tr)} | TEST {stats(te)} | maxDD {dd:+.0f}%")
    mo, _ = gap_month(T)
    g = pd.read_csv("output/growth_monthly.csv", index_col=0); g.index = pd.PeriodIndex(g.index, freq="M")
    mo, _ = gap_month(T, hi=1.5, brake=True)
    X = pd.DataFrame({"GAP": mo.reindex(g.index), "SWING": g.SWING, "OPTS": g.OPTS}).dropna()
    tr, te = X[X.index < SPL], X[X.index >= SPL]
    print("\nPART 2  blend (monthly % of the whole combined money): GAP = H clip1.5+brake")
    rows = []
    for w in itertools.product(range(0, 101, 10), repeat=3):
        if sum(w) != 100: continue
        wv = np.array(w) / 100
        rows.append((w, (tr * wv).sum(axis=1), (te * wv).sum(axis=1)))
    def show(lab, w):
        wv = np.array(w) / 100
        print(f"  {lab:30s} GAP/SWING/OPTS {w} train {stats((tr*wv).sum(axis=1))} | TEST {stats((te*wv).sum(axis=1))}")
    show("GAP only", (100, 0, 0)); show("equal thirds", (34, 33, 33))
    pick = max((r for r in rows if min(r[0][1:]) >= 0), key=lambda r: r[1].mean() / r[1].std() if r[1].std() > 0 else -1)
    show("best sharpe on train", pick[0])
    safe = max((r for r in rows if r[1].mean() > 0.6 * tr.GAP.mean() * 0.5), key=lambda r: r[1].min())
    show("smallest worst month on train", safe[0])
    for w in ((70, 15, 15), (60, 20, 20), (80, 10, 10)):
        show("hand: " + "/".join(map(str, w)), w)
    return 0


if __name__ == "__main__":
    sys.exit(main())
