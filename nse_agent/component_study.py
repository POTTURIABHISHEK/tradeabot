"""Take the stock gap strategy apart, keep only the parts that work, and rebuild it as one rule ("best of the best"), with a train/test split.

    python -m nse_agent.component_study

Baseline = System E (fade gaps of 4-20%, both sides, the 5 biggest a day, no stop). Part 1 lists, for each side, how every slice of the trades did
(gap size, trend, market gap, previous-day move, 5-day move, previous-day range, price level, weekday): trades and average net per trade in 2016-21
(used to choose) and in 2022-26 (not used), plus 2022-26 at harsh costs. Part 2 builds the combined rule ONLY from 2016-21: it removes one slice at a
time (greedy, at most 4, each slice needing 200+ trades) while that improves return-per-risk, then reports the result on 2022-26. Every slice tried is
counted so luck is visible. Read-only research.
"""
from __future__ import annotations
import sys
import numpy as np, pandas as pd
from . import gap_tune as GT, gapdown_opt as G

SPL, REC, END, S0 = pd.Timestamp("2022-01-01"), pd.Timestamp("2023-01-01"), pd.Timestamp("2100-01-01"), pd.Timestamp("2016-01-01")
FEATS = ["gap_abs", "trend", "mkt_gap", "prev_ret", "ret5", "prev_range", "price", "dow"]


def main() -> int:
    T = GT.build()
    T.attrs["cost"] = G.charges_pct(20_000) + 0.003
    T["gap_abs"] = T.gap.abs()
    T = T[(T.gap_abs >= 0.04) & (T.gap_abs < 0.20)].reset_index(drop=True)
    tr = T[T.date < SPL]
    # slice definitions from the training years only
    cuts = {}
    for f in FEATS:
        if f in ("trend", "dow"):
            T[f + "_b"] = T[f].astype(int); cuts[f] = None; continue
        e = np.unique(np.quantile(tr[f].dropna(), [0, .2, .4, .6, .8, 1]))
        e[0], e[-1] = -np.inf, np.inf
        T[f + "_b"] = np.clip(np.digitize(T[f].fillna(np.nanmedian(tr[f])), e[1:-1]), 0, len(e) - 2); cuts[f] = e
    T["side"] = np.where(T.short, "SHORT", "BUY")
    A, B = T[T.date < SPL], T[T.date >= SPL]
    print(f"gap trades 4-20%: {len(T):,} (train {len(A):,}, test {len(B):,}); average net per trade {100 * T.raw.mean():+.2f}%\n")
    print("PART 1: how each slice did (net per trade after normal costs).  ROBUST = positive at harsh costs in BOTH halves with 150+ trades each")
    cells, robust = [], []
    for side in ("SHORT", "BUY"):
        print(f"\n  {side}")
        for f in FEATS:
            for b, g in T[T.side == side].groupby(f + "_b"):
                a, c = g[g.date < SPL], g[g.date >= SPL]
                if len(a) < 100 or len(c) < 100:
                    continue
                if cuts[f] is not None:
                    lo, hi = cuts[f][b], cuts[f][b + 1]
                    lab = f"{f} {'<' if lo == -np.inf else f'{lo:.3g}'}..{'+' if hi == np.inf else f'{hi:.3g}'}"
                else:
                    lab = f"{f}={b}"
                ok = (a.raw.mean() - 0.004 > 0) and (c.raw.mean() - 0.004 > 0) and len(a) >= 150 and len(c) >= 150
                cells.append((side, f, b))
                if ok:
                    robust.append((side, lab))
                print(f"    {lab:34s} train n={len(a):5d} {100 * a.raw.mean():+6.2f}% | test n={len(c):5d} {100 * c.raw.mean():+6.2f}% (harsh {100 * (c.raw.mean() - 0.004):+6.2f}%)  {'ROBUST' if ok else ''}")
    print(f"\nslices examined: {len(cells)}; robust in both halves at harsh costs: {len(robust)}")

    # PART 2: greedy removal, chosen on training years only
    def run(Tm, lo_d, hi_d):
        d = GT.evaluate(Tm, 0.04, 0.20, "both", 5, False)
        return GT.stats(d, lo_d, hi_d), d
    base_tr, _ = run(T, S0, SPL)
    removed, cur = [], T.copy()
    cur_sh = base_tr["sh"]
    for _ in range(4):
        best = None
        for side, f, b in cells:
            m = ~((cur.side == side) & (cur[f + "_b"] == b))
            if m.all() or (~m & (cur.date < SPL)).sum() < 200:
                continue
            r, _d = run(cur[m], S0, SPL)
            if r and r["sh"] > cur_sh * 1.03 and (best is None or r["sh"] > best[0]):
                best = (r["sh"], side, f, b, m)
        if not best:
            break
        cur_sh, side, f, b, m = best
        lab = next((f"{f} {'<' if cuts[f] is not None and cuts[f][b] == -np.inf else ''}") for _ in [0])
        removed.append((side, f, b)); cur = cur[m]
    print("\nPART 2: combined rule built from 2016-21 only")
    names = []
    for side, f, b in removed:
        if cuts[f] is not None:
            lo, hi = cuts[f][b], cuts[f][b + 1]
            names.append(f"{side}: skip {f} in [{'-inf' if lo == -np.inf else f'{lo:.3g}'}, {'+inf' if hi == np.inf else f'{hi:.3g}'})")
        else:
            names.append(f"{side}: skip {f}={b}")
    print("  removed slices:", names if names else "none (no slice improved the training result by 3%+)")
    for lab, Tm in (("BASELINE E (all 4-20% gaps)", T), ("BEST-OF-BEST (slices removed)", cur)):
        a, _ = run(Tm, S0, SPL)
        b, _ = run(Tm, SPL, END)
        r, _ = run(Tm, REC, END)
        d = GT.evaluate(Tm, 0.04, 0.20, "both", 5, False, extra=0.004)
        h = GT.stats(d, SPL, END)
        print(f"  {lab:32s} train {a['month']:+5.1f}%/mo | TEST {b['month']:+5.1f}%/mo, 2023-26 {r['month']:+5.1f}%, harsh {h['month']:+5.1f}%, worst month {b['worst']:+6.1f}%, losing {b['lose']:.0f}%, maxDD {b['dd']:+.0f}%")
    return 0

if __name__ == "__main__":
    sys.exit(main())
