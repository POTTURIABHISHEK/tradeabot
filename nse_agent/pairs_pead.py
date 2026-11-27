"""Two more classic strategies, tested on 10 years of daily data (F&O stocks only, so both legs can be traded long or short through futures).

    python -m nse_agent.pairs_pead

PAIRS: every half year (from H2 2017), pick up to 20 pairs of F&O stocks with the highest return correlation over the previous 252 days (each stock used
once, correlation >= 0.8). During the next 6 months, z = (spread - 60-day average) / 60-day standard deviation of log(A) - beta*log(B). When |z| > 2 at a
close, go long the cheap and short the rich stock at the NEXT open (equal money each side); leave at the next open after |z| < 0.5, after |z| > 4 (stop),
or after 30 days. Cost 0.25% of gross money per round trip (futures brokerage, STT, 0.05% slippage a side); 'harsh' 0.5%.

EARNINGS DRIFT proxy (no earnings dates in our data): an event day is a close-to-close move of 5%+ on 3x or more the stock's previous-20-day average
turnover (the footprint of results or big news). After the event day's close, go the same way as the move at the next open and hold H = 5, 10, 20 days
(long by delivery/futures, short by futures). Cost 0.4% per round trip; harsh 0.7%. 'in season' = the event fell in a results window (mid Jan to Feb,
mid Apr to May, mid Jul to Aug, mid Oct to Nov).

Train = before 2022, test = 2022 onward. Read-only research.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
from . import bhav_panel

SPL = pd.Timestamp("2022-01-01")


def main() -> int:
    root = Path("market_data")
    P = bhav_panel.build(root)
    cf, of = P["cf"], P["of"]
    df = bhav_panel.load_raw(root)
    val = df.pivot(index="date", columns="symbol", values="value").sort_index().reindex(index=cf.index, columns=cf.columns)
    del df
    fo = set(pd.read_csv("market_data/fo/stock_options_entries.csv", usecols=["symbol"]).symbol.unique()) & set(cf.columns)
    cols = sorted(fo)
    C, O, V = cf[cols], of[cols], val[cols]
    print(f"F&O stocks in the panel: {len(cols)}; days {len(C)}; {C.index[0].date()} to {C.index[-1].date()}")
    logC = np.log(C)
    ret = logC.diff()

    # ---------------- PAIRS
    trades = []
    starts = pd.date_range("2017-07-03", C.index[-1], freq="6MS")
    for st in starts:
        en = min(st + pd.DateOffset(months=6), C.index[-1] + pd.Timedelta(days=1))
        form = ret[ret.index < st].tail(252)
        ok = form.notna().sum() >= 240
        names = [c for c in cols if ok[c]]
        if len(names) < 30:
            continue
        cm = form[names].corr().to_numpy()
        iu = np.triu_indices(len(names), 1)
        order = np.argsort(-cm[iu])
        used, pairs = set(), []
        for k in order:
            a, b = iu[0][k], iu[1][k]
            if cm[a, b] < 0.8 or len(pairs) >= 20:
                break
            if a in used or b in used:
                continue
            used |= {a, b}
            pairs.append((names[a], names[b]))
        lf = logC[logC.index < st].tail(252)
        idx_tr = C.index[(C.index >= st) & (C.index < en)]
        for A, B in pairs:
            x, y = lf[B].dropna(), lf[A].dropna()
            j = x.index.intersection(y.index)
            beta = np.polyfit(x[j], y[j], 1)[0]
            spread = logC[A] - beta * logC[B]
            z = (spread - spread.rolling(60).mean()) / spread.rolling(60).std()
            pos = None
            for t in range(len(idx_tr) - 1):
                d = idx_tr[t]
                zt = z.loc[d]
                if not np.isfinite(zt):
                    continue
                i = C.index.get_loc(d)
                nxt = C.index[i + 1]
                if pos is None:
                    if abs(zt) > 2:
                        oa, ob = O.at[nxt, A], O.at[nxt, B]
                        if np.isfinite(oa) and np.isfinite(ob) and oa > 0 and ob > 0:
                            pos = dict(side=-np.sign(zt), oa=oa, ob=ob, t0=nxt, held=0)       # z>0: A rich -> short A long B (side=-1)
                else:
                    pos["held"] += 1
                    if abs(zt) < 0.5 or abs(zt) > 4 or pos["held"] >= 30:
                        ea, eb = O.at[nxt, A], O.at[nxt, B]
                        if np.isfinite(ea) and np.isfinite(eb):
                            ra, rb = ea / pos["oa"] - 1, eb / pos["ob"] - 1
                            r = 0.5 * pos["side"] * (ra - rb)
                            trades.append((pos["t0"], r, pos["held"]))
                        pos = None
    P_ = pd.DataFrame(trades, columns=["date", "r", "days"])
    print("\nPAIRS TRADING")
    for lab, cost in (("normal costs", 0.0025), ("harsh costs", 0.005)):
        a, b = P_[P_.date < SPL], P_[P_.date >= SPL]
        print(f"  {lab}: trades train {len(a)}, test {len(b)} | average net per trade train {100 * (a.r - cost).mean():+.2f}% test {100 * (b.r - cost).mean():+.2f}% | "
              f"win rate test {100 * ((b.r - cost) > 0).mean():.0f}% | average days held {P_.days.mean():.1f}")
    yr = P_.groupby(P_.date.dt.year).apply(lambda g: 100 * (g.r - 0.0025).mean())
    print("  by year, avg net per trade (normal): " + "  ".join(f"{k}:{v:+.2f}%" for k, v in yr.items()))

    # ---------------- EARNINGS-DRIFT PROXY
    turn20 = V.rolling(20, min_periods=15).mean().shift(1)
    r1 = C / C.shift(1) - 1
    event = (r1.abs() >= 0.05) & (r1.abs() < 0.25) & (V >= 3 * turn20) & (turn20 >= 1e7)
    rows = []
    for t in range(21, len(C) - 21):
        d = C.index[t]
        for s in np.flatnonzero(event.iloc[t].to_numpy()):
            sym = cols[s]
            e = O.iat[t + 1, s]
            if not (np.isfinite(e) and e > 0):
                continue
            side = 1 if r1.iat[t, s] > 0 else -1
            md = d.month * 100 + d.day
            season = (115 <= md <= 220) or (415 <= md <= 525) or (715 <= md <= 820) or (1015 <= md <= 1120)
            for h in (5, 10, 20):
                x = C.iat[t + h, s]
                if np.isfinite(x):
                    rows.append((d, sym, side, h, side * (x / e - 1), season))
    E = pd.DataFrame(rows, columns=["date", "sym", "side", "h", "r", "season"])
    print(f"\nEARNINGS-DRIFT PROXY: {E.drop_duplicates(['date', 'sym']).shape[0]:,} event days (move 5%+ on 3x turnover)")
    for h in (5, 10, 20):
        for lab, m in (("all events", E.h == h), ("in results season", (E.h == h) & E.season)):
            for sd, sn in ((1, "after UP moves (long)"), (-1, "after DOWN moves (short)")):
                g = E[m & (E.side == sd)]
                a, b = g[g.date < SPL], g[g.date >= SPL]
                if len(a) < 100 or len(b) < 100:
                    continue
                print(f"  hold {h:2d}d {lab:17s} {sn:25s} train n={len(a):5d} {100 * (a.r - 0.004).mean():+.2f}% | test n={len(b):5d} {100 * (b.r - 0.004).mean():+.2f}% (harsh {100 * (b.r - 0.007).mean():+.2f}%)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
