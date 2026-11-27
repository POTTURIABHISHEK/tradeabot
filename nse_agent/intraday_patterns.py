"""Other intraday patterns on 1-hour bars (research only, 2023-11 to 2026-10, 339 stocks). Every signal uses only bars that have CLOSED before entry.

    python -m nse_agent.intraday_patterns

Bars per day: 09:15 10:15 11:15 12:15 13:15 14:15 15:15 (each 1 hour; the last covers 15:15-15:30). Entry at a bar's open, exit at the 15:15 bar's close.
Patterns (K=5 best signals a day, liquid stocks: median 20-day value traded rank top 150): first-hour continuation / reversal, first-hour range breakout (entry 10:15),
gap fade confirmed by the first hour, last-hour momentum / reversal (entry 14:15), midday reversal after a big morning move (entry 12:15).
Train = 2023-11..2024-12, test = 2025-01..2026-10. Cost 0.45% round trip, harsh +0.3%. Survivor = positive in train, test and test-harsh with 150+ trades each.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SPL = pd.Timestamp("2025-01-01")
COST, HARSH, K = 0.0045, 0.003, 5


def load():
    rows = []
    for f in (ROOT / "market_data" / "60m").glob("*.csv"):
        d = pd.read_csv(f, parse_dates=["datetime"])
        d = d[d.open > 0]
        d["sym"] = f.stem; d["date"] = d.datetime.dt.normalize(); d["b"] = d.datetime.dt.hour * 60 + d.datetime.dt.minute
        rows.append(d)
    return pd.concat(rows)


def main() -> int:
    A = load()
    A = A[A.b.isin([555, 615, 675, 735, 795, 855, 915])]
    P = {c: A.pivot_table(index=["date", "sym"], columns="b", values=c) for c in ("open", "high", "low", "close")}
    o, h, l, c = P["open"], P["high"], P["low"], P["close"]
    ok = o.notna().all(axis=1) & c.notna().all(axis=1)
    o, h, l, c = o[ok], h[ok], l[ok], c[ok]
    # previous close (15:15 bar close of the previous day) per stock
    pc = c[915].groupby(level="sym").shift(1)
    vol = A.assign(v=A.volume * A.close).groupby(["date", "sym"]).v.sum().reindex(o.index)
    adv = vol.groupby(level="sym").transform(lambda s: s.rolling(20, min_periods=10).median().shift(1))
    rk = adv.groupby(level="date").rank(ascending=False)
    liq = rk <= 150
    ex = c[915]
    fh = c[555] / o[555] - 1                       # first-hour move (known at 10:15)
    gap = o[555] / pc - 1
    am = c[675] / o[555] - 1                       # morning move to 12:15
    day_to_14 = c[795] / o[555] - 1                # move up to 14:15
    rng1h_hi, rng1h_lo = h[555], l[555]
    pats = {}
    def add(name, sig, side, entry_col):
        pats[name] = (sig, side, entry_col)
    # (signal strength where larger = stronger, side +1 buy / -1 short as a Series, entry bar)
    add("first-hour CONTINUATION (>1.5%)", fh.abs().where(fh.abs() > 0.015), np.sign(fh), 615)
    add("first-hour REVERSAL (>1.5%)", fh.abs().where(fh.abs() > 0.015), -np.sign(fh), 615)
    add("first-hour REVERSAL (>2.5%)", fh.abs().where(fh.abs() > 0.025), -np.sign(fh), 615)
    brk_up = (c[615] > rng1h_hi) & (fh > 0.005); brk_dn = (c[615] < rng1h_lo) & (fh < -0.005)
    add("range breakout after 2nd hour (entry 11:15)", (c[615] / o[555] - 1).abs().where(brk_up | brk_dn), np.sign(c[615] / o[555] - 1), 675)
    add("gap fade, only if first hour continued the gap", gap.abs().where((gap.abs() > 0.03) & (np.sign(fh) == np.sign(gap))), -np.sign(gap), 615)
    add("gap fade, only if first hour already reversed", gap.abs().where((gap.abs() > 0.03) & (np.sign(fh) == -np.sign(gap))), -np.sign(gap), 615)
    add("last-hour MOMENTUM (day move >2%, entry 14:15)", day_to_14.abs().where(day_to_14.abs() > 0.02), np.sign(day_to_14), 855)
    add("last-hour REVERSAL (day move >2%, entry 14:15)", day_to_14.abs().where(day_to_14.abs() > 0.02), -np.sign(day_to_14), 855)
    add("midday REVERSAL after morning move >2% (entry 12:15)", am.abs().where(am.abs() > 0.02), -np.sign(am), 735)
    add("midday CONTINUATION after morning move >2% (entry 12:15)", am.abs().where(am.abs() > 0.02), np.sign(am), 735)
    print(f"{'pattern':58s}|  train: n  net%/tr  win | test: n net%/tr win | test harsh | %/mo on 60k")
    for name, (sig, side, eb) in pats.items():
        d = pd.DataFrame({"sig": sig, "side": side, "en": o[eb], "ex": ex, "liq": liq}).dropna()
        d = d[d.liq & (d.side != 0)].reset_index()
        d["ret"] = d.side * (d.ex / d.en - 1) - COST
        d = d.sort_values(["date", "sig"], ascending=[True, False]).groupby("date").head(K)
        a, b = d[d.date < SPL], d[d.date >= SPL]
        def st(x, extra=0.0):
            return len(x), 100 * (x.ret.mean() - extra) if len(x) else 0.0, 100 * (x.ret > extra).mean() if len(x) else 0.0
        na, ra, wa = st(a); nb, rb, wb = st(b); _, rh, _ = st(b, HARSH)
        mon = b.groupby(b.date.dt.to_period("M")).apply(lambda x: (x.ret * 12000).sum()).mean() / 60000 * 100 if len(b) else 0.0
        flag = "SURVIVOR" if (ra > 0 and rb > 0 and rh > 0 and na >= 150 and nb >= 150) else ""
        print(f"{name:58s}| {na:5d} {ra:+6.2f} {wa:4.0f}% | {nb:5d} {rb:+6.2f} {wb:4.0f}% | {rh:+6.2f} | {mon:+6.1f} {flag}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
