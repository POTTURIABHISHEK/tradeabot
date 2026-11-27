import numpy as np
import pandas as pd
from nse_agent.strangle_tune import LOT, SLIP, STT, load, cycles

o, idx, vix = load()
ma20 = idx.rolling(20).mean()
days_all = sorted(o.date.unique())
cyc = [(d0, pd.Timestamp(e)) for d0, e in cycles(o) if d0 in idx.index and pd.Timestamp(e) in idx.index]
by_exp = {e: o[o.expiry == e] for _, e in cyc}
FEE_PER_LEG = 25.0

def sim(k=1.25, tm=1.25, pm=1.0, wing_pct=None, oneday=False, stop_mult=None):
    out = []
    for d0, e in cyc:
        sub = by_exp[e]
        if oneday:
            prevs = [d for d in days_all if d < e]
            d0 = pd.Timestamp(prevs[-1]) if prevs else None
            if d0 is None or d0 not in idx.index:
                continue
        entry = sub[sub.date == d0]
        if entry.empty:
            continue
        S, Sx = float(idx.loc[d0]), float(idx.loc[e])
        strikes = np.sort(entry.strike.unique())
        hold_days = 1.5 if oneday else max(1, (e - d0).days)
        sig = float(vix.loc[d0]) / 100 * np.sqrt(hold_days / 365)
        dc = dp = k * sig
        dp *= pm
        if tm != 1.0:
            if S > float(ma20.loc[d0]):
                dc *= tm
            else:
                dp *= tm
        kc_arr = strikes[strikes >= S * (1 + dc)][:1]
        kp_arr = strikes[strikes <= S * (1 - dp)][-1:]
        if not len(kc_arr) or not len(kp_arr):
            continue
        kc, kp = float(kc_arr[0]), float(kp_arr[0])

        rc = entry[(entry.strike == kc) & (entry.type == "CE")]
        rp = entry[(entry.strike == kp) & (entry.type == "PE")]
        if rc.empty or rp.empty or rc.volume.iloc[0] <= 0 or rp.volume.iloc[0] <= 0 or rc.close.iloc[0] <= 0 or rp.close.iloc[0] <= 0:
            continue
        c0, p0 = float(rc.close.iloc[0]), float(rp.close.iloc[0])

        wc = wp = None
        wc0 = wp0 = 0.0
        if wing_pct:
            wc_arr = strikes[strikes >= kc + wing_pct * S][:1]
            wp_arr = strikes[strikes <= kp - wing_pct * S][-1:]
            if not len(wc_arr) or not len(wp_arr):
                continue
            wc, wp = float(wc_arr[0]), float(wp_arr[0])
            rwc = entry[(entry.strike == wc) & (entry.type == "CE")]
            rwp = entry[(entry.strike == wp) & (entry.type == "PE")]
            if rwc.empty or rwp.empty or rwc.close.iloc[0] <= 0 or rwp.close.iloc[0] <= 0:
                continue
            wc0, wp0 = float(rwc.close.iloc[0]), float(rwp.close.iloc[0])

        n_legs = 4 if wing_pct else 2
        credit_gross = (c0 + p0) - (wc0 + wp0)
        if credit_gross <= 0:
            continue
        prem = credit_gross - n_legs * SLIP

        if wing_pct:
            max_width = max(wc - kc, kp - wp)
            margin_req = max(25_000.0, (max_width - credit_gross) * LOT + 10_000.0)
        else:
            margin_req = S * LOT * 0.11

        pnl = None
        if stop_mult:
            for t in sorted(d for d in sub.date.unique() if d0 < d < e):
                a = sub[(sub.date == t) & (sub.strike == kc) & (sub.type == "CE")]
                b = sub[(sub.date == t) & (sub.strike == kp) & (sub.type == "PE")]
                if a.empty or b.empty:
                    continue
                short_val = float(a.close.iloc[0] + b.close.iloc[0])
                wing_val = 0.0
                if wing_pct:
                    wa = sub[(sub.date == t) & (sub.strike == wc) & (sub.type == "CE")]
                    wb = sub[(sub.date == t) & (sub.strike == wp) & (sub.type == "PE")]
                    if wa.empty or wb.empty:
                        continue
                    wing_val = float(wa.close.iloc[0] + wb.close.iloc[0])
                cur_val = short_val - wing_val
                if cur_val >= stop_mult * credit_gross:
                    pnl = prem - cur_val - n_legs * SLIP - (2 * n_legs) * FEE_PER_LEG / LOT
                    break

        if pnl is None:
            short_intr = max(Sx - kc, 0) + max(kp - Sx, 0)
            wing_intr = (max(Sx - wc, 0) + max(wp - Sx, 0)) if wing_pct else 0.0
            net_intr = short_intr - wing_intr
            pnl = prem - net_intr - short_intr * STT - n_legs * FEE_PER_LEG / LOT

        out.append((d0, pnl * LOT, margin_req))
    return pd.DataFrame(out, columns=["d", "rs", "margin"])

variants = [
    ("Condor k=0.75 tm=1.25 wing=1.5%", dict(k=0.75, tm=1.25, wing_pct=0.015)),
    ("Condor k=0.75 tm=1.25 wing=2.0%", dict(k=0.75, tm=1.25, wing_pct=0.02)),
    ("Condor k=1.00 tm=1.25 wing=1.5%", dict(k=1.00, tm=1.25, wing_pct=0.015)),
    ("Condor k=1.00 tm=1.25 wing=2.0%", dict(k=1.00, tm=1.25, wing_pct=0.02)),
    ("Condor k=1.00 tm=1.50 pm=0.85 wing=2.0%", dict(k=1.00, tm=1.50, pm=0.85, wing_pct=0.02)),
    ("Condor k=1.25 tm=1.50 pm=0.85 wing=2.0%", dict(k=1.25, tm=1.50, pm=0.85, wing_pct=0.02)),
    ("1-DAY Condor k=0.75 tm=1.25 wing=1.5%", dict(k=0.75, tm=1.25, wing_pct=0.015, oneday=True)),
    ("1-DAY Condor k=1.00 tm=1.25 wing=1.5%", dict(k=1.00, tm=1.25, wing_pct=0.015, oneday=True)),
    ("1-DAY Strangle k=1.00 tm=1.50", dict(k=1.00, tm=1.50, oneday=True)),
    ("Strangle k=1.00 tm=1.50 pm=0.85", dict(k=1.00, tm=1.50, pm=0.85)),
    ("Strangle k=1.25 tm=1.50 pm=0.85", dict(k=1.25, tm=1.50, pm=0.85)),
]

print(f"{'Variant':41s} | {'Wks':>3s} | {'Win%':>5s} | {'Avg/Wk':>7s} | {'Mo/Margin':>9s} | {'TotalRs':>9s} | {'MaxDD':>8s} | {'AvgMargin':>9s}")
for name, cfg in variants:
    df = sim(**cfg)
    if df.empty:
        continue
    cum = df.rs.cumsum()
    dd = (cum - cum.cummax()).min()
    wr = (df.rs > 0).mean() * 100
    avg_wk = df.rs.mean()
    avg_m = df.margin.mean()
    mo_pct = (avg_wk * 4.33 / avg_m) * 100
    print(f"{name:41s} | {len(df):3d} | {wr:4.1f}% | {avg_wk:+7.0f} | {mo_pct:+8.2f}% | {df.rs.sum():+9,.0f} | {dd:+8,.0f} | {avg_m:9,.0f}")
