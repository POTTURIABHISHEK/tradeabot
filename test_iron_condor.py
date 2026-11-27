import numpy as np
import pandas as pd
from nse_agent.strangle_tune import LOT, SLIP, STT, SPLIT, load, cycles

o, idx, vix = load()
ma20 = idx.rolling(20).mean()
cyc = [(d0, pd.Timestamp(e)) for d0, e in cycles(o) if d0 in idx.index and pd.Timestamp(e) in idx.index]
by_exp = {e: o[o.expiry == e] for _, e in cyc}

# Realistic Kotak Neo / discount F&O cost: Rs 25/leg (includes Rs 20 brokerage + exchange/SEBI/stamp/GST)
FEE_PER_LEG = 25.0

def sim_condor(k=2.0, tm=1.25, wing_pct=None, tp=None, stop_mult=None):
    out = []
    max_margins = []
    for d0, e in cyc:
        sub = by_exp[e]
        entry = sub[sub.date == d0]
        if entry.empty:
            continue
        S, Sx = float(idx.loc[d0]), float(idx.loc[e])
        strikes = np.sort(entry.strike.unique())
        hold_days = max(1, (e - d0).days)
        sig = float(vix.loc[d0]) / 100 * np.sqrt(hold_days / 365)
        dc = dp = k * sig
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

        # Capital / Margin estimate:
        # Iron Condor margin = max spread width * LOT - credit_received (+ small buffer)
        # Naked Strangle margin ≈ ~12% of notional (S * LOT * 0.12)
        if wing_pct:
            max_width = max(wc - kc, kp - wp)
            margin_req = max(25_000.0, (max_width - credit_gross) * LOT + 15_000.0)
        else:
            margin_req = S * LOT * 0.12
        max_margins.append(margin_req)

        pnl = None
        if tp or stop_mult:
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
                if tp and cur_val <= (1 - tp) * credit_gross:
                    pnl = prem - cur_val - n_legs * SLIP - (2 * n_legs) * FEE_PER_LEG / LOT
                    break
                if stop_mult and cur_val >= stop_mult * credit_gross:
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
    ("Naked k=2.0 trend=1.25", dict(k=2.0, tm=1.25)),
    ("Condor k=2.0 trend=1.25 wing=2%", dict(k=2.0, tm=1.25, wing_pct=0.02)),
    ("Condor k=2.0 trend=1.25 wing=2.5%", dict(k=2.0, tm=1.25, wing_pct=0.025)),
    ("Condor k=1.75 trend=1.5 wing=2%", dict(k=1.75, tm=1.5, wing_pct=0.02)),
    ("Condor k=1.75 trend=1.5 wing=2.5%", dict(k=1.75, tm=1.5, wing_pct=0.025)),
    ("Condor k=1.75 trend=1.5 wing=2.5% + TP70", dict(k=1.75, tm=1.5, wing_pct=0.025, tp=0.70)),
    ("Condor k=2.0 trend=1.25 wing=2.5% + TP70", dict(k=2.0, tm=1.25, wing_pct=0.025, tp=0.70)),
    ("Condor k=1.5 trend=1.5 wing=2.5%", dict(k=1.5, tm=1.5, wing_pct=0.025)),
]

print(f"{'Variant':40s} | {'Wks':>3s} | {'Win%':>5s} | {'Avg/Wk':>7s} | {'TotalRs':>9s} | {'WorstWk':>8s} | {'MaxDD':>8s} | {'AvgMargin':>9s}")
for name, cfg in variants:
    df = sim_condor(**cfg)
    if df.empty:
        continue
    cum = df.rs.cumsum()
    dd = (cum - cum.cummax()).min()
    wr = (df.rs > 0).mean() * 100
    print(f"{name:40s} | {len(df):3d} | {wr:4.1f}% | {df.rs.mean():+7.0f} | {df.rs.sum():+9,.0f} | {df.rs.min():+8,.0f} | {dd:+8,.0f} | {df.margin.mean():9,.0f}")
