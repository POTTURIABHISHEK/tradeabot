import numpy as np
import pandas as pd
from nse_agent.strangle_tune import LOT, SLIP, STT, load, cycles

o, idx, vix = load()
ma20 = idx.rolling(20).mean()
r5 = (idx / idx.shift(5) - 1).abs()
vix_chg = vix / vix.shift(1) - 1
days_all = sorted(o.date.unique())
cyc = [(d0, pd.Timestamp(e)) for d0, e in cycles(o) if d0 in idx.index and pd.Timestamp(e) in idx.index]
by_exp = {e: o[o.expiry == e] for _, e in cyc}
FEE_PER_LEG = 25.0

def sim_opt(k=0.75, tm=1.5, pm=0.85, wing_pct=0.015, oneday=True, max_r5=None, max_vix_spike=None):
    out = []
    for d0, e in cyc:
        sub = by_exp[e]
        if oneday:
            prevs = [d for d in days_all if d < e]
            d0 = pd.Timestamp(prevs[-1]) if prevs else None
            if d0 is None or d0 not in idx.index:
                continue
        if max_r5 is not None and pd.notna(r5.get(d0)) and float(r5.loc[d0]) >= max_r5:
            continue
        if max_vix_spike is not None and pd.notna(vix_chg.get(d0)) and float(vix_chg.loc[d0]) >= max_vix_spike:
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
        if tm != 1.0 and d0 in ma20.index and pd.notna(ma20.loc[d0]):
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
        wc = wp = wc0 = wp0 = 0.0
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
        credit = (c0 + p0) - (wc0 + wp0) - n_legs * SLIP
        if credit <= 0:
            continue
        margin_req = max(25_000.0, (max(wc - kc, kp - wp) - (c0 + p0 - wc0 - wp0)) * LOT + 10_000.0) if wing_pct else (S * LOT * 0.11)
        short_intr = max(Sx - kc, 0) + max(kp - Sx, 0)
        wing_intr = (max(Sx - wc, 0) + max(wp - Sx, 0)) if wing_pct else 0.0
        pnl = (credit - (short_intr - wing_intr) - short_intr * STT - n_legs * FEE_PER_LEG / LOT) * LOT
        out.append((d0, pnl, margin_req))
    df = pd.DataFrame(out, columns=["d", "rs", "margin"])
    if df.empty:
        return None
    cum = df.rs.cumsum()
    dd = (cum - cum.cummax()).min()
    wr = (df.rs > 0).mean() * 100
    avg_m = df.margin.mean()
    # calendar months spanned = 59
    mo_pct = (df.rs.sum() / 59 / avg_m) * 100
    return dict(wks=len(df), wr=wr, avg_wk=df.rs.mean(), mo_pct=mo_pct, tot=df.rs.sum(), worst=df.rs.min(), dd=dd, margin=avg_m)

tests = [
    ("V3 base (1D Condor)", dict(k=0.75, tm=1.5, pm=0.85, wing_pct=0.015, oneday=True)),
    ("V3 + skip r5>=2.5%", dict(k=0.75, tm=1.5, pm=0.85, wing_pct=0.015, oneday=True, max_r5=0.025)),
    ("V3 + skip r5>=2.0%", dict(k=0.75, tm=1.5, pm=0.85, wing_pct=0.015, oneday=True, max_r5=0.020)),
    ("V3 + skip VIX spike>=8%", dict(k=0.75, tm=1.5, pm=0.85, wing_pct=0.015, oneday=True, max_vix_spike=0.08)),
    ("V3 k=0.85 + skip r5>=2.5%", dict(k=0.85, tm=1.5, pm=0.85, wing_pct=0.015, oneday=True, max_r5=0.025)),
    ("V2 base (k=2.0, tm=1.25)", dict(k=2.0, tm=1.25, pm=1.0, wing_pct=None, oneday=False)),
    ("V2 sharp (k=1.75, tm=1.35, pm=0.90)", dict(k=1.75, tm=1.35, pm=0.90, wing_pct=None, oneday=False)),
    ("V2 sharp (k=1.65, tm=1.40, pm=0.85)", dict(k=1.65, tm=1.40, pm=0.85, wing_pct=None, oneday=False)),
]

print(f"{'Name':35s} | {'Wks':>3s} | {'Win%':>5s} | {'Avg/Wk':>7s} | {'Mo/Margin':>9s} | {'TotalRs':>9s} | {'Worst':>8s} | {'MaxDD':>8s}")
for name, kw in tests:
    r = sim_opt(**kw)
    if r:
        print(f"{name:35s} | {r['wks']:3d} | {r['wr']:4.1f}% | {r['avg_wk']:+7.0f} | {r['mo_pct']:+8.2f}% | {r['tot']:+9,.0f} | {r['worst']:+8,.0f} | {r['dd']:+8,.0f}")
