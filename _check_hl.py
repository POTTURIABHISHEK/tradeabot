import pandas as pd
from datetime import date
from nse_agent import daily_report as R

h = R.history(date.today())
h.index = pd.to_datetime(h.index)
h["ym"] = h.index.to_period("M")

for col, label in (("net_h", "H (2x)"), ("net_l", "L (3x)")):
    # 1. Raw monthly % on Rs 60,000 fixed base
    mo = h.groupby("ym")[col].sum() / R.START_CAPITAL * 100
    print(f"=== {label} Raw (Fixed Rs 60k base, {len(mo)} months) ===")
    print(f"Mean: {mo.mean():+.2f}%/mo | Win months: {(mo>0).mean()*100:.1f}% | Worst: {mo.min():+.2f}% | Best: {mo.max():+.2f}%")

    # 2. Compounded monthly % (using actual cap_e or rolling capital)
    # Also test a Monthly Drawdown Brake: if month P&L <= -6% (halve size) or <= -8% (pause until next month)
    for stop_pct in (-6.0, -7.5, -8.5):
        mo_capped = []
        for ym, g in h.groupby("ym"):
            cum = 0.0
            for pnl in g[col]:
                pct = pnl / R.START_CAPITAL * 100
                if cum <= stop_pct:
                    break
                cum += pct
            mo_capped.append(cum)
        s = pd.Series(mo_capped)
        print(f"  {label} + Monthly Brake ({stop_pct}%): Mean={s.mean():+.2f}%/mo | Win={(s>0).mean()*100:.1f}% | Worst={s.min():+.2f}% | Best={s.max():+.2f}%")
