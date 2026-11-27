import numpy as np
import pandas as pd
from test_high_roc import sim

variants = [
    ("1-DAY Condor k=0.60 tm=1.25 wing=1.5%", dict(k=0.60, tm=1.25, wing_pct=0.015, oneday=True)),
    ("1-DAY Condor k=0.65 tm=1.25 wing=1.5%", dict(k=0.65, tm=1.25, wing_pct=0.015, oneday=True)),
    ("1-DAY Condor k=0.75 tm=1.25 wing=1.5%", dict(k=0.75, tm=1.25, wing_pct=0.015, oneday=True)),
    ("1-DAY Condor k=0.75 tm=1.50 pm=0.85 wing=1.5%", dict(k=0.75, tm=1.50, pm=0.85, wing_pct=0.015, oneday=True)),
    ("1-DAY Condor k=0.85 tm=1.50 pm=0.85 wing=1.5%", dict(k=0.85, tm=1.50, pm=0.85, wing_pct=0.015, oneday=True)),
    ("1-DAY Condor k=0.75 tm=1.25 wing=1.0%", dict(k=0.75, tm=1.25, wing_pct=0.010, oneday=True)),
    ("1-DAY Condor k=0.65 tm=1.25 wing=1.0%", dict(k=0.65, tm=1.25, wing_pct=0.010, oneday=True)),
    ("1-DAY Condor k=0.75 tm=1.50 pm=0.85 wing=1.0%", dict(k=0.75, tm=1.50, pm=0.85, wing_pct=0.010, oneday=True)),
]

print(f"{'Variant':46s} | {'Wks':>3s} | {'Win%':>5s} | {'Avg/Wk':>7s} | {'Mo/Margin':>9s} | {'TotalRs':>9s} | {'MaxDD':>8s} | {'AvgMargin':>9s}")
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
    print(f"{name:46s} | {len(df):3d} | {wr:4.1f}% | {avg_wk:+7.0f} | {mo_pct:+8.2f}% | {df.rs.sum():+9,.0f} | {dd:+8,.0f} | {avg_m:9,.0f}")
