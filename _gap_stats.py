import pandas as pd
g = pd.read_csv("output/growth_monthly.csv", index_col=0)
for col in ["GAP", "SWING"]:
    s = g[col]
    print(f"{col}: mean={s.mean():+.2f}%/mo (~{s.mean()*12:+.0f}%/yr simple), win_months={(s>0).mean()*100:.0f}%, worst={s.min():+.2f}%, best={s.max():+.2f}%")
print("2025-2026 GAP mean:", g.loc["2025-01":, "GAP"].mean())
