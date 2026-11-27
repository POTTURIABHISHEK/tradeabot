"""Buy a STOCK OPTION instead of fading the gap with the stock (research only, NSE end-of-day option prices).

    python -m nse_agent.options_gap_stock_bt

Gap-up -> buy a put; gap-down -> buy a call (so the loss is capped at the premium). The 4 biggest gaps a day among F&O stocks, equal money per trade (premium spent).
Entry = the option's day open print, exit = its day close (end-of-day prices; no intraday path). Strike choices: ATM, 2% OTM, 4% OTM. Slippage per side 3% / 6% of price
(stock options are wide), STT 0.1% on the premium sold, other charges 0.1%. Min traded volume 50 contracts so the price is real. Train 2022-23, test 2024-26.
Baseline: the same stocks and days, faded with the stock itself (cost 0.45% round trip).
"""
from __future__ import annotations
import sys
import numpy as np, pandas as pd

SPL = pd.Timestamp("2024-01-01")
F = "market_data/fo/gap_options.csv"


def main() -> int:
    o = pd.read_csv(F, parse_dates=["date", "expiry"])
    o = o[(o.open > 0) & (o.close > 0) & (o.volume >= 50)]
    o["side"] = np.where(o.gap > 0, "PE", "CE")                      # fade: gap-up -> put, gap-down -> call
    o = o[o.type == o.side].copy()
    o["otm"] = np.where(o.type == "PE", 1 - o.strike / o.eq_open, o.strike / o.eq_open - 1)   # >0 = out of the money
    print(len(o), "option rows;", o.date.min().date(), "to", o.date.max().date(), ";", o.date.nunique(), "days with gaps")
    # baseline: stock itself
    base = o.drop_duplicates(["date", "symbol"]).copy()
    base["ret"] = np.where(base.gap > 0, -(base.eq_close / base.eq_open - 1), base.eq_close / base.eq_open - 1) - 0.0045
    def pick(d, n=4):
        d = d.assign(ga=d.gap.abs()).sort_values(["date", "ga"], ascending=[True, False])
        return d.groupby("date").head(n)
    def mon(d):
        return (d.groupby(d.date.dt.to_period("M")).ret.sum() * 15000 / 60000 * 100).mean()
    b = pick(base)
    print(f"{'':34s}| train: n   net%/tr  %/mo | test: n   net%/tr  %/mo | harsh test")
    for lab, d in (("BASELINE fade with the stock", b),):
        tr, te = d[d.date < SPL], d[d.date >= SPL]
        print(f"{lab:34s}| {len(tr):5d} {100*tr.ret.mean():+7.2f} {mon(tr):+6.1f} | {len(te):5d} {100*te.ret.mean():+7.2f} {mon(te):+6.1f} | {100*te.ret.mean()-0.3:+6.2f}")
    for target, tol in ((0.0, 0.012), (0.02, 0.012), (0.04, 0.012)):
        x = o[(o.otm - target).abs() <= tol].copy()
        x["d"] = (x.otm - target).abs()
        x = x.sort_values("d").drop_duplicates(["date", "symbol"])
        for slip in (0.03, 0.06):
            ret = (x.close * (1 - slip - 0.001) - x.open * (1 + slip) - 0.001 * x.open) / (x.open * (1 + slip))
            d = pick(x.assign(ret=ret))
            tr, te = d[d.date < SPL], d[d.date >= SPL]
            lab = f"buy option {int(target*100)}% OTM, slip {int(slip*100)}%/side"
            print(f"{lab:34s}| {len(tr):5d} {100*tr.ret.mean():+7.2f} {mon(tr):+6.1f} | {len(te):5d} {100*te.ret.mean():+7.2f} {mon(te):+6.1f} |   (win {100*(te.ret>0).mean():.0f}%, worst trade {100*te.ret.min():+.0f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
