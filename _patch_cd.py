with open(r"C:\Users\User\Desktop\Abhi-Trading\nse_agent\console_data.py", "r", encoding="utf-8") as f:
    src = f.read()

old_mark = '''def _mark(s: dict):
    pos = s["open"]
    best = None
    for ch in pd.read_csv("market_data/fo/index_options.csv", usecols=["date", "symbol", "expiry", "strike", "type", "close"], parse_dates=["date", "expiry"], chunksize=400_000):
        x = ch[(ch.symbol == "NIFTY") & (ch.expiry == pd.Timestamp(pos["expiry"])) & (ch.strike.isin([pos["kc"], pos["kp"]]))]
        if len(x):
            best = x if best is None else pd.concat([best, x])
    if best is None or best.empty:
        return None
    d = best.date.max()
    last = best[best.date == d]
    c, p = last[(last.strike == pos["kc"]) & (last.type == "CE")], last[(last.strike == pos["kp"]) & (last.type == "PE")]
    if c.empty or p.empty:
        return None
    val = float(c.close.iloc[0] + p.close.iloc[0])
    return {"day": str(d.date()), "value": round(val, 1), "unreal_pts": round(pos["credit"] - val, 1), "unreal_rs": round((pos["credit"] - val) * pos["lot"])}'''

new_mark = '''def _mark(s: dict):
    pos = s["open"]
    strikes = [pos["kc"], pos["kp"]]
    if pos.get("wc") is not None and pos.get("wp") is not None:
        strikes.extend([pos["wc"], pos["wp"]])
    best = None
    for ch in pd.read_csv("market_data/fo/index_options.csv", usecols=["date", "symbol", "expiry", "strike", "type", "close"], parse_dates=["date", "expiry"], chunksize=400_000):
        x = ch[(ch.symbol == "NIFTY") & (ch.expiry == pd.Timestamp(pos["expiry"])) & (ch.strike.isin(strikes))]
        if len(x):
            best = x if best is None else pd.concat([best, x])
    if best is None or best.empty:
        return None
    d = best.date.max()
    last = best[best.date == d]
    c, p = last[(last.strike == pos["kc"]) & (last.type == "CE")], last[(last.strike == pos["kp"]) & (last.type == "PE")]
    if c.empty or p.empty:
        return None
    val = float(c.close.iloc[0] + p.close.iloc[0])
    if pos.get("wc") is not None and pos.get("wp") is not None:
        wc = last[(last.strike == pos["wc"]) & (last.type == "CE")]
        wp = last[(last.strike == pos["wp"]) & (last.type == "PE")]
        if not wc.empty and not wp.empty:
            val -= float(wc.close.iloc[0] + wp.close.iloc[0])
    return {"day": str(d.date()), "value": round(val, 1), "unreal_pts": round(pos["credit"] - val, 1), "unreal_rs": round((pos["credit"] - val) * pos["lot"])}'''

old_lots = '''def lots() -> dict:
    from . import strangle_paper as SP
    out = _lots_for(SP.STATE)
    out["v2"] = _lots_for(SP.STATE_V2)
    return out'''

new_lots = '''def _replay_summary(csv_path: str, label: str, margin_est: float) -> dict | None:
    p = Path(csv_path)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if df.empty:
        return None
    wr = round(float((df["pnl_rs"] > 0).mean() * 100), 1)
    avg_wk = round(float(df["pnl_rs"].mean()))
    mo_pct = round(avg_wk * 4.33 / margin_est * 100, 2)
    return {
        "name": label,
        "weeks": int(len(df)),
        "win_pct": wr,
        "avg_wk": avg_wk,
        "mo_pct": mo_pct,
        "worst": round(float(df["pnl_rs"].min())),
        "total": round(float(df["pnl_rs"].sum())),
        "margin": round(margin_est),
    }


def lots() -> dict:
    from . import strangle_paper as SP
    out = _lots_for(SP.STATE)
    out["v2"] = _lots_for(SP.STATE_V2)
    out["v3"] = _lots_for(SP.STATE_V3)
    comp = [
        _replay_summary("output/strangle_replay_v2.csv", "V2 · 6-Day Strangle (k=2.0, 99% WR)", 195_000.0),
        _replay_summary("output/strangle_replay_v3.csv", "V3 · 1-Day Iron Condor (+3.3%/mo)", 34_266.0),
    ]
    out["comparison"] = [c for c in comp if c is not None]
    return out'''

assert old_mark in src, "old_mark not found"
assert old_lots in src, "old_lots not found"
src = src.replace(old_mark, new_mark).replace(old_lots, new_lots)
with open(r"C:\Users\User\Desktop\Abhi-Trading\nse_agent\console_data.py", "w", encoding="utf-8") as f:
    f.write(src)
print("Patched console_data.py successfully!")
