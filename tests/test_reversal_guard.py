"""Tests for live intraday reversal detection in FIRE."""
from __future__ import annotations

from datetime import date

from nse_agent import console_data


def test_live_flips_regime_on_intraday_negative_reversal(tmp_path, monkeypatch):
    today = date.today()
    qfile = tmp_path / f"{today:%Y%m%d}_quotes.csv"
    qfile.write_text(
        "ts,sym,ltp,open,prev\n"
        "09:15:05,NIFTYBEES,280.0,280.0,279.0\n"
        "11:30:00,NIFTYBEES,277.0,280.0,279.0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(console_data, "LIVE", tmp_path)
    monkeypatch.setattr(
        console_data,
        "_cached_regime_info",
        lambda: {"mode": "GREEN", "direction": "UP", "regime": "TRENDING_BULL", "active_strategy": "BREAKOUT_LONG", "reason": "morning bull"},
    )
    out = console_data.live(60_000.0)
    assert out["regime_info"]["direction"] == "DOWN"
    assert out["regime_info"]["regime"] == "INTRADAY_REVERSAL_BEAR"
    assert out["regime_info"]["mode"] == "AMBER"


def test_eval_plan_h_exits_losing_long_on_intraday_reversal():
    import pandas as pd
    today = date.today().isoformat()
    q = pd.DataFrame([
        {"ts": "09:15:05", "sym": "NIFTYBEES", "ltp": 280.0, "open": 280.0, "prev": 279.0},
        {"ts": "09:15:05", "sym": "STOCKA", "ltp": 100.0, "open": 100.0, "prev": 106.0},
        {"ts": "11:00:00", "sym": "NIFTYBEES", "ltp": 277.5, "open": 280.0, "prev": 279.0},
        {"ts": "11:00:00", "sym": "STOCKA", "ltp": 99.0, "open": 100.0, "prev": 106.0},
        {"ts": "14:00:00", "sym": "STOCKA", "ltp": 96.8, "open": 100.0, "prev": 106.0},
    ])
    q["t"] = pd.to_datetime(today + " " + q["ts"])
    cands = pd.DataFrame([{"open": 100.0, "prev": 106.0, "gap": -0.0566}], index=["STOCKA"])
    lastp = pd.DataFrame([{"ltp": 96.8}], index=["STOCKA"])
    pos, _, _ = console_data._eval_plan_h_positions(q, cands, lastp, 60_000.0)
    assert len(pos) == 1
    assert pos[0]["last"] == 99.0  # exited at 11:00 reversal (-1%), not held to 96.8 (-3.2%)

