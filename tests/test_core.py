"""Core safety tests: no look-ahead, correct candle alignment, fills, costs, sizing.

Run:  python -m pytest -q
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from nse_agent.config import DEFAULT_CONFIG
from nse_agent.costs import CostModel
from nse_agent.indicators import ta
from nse_agent.indicators.v14 import compute_v14
from nse_agent.market_context import day_context
from nse_agent.marketdata import bad_bar_mask
from nse_agent.news import assess_news
from nse_agent.portfolio import Order, Portfolio
from nse_agent.strategy import stock_candidates
from nse_agent.timeframes import align_completed, resample_nse


def session_index(days: int, minutes: int = 15) -> pd.DatetimeIndex:
    out = []
    for d in pd.bdate_range("2026-01-05", periods=days):
        t = pd.Timestamp(d.date()).tz_localize("Asia/Kolkata") + pd.Timedelta(hours=9, minutes=15)
        end = t + pd.Timedelta(minutes=375)
        while t < end:
            out.append(t)
            t += pd.Timedelta(minutes=minutes)
    return pd.DatetimeIndex(out)


def random_bars(days: int = 40, seed: int = 1, minutes: int = 15) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = session_index(days, minutes)
    c = 1000 * np.exp(np.cumsum(rng.normal(0, 0.003, len(idx))))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + rng.uniform(0, 0.002, len(idx)))
    l = np.minimum(o, c) * (1 - rng.uniform(0, 0.002, len(idx)))
    v = rng.integers(10_000, 100_000, len(idx)).astype(float) * 50
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=idx)


# ---------------------------------------------------------------- timeframes
def test_2h_bars_start_at_0915_1115_1315_and_stub():
    h2 = resample_nse(random_bars(3), 120)
    assert sorted(set(h2.index.strftime("%H:%M"))) == ["09:15", "11:15", "13:15", "15:15"]
    assert len(h2) == 12


def test_2h_from_hourly_matches_2h_from_15m():
    b15 = random_bars(3)
    b60 = resample_nse(b15, 60)
    assert sorted(set(b60.index.strftime("%H:%M")))[0] == "09:15"
    a = resample_nse(b15, 120)
    b = resample_nse(b60, 120, src_minutes=60)
    pd.testing.assert_frame_equal(a, b, check_freq=False)


def test_higher_timeframe_value_only_after_bar_closes():
    b15 = random_bars(2)
    h2 = resample_nse(b15, 120)
    al = align_completed(h2[["close"]], 120, b15.index)
    day1 = b15.index[0].normalize()
    # the 09:15-11:15 bar becomes visible on the 11:00 candle (which closes at 11:15), not before
    assert np.isnan(al.loc[day1 + pd.Timedelta(hours=10, minutes=45), "close"])
    assert al.loc[day1 + pd.Timedelta(hours=11), "close"] == h2.iloc[0]["close"]


# ---------------------------------------------------------------- no look-ahead
def test_v14_has_no_lookahead():
    df = random_bars(30)
    full = compute_v14(df)
    cut = 500
    part = compute_v14(df.iloc[:cut])
    cols = ["ml_score", "final_score", "buy_signal", "sell_signal", "disqualified", "atr", "struct_trend"]
    pd.testing.assert_frame_equal(full[cols].iloc[:cut], part[cols], check_dtype=False)


def test_strategy_candidates_have_no_lookahead():
    stock = random_bars(40, seed=3)
    nifty = random_bars(40, seed=4)
    ctx_full = day_context(nifty)
    full = stock_candidates("X", stock, bars60=None, nifty15=nifty, day_ctx=ctx_full)
    cut = stock.index[700]
    ctx_part = day_context(nifty[nifty.index <= cut])
    part = stock_candidates("X", stock[stock.index <= cut], bars60=None,
                            nifty15=nifty[nifty.index <= cut], day_ctx=ctx_part)
    a = full[full["time"] <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, part.reset_index(drop=True), check_dtype=False)


# ---------------------------------------------------------------- indicators
def test_rsi_extremes():
    up = np.arange(1, 60, dtype=float)
    assert ta.rsi(up, 14)[-1] == 100.0
    assert ta.rsi(up[::-1], 14)[-1] == 0.0


def test_supertrend_direction_follows_trend():
    n = 200
    c = np.linspace(100, 200, n)
    _, d = ta.supertrend(c + 1, c - 1, c, 3.0, 10)
    assert d[-1] == -1  # Pine: -1 = uptrend


# ---------------------------------------------------------------- portfolio fills
def _pf():
    cfg = replace(DEFAULT_CONFIG, slippage_pct=0.0, use_news=False, time_stop_bars=3)
    return Portfolio(cfg)


def _order(pf, ts, limit=100.0, side=1, qty=10, sd=1.0):
    pf._roll_calendar(ts)
    pf.orders["X"] = Order("X", "S", side, limit, qty, sd, 80, "TEST", ts, 2, 10)


def test_limit_fills_only_when_price_comes_back():
    pf = _pf()
    t0 = pd.Timestamp("2026-01-05 10:00", tz="Asia/Kolkata")
    _order(pf, t0)
    pf.on_bar(t0 + pd.Timedelta(minutes=15), {"X": (100.5, 101, 100.2, 100.8)}, [])  # never back to 100
    assert "X" not in pf.positions
    pf.on_bar(t0 + pd.Timedelta(minutes=30), {"X": (101, 102, 100.9, 101.5)}, [])    # second miss -> expired
    assert "X" not in pf.orders and not pf.positions


def test_stop_assumed_before_target_in_same_candle():
    pf = _pf()
    t0 = pd.Timestamp("2026-01-05 10:00", tz="Asia/Kolkata")
    _order(pf, t0)
    pf.on_bar(t0 + pd.Timedelta(minutes=15), {"X": (100.2, 100.3, 99.9, 100.1)}, [])  # fill at 100
    assert "X" in pf.positions
    pf.on_bar(t0 + pd.Timedelta(minutes=30), {"X": (100, 102, 98.5, 101)}, [])       # touches T1 and stop
    trade = pf.closed[0]
    assert trade.exits[0]["reason"] == "Stop loss"
    assert trade.realized < 0


def test_square_off_at_1515():
    pf = _pf()
    t0 = pd.Timestamp("2026-01-05 14:15", tz="Asia/Kolkata")
    _order(pf, t0)
    pf.on_bar(t0 + pd.Timedelta(minutes=15), {"X": (100, 100.6, 99.9, 100.4)}, [])
    pf.positions["X"].mfe = 10  # keep the time stop out of the way
    pf.on_bar(pd.Timestamp("2026-01-05 15:00", tz="Asia/Kolkata"), {"X": (100.4, 100.6, 100.3, 100.5)}, [])
    assert pf.closed and pf.closed[0].exits[-1]["reason"] == "Square-off 15:15"


# ---------------------------------------------------------------- costs and sizing
def test_costs_kotak_example():
    m = CostModel()
    buy = m.order_cost(1000, 10, is_buy=True)     # turnover 10,000 -> brokerage min(10, 5) = 5
    sell = m.order_cost(1000, 10, is_buy=False)
    assert buy == pytest.approx(5 + 0.297 + 0.01 + (5 + 0.297 + 0.01) * 0.18 + 0.3, rel=1e-6)
    assert sell == pytest.approx(5 + 0.297 + 0.01 + (5 + 0.297 + 0.01) * 0.18 + 2.5, rel=1e-6)


def _cand(price, stop, sym="X"):
    return {"symbol": sym, "sector": "S", "side": "BUY", "trigger": "TEST", "score": 80.0, "entry": price,
            "stop_dist": stop, "size_factor": 1.0, "reason": "OK"}


def _placed_qty(cfg, price, stop):
    """Quantity Portfolio._decide sizes for a candidate (0 if rejected)."""
    pf = Portfolio(replace(cfg, use_news=False))
    ts = pd.Timestamp("2026-01-05 10:00", tz="Asia/Kolkata")
    pf._roll_calendar(ts)
    return pf.orders["X"].qty if pf._decide(_cand(price, stop), ts) is None else 0


@pytest.mark.parametrize("price,stop,expect", [(250, 5, 13), (4500, 60, 0), (7000, 10, 0)])
def test_blueprint_sizing_table_with_3300_cap(price, stop, expect):
    assert _placed_qty(replace(DEFAULT_CONFIG, max_position_value=3_300.0), price, stop) == expect


def test_sizing_with_60k_capital_uses_full_risk():
    qty = _placed_qty(DEFAULT_CONFIG, 1000, 7.5)
    assert qty == 13 and qty * 7.5 <= 100


def test_pending_order_cancelled_when_loss_limit_trips_before_fill():
    pf = _pf()
    t0 = pd.Timestamp("2026-01-05 10:00", tz="Asia/Kolkata")
    _order(pf, t0)
    pf.day_pnl = -pf.cfg.max_daily_loss          # another trade just hit the daily loss limit
    pf.on_bar(t0 + pd.Timedelta(minutes=15), {"X": (100.2, 100.3, 99.9, 100.1)}, [])  # would have filled
    assert "X" not in pf.orders and "X" not in pf.positions
    assert pf.log[-1]["status"] == "EXPIRED" and "Daily loss limit" in pf.log[-1]["reason"]


# ---------------------------------------------------------------- causal data-quality mask
def test_bad_bar_mask_is_causal_and_partial_day_is_not_bad():
    df = random_bars(5)
    cut = 3 * 25 + 4                              # 10:15 on day 4: only 5 bars of that day exist
    pd.testing.assert_series_equal(pd.Series(bad_bar_mask(df)[:cut]), pd.Series(bad_bar_mask(df.iloc[:cut])))
    assert not bad_bar_mask(df.iloc[:cut]).any()  # a live scan early in the day is not "bad data"


def test_bad_bar_mask_flags_from_the_problem_bar_onward_only():
    df = random_bars(3)
    day2 = 25                                      # first bar of day 2
    df.iloc[day2 + 10, df.columns.get_loc("volume")] = 0.0   # zero-volume candle at 11:45
    mask = bad_bar_mask(df)
    assert not mask[:day2 + 10].any()              # nothing before it is rejected
    assert mask[day2 + 10:day2 + 25].all()         # rest of that day is
    assert not mask[day2 + 25:].any()              # next day is clean


# ---------------------------------------------------------------- news
def test_no_news_feed_does_not_block(tmp_path):
    a = assess_news("RELIANCE", tmp_path / "missing.json")
    assert not a.veto and a.verdict == "NEUTRAL"


def test_results_within_three_days_blocks(tmp_path):
    f = tmp_path / "news.json"
    f.write_text('{"items":[{"symbol":"RELIANCE","results_date":"2026-01-07"}]}')
    a = assess_news("RELIANCE", f, as_of=pd.Timestamp("2026-01-05", tz="UTC").to_pydatetime())
    assert a.veto


# ---------------------------------------------------------------- app modules load
def test_every_module_imports():
    import importlib
    for m in ("nse_agent.webapp", "nse_agent.agent", "nse_agent.backtest", "nse_agent.hourly",
              "nse_agent.kotak_data", "nse_agent.yahoo_data", "nse_agent.agent_cli", "nse_agent.cli"):
        importlib.import_module(m)
