"""Investor system: panic guard, two-review replacement rule, cash safety. No market data needed."""
import numpy as np
import pandas as pd
import pytest

from nse_agent import investor as I


def fake_signals(weak=()):
    """40 liquid stocks S0..S39; names in `weak` are in the bottom quartile of 12m return and below the 200-day average."""
    names = [f"S{i}" for i in range(40)]
    mom = pd.Series(np.linspace(-0.4, 0.8, 40), index=names)
    trend = pd.Series(True, index=names)
    for w in weak:
        mom[w], trend[w] = -0.35, False
    pool = pd.Series(True, index=names)
    return {"date": pd.Timestamp("2026-01-05").date(), "price": pd.Series(100.0, index=names), "mom": mom,
            "trend": trend, "pool": pool, "rank": pd.Series(np.arange(1, 41), index=names),
            "cut": float(np.quantile(mom, I.CFG.laggard_quantile)), "index_dd": -0.12, "index_last": 1.0}


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setattr(I, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(I, "etf_close", lambda root, name: 100.0)
    monkeypatch.setattr(I, "ROOT", tmp_path)                      # no daily_etf folder here
    s = I.load_state()
    s["cash"] = 100_000.0
    I.save_state(s)
    return s


class Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_laggard_needs_bottom_quartile_and_below_200_day():
    sig = fake_signals(weak=["S5"])
    assert I.laggards(sig, ["S5", "S20"]) == {"S5"}
    sig["trend"]["S5"] = True                       # weak return but above its 200-day average: keep
    assert I.laggards(sig, ["S5"]) == set()


def test_record_buy_refuses_more_than_cash(state):
    with pytest.raises(SystemExit):
        I.cmd_record(Args(side="buy", symbol="S1", qty="1000", price="500"))
    assert I.load_state()["cash"] == 100_000.0


def test_sell_is_blocked_unless_review_approved(state, capsys):
    I.cmd_record(Args(side="buy", symbol="S1", qty="10", price="100"))
    I.cmd_sell_check(Args(symbol="S1", override=None))
    assert "BLOCKED" in capsys.readouterr().out
    s = I.load_state()
    s["approved_sells"] = ["S1"]
    I.save_state(s)
    I.cmd_sell_check(Args(symbol="S1", override=None))
    assert "ALLOWED" in capsys.readouterr().out


def test_override_starts_cooling_off_not_instant_sell(state, capsys):
    I.cmd_record(Args(side="buy", symbol="S1", qty="10", price="100"))
    I.cmd_sell_check(Args(symbol="S1", override="scared"))
    out = capsys.readouterr().out
    assert "BLOCKED" in out and "Cooling-off" in out
    I.cmd_sell_check(Args(symbol="S1", override=None))          # asked again the same day
    assert "BLOCKED" in capsys.readouterr().out


def test_stock_replaced_only_after_two_weak_reviews(state, monkeypatch, capsys):
    I.cmd_record(Args(side="buy", symbol="S5", qty="10", price="100"))
    monkeypatch.setattr(I, "signals", lambda root=I.ROOT, refresh=False: fake_signals(weak=["S5"]))
    I.cmd_review(Args(refresh=False))
    assert I.load_state()["approved_sells"] == []              # weak once: watch only
    I.cmd_review(Args(refresh=False))
    assert I.load_state()["approved_sells"] == ["S5"]          # weak twice in a row: replace
    monkeypatch.setattr(I, "signals", lambda root=I.ROOT, refresh=False: fake_signals(weak=[]))
    I.cmd_review(Args(refresh=False))                          # recovered: no longer approved
    assert I.load_state()["approved_sells"] == []
