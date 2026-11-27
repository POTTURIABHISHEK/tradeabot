"""Fortnightly investor agent: schedule, XIRR, SIP bookkeeping."""
from datetime import date, timedelta

import pytest

from nse_agent import invest_agent as A
from nse_agent import investor as I


def test_xirr_matches_known_return():
    start = date.today() - timedelta(days=365)
    assert A.xirr([(start, 1000.0)], 1100.0, date.today()) == pytest.approx(0.10, abs=1e-3)


def test_xirr_too_short_is_none():
    assert A.xirr([(date.today() - timedelta(days=10), 1000.0)], 1010.0, date.today()) is None


@pytest.fixture
def st(tmp_path, monkeypatch):
    monkeypatch.setattr(I, "STATE_FILE", tmp_path / "state.json")
    return I.load_state()


def test_next_due_is_15_days_after_last_check(st):
    assert A.next_due(st) == date.today()
    st["last_check"] = str(date.today() - timedelta(days=5))
    assert A.next_due(st) == date.today() + timedelta(days=10)


def test_review_stays_quarterly(st):
    assert A.review_due(st)
    st["last_review"] = str(date.today() - timedelta(days=20))
    assert not A.review_due(st)
    st["last_review"] = str(date.today() - timedelta(days=90))
    assert A.review_due(st)


def test_setup_then_deposit_records_flows(st):
    class Ns:
        def __init__(self, **k): self.__dict__.update(k)
    A.cmd_setup(Ns(cash=60000, sip=5000))
    A.cmd_deposit(Ns(amount=2000))
    s = I.load_state()
    assert s["cash"] == 62000 and [f["amount"] for f in s["flows"]] == [60000, 2000] and s["sip"] == 5000
