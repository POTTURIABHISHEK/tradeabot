from nse_agent.rotation_live import make_plan

ORDER = [f"S{i}" for i in range(30)]
PX = {s: 100.0 for s in ORDER}


def test_fresh_start_buys_ten_names_within_cash():
    p = make_plan(ORDER, PX, {}, 60_000)
    assert len(p["buy"]) == 10 and not p["sell"]
    assert sum(q * PX[s] for s, q in p["buy"].items()) <= 60_000


def test_held_name_inside_keep_zone_is_not_sold():
    p = make_plan(ORDER, PX, {"S15": 10}, 50_000)        # rank 16 < 20: stays
    assert "S15" not in p["sell"] and "S15" in p["keep"]


def test_held_name_outside_keep_zone_or_unranked_is_sold():
    p = make_plan(ORDER, PX, {"S25": 10, "GONE": 5}, 50_000)
    assert set(p["sell"]) == {"S25", "GONE"}


def test_price_above_one_slot_is_never_bought():
    px = dict(PX, S0=50_000.0)
    p = make_plan(ORDER, px, {}, 60_000)                  # slot = 6,000
    assert "S0" not in p["buy"]


def test_market_weak_sells_stocks_and_buys_the_index_etf():
    px = dict(PX, NIFTYBEES=250.0)
    p = make_plan(ORDER, px, {"S1": 10, "S2": 20}, 10_000, risk_off=True)
    assert set(p["sell"]) == {"S1", "S2"} and list(p["buy"]) == ["NIFTYBEES"]
    assert p["buy"]["NIFTYBEES"] * 250.0 <= 10_000 + 30 * 100.0


def test_market_strong_again_sells_the_etf_and_buys_stocks():
    px = dict(PX, NIFTYBEES=250.0)
    p = make_plan(ORDER, px, {"NIFTYBEES": 200}, 0, risk_off=False)       # Rs 50,000 parked
    assert p["sell"] == {"NIFTYBEES": 200} and len(p["buy"]) == 10
