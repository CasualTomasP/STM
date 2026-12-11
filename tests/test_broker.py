"""Fill rules and cost math (engine/broker.py)."""

import pytest

from stm.engine.broker import Costs, Order, entry_fill, protective_exit, trail_level
from stm.engine.risk.profile import builtin


def order(side=1, limit=None, trigger=None):
    return Order(symbol="S", kind="entry", side=side, qty=10, created_bar=0, expires_bar=1, limit=limit, trigger=trigger)


# --- entries ----------------------------------------------------------------------

def test_market_order_fills_at_open():
    assert entry_fill(order(), 100, 105, 95) == 100


@pytest.mark.parametrize("side,limit,o,h,lo,expected", [
    (1, 99, 100, 101, 98, 99),       # buy limit touched -> limit price
    (1, 99, 98, 101, 97, 98),        # opens below the buy limit -> better price (open)
    (1, 99, 100, 101, 99.5, None),   # never reaches the limit
    (-1, 101, 100, 102, 99, 101),    # sell limit
    (-1, 101, 103, 104, 99, 103),    # opens above the sell limit -> open
    (-1, 101, 100, 100.5, 99, None),
])
def test_limit_orders(side, limit, o, h, lo, expected):
    assert entry_fill(order(side, limit=limit), o, h, lo) == expected


@pytest.mark.parametrize("side,trigger,o,h,lo,expected", [
    (1, 102, 100, 103, 99, 102),     # buy stop triggered intrabar -> trigger
    (1, 102, 104, 105, 103, 104),    # gaps through the trigger -> open
    (1, 102, 100, 101, 99, None),
    (-1, 98, 100, 101, 97, 98),      # sell stop
    (-1, 98, 96, 97, 95, 96),        # gap down through it -> open
])
def test_stop_entries(side, trigger, o, h, lo, expected):
    assert entry_fill(order(side, trigger=trigger), o, h, lo) == expected


def test_stop_limit_rejects_fill_beyond_limit():
    o = Order(symbol="S", kind="entry", side=1, qty=1, created_bar=0, expires_bar=1, trigger=102, limit=103)
    assert entry_fill(o, 100, 104, 99) == 102
    assert entry_fill(o, 104, 105, 103.5) is None       # gap open 104 > limit 103


# --- protective exits -----------------------------------------------------------------

def test_stop_before_target_when_both_touched():
    hit = protective_exit(1, stop=95, trail_stop=None, target=110, o=100, h=112, lo=94, gap_fills=True)
    assert hit.reason == "stop" and hit.price == 95 and hit.slip


def test_target_fills_at_target_without_slippage():
    hit = protective_exit(1, stop=95, trail_stop=None, target=110, o=100, h=112, lo=97, gap_fills=True)
    assert hit.reason == "target" and hit.price == 110 and not hit.slip


def test_gap_through_stop_fills_at_open():
    hit = protective_exit(1, stop=95, trail_stop=None, target=None, o=90, h=92, lo=88, gap_fills=True)
    assert hit.price == 90
    hit = protective_exit(1, stop=95, trail_stop=None, target=None, o=90, h=92, lo=88, gap_fills=False)
    assert hit.price == 95


def test_gap_through_target_fills_at_open():
    hit = protective_exit(1, stop=95, trail_stop=None, target=110, o=115, h=116, lo=113, gap_fills=True)
    assert hit.reason == "target" and hit.price == 115


def test_short_exits_mirror_longs():
    hit = protective_exit(-1, stop=105, trail_stop=None, target=90, o=100, h=106, lo=89, gap_fills=True)
    assert hit.reason == "stop" and hit.price == 105
    hit = protective_exit(-1, stop=105, trail_stop=None, target=90, o=108, h=109, lo=107, gap_fills=True)
    assert hit.price == 108


def test_tighter_trail_wins_over_stop():
    hit = protective_exit(1, stop=90, trail_stop=96, target=None, o=100, h=101, lo=95, gap_fills=True)
    assert hit.reason == "trail" and hit.price == 96
    assert trail_level(1, 3.0, 110.0, 90.0) == 107.0
    assert trail_level(-1, 3.0, 110.0, 90.0) == 93.0
    assert trail_level(1, None, 110.0, 90.0) is None


# --- costs --------------------------------------------------------------------------

def test_fee_and_price_math():
    p = builtin("Normal")                 # commission 0.05 %, spread 2 bps, slippage 5 bps
    c = Costs(p)
    assert c.price(100.0, 1) == pytest.approx(100.0 * (1 + 0.0001 + 0.0005))
    assert c.price(100.0, -1) == pytest.approx(100.0 * (1 - 0.0001 - 0.0005))
    assert c.price(100.0, 1, slip=False) == pytest.approx(100.01)
    assert c.fee(10, 100.0) == pytest.approx(0.5)
    p.set("commission", "mode", "per_share")
    p.set("commission", "min_fee", 1.0)
    c = Costs(p)
    assert c.fee(10, 100.0) == pytest.approx(1.0)        # 10 x 0.005 = 0.05 -> min fee 1
    assert c.fee(1000, 100.0) == pytest.approx(5.0)
    assert c.fee(0, 100.0) == 0.0


def test_thin_liquidity_widens_costs_capped_at_10x():
    c = Costs(builtin("Normal"))
    base = c.price(100.0, 1) - 100.0
    assert c.price(100.0, 1, liquidity=0.5) - 100.0 == pytest.approx(2 * base)
    assert c.price(100.0, 1, liquidity=0.01) - 100.0 == pytest.approx(10 * base)


def test_costs_off():
    p = builtin("Normal")
    for r in ("commission", "spread", "slippage"):
        p.set(r, "on", False)
    c = Costs(p)
    assert c.price(100.0, 1) == 100.0 and c.fee(10, 100.0) == 0.0
