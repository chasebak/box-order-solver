"""The solver against a full search of every possible small order, plus one test per rule."""

import itertools
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solver  # noqa: E402
from solver import Box, Settings  # noqa: E402


def make_box(name="A", unit=50.0, bulk=None, need=None, price=90.0, weekly=200.0, shelf=0):
    return Box(name, unit, bulk, need, price, weekly, shelf)


def best_by_search(boxes, settings):
    """Highest profit over every order, or None. Slow on purpose: it shares no code with the MILP."""
    ranges = []
    for box in boxes:
        ranges.append(range(solver.room_for(box) + 1))
    best = None
    for amounts in itertools.product(*ranges):
        if sum(amounts) != settings.boxes:
            continue
        spend = settings.shipping
        income = 0.0
        for box, amount in zip(boxes, amounts, strict=True):
            each = box.unit_cost
            if box.bulk_cost is not None and amount >= box.bulk_boxes:
                each = min(each, box.bulk_cost)
            spend += amount * each
            income += amount * (box.market_price * (1 - settings.fee_share) - settings.fee_fixed)
        profit = income - spend
        if profit < settings.min_return * spend:
            continue
        if best is None or profit > best:
            best = profit
    return best


@pytest.mark.parametrize("seed", range(60))
def test_matches_a_full_search(seed):
    rng = random.Random(seed)
    boxes = []
    for number in range(4):
        unit = rng.uniform(30, 100)
        bulk = None
        need = None
        if rng.random() < 0.6:
            bulk = unit * rng.uniform(0.8, 0.98)
            need = rng.randint(2, 5)
        box = make_box(f"box {number}", unit, bulk, need, unit * rng.uniform(1.1, 1.9),
                       rng.uniform(0, 150), rng.randint(0, 2))
        boxes.append(box)
    settings = Settings(boxes=rng.randint(3, 8), shipping=rng.uniform(10, 60))
    expected = best_by_search(boxes, settings)
    picks = solver.solve(boxes, settings)
    if expected is None:
        assert picks is None
        return
    _, profit = solver.totals(picks, settings)
    assert profit == pytest.approx(expected, abs=1e-4)


def test_bulk_price_needs_enough_boxes():
    box = make_box(bulk=40.0, need=4)
    few = solver.solve([box], Settings(boxes=3, shipping=10))
    enough = solver.solve([box], Settings(boxes=4, shipping=10))
    assert not few[0].used_bulk
    assert enough[0].used_bulk


def test_shelf_stock_counts_against_the_hold_limit():
    assert solver.room_for(make_box(weekly=120, shelf=2)) == 4
    assert solver.room_for(make_box(weekly=12, shelf=5)) == 0


def test_must_buy_is_kept_even_when_it_is_worse():
    good = make_box("good", price=100)
    worse = make_box("worse", price=80)
    picks = solver.solve([good, worse], Settings(boxes=4, shipping=10), {"worse": 1})
    amounts = {pick.box.name: pick.quantity for pick in picks}
    assert amounts == {"good": 3, "worse": 1}


def test_low_return_order_is_refused():
    assert solver.solve([make_box(unit=80, price=95)], Settings(boxes=3, shipping=10)) is None


def test_unknown_must_buy_is_an_error():
    with pytest.raises(ValueError):
        solver.solve([make_box()], Settings(boxes=1), {"typo": 1})


def test_sample_order_has_twelve_boxes():
    settings = Settings()
    picks = solver.solve(solver.read_boxes(solver.DEFAULT_DATA), settings)
    assert sum(pick.quantity for pick in picks) == 12
    assert "Total: 12 boxes" in solver.report(picks, settings)
