"""Pick the best N boxes for one wholesale order that ships for one flat bill.

Solves this mixed-integer linear program exactly (scipy milp, HiGHS):

  x_i  boxes of i bought at the one-box price     (integer >= 0)
  z_i  boxes of i bought at the bulk price        (integer >= 0)
  y_i  1 if the bulk price of i is used, else 0   (binary)

  c_i, b_i  one-box cost and bulk cost
  B_i       boxes of i needed to get the bulk price
  n_i       what the shop keeps from one sale: price * (1 - fee share) - fixed fee
  U_i       most new boxes of i we want: hold limit - boxes already on the shelf
  S         shipping bill,  rho  lowest return the whole order may have

  maximize    sum_i [ (n_i - c_i) x_i + (n_i - b_i) z_i ] - S
  subject to  sum_i (x_i + z_i) = N
              must_i <= x_i + z_i <= U_i
              B_i y_i <= z_i <= N y_i          (bulk price only at B_i boxes or more)
              x_i <= N (1 - y_i)               (one price per product, never both)
              profit >= rho * (cost of the boxes + S)

Usage: python solver.py [--boxes 12] [--shipping 50] [--must "Frost Voyage=1"]
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "boxes.csv"

# Units sold per week -> most copies to hold at once (shelf + new).
HOLD_LIMITS = [(100.0, 6), (50.0, 4), (20.0, 3), (10.0, 2), (5.0, 1), (0.0, 0)]


@dataclass(frozen=True)
class Box:
    name: str
    unit_cost: float
    bulk_cost: float | None
    bulk_boxes: int | None
    market_price: float
    sold_per_week: float
    on_shelf: int


@dataclass(frozen=True)
class Settings:
    boxes: int = 12
    shipping: float = 50.0
    fee_share: float = 0.13
    fee_fixed: float = 0.30
    min_return: float = 0.08


@dataclass(frozen=True)
class Pick:
    box: Box
    quantity: int
    used_bulk: bool

    @property
    def cost_each(self) -> float:
        if self.used_bulk:
            return self.box.bulk_cost
        return self.box.unit_cost


def read_boxes(path):
    boxes = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            bulk_cost = None
            bulk_boxes = None
            if row["bulk_cost"]:
                bulk_cost = float(row["bulk_cost"])
                bulk_boxes = int(row["bulk_boxes"])
            box = Box(
                name=row["name"],
                unit_cost=float(row["unit_cost"]),
                bulk_cost=bulk_cost,
                bulk_boxes=bulk_boxes,
                market_price=float(row["market_price"]),
                sold_per_week=float(row["sold_per_week"]),
                on_shelf=int(row["on_shelf"]),
            )
            boxes.append(box)
    return boxes


def hold_limit(sold_per_week):
    for floor, limit in HOLD_LIMITS:
        if sold_per_week >= floor:
            return limit
    return 0


def room_for(box):
    limit = hold_limit(box.sold_per_week)
    return max(limit - box.on_shelf, 0)


def net_sale(box, settings):
    return box.market_price * (1.0 - settings.fee_share) - settings.fee_fixed


def solve(boxes, settings, must=None):
    """The best order as a list of Pick, or None when no order meets every rule."""
    must = must or {}
    names = [box.name for box in boxes]
    for name in must:
        if name not in names:
            raise ValueError(f"unknown box: {name}")

    count = len(boxes)
    size = 3 * count  # x_0..x_n-1, then z_0..z_n-1, then y_0..y_n-1
    profit = np.zeros(size)
    cost = np.zeros(size)
    upper = np.zeros(size)
    rows = []
    lows = []
    highs = []

    def add_rule(coefficients, low, high):
        row = np.zeros(size)
        for index, value in coefficients:
            row[index] = value
        rows.append(row)
        lows.append(low)
        highs.append(high)

    every_box = []
    for i, box in enumerate(boxes):
        x = i
        z = count + i
        y = 2 * count + i
        room = room_for(box)
        net = net_sale(box, settings)
        every_box.append((x, 1.0))
        every_box.append((z, 1.0))

        upper[x] = room
        cost[x] = box.unit_cost
        profit[x] = net - box.unit_cost
        add_rule([(x, 1.0), (z, 1.0)], must.get(box.name, 0), room)
        if box.bulk_cost is None:
            continue
        upper[z] = room
        upper[y] = 1
        cost[z] = box.bulk_cost
        profit[z] = net - box.bulk_cost
        add_rule([(z, 1.0), (y, -box.bulk_boxes)], 0.0, np.inf)
        add_rule([(z, 1.0), (y, -settings.boxes)], -np.inf, 0.0)
        add_rule([(x, 1.0), (y, settings.boxes)], -np.inf, settings.boxes)

    add_rule(every_box, settings.boxes, settings.boxes)
    rows.append(profit - settings.min_return * cost)
    lows.append((1.0 + settings.min_return) * settings.shipping)
    highs.append(np.inf)

    result = milp(
        c=-profit,
        constraints=LinearConstraint(np.array(rows), lows, highs),
        integrality=np.ones(size),
        bounds=Bounds(np.zeros(size), upper),
    )
    if result.status == 2:  # infeasible
        return None
    if not result.success:
        raise RuntimeError(result.message)

    amounts = np.round(result.x).astype(int)
    picks = []
    for i, box in enumerate(boxes):
        singles = int(amounts[i])
        bulk = int(amounts[count + i])
        if singles + bulk > 0:
            picks.append(Pick(box=box, quantity=singles + bulk, used_bulk=bulk > 0))
    return picks


def totals(picks, settings):
    """(money spent, profit) for the whole order, shipping included."""
    spend = settings.shipping
    profit = -settings.shipping
    for pick in picks:
        net = net_sale(pick.box, settings)
        spend += pick.quantity * pick.cost_each
        profit += pick.quantity * (net - pick.cost_each)
    return spend, profit


def report(picks, settings):
    if picks is None:
        return f"No {settings.boxes}-box order meets every rule."
    ship_each = settings.shipping / settings.boxes
    lines = []
    lines.append("| Buy | Box | Cost each with shipping | Sells at | Profit each |")
    lines.append("|---|---|---|---|---|")
    for pick in picks:
        landed = pick.cost_each + ship_each
        each = net_sale(pick.box, settings) - landed
        note = ""
        if pick.used_bulk:
            note = " (bulk price)"
        price = pick.box.market_price
        lines.append(f"| {pick.quantity} | {pick.box.name}{note} | ${landed:.2f} | ${price:.2f} | ${each:.2f} |")
    spend, profit = totals(picks, settings)
    share = profit / spend * 100
    lines.append("")
    lines.append(f"Total: {settings.boxes} boxes, spend ${spend:.2f}, profit ${profit:.2f}, return {share:.1f}%")
    return "\n".join(lines)


def read_must(texts):
    must = {}
    for text in texts:
        name, amount = text.rsplit("=", 1)
        must[name.strip()] = int(amount)
    return must


def main():
    parser = argparse.ArgumentParser(description="Pick the best boxes for one wholesale order.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--boxes", type=int, default=Settings.boxes)
    parser.add_argument("--shipping", type=float, default=Settings.shipping)
    parser.add_argument("--must", action="append", default=[], help='a box to include, "name=count"')
    args = parser.parse_args()
    settings = Settings(boxes=args.boxes, shipping=args.shipping)
    boxes = read_boxes(args.data)
    must = read_must(args.must)
    picks = solve(boxes, settings, must)
    print(report(picks, settings))


if __name__ == "__main__":
    main()
