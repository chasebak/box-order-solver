# Box order solver

[![CI](https://github.com/chasebak/box-order-solver/actions/workflows/ci.yml/badge.svg)](https://github.com/chasebak/box-order-solver/actions/workflows/ci.yml)

A supplier ships 12 boxes for one flat shipping bill. Which 12 should a small shop buy?

This solves it exactly as a mixed-integer linear program (SciPy, HiGHS). **Every product and price here is made up.** I use the same kind of model for
wholesale orders in my own card business.

```
$ python solver.py
| Buy | Box | Cost each with shipping | Sells at | Profit each |
|---|---|---|---|---|
| 5 | Ember Dragons (bulk price) | $60.67 | $96.00 | $22.55 |
| 3 | Midnight Circuit (bulk price) | $70.17 | $112.00 | $26.97 |
| 2 | Clockwork City (bulk price) | $89.17 | $139.00 | $31.46 |
| 2 | Starlight Festival | $109.17 | $168.00 | $36.69 |

Total: 12 boxes, spend $910.50, profit $330.00, return 36.2%
```

## The rules it follows

- The order has exactly the number of boxes that fit the shipping bill.
- A bulk price counts only when enough boxes of that product are bought.
- Slow sellers get a low limit, and boxes already on the shelf count against it.
- Boxes you insist on (`--must "Frost Voyage=1"`) are always included.
- The whole order must return at least 8% after selling fees and shipping. If no order does, it says so.

The full math is at the top of [`solver.py`](solver.py).

## How I know it is right

The tests compare the solver with a separate full search of every possible order on 60 random small problems. The best profit matches each time,
including the problems where no order is good enough.

## Run it

```bash
pip install -r requirements.txt
python solver.py --boxes 12 --shipping 50
python -m pytest -q
```

To use your own numbers, edit [`data/boxes.csv`](data/boxes.csv).

**Limits:** it treats selling prices as known, and the hold limits are a simple rule from weekly sales. My larger project,
[milo](https://github.com/chasebak/milo), handles uncertain demand.

Built by directing Claude Code agents. MIT license.
