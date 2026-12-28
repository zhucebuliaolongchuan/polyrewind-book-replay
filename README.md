# bookreplay

Rebuild a recorded Polymarket order book in Python and backtest against it, with the holes in
the recording treated as holes.

Most order book backtests go wrong before the strategy runs. They price an order at the best
price although only a few shares rest there, or they keep trading on a book that silently lost
an update. `bookreplay` is a small library (pandas and pyarrow, nothing else) that does the
boring part carefully:

- rebuilds the book of one token from snapshots and numbered changes,
- finds every break in the numbering and stops trusting the book until the next snapshot,
- fills your orders against the recorded levels, one price at a time, after a delay you set,
- never fills an order that reached a broken book, and tells you which ones those were.

```
pip install git+https://github.com/zhucebuliaolongchuan/polyrewind-book-replay
bookreplay teach demo          # a small made-up recording, to try things offline
bookreplay holes demo
bookreplay run demo --fee-rate 0.05 --fills
```

```
                         time  order_id side     shares    price      fee liquidity
2026-12-20 15:00:00.150+00:00         1  BUY 100.000000 0.512000 1.248800     taker
2026-12-20 15:01:01.150+00:00         2 SELL 100.000000 0.510000 1.249500     taker
...
book whole for 165.0 s, not whole for 5.0 s, holes in the numbering: 1
orders: 4 filled
result on shares sold, before fees: -1.200000
```

## Your own strategy

```python
from decimal import Decimal
import bookreplay as br

class BuyStrength(br.Strategy):
    def on_start(self, bt):
        self.seen = []

    def on_book(self, bt):                      # after every event, while the book is whole
        bid, ask = bt.book.best_bid, bt.book.best_ask
        if bid is None or ask is None:
            return
        self.seen = [(t, p) for t, p in self.seen if (bt.now - t).total_seconds() <= 30]
        self.seen.append((bt.now, bid))
        if bt.open_orders:
            return
        if bt.position == 0 and bid - self.seen[0][1] >= Decimal("0.02"):
            bt.buy(50, limit=ask)               # take what is offered up to this price
        elif bt.position > 0:
            bt.sell(bt.position, limit=bt.avg_cost + Decimal("0.01"), rest=True)

snaps, changes, _ = br.load("demo")
result = br.Backtest(snaps, changes, latency_ms=150, fee_rate="0.05").run(BuyStrength())
print(result.summary())
result.fills, result.orders, result.holes       # pandas DataFrames
```

The full example is `examples/first_backtest.py`.

What a strategy can use:

| | |
|---|---|
| `bt.book` | `best_bid`, `best_ask`, `mid`, `spread`, `bid_levels(n)`, `ask_levels(n)`, `depth(side, within)`, `bids`, `asks` |
| `bt.buy(shares, limit=None, rest=False)` | no limit: a market order. With a limit: fill up to that price and cancel the rest. `rest=True`: the rest stays in the book at the limit |
| `bt.sell(...)` | the same, for shares you hold |
| `bt.cancel(order)` | takes effect one delay later |
| `bt.position`, `bt.avg_cost`, `bt.cash`, `bt.open_orders`, `bt.now` | where you stand |
| `on_fill`, `on_order`, `on_gap`, `on_start`, `on_end` | callbacks besides `on_book` |

Prices and sizes are `Decimal` (or `str`/`int`); floats are refused, because money sums must be
exact.

## How orders are filled

All rules lean to the careful side. A fill is an estimate against a recorded book, never proof
that a real order would have filled.

1. An order reaches the book `latency_ms` after it was sent and fills against the book as it
   stood then, best price first. What the book cannot fill is not filled and not priced.
2. **Holes.** A change whose number does not follow the last one means an update was lost
   before it. From there until the next snapshot the book is not whole. An order that reaches
   the book in that time gets the status `unknown`: it is not filled and not moved to a later
   time. Orders resting in the book when a hole opens become `unknown` as well. The strategy
   is not called while the book is broken (`on_gap` tells it). `result.unknown` lists these
   orders; they are in no money figure.
3. A resting order fills only when the other side's recorded prices cross it, at its own
   price, and only against shares it has not already used. There is no queue model: an order
   never fills because trades happened at its price. This under-counts fills on purpose.
4. Your orders do not change the recorded book. Sizes that are large against the book's depth
   are flattered.
5. Sells are capped at the shares held. To bet against an outcome, buy the other token.
6. Fees: `shares x rate x price x (1 - price)` for orders that take, with the rate of your
   market; the default is 0, so set it.

The result keeps three money figures apart: the result on the shares sold (average cost),
the fees, and cash in minus cash out. Shares still held at the end are reported with a mark at
the last mid price, which is a mark and not money.

## The data

`bookreplay` reads two Parquet files for one hour:

| file | columns used |
|---|---|
| `book_snapshots.parquet` | `asset_id`, `ts_recv`, `epoch`, `seq`, `bids`, `asks` (lists of `price`, `size`) |
| `book_changes.parquet` | `asset_id`, `ts_recv`, `epoch`, `seq`, `side` (`BUY`/`SELL`), `price`, `size` |

A change sets the size resting at one price; size 0 removes the level. `epoch` and `seq` are
the exchange's own numbering of updates.

This is the layout [PolyRewind](https://polyrewind.com) publishes. A free sample hour of both
files can be downloaded there without an account:
[polyrewind.com/data#samples](https://polyrewind.com/data#samples). Save the two files in one
folder under the names above and point `bookreplay` at it. Every market's coverage, hour by
hour, is at [polyrewind.com/coverage](https://polyrewind.com/coverage); the column reference is
in the [docs](https://polyrewind.com/docs). Your own recording works too, as long as it has
these columns.

A busy hour holds tens of millions of rows. Read one token only:

```python
snaps, changes, _ = br.load("hour", asset="<asset_id>")
```

`bookreplay tokens <folder>` lists the tokens of a folder, busiest first.

## Commands

```
bookreplay teach  [folder]                  write the made-up teaching recording
bookreplay tokens [folder]                  tokens that can be replayed
bookreplay holes  [folder] [--token ID]     breaks in the numbering, and when they were repaired
bookreplay book   [folder] --at TIME        the book at one moment
bookreplay run    [folder] [--strategy imbalance|quote] [--shares N] [--latency-ms N]
                           [--fee-rate R] [--fills]
```

## Development

```
pip install -e ".[dev]"
pytest -q
ruff check . && ruff format --check .
```

The tests run on small made-up recordings with known answers: partial fills, an order on its
way into a hole, resting orders, cancels, average cost.

## Limits, said plainly

One token per run. No queue position, no market impact, no trades feed. It models taker fills
well and resting fills cautiously. It makes no claim about profit, and neither do the example
strategies: they exist to show the API.

MIT licence. Not affiliated with Polymarket.
