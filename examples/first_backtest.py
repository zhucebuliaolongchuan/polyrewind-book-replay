"""A first backtest, start to finish, on the made-up teaching recording.

    python examples/first_backtest.py [folder with book_snapshots.parquet and book_changes.parquet]

Without a folder it writes the teaching files to a temporary one and runs on those.
"""

import sys
import tempfile
from decimal import Decimal

import bookreplay as br
from bookreplay import teaching


class BuyStrength(br.Strategy):
    """Buy 50 shares when the best bid is 2 cents or more above its level 30 s ago, then rest
    a sell 1 cent above cost. A toy: it shows the API, not a way to make money."""

    def on_start(self, bt):
        self.seen = []  # (time, best bid)

    def on_book(self, bt):
        bid, ask = bt.book.best_bid, bt.book.best_ask
        if bid is None or ask is None:
            return
        self.seen = [(when, p) for when, p in self.seen if (bt.now - when).total_seconds() <= 30]
        self.seen.append((bt.now, bid))
        if bt.open_orders:
            return
        if bt.position == 0 and bid - self.seen[0][1] >= Decimal("0.02"):
            bt.buy(50, limit=ask)  # take what is offered at this price, cancel the rest
        elif bt.position > 0:
            bt.sell(bt.position, limit=bt.avg_cost + Decimal("0.01"), rest=True)

    def on_order(self, bt, order):
        if order.status == "unknown":
            print(f"  {bt.now}: order {order.id} cannot be judged: {order.reason}")

    def on_gap(self, bt, hole):
        print(f"  {hole['time']}: the numbering broke ({hole['kind']}); sitting out")


def main(folder: str | None) -> None:
    if folder is None:
        folder = tempfile.mkdtemp()
        teaching.write(folder)
    snaps, changes, _ = br.load(folder)
    print(br.tokens(snaps, changes).head().to_string(index=False), "\n")
    result = br.Backtest(snaps, changes, latency_ms=150, fee_rate="0.05").run(BuyStrength())
    if len(result.fills):
        print(result.fills.to_string(index=False), "\n")
    print(result.summary())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
