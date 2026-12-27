"""Small example strategies. They show how to write one; none of them is meant to make money."""

from __future__ import annotations

from decimal import Decimal

import pandas as pd

from .engine import Backtest, Fill, Strategy


class Imbalance(Strategy):
    """Buy when the best bid holds `lean` times the shares of the best ask; sell `hold_s` later.

    A teaching rule: it gives the engine something to fill. One position at a time, market
    orders both ways. If its sell meets a hole and cannot be judged, the shares are still
    held, and it sells again once the book is whole.
    """

    def __init__(self, shares=100, lean=4, hold_s=60):
        self.shares, self.lean = Decimal(str(shares)), Decimal(str(lean))
        self.hold = pd.Timedelta(seconds=hold_s)
        self.exit_at: pd.Timestamp | None = None
        self.signals = 0

    def on_book(self, bt: Backtest) -> None:
        if bt.open_orders:
            return
        if bt.position > 0:
            if self.exit_at is not None and bt.now >= self.exit_at:
                bt.sell(bt.position, tag="exit")
            return
        book = bt.book
        if (
            book.bids
            and book.asks
            and book.bids[book.best_bid] > self.lean * book.asks[book.best_ask]
        ):
            bt.buy(self.shares, tag="entry")
            self.signals += 1

    def on_fill(self, bt: Backtest, fill: Fill) -> None:
        if fill.side == "BUY":
            self.exit_at = fill.time + self.hold


class Quote(Strategy):
    """Rest a buy `edge` below the mid price; once filled, rest a sell `edge` above the cost.

    Shows resting orders: they fill only when the other side's prices cross them. Orders are
    re-priced when the mid moves by more than `edge`.
    """

    def __init__(self, shares=50, edge="0.01"):
        self.shares, self.edge = Decimal(str(shares)), Decimal(str(edge))

    def on_book(self, bt: Backtest) -> None:
        mid = bt.book.mid
        if mid is None:
            return
        resting = [o for o in bt.open_orders]
        if bt.position == 0:
            want = (mid - self.edge).quantize(Decimal("0.01"))
            if not resting and want > 0:
                bt.buy(self.shares, limit=want, rest=True, tag="bid")
            elif (
                resting
                and resting[0].status == "resting"
                and abs(resting[0].limit - want) > self.edge
            ):
                bt.cancel(resting[0])
        elif not resting:
            ask = (bt.avg_cost + self.edge).quantize(Decimal("0.01"))
            bt.sell(bt.position, limit=min(ask, Decimal("0.99")), rest=True, tag="ask")
