"""An event-driven backtest against a recorded order book.

    bt = Backtest(snaps, changes, latency_ms=150, fee_rate="0.05")
    result = bt.run(my_strategy)

The engine walks one token's events in the order they were recorded. After each one, while
the book is whole, it calls the strategy, which reads `bt.book` and may send orders. An order
reaches the book `latency_ms` after it was sent and is filled against the book as it stood
then, level by level.

What a fill here is: an estimate against a recorded book. The rules, all on the careful side:

* An order that reaches a book with a hole in it (a lost update since the last snapshot) is
  neither filled nor moved to a later time. Its status is `unknown`.
* Orders that rest in the book when a hole opens become `unknown` from that moment: nobody
  can say whether they traded.
* A resting order fills only when the other side's recorded prices cross it, at its own
  price, and only against shares it has not used before. There is no queue model: an order
  never fills because trades happened at its price.
* Your orders do not change the recorded book. Sizes that are large against the book's
  depth are therefore flattered.
* Sells are capped at the shares held: a token cannot be sold short here.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from decimal import Decimal

import pandas as pd

from .book import Book, events_for
from .data import pick_asset

_MICRO = Decimal("0.000001")
ZERO = Decimal(0)


def _d(x) -> Decimal:
    if isinstance(x, float):
        raise TypeError("pass prices and sizes as str, int or Decimal, not float")
    return x if isinstance(x, Decimal) else Decimal(str(x))


def _q(x: Decimal | None) -> Decimal | None:
    return None if x is None else x.quantize(_MICRO)


@dataclass
class Order:
    """One order of the strategy, from the moment it was sent to its final status."""

    id: int
    side: str  # "BUY" or "SELL"
    shares: Decimal
    limit: Decimal | None  # worst price accepted; None = any price (a market order)
    rest: bool  # True: what does not fill on arrival rests in the book at `limit`
    sent: pd.Timestamp
    arrives: pd.Timestamp
    tag: str = ""
    filled: Decimal = ZERO
    cost: Decimal = ZERO  # paid (buy) or received (sell) for the filled part, before fees
    fee: Decimal = ZERO
    # sent -> resting -> filled | partly_filled | unfilled | cancelled | unknown | rejected
    status: str = "sent"
    reason: str = ""
    _used: dict = field(default_factory=dict, repr=False)  # price -> shares already taken

    @property
    def remaining(self) -> Decimal:
        return self.shares - self.filled

    @property
    def avg_price(self) -> Decimal | None:
        return self.cost / self.filled if self.filled else None

    @property
    def open(self) -> bool:
        return self.status in ("sent", "resting")


@dataclass(frozen=True)
class Fill:
    time: pd.Timestamp
    order_id: int
    side: str
    shares: Decimal
    price: Decimal  # average over the levels this fill took
    fee: Decimal
    liquidity: str  # "taker": it took resting shares; "maker": it was resting and got crossed


class Strategy:
    """Subclass this and override what you need. `bt` is the running Backtest."""

    def on_start(self, bt: Backtest) -> None: ...

    def on_book(self, bt: Backtest) -> None:
        """After every event, while the book is whole."""

    def on_fill(self, bt: Backtest, fill: Fill) -> None: ...

    def on_order(self, bt: Backtest, order: Order) -> None:
        """An order reached a final status (filled, cancelled, unknown, ...)."""

    def on_gap(self, bt: Backtest, hole: dict) -> None:
        """The numbering broke: the book is not whole until the next snapshot."""

    def on_end(self, bt: Backtest) -> None: ...


class _Function(Strategy):
    def __init__(self, fn):
        self.fn = fn

    def on_book(self, bt):
        self.fn(bt)


class Backtest:
    """Replays one token and lets a strategy trade against it.

    `fee_rate`: taker fee as Polymarket charges it, shares x rate x price x (1 - price);
    look up your market's rate. `maker_fee_rate`: the same for fills of resting orders.
    `trade_untrusted=True` switches the hole rules off, to see what they protect from.
    """

    def __init__(
        self,
        snaps: pd.DataFrame,
        changes: pd.DataFrame,
        asset: str | None = None,
        *,
        latency_ms: int = 150,
        fee_rate: str | int | Decimal = 0,
        maker_fee_rate: str | int | Decimal = 0,
        trade_untrusted: bool = False,
    ):
        self.asset = asset or pick_asset(snaps, changes)
        self._events = events_for(snaps, changes, self.asset)
        self.latency = pd.Timedelta(milliseconds=latency_ms)
        self.fee_rate, self.maker_fee_rate = _d(fee_rate), _d(maker_fee_rate)
        self.trade_untrusted = trade_untrusted
        self.book = Book()
        self.now: pd.Timestamp | None = None
        self.position = ZERO
        self.cash = ZERO  # money in minus money out, fees included
        self.avg_cost = ZERO  # average price paid for the shares held
        self.realized = ZERO  # result of the shares sold, before fees
        self.fees = ZERO
        self.orders: list[Order] = []
        self.fills: list[Fill] = []
        self.holes: list[dict] = []
        self._due: list[tuple] = []  # heap of (time, n, "order" | "cancel", order)
        self._resting: list[Order] = []
        self._n = 0
        self._strategy: Strategy = Strategy()

    # --- what a strategy may do --------------------------------------------------------------

    @property
    def trusted(self) -> bool:
        return self.book.trusted

    @property
    def open_orders(self) -> list[Order]:
        return [o for o in self.orders if o.open]

    def buy(self, shares, limit=None, *, rest: bool = False, tag: str = "") -> Order:
        """Send a buy. No `limit`: take whatever is offered. `rest=True` needs a limit."""
        return self._send("BUY", shares, limit, rest, tag)

    def sell(self, shares, limit=None, *, rest: bool = False, tag: str = "") -> Order:
        """Send a sell of shares held. No `limit`: hit whatever is bid."""
        return self._send("SELL", shares, limit, rest, tag)

    def cancel(self, order: Order) -> None:
        """Ask to cancel; it takes effect one latency later, if the order still rests then."""
        if order.open:
            self._push(self.now + self.latency, "cancel", order)

    def _send(self, side, shares, limit, rest, tag) -> Order:
        if self.now is None:
            raise RuntimeError("orders can only be sent while the backtest runs")
        n = _d(shares)
        if n <= 0:
            raise ValueError("shares must be positive")
        lim = None if limit is None else _d(limit)
        if rest and lim is None:
            raise ValueError("a resting order needs a limit price")
        o = Order(len(self.orders) + 1, side, n, lim, rest, self.now, self.now + self.latency, tag)
        self.orders.append(o)
        self._push(o.arrives, "order", o)
        return o

    def _push(self, when, kind, order) -> None:
        self._n += 1
        heapq.heappush(self._due, (when, self._n, kind, order))

    # --- the loop ----------------------------------------------------------------------------

    def run(self, strategy) -> Result:
        """Run `strategy` (a Strategy, or a plain function called like `on_book`)."""
        s = strategy if isinstance(strategy, Strategy) else _Function(strategy)
        self._strategy = s
        first = last = None
        whole_for = broken_for = pd.Timedelta(0)
        started = False
        for row in self._events.itertuples():
            now = row.ts_recv
            if last is not None:
                if self.book.trusted:
                    whole_for += now - last
                else:
                    broken_for += now - last
            first, last = (now if first is None else first), now
            self.now = now
            if not started:
                s.on_start(self)
                started = True
            # 1. This event may be the one that shows a hole: updates went missing before it.
            #    So look at its number before filling anything that is due by now.
            whole = (self.book.trusted and not self.book.breaks(row)) or self.trade_untrusted
            self._arrivals(now, whole)
            # 2. Bring the book up to date.
            hole = self.book.apply(row)
            if hole:
                self.holes.append({**hole, "repaired": pd.NaT})
                if not self.trade_untrusted:
                    for o in self._resting:
                        self._close(o, "unknown", "the book lost updates while the order rested")
                    self._resting = []
                s.on_gap(self, hole)
            elif row.kind == 0 and self.holes and self.holes[-1]["repaired"] is pd.NaT:
                self.holes[-1]["repaired"] = now
            # 3. Resting orders against the new book, then the strategy.
            if self.book.trusted or self.trade_untrusted:
                self._cross(now)
                s.on_book(self)
        s.on_end(self)
        for o in self.orders:
            if o.status == "sent":
                o.reason = "the recording ended before it reached the book"
            elif o.status == "resting":
                o.reason = "still resting when the recording ended"
        return Result(self, first, last, whole_for, broken_for)

    def _arrivals(self, now, whole: bool) -> None:
        while self._due and self._due[0][0] <= now:
            when, _, kind, o = heapq.heappop(self._due)
            if kind == "cancel":
                if o.status == "resting":
                    self._resting.remove(o)
                    self._close(o, "cancelled" if not o.filled else "partly_filled", "cancelled")
                continue
            if not whole:
                self._close(o, "unknown", "it reached a book with a hole in it")
                continue
            if o.side == "SELL":
                spoken_for = sum((r.remaining for r in self._resting if r.side == "SELL"), ZERO)
                can = self.position - spoken_for
                if can <= 0:
                    self._close(o, "rejected", "no shares to sell")
                    continue
                if can < o.shares:
                    o.shares, o.reason = can, "cut to the shares held"
            levels = self.book.asks if o.side == "BUY" else self.book.bids
            self._take(o, levels, when)
            if o.remaining == 0:
                self._close(o, "filled")
            elif o.rest:
                o.status = "resting"
                self._resting.append(o)
            else:
                self._close(o, "partly_filled" if o.filled else "unfilled", o.reason)

    def _take(self, o: Order, levels, when) -> None:
        """Fill what the opposite side offers within the limit, best price first."""
        got = cost = fee = ZERO
        for price in sorted(levels, reverse=(o.side == "SELL")):
            if got >= o.remaining:
                break
            if o.limit is not None and (price > o.limit if o.side == "BUY" else price < o.limit):
                break
            n = min(o.remaining - got, levels[price])
            got, cost = got + n, cost + n * price
            fee += n * self.fee_rate * price * (1 - price)
            o._used[price] = n  # these shares are spent: a resting remainder can't take them again
        if got:
            self._fill(o, when, got, cost, fee, "taker")

    def _cross(self, now) -> None:
        """A resting order fills when the other side's prices cross it, at its own price."""
        done = []
        for o in self._resting:
            levels = self.book.asks if o.side == "BUY" else self.book.bids
            for p in list(o._used):  # a level that shrank or went was used up by others
                if p not in levels:
                    del o._used[p]
                elif levels[p] < o._used[p]:
                    o._used[p] = levels[p]
            got = ZERO
            for price in sorted(levels, reverse=(o.side == "SELL")):
                if price > o.limit if o.side == "BUY" else price < o.limit:
                    break
                n = min(o.remaining - got, levels[price] - o._used.get(price, ZERO))
                if n > 0:
                    got += n
                    o._used[price] = o._used.get(price, ZERO) + n
                if got >= o.remaining:
                    break
            if got:
                fee = got * self.maker_fee_rate * o.limit * (1 - o.limit)
                self._fill(o, now, got, got * o.limit, fee, "maker")
                if o.remaining == 0:
                    done.append(o)
        for o in done:
            self._resting.remove(o)
            self._close(o, "filled")

    def _fill(self, o: Order, when, shares, cost, fee, liquidity) -> None:
        o.filled, o.cost, o.fee = o.filled + shares, o.cost + cost, o.fee + fee
        price = cost / shares
        if o.side == "BUY":
            total = self.avg_cost * self.position + cost
            self.position += shares
            self.avg_cost = total / self.position
            self.cash -= cost + fee
        else:
            self.realized += (price - self.avg_cost) * shares
            self.position -= shares
            if self.position == 0:
                self.avg_cost = ZERO
            self.cash += cost - fee
        self.fees += fee
        f = Fill(when, o.id, o.side, shares, price, fee, liquidity)
        self.fills.append(f)
        self._strategy.on_fill(self, f)

    def _close(self, o: Order, status: str, reason: str = "") -> None:
        o.status, o.reason = status, reason or o.reason
        self._strategy.on_order(self, o)


FILL_COLUMNS = ["time", "order_id", "side", "shares", "price", "fee", "liquidity"]
ORDER_COLUMNS = [
    "id", "side", "shares", "limit", "rest", "sent", "arrives", "filled", "avg_price", "fee",
    "status", "reason", "tag",
]  # fmt: skip


class Result:
    """What a run produced. Tables are pandas DataFrames; money is exact (Decimal)."""

    def __init__(self, bt: Backtest, first, last, whole_for, broken_for):
        self.asset = bt.asset
        self.fills = pd.DataFrame(
            [(f.time, f.order_id, f.side, _q(f.shares), _q(f.price), _q(f.fee), f.liquidity)
             for f in bt.fills],
            columns=FILL_COLUMNS,
        )  # fmt: skip
        self.orders = pd.DataFrame(
            [(o.id, o.side, _q(o.shares), _q(o.limit), o.rest, o.sent, o.arrives, _q(o.filled),
              _q(o.avg_price), _q(o.fee), o.status, o.reason, o.tag) for o in bt.orders],
            columns=ORDER_COLUMNS,
        )  # fmt: skip
        self.holes = pd.DataFrame(bt.holes, columns=["time", "kind", "expected", "got", "repaired"])
        self.position = bt.position  # shares still held
        self.avg_cost = _q(bt.avg_cost)
        self.cash = _q(bt.cash)  # money in minus money out, after fees
        self.fees = _q(bt.fees)
        self.realized = _q(bt.realized)  # on the shares sold, before fees
        self.last_mid = _q(bt.book.mid) if bt.book.trusted else None
        self.first_event, self.last_event = first, last
        self.whole_seconds = whole_for.total_seconds()
        self.broken_seconds = broken_for.total_seconds()
        self.events = len(bt._events)

    @property
    def unknown(self) -> pd.DataFrame:
        """Orders nobody can judge: they met a hole. Not in any money figure."""
        return self.orders[self.orders["status"] == "unknown"]

    @property
    def open_value(self) -> Decimal | None:
        """Shares still held, at the last mid price. A mark, not money; None without a mid."""
        if self.position == 0:
            return Decimal(0)
        return None if self.last_mid is None else _q(self.position * self.last_mid)

    def summary(self) -> str:
        o = self.orders["status"].value_counts().to_dict()
        lines = [
            f"token {self.asset}",
            f"recording: {self.first_event} to {self.last_event}, {self.events:,} events",
            f"book whole for {self.whole_seconds:,.1f} s, not whole for "
            f"{self.broken_seconds:,.1f} s, holes in the numbering: {len(self.holes)}",
            "orders: " + (", ".join(f"{n} {s}" for s, n in sorted(o.items())) or "none"),
            f"fills: {len(self.fills)}",
            f"result on shares sold, before fees: {self.realized}",
            f"fees: {self.fees}",
            f"cash in minus cash out, after fees: {self.cash}",
            f"shares still held: {_q(self.position)}"
            + (f" (average cost {self.avg_cost})" if self.position else ""),
        ]
        if self.position:
            mark = (
                "unknown: no whole book at the end"
                if self.open_value is None
                else (
                    f"{self.open_value} at the last mid price {self.last_mid}, a mark and not money"
                )
            )
            lines.append(f"those shares: {mark}")
        if len(self.unknown):
            lines.append(
                f"{len(self.unknown)} order(s) met a hole and could not be judged; "
                "they are in no figure above"
            )
        return "\n".join(lines)
