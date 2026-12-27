"""One token's order book, rebuilt event by event, with a check that it is still whole.

A book can be rebuilt from a full snapshot plus every change after it. Changes carry a number
(`epoch`, `seq`); when a number is missing, an update was lost and the book is wrong from
there until the next snapshot. `Book.trusted` says which of the two states you are in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

import pandas as pd

Levels = dict[Decimal, Decimal]  # price -> shares resting at that price


def events_for(snaps: pd.DataFrame, changes: pd.DataFrame, asset: str) -> pd.DataFrame:
    """Everything recorded about one token, in the order it arrived.

    `kind` is 0 for a snapshot and 1 for a change; at the same instant the snapshot goes
    first. Changes before the token's first snapshot are left out: nothing can be rebuilt
    from them.
    """
    s = snaps[snaps["asset_id"] == asset]
    if s.empty:
        raise ValueError(f"no snapshot of token {asset} in these files")
    c = changes[
        (changes["asset_id"] == asset)
        & (changes["ts_recv"] >= s["ts_recv"].min())
        & changes["price"].notna()
    ]
    both = pd.concat([s.assign(kind=0), c.assign(kind=1)])
    return both.sort_values(["ts_recv", "kind", "seq"], kind="stable").reset_index(drop=True)


@dataclass
class Book:
    """The book of one token while its events are applied one by one."""

    bids: Levels = field(default_factory=dict)
    asks: Levels = field(default_factory=dict)
    cursor: tuple[str, int] | None = None  # (epoch, seq) of the last change applied
    trusted: bool = False  # is the book we hold complete right now?
    holes: int = 0  # breaks in the numbering met so far

    def breaks(self, row) -> bool:
        """Would this event show that updates went missing before it? Changes nothing."""
        if row.kind == 0:
            return False
        if pd.isna(row.seq):
            return True
        if not self.cursor:
            return False
        if row.epoch != self.cursor[0]:
            return True
        return int(row.seq) > self.cursor[1] + 1

    def apply(self, row) -> dict | None:
        """Apply one event. Returns the hole it opened, if it opened one."""
        if row.kind == 0:  # a full snapshot replaces the book and makes it whole again
            numbered = not pd.isna(row.seq)
            if self.cursor and numbered and row.epoch == self.cursor[0]:
                if row.seq < self.cursor[1]:
                    return None  # older than the book we hold
            self.bids = {Decimal(lv["price"]): Decimal(lv["size"]) for lv in row.bids}
            self.asks = {Decimal(lv["price"]): Decimal(lv["size"]) for lv in row.asks}
            self.bids = {p: s for p, s in self.bids.items() if s > 0}
            self.asks = {p: s for p, s in self.asks.items() if s > 0}
            self.cursor = (row.epoch, int(row.seq)) if numbered else None
            self.trusted = True
            return None
        hole = None
        if pd.isna(row.seq):  # a change without a number cannot be checked: do not trust it
            if self.trusted:
                self.holes += 1
                hole = {"time": row.ts_recv, "kind": "unnumbered", "expected": None, "got": None}
            self.trusted, self.cursor = False, None
            self._set(row)
            return hole
        seq = int(row.seq)
        if self.cursor and row.epoch == self.cursor[0] and seq <= self.cursor[1]:
            return None  # already in the book
        if self.cursor and (row.epoch != self.cursor[0] or seq != self.cursor[1] + 1):
            if self.trusted:  # count a break once; the book stays wrong until a snapshot
                self.holes += 1
                same = row.epoch == self.cursor[0]
                hole = {
                    "time": row.ts_recv,
                    "kind": "gap" if same else "epoch_change",
                    "expected": self.cursor[1] + 1 if same else None,
                    "got": seq,
                }
            self.trusted = False
        self.cursor = (row.epoch, seq)
        self._set(row)
        return hole

    def _set(self, row) -> None:
        side = self.bids if row.side == "BUY" else self.asks
        if Decimal(row.size) == 0:  # a change sets the size at one price; 0 removes it
            side.pop(Decimal(row.price), None)
        else:
            side[Decimal(row.price)] = Decimal(row.size)

    # --- reading the book ----------------------------------------------------------------

    @property
    def best_bid(self) -> Decimal | None:
        return max(self.bids) if self.bids else None

    @property
    def best_ask(self) -> Decimal | None:
        return min(self.asks) if self.asks else None

    @property
    def mid(self) -> Decimal | None:
        """Halfway between the best bid and the best ask; None when a side is empty."""
        if not self.bids or not self.asks:
            return None
        return (self.best_bid + self.best_ask) / 2

    @property
    def spread(self) -> Decimal | None:
        if not self.bids or not self.asks:
            return None
        return self.best_ask - self.best_bid

    def bid_levels(self, n: int | None = None) -> list[tuple[Decimal, Decimal]]:
        """(price, shares) of the bids, best first."""
        return sorted(self.bids.items(), reverse=True)[:n]

    def ask_levels(self, n: int | None = None) -> list[tuple[Decimal, Decimal]]:
        """(price, shares) of the asks, best first."""
        return sorted(self.asks.items())[:n]

    def depth(self, side: str, within: Decimal | str | None = None) -> Decimal:
        """Shares resting on one side ("BUY" = bids, "SELL" = asks).

        `within`: only the levels at most this far from the best price of that side.
        """
        levels = self.bids if side == "BUY" else self.asks
        if not levels:
            return Decimal(0)
        if within is None:
            return sum(levels.values(), Decimal(0))
        best = max(levels) if side == "BUY" else min(levels)
        w = Decimal(str(within))
        return sum((s for p, s in levels.items() if abs(p - best) <= w), Decimal(0))


def numbering_holes(snaps: pd.DataFrame, changes: pd.DataFrame, asset: str) -> pd.DataFrame:
    """Where the numbering of one token breaks, found from the rows themselves.

    One row per break: when it was noticed, the number that should have come, the number
    that came, and when the next snapshot repaired the book (NaT: not within these files).
    Between `time` and `repaired` the rebuilt book may be wrong and must not be traded on.
    """
    book, found = Book(), []
    for row in events_for(snaps, changes, asset).itertuples():
        if row.kind == 0 and found and found[-1]["repaired"] is pd.NaT and not book.trusted:
            found[-1]["repaired"] = row.ts_recv
        hole = book.apply(row)
        if hole:
            found.append({**hole, "repaired": pd.NaT})
    return pd.DataFrame(found, columns=["time", "kind", "expected", "got", "repaired"])


def book_at(snaps: pd.DataFrame, changes: pd.DataFrame, asset: str, when) -> Book:
    """The book of `asset` as it stood at `when` (a timestamp or a string pandas can read)."""
    t = pd.Timestamp(when)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    book = Book()
    for row in events_for(snaps, changes, asset).itertuples():
        if row.ts_recv > t:
            break
        book.apply(row)
    return book
