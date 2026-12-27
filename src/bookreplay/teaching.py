"""A tiny, made-up order book recording, in the layout of the PolyRewind files.

    bookreplay teach [folder]

writes `book_snapshots.parquet`, `book_changes.parquet` and `data_quality.parquet` with the
same columns and types as the real downloads, so every example runs offline, in a second,
with a known answer. Nothing in these files happened on any market: one invented market,
three minutes, about thirty rows. The story they hold:

1. 15:00:00 a snapshot of the YES token: 40 shares offered at 0.50, 60 at 0.52, a heavy bid.
2. 0.3 s later 30 of the 40 shares at 0.50 are gone. An order that arrives within 150 ms
   still buys 100 at 0.512 on average; one that needs 500 ms pays 0.527. Then the book
   drifts up.
3. 15:01:30 one update is missing: the numbering jumps from 108 to 110. From here the book
   cannot be trusted. A very tempting book follows; a careful backtest must not trade on it.
4. 15:01:35 a fresh snapshot repairs the book.

The hole is in `data_quality.parquet` as well, the way a recorder logs its own gaps.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

UTC = timezone.utc

T0 = datetime(2026, 12, 20, 15, 0, 0, tzinfo=UTC)
MARKET = "0x" + "7e" * 32  # not a real condition id
YES, NO = "1001", "1002"  # not real token ids
EPOCH = "00000000-0000-4000-8000-00000000e001"

PRICE = pa.decimal128(18, 6)
SIZE = pa.decimal128(38, 6)
TS_EXCHANGE = pa.timestamp("us", tz="UTC")
TS_RECV = pa.timestamp("ns", tz="UTC")
LEVELS = pa.list_(pa.struct([("price", PRICE), ("size", SIZE)]))

SNAPSHOTS = pa.schema(
    [
        ("asset_id", pa.string()),
        ("market", pa.string()),
        ("ts_exchange", TS_EXCHANGE),
        ("ts_recv", TS_RECV),
        ("epoch", pa.string()),
        ("seq", pa.uint64()),
        ("bids", LEVELS),
        ("asks", LEVELS),
        ("hash", pa.string()),
        ("source", pa.string()),
    ]
)
CHANGES = pa.schema(
    [
        ("asset_id", pa.string()),
        ("market", pa.string()),
        ("ts_exchange", TS_EXCHANGE),
        ("ts_recv", TS_RECV),
        ("epoch", pa.string()),
        ("seq", pa.uint64()),
        ("side", pa.string()),
        ("price", PRICE),
        ("size", SIZE),
        ("best_bid", PRICE),
        ("best_ask", PRICE),
        ("hash", pa.binary(20)),
        ("source", pa.string()),
    ]
)
DATA_QUALITY = pa.schema(
    [
        ("kind", pa.string()),
        ("ts", TS_RECV),
        ("asset_id", pa.string()),
        ("epoch", pa.string()),
        ("expected", pa.uint64()),
        ("got", pa.uint64()),
    ]
)


def _at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def _levels(pairs: list[tuple[str, int]]) -> list[dict]:
    return [{"price": Decimal(p), "size": Decimal(s)} for p, s in pairs]


def _snapshot(asset: str, seconds: float, bids, asks) -> dict:
    # A snapshot sent on (re)subscribe carries no epoch or number, like the real feed's.
    t = _at(seconds)
    return {
        "asset_id": asset,
        "market": MARKET,
        "ts_exchange": t,
        "ts_recv": t,
        "epoch": "",
        "seq": None,
        "bids": _levels(bids),
        "asks": _levels(asks),
        "hash": "",
        "source": "teaching",
    }


def _change(asset: str, seconds: float, seq: int, side: str, price: str, size: int) -> dict:
    t = _at(seconds)
    return {
        "asset_id": asset,
        "market": MARKET,
        "ts_exchange": t,
        "ts_recv": t,
        "epoch": EPOCH,
        "seq": seq,
        "side": side,
        "price": Decimal(price),
        "size": Decimal(size),
        "best_bid": None,
        "best_ask": None,
        "hash": bytes(20),
        "source": "teaching",
    }


def rows() -> tuple[list[dict], list[dict], list[dict]]:
    """(snapshots, changes, data_quality) as plain rows, in time order."""
    snaps = [
        _snapshot(
            YES,
            0,
            bids=[("0.48", 300), ("0.47", 500), ("0.45", 900)],
            asks=[("0.50", 40), ("0.52", 60), ("0.55", 400)],
        ),
        _snapshot(NO, 0, bids=[("0.45", 400)], asks=[("0.50", 300), ("0.52", 300)]),
        # The repair: asked for right after the hole at 90 s.
        _snapshot(
            YES,
            95,
            bids=[("0.52", 1000), ("0.51", 300)],
            asks=[("0.54", 100), ("0.56", 300)],
        ),
    ]
    c = _change
    changes = [
        # 0.3 s after the snapshot somebody else takes 30 of the 40 shares at 0.50. An order
        # that needs 150 ms to arrive is in before that; one that needs 500 ms is not.
        c(YES, 0.3, 100, "SELL", "0.50", 10),
        c(YES, 1, 101, "BUY", "0.47", 450),
        c(YES, 10, 102, "SELL", "0.50", 0),
        c(YES, 20, 103, "SELL", "0.52", 0),
        c(YES, 30, 104, "BUY", "0.49", 200),
        c(YES, 40, 105, "BUY", "0.50", 100),
        c(YES, 50, 106, "BUY", "0.51", 150),
        c(YES, 61, 107, "SELL", "0.55", 380),  # the sell (60 s later) fills here, at 0.51
        c(YES, 75, 108, "BUY", "0.51", 120),
        # 109 never arrived. The book below looks like a gift (a heavy bid, a thin ask) and
        # must not be traded: one unknown update sits between it and the last good book.
        c(YES, 90, 110, "BUY", "0.53", 5000),
        c(YES, 92, 111, "SELL", "0.55", 10),
        # After the repair at 95 s the numbering goes on and the second round trip runs.
        c(YES, 96, 112, "BUY", "0.51", 320),
        c(YES, 120, 113, "SELL", "0.54", 400),
        c(YES, 140, 114, "BUY", "0.53", 250),
        c(YES, 156, 115, "SELL", "0.56", 280),  # the second sell fills here, at 0.53
        c(YES, 170, 116, "BUY", "0.52", 900),
        # The other token of the market: quieter, so the guide's script picks YES.
        c(NO, 5, 201, "BUY", "0.45", 420),
        c(NO, 65, 202, "SELL", "0.50", 280),
        c(NO, 130, 203, "BUY", "0.46", 100),
    ]
    changes.sort(key=lambda r: (r["ts_recv"], r["seq"]))
    dq = [
        {
            "kind": "gap",
            "ts": _at(90),
            "asset_id": YES,
            "epoch": EPOCH,
            "expected": 109,
            "got": 110,
        }
    ]
    return snaps, changes, dq


def write(folder: str | Path = ".") -> list[Path]:
    """Write the three files into `folder` and return their paths."""
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    snaps, changes, dq = rows()
    paths = []
    for name, schema, data in (
        ("book_snapshots", SNAPSHOTS, snaps),
        ("book_changes", CHANGES, changes),
        ("data_quality", DATA_QUALITY, dq),
    ):
        path = out / f"{name}.parquet"
        pq.write_table(pa.Table.from_pylist(data, schema=schema), path, compression="zstd")
        paths.append(path)
    return paths


if __name__ == "__main__":
    for p in write(sys.argv[1] if len(sys.argv) > 1 else "."):
        print("wrote", p)
