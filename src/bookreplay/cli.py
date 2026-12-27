"""Command line: `bookreplay teach|tokens|holes|book|run`."""

from __future__ import annotations

import argparse
import sys

from . import Backtest, Imbalance, Quote, book_at, load, numbering_holes, pick_asset, tokens


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="bookreplay",
        description="Rebuild a recorded order book and backtest against it.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def folder(sp, token=True):
        sp.add_argument("folder", nargs="?", default=".", help="folder with the two book files")
        if token:
            sp.add_argument("--token", help="asset_id to use (default: the busiest one)")
        return sp

    folder(sub.add_parser("teach", help="write a small made-up recording to try things on"), False)
    folder(sub.add_parser("tokens", help="list the tokens that can be replayed"), False)
    folder(sub.add_parser("holes", help="where the numbering of a token breaks"))
    b = folder(sub.add_parser("book", help="the book at one moment"))
    b.add_argument("--at", required=True, help='a time, such as "2026-12-20 15:00:05Z"')
    b.add_argument("--levels", type=int, default=5)
    r = folder(sub.add_parser("run", help="run an example strategy"))
    r.add_argument("--strategy", choices=["imbalance", "quote"], default="imbalance")
    r.add_argument("--shares", default="100")
    r.add_argument("--latency-ms", type=int, default=150)
    r.add_argument("--fee-rate", default="0", help="taker fee rate of your market, such as 0.05")
    r.add_argument("--hold-s", type=int, default=60, help="imbalance: seconds to hold")
    r.add_argument("--edge", default="0.01", help="quote: distance from the mid price")
    r.add_argument("--fills", action="store_true", help="print every fill")
    a = p.parse_args(argv)

    if a.cmd == "teach":
        from .teaching import write

        for path in write(a.folder):
            print("wrote", path)
        return 0
    try:
        snaps, changes, _ = load(a.folder)
        if a.cmd == "tokens":
            print(tokens(snaps, changes).to_string(index=False))
            return 0
        asset = a.token or pick_asset(snaps, changes)
        if a.cmd == "holes":
            h = numbering_holes(snaps, changes, asset)
            print(f"token {asset}: {len(h)} hole(s) in the numbering")
            if len(h):
                print(h.to_string(index=False))
        elif a.cmd == "book":
            book = book_at(snaps, changes, asset, a.at)
            state = "whole" if book.trusted else "NOT whole: a hole is open, or no snapshot yet"
            print(f"token {asset} at {a.at}: the book is {state}")
            for price, size in reversed(book.ask_levels(a.levels)):
                print(f"  ask {price:>10} {size:>16}")
            for price, size in book.bid_levels(a.levels):
                print(f"  bid {price:>10} {size:>16}")
        else:
            s = (
                Imbalance(a.shares, hold_s=a.hold_s)
                if a.strategy == "imbalance"
                else Quote(a.shares, a.edge)
            )
            result = Backtest(
                snaps, changes, asset, latency_ms=a.latency_ms, fee_rate=a.fee_rate
            ).run(s)
            if a.fills and len(result.fills):
                print(result.fills.to_string(index=False))
            print(result.summary())
    except (FileNotFoundError, ValueError) as e:
        print(f"bookreplay: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
