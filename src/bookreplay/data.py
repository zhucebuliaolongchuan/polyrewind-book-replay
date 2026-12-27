"""Reading recorded order book files.

The layout is the one PolyRewind publishes (https://polyrewind.com/docs): two Parquet files
for one hour of one category.

`book_snapshots.parquet`: asset_id, ts_recv, epoch, seq, bids, asks (lists of price/size).
`book_changes.parquet`:   asset_id, ts_recv, epoch, seq, side (BUY/SELL), price, size.

A change sets the size resting at one price; size 0 removes the level. Any other source with
these columns works the same way.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

SNAPSHOT_COLUMNS = ["asset_id", "ts_recv", "epoch", "seq", "bids", "asks"]
CHANGE_COLUMNS = ["asset_id", "ts_recv", "epoch", "seq", "side", "price", "size"]


def load(folder: str | Path = ".", asset: str | None = None):
    """(snapshots, changes, data_quality or None) from `folder`.

    Reads `book_snapshots.parquet` and `book_changes.parquet`; `data_quality.parquet` is
    used when it is there. `asset`: read the rows of one token only, which keeps a busy hour
    (tens of millions of rows) within memory.
    """
    d = Path(folder)
    missing = [n for n in ("book_snapshots", "book_changes") if not (d / f"{n}.parquet").exists()]
    if missing:
        raise FileNotFoundError(
            f"{', '.join(n + '.parquet' for n in missing)} not found in {d.resolve()}: "
            "put both book files of the same hour there, or run `bookreplay teach <folder>` "
            "for a small made-up recording"
        )
    only = [("asset_id", "==", asset)] if asset else None
    snaps = pd.read_parquet(d / "book_snapshots.parquet", columns=SNAPSHOT_COLUMNS, filters=only)
    changes = pd.read_parquet(d / "book_changes.parquet", columns=CHANGE_COLUMNS, filters=only)
    dq_path = d / "data_quality.parquet"
    dq = pd.read_parquet(dq_path) if dq_path.exists() else None
    return snaps, changes, dq


def tokens(snaps: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    """Every token that can be replayed, busiest first.

    One row per token: its first snapshot, how many snapshots it has, and how many changes
    follow that first snapshot. Changes before a token's first snapshot are of no use.
    """
    if snaps.empty:
        return pd.DataFrame(columns=["asset_id", "first_snapshot", "snapshots", "changes"])
    g = snaps.groupby("asset_id")["ts_recv"].agg(first_snapshot="min", snapshots="count")
    known = changes[changes["asset_id"].isin(g.index)]
    usable = known[known["ts_recv"] >= known["asset_id"].map(g["first_snapshot"])]
    g["changes"] = usable["asset_id"].value_counts().reindex(g.index).fillna(0).astype(int)
    out = g.reset_index().sort_values(["changes", "asset_id"], ascending=[False, True])
    return out.reset_index(drop=True)


def pick_asset(snaps: pd.DataFrame, changes: pd.DataFrame) -> str:
    """The token with the most changes after its first snapshot."""
    t = tokens(snaps, changes)
    if t.empty or int(t["changes"].iloc[0]) == 0:
        raise ValueError("no token has a snapshot followed by changes in these files")
    return str(t["asset_id"].iloc[0])
