"""Reading files, rebuilding the book, and the command line."""

from __future__ import annotations

from decimal import Decimal as D

import pandas as pd
import pytest

import bookreplay as br
from bookreplay import teaching as t
from bookreplay.cli import main


@pytest.fixture
def folder(tmp_path):
    t.write(tmp_path)
    return tmp_path


def test_load_needs_both_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="book_snapshots.parquet, book_changes.parquet"):
        br.load(tmp_path)


def test_tokens_and_pick(folder):
    snaps, changes, dq = br.load(folder)
    tk = br.tokens(snaps, changes)
    assert list(tk["asset_id"]) == [t.YES, t.NO] and list(tk["changes"]) == [16, 3]
    assert br.pick_asset(snaps, changes) == t.YES
    assert dq is not None and list(dq["kind"]) == ["gap"]
    only, _, _ = br.load(folder, asset=t.NO)
    assert set(only["asset_id"]) == {t.NO}


def test_book_at_and_its_helpers(folder):
    snaps, changes, _ = br.load(folder)
    b = br.book_at(snaps, changes, t.YES, "2026-12-20 15:00:05")
    assert b.trusted and (b.best_bid, b.best_ask) == (D("0.48"), D("0.50"))
    assert b.mid == D("0.49") and b.spread == D("0.02")
    assert b.ask_levels(2) == [(D("0.50"), D(10)), (D("0.52"), D(60))]
    assert b.depth("SELL") == D(470) and b.depth("SELL", within="0.02") == D(70)
    assert b.depth("BUY", within=0) == D(300)
    broken = br.book_at(snaps, changes, t.YES, "2026-12-20 15:01:32Z")
    assert not broken.trusted
    assert br.book_at(snaps, changes, t.YES, "2026-12-20 15:01:36Z").trusted


def test_numbering_holes_match_the_gap_log(folder):
    snaps, changes, dq = br.load(folder)
    h = br.numbering_holes(snaps, changes, t.YES)
    assert len(h) == 1 and (h["expected"].iloc[0], h["got"].iloc[0]) == (109, 110)
    assert h["time"].iloc[0] == dq["ts"].iloc[0]
    assert h["repaired"].iloc[0] == pd.Timestamp("2026-12-20 15:01:35Z")
    assert br.numbering_holes(snaps, changes, t.NO).empty


def test_a_change_without_a_number_is_not_trusted(folder):
    snaps, changes, _ = br.load(folder)
    c = changes.copy()
    c.loc[(c["asset_id"] == t.YES) & (c["seq"] == 104), "seq"] = None
    assert list(br.numbering_holes(snaps, c, t.YES)["kind"])[0] == "unnumbered"


def test_unknown_token(folder):
    snaps, changes, _ = br.load(folder)
    with pytest.raises(ValueError, match="no snapshot of token 9"):
        br.Backtest(snaps, changes, "9")


def test_cli(tmp_path, capsys):
    assert main(["teach", str(tmp_path)]) == 0
    assert main(["tokens", str(tmp_path)]) == 0
    assert main(["holes", str(tmp_path)]) == 0
    assert main(["book", str(tmp_path), "--at", "2026-12-20 15:00:05Z", "--levels", "2"]) == 0
    assert main(["run", str(tmp_path), "--fee-rate", "0.05", "--fills"]) == 0
    assert main(["run", str(tmp_path), "--strategy", "quote"]) == 0
    out = capsys.readouterr().out
    assert "1 hole(s) in the numbering" in out and "the book is whole" in out
    assert "orders: 4 filled" in out and "result on shares sold, before fees: -1.200000" in out


def test_cli_says_what_is_missing(tmp_path, capsys):
    assert main(["run", str(tmp_path)]) == 2
    assert "bookreplay teach" in capsys.readouterr().err
