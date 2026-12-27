"""The engine on recordings with a known answer."""

from __future__ import annotations

from decimal import Decimal as D

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import bookreplay as br
from bookreplay import teaching as t

YES = t.YES


def at(seconds: float) -> pd.Timestamp:
    return pd.Timestamp(t._at(seconds))


def frames(tmp_path, snaps, changes):
    """Write rows in the published layout and read them back, as a user would."""
    pq.write_table(
        pa.Table.from_pylist(snaps, schema=t.SNAPSHOTS), tmp_path / "book_snapshots.parquet"
    )
    pq.write_table(
        pa.Table.from_pylist(changes, schema=t.CHANGES), tmp_path / "book_changes.parquet"
    )
    s, c, _ = br.load(tmp_path)
    return s, c


@pytest.fixture
def teaching(tmp_path):
    t.write(tmp_path)
    s, c, _ = br.load(tmp_path)
    return s, c


class Once(br.Strategy):
    """Sends the given orders at the first event at or after each time."""

    def __init__(self, *plan):
        self.plan = sorted(plan, key=lambda p: p[0])
        self.sent = []
        self.seen = []

    def on_book(self, bt):
        while self.plan and bt.now >= at(self.plan[0][0]):
            _, side, shares, kw = self.plan.pop(0)
            self.sent.append((bt.buy if side == "BUY" else bt.sell)(shares, **kw))

    def on_order(self, bt, order):
        self.seen.append((order.id, order.status))


def buy(seconds, shares, **kw):
    return (seconds, "BUY", shares, kw)


def sell(seconds, shares, **kw):
    return (seconds, "SELL", shares, kw)


# --- taking: market and limit orders ---------------------------------------------------------


def test_a_market_buy_walks_the_levels(teaching):
    s = Once(buy(0, 100))
    r = br.Backtest(*teaching, latency_ms=150).run(s)
    # 40 at 0.50 and 60 at 0.52: the order is in before 30 of the first 40 are taken at 0.3 s.
    assert list(r.fills["price"]) == [D("0.512")]
    assert r.fills["time"].iloc[0] == at(0.15)
    assert (r.position, r.cash, r.avg_cost) == (D(100), D("-51.2"), D("0.512"))
    assert s.sent[0].status == "filled"


def test_a_slower_order_meets_a_thinner_book(teaching):
    r = br.Backtest(*teaching, latency_ms=500).run(Once(buy(0, 100)))
    # 10 at 0.50, 60 at 0.52, 30 at 0.55
    assert r.fills["price"].iloc[0] == D("0.527")


def test_a_limit_stops_the_walk_and_the_rest_is_cancelled(teaching):
    s = Once(buy(0, 100, limit="0.50"))
    r = br.Backtest(*teaching).run(s)
    assert (r.position, s.sent[0].status, s.sent[0].remaining) == (D(40), "partly_filled", D(60))
    nothing = Once(buy(0, 100, limit="0.49"))
    r = br.Backtest(*teaching).run(nothing)
    assert r.fills.empty and nothing.sent[0].status == "unfilled"


def test_a_book_that_cannot_fill_the_size_reports_the_rest(teaching):
    s = Once(buy(0, 10_000))
    r = br.Backtest(*teaching).run(s)
    assert r.position == D(500) and s.sent[0].status == "partly_filled"  # 40 + 60 + 400


def test_fees_follow_the_rate_times_price_times_one_minus_price(teaching):
    r = br.Backtest(*teaching, fee_rate="0.05").run(Once(buy(0, 100)))
    fee = D("0.05") * (40 * D("0.50") * D("0.50") + 60 * D("0.52") * D("0.48"))
    assert r.fees == fee and r.cash == D("-51.2") - fee


def test_sells_are_capped_at_the_shares_held(teaching):
    s = Once(sell(0, 50), buy(1, 100), sell(30, 500))
    r = br.Backtest(*teaching).run(s)
    assert s.sent[0].status == "rejected" and s.sent[0].reason == "no shares to sell"
    assert s.sent[2].shares == s.sent[1].filled and s.sent[2].reason == "cut to the shares held"
    assert r.position == 0


def test_floats_are_refused(teaching):
    with pytest.raises(TypeError):
        br.Backtest(*teaching).run(Once(buy(0, 1.5)))
    with pytest.raises(ValueError):
        br.Backtest(*teaching).run(Once(buy(0, 10, rest=True)))


# --- holes -----------------------------------------------------------------------------------


def outage(tmp_path, *, at_sell: bool):
    """Snapshot at -1 s, a heavy bid at 0 s. Updates go missing either right after (before a
    buy sent at 0 s arrives) or around 60 s. A snapshot repairs the book at 70 s."""
    snaps = [t._snapshot(YES, -1, [("0.50", 100)], [("0.52", 500)])]
    ch = [t._change(YES, 0, 101, "BUY", "0.50", 5000)]
    if at_sell:
        ch += [
            t._change(YES, 30, 102, "BUY", "0.49", 300),
            t._change(YES, 60, 103, "BUY", "0.49", 310),
            t._change(YES, 60.1, 105, "BUY", "0.50", 0),  # 104 never came
            t._change(YES, 60.2, 106, "BUY", "0.49", 250),
        ]
    else:
        ch += [
            t._change(YES, 0.1, 104, "SELL", "0.52", 40),  # 102 and 103 never came
            t._change(YES, 0.2, 105, "SELL", "0.53", 900),
        ]
    snaps.append(t._snapshot(YES, 70, [("0.45", 400)], [("0.47", 500)]))
    ch += [t._change(YES, 71, 107, "BUY", "0.44", 10), t._change(YES, 72, 108, "BUY", "0.43", 10)]
    return frames(tmp_path, snaps, ch)


def test_an_order_that_reaches_a_hole_is_unknown_not_filled(tmp_path):
    s = Once(buy(0, 100))
    r = br.Backtest(*outage(tmp_path, at_sell=False)).run(s)
    assert r.fills.empty and r.position == 0 and r.cash == 0
    assert s.sent[0].status == "unknown" and len(r.unknown) == 1
    assert len(r.holes) == 1 and r.holes["repaired"].iloc[0] == at(70)
    # Without the rule the order buys 40 shares that only the broken book showed.
    careless = br.Backtest(*outage(tmp_path, at_sell=False), trade_untrusted=True).run(
        Once(buy(0, 100))
    )
    assert careless.position == D(40)


def test_the_event_that_shows_the_hole_does_not_fill_what_was_due_before_it(tmp_path):
    """Sell sent at 60 s, due at 60.15 s. The hole shows at 60.1 s; the next row (60.2 s)
    follows its number. The sell is unknown, not filled there and not moved to 70 s."""
    s = Once(buy(0, 100), sell(60, 100))
    r = br.Backtest(*outage(tmp_path, at_sell=True), latency_ms=150).run(s)
    assert [o.status for o in s.sent] == ["filled", "unknown"]
    assert list(r.fills["side"]) == ["BUY"] and r.position == D(100)
    # The shares are still held and say so; the mark uses the repaired book, as a mark only.
    assert r.open_value == D(100) * D("0.46") and "a mark and not money" in r.summary()


def test_the_strategy_is_not_called_while_the_book_is_broken(tmp_path):
    calls = []
    r = br.Backtest(*outage(tmp_path, at_sell=True)).run(lambda bt: calls.append(bt.now))
    assert at(60.1) not in calls and at(60.2) not in calls and at(70) in calls
    assert r.broken_seconds == pytest.approx(9.9) and r.whole_seconds == pytest.approx(63.1)


def test_on_gap_tells_the_strategy(tmp_path):
    class S(br.Strategy):
        gaps = []

        def on_gap(self, bt, hole):
            self.gaps.append((hole["kind"], hole["expected"], hole["got"]))

    br.Backtest(*outage(tmp_path, at_sell=True)).run(S())
    assert S.gaps == [("gap", 104, 105)]


def test_a_new_epoch_is_a_hole(tmp_path):
    snaps = [t._snapshot(YES, 0, [("0.50", 100)], [("0.52", 100)])]
    other = t._change(YES, 2, 1, "BUY", "0.49", 10)
    other["epoch"] = "00000000-0000-4000-8000-00000000e002"
    s, c = frames(tmp_path, snaps, [t._change(YES, 1, 5, "BUY", "0.50", 90), other])
    assert list(br.numbering_holes(s, c, YES)["kind"]) == ["epoch_change"]


def test_a_change_delivered_twice_is_applied_once(teaching):
    s, c = teaching
    twice = pd.concat([c, c[(c["asset_id"] == YES) & (c["seq"] == 104)]], ignore_index=True)
    a = br.Backtest(s, c).run(br.Imbalance())
    b = br.Backtest(s, twice).run(br.Imbalance())
    assert a.fills.equals(b.fills) and len(b.holes) == 1


# --- resting orders --------------------------------------------------------------------------


def quiet(tmp_path, *more):
    snaps = [t._snapshot(YES, 0, [("0.48", 300)], [("0.52", 100)])]
    ch = [t._change(YES, 1, 101, "BUY", "0.47", 10), *more]
    return frames(tmp_path, snaps, ch)


def test_a_resting_buy_fills_only_when_the_asks_cross_it_at_its_own_price(tmp_path):
    s = Once(buy(1, 100, limit="0.50", rest=True))
    data = quiet(
        tmp_path,
        t._change(YES, 5, 102, "SELL", "0.51", 80),  # not at our price: nothing
        t._change(YES, 10, 103, "SELL", "0.49", 30),  # crosses: 30 fill, at 0.50
        t._change(YES, 11, 104, "BUY", "0.47", 20),  # the same 30 are still shown: no refill
        t._change(YES, 12, 105, "SELL", "0.49", 45),  # 15 more appear
        t._change(YES, 13, 106, "SELL", "0.50", 200),  # the rest
    )
    r = br.Backtest(*data, maker_fee_rate="0.01").run(s)
    assert list(r.fills["shares"]) == [D(30), D(15), D(55)]
    assert set(r.fills["price"]) == {D("0.5")} and set(r.fills["liquidity"]) == {"maker"}
    assert list(r.fills["time"]) == [at(10), at(12), at(13)]
    assert s.sent[0].status == "filled" and r.cash == D(-50) - r.fees
    assert r.fees == 100 * D("0.01") * D("0.5") * D("0.5")


def test_a_resting_order_first_takes_what_crosses_on_arrival(tmp_path):
    s = Once(buy(1, 150, limit="0.52", rest=True))
    data = quiet(
        tmp_path,
        t._change(YES, 5, 102, "BUY", "0.47", 20),
        t._change(YES, 9, 103, "SELL", "0.52", 130),
    )
    r = br.Backtest(*data).run(s)
    # 100 taken on arrival at 0.52; those shares are not filled again; 30 new ones at 9 s.
    assert list(r.fills["liquidity"]) == ["taker", "maker"]
    assert list(r.fills["shares"]) == [D(100), D(30)] and s.sent[0].status == "resting"


def test_cancel_takes_effect_one_latency_later(tmp_path):
    class S(br.Strategy):
        order = None

        def on_book(self, bt):
            if self.order is None:
                self.order = bt.buy(100, limit="0.50", rest=True)
            elif bt.now == at(5):
                bt.cancel(self.order)

    data = quiet(
        tmp_path,
        t._change(YES, 5, 102, "BUY", "0.47", 20),
        t._change(YES, 5.1, 103, "SELL", "0.50", 10),  # the cancel is still on its way
        t._change(YES, 6, 104, "SELL", "0.50", 500),  # too late
    )
    s = S()
    r = br.Backtest(*data, latency_ms=150).run(s)
    assert list(r.fills["shares"]) == [D(10)]
    assert s.order.status == "partly_filled" and s.order.reason == "cancelled"


def test_resting_orders_become_unknown_when_a_hole_opens(tmp_path):
    s = Once(buy(1, 100, limit="0.50", rest=True))
    data = quiet(
        tmp_path,
        t._change(YES, 2, 102, "BUY", "0.47", 30),  # the order rests from 1.15 s on
        t._change(YES, 5, 105, "SELL", "0.49", 500),  # 103 and 104 never came
    )
    r = br.Backtest(*data).run(s)
    assert r.fills.empty and s.sent[0].status == "unknown"
    assert "lost updates while the order rested" in s.sent[0].reason


def test_orders_still_open_when_the_recording_ends_say_so(tmp_path):
    s = Once(buy(1, 100, limit="0.40", rest=True), buy(5, 10))
    r = br.Backtest(*quiet(tmp_path, t._change(YES, 5, 102, "BUY", "0.47", 20))).run(s)
    assert list(r.orders["status"]) == ["resting", "sent"]
    assert "recording ended" in r.orders["reason"].iloc[1]


# --- accounting and the example strategies ---------------------------------------------------


def test_average_cost_and_result_on_shares_sold(tmp_path):
    snaps = [t._snapshot(YES, 0, [("0.48", 1000)], [("0.50", 1000)])]
    ch = [
        t._change(YES, 10, 101, "SELL", "0.60", 1000),
        t._change(YES, 11, 102, "SELL", "0.50", 0),
        t._change(YES, 20, 103, "BUY", "0.58", 1000),
        t._change(YES, 30, 104, "BUY", "0.57", 10),
    ]
    s = Once(buy(0, 100), buy(11, 100), sell(20, 150))
    r = br.Backtest(*frames(tmp_path, snaps, ch)).run(s)
    # 100 at 0.50 and 100 at 0.60: average 0.55. 150 sold at 0.58: 150 x 0.03.
    assert (r.avg_cost, r.realized, r.position) == (D("0.55"), D("4.5"), D(50))
    assert r.cash == D(-50) - D(60) + D(87)
    assert r.open_value == D(50) * r.last_mid


def test_imbalance_on_the_teaching_recording(teaching):
    s = br.Imbalance(shares=100)
    r = br.Backtest(*teaching, latency_ms=150, fee_rate="0.05").run(s)
    assert list(r.fills["side"]) == ["BUY", "SELL", "BUY", "SELL"]
    assert list(r.fills["price"]) == [D("0.512"), D("0.51"), D("0.54"), D("0.53")]
    assert r.realized == D("-1.2") and r.position == 0 and len(r.holes) == 1
    # No buy between the hole (90 s) and its repair (95 s), though that book was tempting.
    assert not any(at(90) <= x < at(95) for x in r.fills["time"])
    careless = br.Backtest(*teaching, trade_untrusted=True).run(br.Imbalance())
    assert any(at(90) <= x < at(95) for x in careless.fills["time"])


def test_quote_rests_orders_and_never_crosses(teaching):
    r = br.Backtest(*teaching).run(br.Quote(shares=50))
    assert set(r.fills["liquidity"]) <= {"maker"}
    assert (r.orders["rest"]).all()


def test_summary_reads_as_text(teaching):
    text = br.Backtest(*teaching).run(br.Imbalance()).summary()
    assert "holes in the numbering: 1" in text and "orders: 4 filled" in text
