from datetime import date, timedelta

import pytest
from paper_helpers import CONFIG, Account, option, signal
from sqlalchemy import select, update

from falcon.contracts import Decision
from falcon.core.clock import IST
from falcon.core.db import EntryRow, FillRow, PositionRow, create_all, make_engine, session_factory
from falcon.management import Reason
from falcon.paper.costs import breakeven, buy_price, order_cost, sell_price
from falcon.paper.journal import closed, summary
from falcon.paper.store import Closing

ENTRY = signal().as_of
SOON = ENTRY + timedelta(minutes=20)


@pytest.fixture
def engine(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'paper.sqlite'}")
    create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def account(engine):
    return Account(engine)


def rows(engine, table):
    with session_factory(engine)() as session:
        return session.scalars(select(table)).all()


# Entries


def test_a_buy_fills_above_the_ask_with_the_size_that_risk_allows(account, engine):
    entry = account.buy()
    assert entry.outcome == "OPENED"
    (position,), (fill,) = rows(engine, PositionRow), rows(engine, FillRow)
    assert fill.price == 50.25  # The ask of 50 and 0.5% slippage.
    # Rs 50,000 at risk, from 50.50 to a stop that fills 2% under 40: 44 lots of 100.
    assert position.quantity_open == fill.quantity == 4400
    assert fill.costs == pytest.approx(order_cost(CONFIG, ENTRY.date(), 50.25 * 4400, sell=False))
    stored = account.risk.account(ENTRY)
    assert stored.positions[0].quantity_at(ENTRY) == 4400


def test_the_size_is_capped_by_what_the_option_trades(account, engine):
    account.data.changes = {"volume": 50_000}
    account.buy()
    assert rows(engine, PositionRow)[0].quantity_open == 1000  # 2% of 500 lots.


def test_the_fill_never_passes_the_entry_range(account, engine):
    account.data.bid = 50  # Asks 50.50, the end of the range.
    account.buy()
    assert rows(engine, FillRow)[0].price == 50.5


def test_a_signal_opens_one_position_however_often_it_is_seen(account, engine):
    assert account.buy().outcome == account.buy().outcome == "OPENED"
    account.restart()
    assert account.paper.enter_all(ENTRY + timedelta(minutes=1)) == []
    held = next(iter(account.store.held()[0].values()))
    assert not account.store.open(signal(), held, 0, "again", {})
    assert len(rows(engine, PositionRow)) == len(rows(engine, FillRow)) == 1


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"bid": None}, "no fresh bid"),
        ({"bid": 50.6}, "entry range"),
        ({"changes": {"at": ENTRY - timedelta(minutes=1)}}, "before the signal"),
    ],
)
def test_an_order_waits_for_a_price_and_is_missed_when_the_signal_expires(account, change, why):
    vars(account.data).update(change)
    entry = account.buy()
    assert entry.outcome == "WAITING" and why in entry.reason
    vars(account.data).update(bid=49.5, changes={})
    (late,) = account.paper.enter_all(ENTRY + timedelta(minutes=15))
    assert late.outcome == "MISSED" and why in late.reason
    assert account.paper.enter_all(ENTRY + timedelta(minutes=16)) == []


def test_a_waiting_order_can_still_fill(account):
    account.data.bid = 50.6
    account.buy()
    account.data.bid = 49.5
    (entry,) = account.paper.enter_all(ENTRY + timedelta(minutes=5))
    assert entry.outcome == "OPENED"


def test_refusals_are_final(account, engine):
    account.data.bid = 40
    assert "at or below the stop" in account.buy().reason
    account.data.bid = 49.5
    assert account.buy().outcome == "REFUSED"
    assert rows(engine, PositionRow) == []


def test_an_option_with_other_terms_or_too_near_expiry_is_refused(engine):
    account = Account(engine)
    account.universe.listed = (option(strike=500.0),)
    assert "terms" in account.buy().reason
    near = Account(make(engine), option(expiry=ENTRY.date() + timedelta(days=4)))
    assert "too soon" in near.buy().reason


def make(engine):
    other = make_engine("sqlite://")
    create_all(other)
    return other


def test_the_market_must_be_open(account):
    saturday = ENTRY.replace(day=19)
    assert "closed" in account.buy(saturday, at=saturday).reason


def test_the_emergency_stop_blocks_entries_but_not_exits(account):
    account.buy()
    account.risk.halt("test", ENTRY)
    account.data.bid = 39
    (managed,) = account.paper.manage(SOON)
    assert managed.sales[0].reason is Reason.STOP
    account.data.bid = 49.5
    later = SOON + timedelta(hours=2)
    entry = account.buy(later, id="s2", at=later)
    assert entry.outcome == "WAITING" and "emergency stop" in entry.reason


def test_an_account_that_does_not_add_up_blocks_entries_but_not_exits(account, engine):
    account.buy()
    with session_factory(engine).begin() as session:
        session.execute(update(FillRow).values(quantity=1))
    assert account.risk.account(SOON) is None
    account.data.bid = 39
    assert account.paper.manage(SOON)[0].held.quantity == 0


def test_only_buy_signals_open_a_position(account):
    with pytest.raises(ValueError, match="BUY"):
        account.paper.enter(signal(decision=Decision.EXIT), ENTRY)


def test_buying_the_same_stock_again(account):
    account.buy()
    soon = ENTRY + timedelta(minutes=5)
    assert "already has an open" in account.buy(soon, id="s2", at=soon).reason
    account.data.bid = 39
    account.paper.manage(SOON)
    account.data.bid = 49.5
    early, late = SOON + timedelta(minutes=59), SOON + timedelta(minutes=60)
    assert "60 minutes later" in account.buy(early, id="s3", at=early).reason
    assert account.buy(late, id="s4", at=late).outcome == "OPENED"
    account.data.bid = 39
    account.paper.manage(late + timedelta(minutes=1))
    account.data.bid = 49.5
    third = late + timedelta(minutes=70)
    assert "2 times today" in account.buy(third, id="s5", at=third).reason


# Exits


def test_booking_in_parts_across_restarts(account, engine):
    account.buy()
    for minutes, bid in ((20, 60), (40, 70), (60, 55)):
        account.data.bid = bid
        account.restart()
        account.paper.manage(ENTRY + timedelta(minutes=minutes))
    (position,) = rows(engine, PositionRow)
    fills = sorted(rows(engine, FillRow), key=lambda f: f.at)
    assert [f.reason for f in fills] == ["ENTRY", "TARGET 1", "TARGET 2", "TRAILING STOP"]
    assert [f.quantity for f in fills] == [4400, 1500, 1400, 1500]
    # A target is a limit order. A stop slips: 55 less 0.5%, down to a whole tick.
    assert [f.price for f in fills[1:]] == [60, 70, 54.7]
    assert position.quantity_open == 0 and position.closed_at == fills[-1].at
    assert position.stop_loss > 50
    assert account.risk.account(SOON + timedelta(hours=1)) is not None
    assert account.paper.manage(ENTRY + timedelta(hours=2)) == []


def test_the_raised_stop_is_what_risk_sees(account):
    account.buy()
    account.data.bid = 60
    account.paper.manage(SOON)
    (position,) = account.risk.account(SOON).positions
    assert position.stop_loss > position.entry.price


def test_a_second_process_cannot_sell_the_same_shares(account, engine):
    account.buy()
    ((id, before),) = account.store.held()[0].items()
    after = before.model_copy(update={"quantity": 0})
    sale = Closing(before.quantity, 45, 10, "STOP", SOON)
    assert account.store.update(id, before, after, [sale])
    assert not account.store.update(id, before, after, [sale])
    assert len(rows(engine, FillRow)) == 2
    with pytest.raises(ValueError, match="do not match"):
        account.store.update(id, before, after, [])


def test_one_unreadable_position_does_not_stop_the_others(account, engine, caplog):
    account.buy()
    with session_factory(engine).begin() as session:
        row = session.scalars(select(PositionRow)).one()
        values = {c.name: getattr(row, c.name) for c in PositionRow.__table__.columns}
        account.scans.save(signal("s9", at=ENTRY + timedelta(minutes=5)))
        session.add(PositionRow(**(values | {"id": "bad", "signal_id": "s9", "state": {}})))
    account.data.bid = 39
    (managed,) = account.paper.manage(SOON)
    assert managed.held.quantity == 0 and "bad" in caplog.text


def test_a_worthless_expiry_costs_the_premium_and_nothing_more(engine):
    account = Account(engine, option(expiry=date(2026, 12, 22)))
    assert account.buy().outcome == "OPENED"
    account.data.bid = None
    from option_helpers import bar

    account.data.stock = [
        bar(ENTRY.replace(day=22, hour=15, minute=5 * i), 900, 910) for i in range(6)
    ]
    account.paper.manage(ENTRY.replace(day=23))
    (trade,) = closed(engine)
    assert trade.sold == 0 and trade.reasons == ("SETTLED AT EXPIRY",)
    assert trade.net == pytest.approx(-trade.paid * trade.quantity - rows(engine, FillRow)[0].costs)
    assert account.risk.account(ENTRY.replace(day=23)).positions[0].fills[-1].price == 0


def test_another_reason_to_exit_needs_a_price_too(account):
    account.buy()
    ((id, held),) = account.store.held()[0].items()
    account.data.bid = None
    waiting = account.paper.close(id, held, SOON, Reason.EVIDENCE, "it turned")
    assert waiting.sales == () and waiting.warnings
    account.data.bid = 47
    assert account.paper.close(id, held, SOON, Reason.EVIDENCE, "it turned").held.quantity == 0


# Money


def test_charges_match_the_backtest():
    from falcon.backtest.config import load as load_backtest
    from falcon.backtest.costs import order_cost as backtest_cost

    past = load_backtest()
    assert (past.slippage_pct, past.max_quote_age_minutes) == (
        CONFIG.slippage_pct, CONFIG.max_quote_age_minutes,
    )  # fmt: skip
    for sell in (True, False):
        for turnover in (1000, 250_000):
            assert order_cost(CONFIG, ENTRY.date(), turnover, sell=sell) == pytest.approx(
                backtest_cost(past, ENTRY.date(), turnover, sell=sell)
            )


def test_charges_of_a_round_trip_by_hand():
    buy = order_cost(CONFIG, ENTRY.date(), 100_000, sell=False)
    sell = order_cost(CONFIG, ENTRY.date(), 100_000, sell=True)
    # Brokerage 20, exchange 35.53, SEBI 0.10, GST 18% of those, then stamp 3 or STT 150.
    assert buy == pytest.approx(55.63 * 1.18 + 3) and sell == pytest.approx(55.63 * 1.18 + 150)
    with pytest.raises(ValueError, match="No charges"):
        order_cost(CONFIG, date(2025, 1, 1), 1000, sell=True)


@pytest.mark.parametrize(("paid", "quantity"), [(50, 100), (2.05, 6000), (400, 250), (50, 5000)])
def test_selling_at_breakeven_loses_nothing(paid, quantity):
    day = ENTRY.date()
    bid = breakeven(CONFIG, day, paid, quantity, 0.05)
    got = sell_price(CONFIG, bid, 0.05) * quantity
    spent = paid * quantity + order_cost(CONFIG, day, paid * quantity, sell=False)
    left = got - order_cost(CONFIG, day, got, sell=True) - spent
    assert 0 <= left <= 0.12 * quantity


def test_prices_are_whole_ticks_on_the_worse_side():
    assert buy_price(CONFIG, 50, 60, 0.05) == 50.25
    assert buy_price(CONFIG, 2, 2, 0.05) == 2
    assert sell_price(CONFIG, 50.1, 0.05) == 49.8
    assert sell_price(CONFIG, 0.05, 0.05) == 0.05


def test_the_journal_adds_up(account, engine):
    account.buy()
    account.data.bid = 60
    account.paper.manage(SOON)
    account.data.bid = 45
    account.paper.manage(SOON + timedelta(minutes=5))
    later = SOON + timedelta(hours=2)
    account.data.bid = 49.5
    account.buy(later, id="s2", at=later)
    account.data.bid = 38
    account.paper.manage(later + timedelta(minutes=5))
    win, loss = closed(engine)
    fills = rows(engine, FillRow)
    cash = sum((1 if f.side == "CLOSE" else -1) * f.price * f.quantity - f.costs for f in fills)
    total = summary([win, loss])
    assert total.net == pytest.approx(cash) and total.trades == 2
    assert loss.r < -1 and loss.reasons == ("STOP",)
    assert summary([]).win_rate is None
    assert loss.closed_at.astimezone(IST) == later + timedelta(minutes=5)
    (payload, *_) = [e.payload for e in rows(engine, EntryRow)]
    assert payload["assessment"]["lots"] == 44
