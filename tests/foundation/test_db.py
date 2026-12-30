from datetime import UTC, date, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, StatementError

from falcon.core.clock import IST
from falcon.core.db import (
    EntryRow,
    FillRow,
    PositionRow,
    SignalRow,
    create_all,
    make_engine,
    session_factory,
)

NOW = datetime(2026, 12, 24, 10, 0, tzinfo=IST)


@pytest.fixture
def session(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'test.sqlite'}")
    create_all(engine)
    with session_factory(engine)() as s:
        s.add(
            SignalRow(
                id="s1",
                dedupe_key="k1",
                symbol="TESTCO",
                decision="BUY CE",
                as_of=NOW,
                expires_at=NOW + timedelta(minutes=15),
                payload={},
            )  # fmt: skip
        )
        s.commit()
        yield s
    engine.dispose()


def position(**changes):
    values = dict(
        id="p1", signal_id="s1", symbol="TESTCO", instrument_key="NSE_FO|1", option_type="CE",
        expiry=date(2027, 1, 25), lot_size=500, quantity_opened=500, quantity_open=500,
        entry_price=20.0, stop_loss=14.0, opened_at=NOW, state={},
    )  # fmt: skip
    return PositionRow(**(values | changes))


def test_times_come_back_with_a_timezone(session):
    row = session.scalars(select(SignalRow)).one()
    session.refresh(row)
    assert row.as_of == NOW and row.as_of.tzinfo is UTC


def test_times_without_a_timezone_are_refused(session):
    session.add(position(opened_at=datetime(2026, 12, 24, 10, 0)))  # noqa: DTZ001
    with pytest.raises(StatementError):
        session.commit()


@pytest.mark.parametrize(
    "changes", [{"quantity_open": -500}, {"quantity_opened": -500}, {"option_type": "FU"}]
)
def test_a_short_position_cannot_be_stored(session, changes):
    session.add(position(**changes))
    with pytest.raises(IntegrityError):
        session.commit()


def test_one_position_per_signal_and_no_duplicate_signals(session):
    session.add_all([position(), position(id="p2")])
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()
    session.add(
        SignalRow(
            id="s2",
            dedupe_key="k1",
            symbol="TESTCO",
            decision="BUY CE",
            as_of=NOW,
            expires_at=NOW,
            payload={},
        )  # fmt: skip
    )
    with pytest.raises(IntegrityError):
        session.commit()


def test_fills_belong_to_a_position(session):
    session.add(
        FillRow(
            id="f1",
            position_id="none",
            side="CLOSE",
            quantity=1,
            price=1,
            costs=0,
            reason="x",
            at=NOW,
        )  # fmt: skip
    )
    with pytest.raises(IntegrityError):
        session.commit()


def test_each_signal_has_one_known_entry_outcome(session):
    session.add(EntryRow(signal_id="s1", at=NOW, outcome="WAITING", reason="no price", payload={}))
    session.commit()
    session.add(EntryRow(signal_id="s1", at=NOW, outcome="OPENED", reason="filled", payload={}))
    with pytest.raises(IntegrityError):
        session.commit()
