"""The paper account's tables. Everything is read from here on every pass, so a restart
continues where the last pass ended.

`paper_position.state` holds the whole `Held`, so an exit needs no other table. A position and
its fills are always written together.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy import Engine, select, update
from sqlalchemy.exc import IntegrityError

from falcon.contracts import Decision, Signal
from falcon.core.clock import IST
from falcon.core.db import EntryRow, FillRow, PositionRow, SignalRow, session_factory
from falcon.management import Held

log = logging.getLogger(__name__)
BUYS = (Decision.BUY_CE.value, Decision.BUY_PE.value)


def _id(*parts: object) -> str:
    return str(uuid5(NAMESPACE_URL, "|".join(["paper", *map(str, parts)])))


def position_id(signal_id: str) -> str:
    return _id(signal_id)


@dataclass(frozen=True)
class Closing:
    """One sale, after slippage."""

    quantity: int
    price: float
    costs: float
    reason: str
    at: datetime


class PaperStore:
    def __init__(self, engine: Engine) -> None:
        self._sessions = session_factory(engine)

    # Signals

    def waiting(self, now: datetime) -> list[Signal]:
        """BUY signals without a final outcome, the best score first. Also expired ones."""
        with self._sessions() as session:
            rows = session.scalars(
                select(SignalRow)
                .outerjoin(EntryRow, EntryRow.signal_id == SignalRow.id)
                .where(
                    SignalRow.decision.in_(BUYS),
                    SignalRow.as_of <= now,
                    EntryRow.outcome.is_(None) | (EntryRow.outcome == "WAITING"),
                )
            )
            found = [Signal.model_validate({**r.payload, "evidence": ()}) for r in rows]
        return sorted(found, key=lambda s: (-s.score, s.as_of, s.symbol))

    def outcome(self, signal_id: str) -> tuple[str, str] | None:
        with self._sessions() as session:
            row = session.get(EntryRow, signal_id)
            return (row.outcome, row.reason) if row else None

    def note(self, signal: Signal, now: datetime, outcome: str, reason: str) -> None:
        """Why there is no position yet, or never will be. A final outcome stays."""
        with self._sessions.begin() as session:
            row = session.get(EntryRow, signal.id)
            if row is None:
                session.add(
                    EntryRow(signal_id=signal.id, at=now, outcome=outcome, reason=reason,
                             payload={})
                )  # fmt: skip
            elif row.outcome == "WAITING":
                row.at, row.outcome, row.reason = now, outcome, reason

    def signal_of(self, position: str) -> Signal | None:
        """The BUY signal as it was at the entry; a later scan may have replaced the stored one."""
        with self._sessions() as session:
            payload = session.scalar(
                select(EntryRow.payload)
                .join(PositionRow, PositionRow.signal_id == EntryRow.signal_id)
                .where(PositionRow.id == position)
            )
        return Signal.model_validate(payload["signal"]) if payload else None

    # Positions

    def open(
        self, signal: Signal, held: Held, costs: float, reason: str, payload: dict[str, Any]
    ) -> bool:
        """False when this signal already has a position."""
        contract = held.plan.contract
        position = position_id(signal.id)
        slim = signal.model_copy(update={"evidence": ()}).model_dump(mode="json")
        try:
            with self._sessions.begin() as session:
                session.add(
                    PositionRow(
                        id=position, signal_id=signal.id, symbol=signal.symbol,
                        instrument_key=contract.instrument_key, option_type=contract.kind,
                        expiry=contract.expiry, lot_size=contract.lot_size,
                        quantity_opened=held.quantity, quantity_open=held.quantity,
                        entry_price=held.paid, stop_loss=held.stop.price,
                        opened_at=held.bought_at, closed_at=None,
                        state=held.model_dump(mode="json"),
                    )
                )  # fmt: skip
                session.flush()
                session.add(
                    FillRow(id=_id(position, "open"), position_id=position, side="OPEN",
                            quantity=held.quantity, price=held.paid, costs=costs, reason="ENTRY",
                            at=held.bought_at)
                )  # fmt: skip
                session.merge(
                    EntryRow(signal_id=signal.id, at=held.bought_at, outcome="OPENED",
                             reason=reason, payload={"signal": slim, **payload})
                )  # fmt: skip
        except IntegrityError:
            return False
        return True

    def held(self) -> tuple[dict[str, Held], list[str]]:
        """Open positions by id, and the ids that cannot be read. One bad row does not keep
        the others from being closed."""
        found, broken = {}, []
        with self._sessions() as session:
            rows = session.scalars(
                select(PositionRow)
                .where(PositionRow.quantity_open > 0)
                .order_by(PositionRow.opened_at, PositionRow.id)
            )
            for row in rows:
                try:
                    held = Held.model_validate(row.state)
                    if held.quantity != row.quantity_open:
                        raise ValueError("its state and its open quantity differ")
                    found[row.id] = held
                except ValueError as error:
                    log.error("Position %s (%s) cannot be read: %s", row.id, row.symbol, error)
                    broken.append(row.id)
        return found, broken

    def update(
        self, position: str, before: Held, after: Held, sales: Sequence[Closing]
    ) -> bool:
        """Store a check and its sales. False when another process changed the position first;
        then nothing is written."""
        left = before.quantity - sum(s.quantity for s in sales)
        if left != after.quantity or left < 0:
            raise ValueError("The sales do not match the quantity that is left.")
        with self._sessions.begin() as session:
            newest = session.scalar(
                select(FillRow.at).where(FillRow.position_id == position)
                .order_by(FillRow.at.desc()).limit(1)
            )  # fmt: skip
            times = []
            for sale in sales:
                # A bar can arrive after a later sale was made; fills stay in time order.
                newest = max(sale.at, newest) if newest else sale.at
                times.append(newest)
            changed = session.execute(
                update(PositionRow)
                .where(PositionRow.id == position, PositionRow.quantity_open == before.quantity)
                .values(
                    quantity_open=left, stop_loss=after.stop.price,
                    state=after.model_dump(mode="json"),
                    closed_at=times[-1] if times and left == 0 else None,
                )
            )  # fmt: skip
            if changed.rowcount != 1:
                return False
            quantity = before.quantity
            for sale, moment in zip(sales, times, strict=True):
                session.add(
                    FillRow(id=_id(position, "close", quantity), position_id=position,
                            side="CLOSE", quantity=sale.quantity, price=sale.price,
                            costs=sale.costs, reason=sale.reason, at=moment)
                )  # fmt: skip
                quantity -= sale.quantity
        return True

    def recent(self, symbol: str, now: datetime) -> tuple[int, datetime | None, bool]:
        """For buying a stock again: entries today, the last exit, and whether one is open."""
        midnight = datetime.combine(now.astimezone(IST).date(), time(0), IST)
        with self._sessions() as session:
            rows = session.scalars(
                select(PositionRow).where(
                    PositionRow.symbol == symbol,
                    PositionRow.opened_at >= midnight - timedelta(days=60),
                )
            ).all()
        exits = [r.closed_at for r in rows if r.closed_at]
        return (
            sum(r.opened_at >= midnight for r in rows),
            max(exits, default=None),
            any(r.quantity_open for r in rows),
        )
