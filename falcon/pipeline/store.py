"""Stores a scan and reads it back.

A signal and its evidence are written in one transaction. The signal's key is its stock and
time, so scanning the same moment again replaces the earlier rows and adds none.
The evidence lives only in the `evidence` table: `SignalRow.payload` leaves it out, because
it is large. Use `latest` to get whole signals.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy import Engine, delete, func, select
from sqlalchemy.dialects import postgresql, sqlite

from falcon.contracts import Decision, Signal
from falcon.core.db import EvidenceRow, SignalRow, session_factory


def dedupe_key(symbol: str, as_of: datetime) -> str:
    return f"scan|{symbol}|{as_of.astimezone(UTC).isoformat()}"


def signal_id(symbol: str, as_of: datetime) -> str:
    return str(uuid5(NAMESPACE_URL, dedupe_key(symbol, as_of)))


def review_key(position_id: str, as_of: datetime) -> str:
    return f"review|{position_id}|{as_of.astimezone(UTC).isoformat()}"


class ScanStore:
    def __init__(self, engine: Engine) -> None:
        self._sessions = session_factory(engine)
        self._insert = postgresql.insert if engine.dialect.name == "postgresql" else sqlite.insert

    def save(self, signal: Signal) -> None:
        row = {
            "id": signal.id,
            "dedupe_key": dedupe_key(signal.symbol, signal.as_of),
            "symbol": signal.symbol,
            "decision": signal.decision.value,
            "as_of": signal.as_of,
            "expires_at": signal.expires_at,
            "payload": signal.model_dump(mode="json", exclude={"evidence"}),
        }
        statement = self._insert(SignalRow).values(row)
        with self._sessions.begin() as session:
            # First, so that two scans of the same moment wait for each other here.
            session.execute(
                statement.on_conflict_do_update(
                    index_elements=["dedupe_key"],
                    set_={k: statement.excluded[k] for k in ("decision", "expires_at", "payload")},
                )
            )
            session.execute(
                delete(EvidenceRow).where(
                    EvidenceRow.symbol == signal.symbol, EvidenceRow.as_of == signal.as_of
                )
            )
            session.add_all(
                EvidenceRow(
                    symbol=e.symbol, component=e.component.value, as_of=e.as_of,
                    status=e.status.value, payload=e.model_dump(mode="json"),
                )
                for e in signal.evidence
            )  # fmt: skip

    def save_review(self, position_id: str, signal: Signal) -> None:
        """A HOLD or EXIT for an open position. One a moment; checking again replaces it."""
        key = review_key(position_id, signal.as_of)
        row = {
            "id": signal.id, "dedupe_key": key, "symbol": signal.symbol,
            "decision": signal.decision.value, "as_of": signal.as_of,
            "expires_at": signal.expires_at,
            "payload": signal.model_dump(mode="json", exclude={"evidence"}),
        }  # fmt: skip
        statement = self._insert(SignalRow).values(row)
        with self._sessions.begin() as session:
            session.execute(
                statement.on_conflict_do_update(
                    index_elements=["dedupe_key"],
                    set_={k: statement.excluded[k] for k in ("decision", "expires_at", "payload")},
                )
            )

    def latest(self) -> list[Signal]:
        """Every signal of the newest scan, with its evidence."""
        with self._sessions() as session:
            newest = session.scalar(
                select(func.max(SignalRow.as_of)).where(SignalRow.dedupe_key.startswith("scan|"))
            )
            if newest is None:
                return []
            evidence = defaultdict(list)
            for row in session.scalars(
                select(EvidenceRow).where(EvidenceRow.as_of == newest).order_by(EvidenceRow.id)
            ):
                evidence[row.symbol].append(row.payload)
            return [
                Signal.model_validate({**row.payload, "evidence": evidence[row.symbol]})
                for row in session.scalars(
                    select(SignalRow).where(
                        SignalRow.as_of == newest, SignalRow.dedupe_key.startswith("scan|")
                    )
                )
            ]

    def live_buys(self, as_of: datetime) -> list[Signal]:
        """The BUY signals still valid at `as_of`, oldest first, without their evidence."""
        buys = (Decision.BUY_CE.value, Decision.BUY_PE.value)
        with self._sessions() as session:
            return [
                Signal.model_validate({**row.payload, "evidence": ()})
                for row in session.scalars(
                    select(SignalRow)
                    .where(
                        SignalRow.decision.in_(buys),
                        SignalRow.as_of <= as_of,
                        SignalRow.expires_at > as_of,
                    )
                    .order_by(SignalRow.as_of)
                )
            ]
