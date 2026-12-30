"""Stores and reads external items: news, results, corporate actions, foreign closes.

They share the `external_event` table. A fact that changes gets a new row, and the old one
stays, so that a past moment still returns what was known then. Each successful look-up leaves
a row of its own, because finding nothing is an answer and not looking is not.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Collection, Sequence
from datetime import datetime, timedelta

from sqlalchemy import Engine, func, or_, select
from sqlalchemy.orm import Session, sessionmaker

from falcon.contracts import DataStatus, ExternalItem, Provenance
from falcon.core.clock import now
from falcon.core.db import ExternalEvent, session_factory
from falcon.data.config import DataConfig
from falcon.data.quality import Issue, QualityLog
from falcon.data.store import Saved

WITHDRAWN = "WITHDRAWN"
_LOOKUP = "lookup:"
_MAX_KEY = 100


def _name(symbol: str | None, key: str) -> str:
    """The key with its stock, since one article can be about several. Long ones are hashed."""
    if len(key) > _MAX_KEY:
        key = "sha256-" + hashlib.sha256(key.encode()).hexdigest()
    return f"{symbol or '*'}|{key}"


def _split(dedupe_key: str) -> tuple[str, int]:
    name, _, version = dedupe_key.rpartition("#")
    return name, int(version)


def _of(kind: str, symbol: str | None) -> tuple:
    same = ExternalEvent.symbol.is_(None) if symbol is None else ExternalEvent.symbol == symbol
    return (ExternalEvent.kind == kind, same)


class ExternalStore:
    def __init__(
        self,
        engine: Engine,
        config: DataConfig,
        log: QualityLog,
        clock: Callable[[], datetime] = now,
    ) -> None:
        self._sessions = session_factory(engine)
        self._log = log
        self._clock = clock
        self._tolerance = timedelta(seconds=config.clock_tolerance_seconds)

    def save(self, kind: str, symbol: str | None, items: Sequence[ExternalItem]) -> Saved:
        """Store the answer of one successful look-up, also when it is empty.

        The same fact again changes nothing. It is a new version when its payload, address,
        source, status or `disclosed` differ; another `data_ts` alone is not a change, because
        some sources give no time and are stamped on arrival.
        """
        received = self._clock()
        good: dict[str, ExternalItem] = {}
        duplicate = rejected = 0
        for item in items:
            if (item.kind, item.symbol) != (kind, symbol):
                raise ValueError(f"{item.key} is not a {kind} item of {symbol or 'the market'}.")
            origin = item.provenance
            if origin.data_ts > received + self._tolerance:
                rejected += 1
                self._log.add(Issue.FUTURE_TIME, origin.source, f"{kind} {symbol or '*'}")
                continue
            name = _name(symbol, item.key)
            if name in good:
                duplicate += 1
                self._log.add(Issue.DUPLICATE, origin.source, f"{kind} {symbol or '*'}")
            good[name] = item
        new = changed = 0
        with self._sessions.begin() as session:
            known = self._newest(session, kind, symbol)
            for name, item in good.items():
                version, old = known.get(name, (-1, None))
                if old is not None and _same(old, item):
                    duplicate += 1
                    continue
                new += old is None
                changed += old is not None
                origin = item.provenance
                session.add(
                    ExternalEvent(
                        kind=kind, symbol=symbol, dedupe_key=f"{name}#{version + 1}",
                        url=item.url, disclosed=item.disclosed,
                        payload={"key": item.key, "item": item.payload}, source=origin.source,
                        # A clock slightly ahead of ours must not hide the item from itself.
                        data_ts=min(origin.data_ts, received), received_ts=received,
                        status=origin.status.value,
                    )
                )  # fmt: skip
            self._looked(session, kind, symbol, received)
        return Saved(new=new, changed=changed, duplicate=duplicate, rejected=rejected)

    def withdraw(self, kind: str, symbol: str | None, keys: Collection[str]) -> int:
        """For what the source no longer lists, such as a cancelled event. The past keeps it."""
        received = self._clock()
        gone = 0
        with self._sessions.begin() as session:
            known = self._newest(session, kind, symbol)
            for key in set(keys):
                name = _name(symbol, key)
                version, old = known.get(name, (-1, None))
                if old is None or old.status == WITHDRAWN:
                    continue
                gone += 1
                session.add(
                    ExternalEvent(
                        kind=kind, symbol=symbol, dedupe_key=f"{name}#{version + 1}", url=old.url,
                        disclosed=old.disclosed, payload=old.payload, source=old.source,
                        data_ts=received, received_ts=received, status=WITHDRAWN,
                    )
                )  # fmt: skip
        return gone

    @staticmethod
    def _newest(
        session: Session, kind: str, symbol: str | None
    ) -> dict[str, tuple[int, ExternalEvent]]:
        out: dict[str, tuple[int, ExternalEvent]] = {}
        for row in session.scalars(select(ExternalEvent).where(*_of(kind, symbol))):
            name, version = _split(row.dedupe_key)
            if name not in out or version > out[name][0]:
                out[name] = (version, row)
        return out

    @staticmethod
    def _looked(session: Session, kind: str, symbol: str | None, at: datetime) -> None:
        key = f"{symbol or '*'}|{at.isoformat()}"
        lookup = _LOOKUP + kind
        if session.scalar(
            select(ExternalEvent.id).where(
                ExternalEvent.kind == lookup, ExternalEvent.dedupe_key == key
            )
        ):
            return
        session.add(
            ExternalEvent(
                kind=lookup, symbol=symbol, dedupe_key=key, url=None, disclosed=False, payload={},
                source="falcon", data_ts=at, received_ts=at, status=DataStatus.VALID.value,
            )
        )  # fmt: skip


def _same(row: ExternalEvent, item: ExternalItem) -> bool:
    return (row.payload["item"], row.url, row.source, row.status, row.disclosed) == (
        item.payload, item.url, item.provenance.source, item.provenance.status.value,
        item.disclosed,
    )  # fmt: skip


def read_items(
    sessions: sessionmaker,
    kind: str,
    symbol: str | None,
    as_of: datetime,
    since: datetime | None,
    backfilled: bool,
) -> tuple[ExternalItem, ...]:
    """See `falcon.contracts.ExternalData.external`."""
    query = select(ExternalEvent).where(*_of(kind, symbol), ExternalEvent.data_ts <= as_of)
    if not backfilled:
        query = query.where(ExternalEvent.received_ts <= as_of)
    if since is not None:
        # A later version can carry an earlier time, so versions after the first are always read.
        first = ExternalEvent.dedupe_key.endswith("#0")
        query = query.where(or_(ExternalEvent.data_ts >= since, ~first))
    newest: dict[str, tuple[int, ExternalEvent]] = {}
    with sessions() as session:
        for row in session.scalars(query):
            name, version = _split(row.dedupe_key)
            if name not in newest or version > newest[name][0]:
                newest[name] = (version, row)
    rows = [
        row for _, row in newest.values()
        if row.status != WITHDRAWN and (since is None or row.data_ts >= since)
    ]  # fmt: skip
    rows.sort(key=lambda row: (row.data_ts, row.id))
    return tuple(
        ExternalItem(
            kind=kind, key=row.payload["key"], symbol=symbol, disclosed=row.disclosed,
            url=row.url, payload=row.payload["item"],
            provenance=Provenance(
                source=row.source, data_ts=row.data_ts, received_ts=row.received_ts,
                status=DataStatus(row.status),
            ),
        )
        for row in rows
    )  # fmt: skip


def last_lookup(
    sessions: sessionmaker, kind: str, symbol: str | None, as_of: datetime
) -> datetime | None:
    with sessions() as session:
        return session.scalar(
            select(func.max(ExternalEvent.data_ts)).where(
                *_of(_LOOKUP + kind, symbol), ExternalEvent.data_ts <= as_of
            )
        )
