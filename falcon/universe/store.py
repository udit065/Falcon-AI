"""Stores one universe a day and answers what was listed on any stored day.

`contract` holds each contract's newest terms. When NSE changes the terms of a live
contract (a bonus issue or split changes its lot size and strike), the terms before the
change are kept as an `external_event`, so a past date still returns what was true then.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from sqlalchemy import Engine, bindparam, delete, func, insert, select, update
from sqlalchemy.orm import Session

from falcon.contracts import Contract, DataStatus, Stock
from falcon.core.db import Contract as ContractRow
from falcon.core.db import DataQualityLog, ExternalEvent, UniverseMember, session_factory
from falcon.universe.config import UniverseConfig, load
from falcon.universe.instruments import SOURCE, Snapshot, UniverseError

CHANGE = "contract_change"
_TERMS = ("symbol", "kind", "strike", "lot_size", "tick_size", "trading_symbol")


@dataclass(frozen=True)
class Saved:
    trade_date: date
    eligible: int
    contracts: int
    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed_contracts: int
    issues: Counter[str]


class StoredUniverse:
    """Implements `falcon.contracts.Universe` over the database.

    A day without its own list (a weekend, or a missed run) uses the last one before it,
    up to `max_age_days` old. Before the first stored day the answer is empty: today's
    list is never used for the past.
    """

    def __init__(self, engine: Engine, config: UniverseConfig | None = None) -> None:
        self._sessions = session_factory(engine)
        self._config = config or load()

    # Reading

    def stocks(self, on: date) -> Sequence[Stock]:
        with self._sessions() as session:
            day = self._day(session, on)
            if day is None:
                return ()
            members = session.scalars(
                select(UniverseMember)
                .where(UniverseMember.trade_date == day, UniverseMember.eligible)
                .order_by(UniverseMember.symbol)
            ).all()
            if on > day:
                # The last contracts of a stock may have expired since that list.
                live = set(
                    session.scalars(select(ContractRow.symbol).where(*_listed(day, on)).distinct())
                )
                members = [m for m in members if m.symbol in live]
            return tuple(Stock(symbol=m.symbol, instrument_key=m.instrument_key) for m in members)

    def contracts(self, symbol: str, on: date) -> Sequence[Contract]:
        """Nearest expiry first; in each expiry the future, then options by strike."""
        with self._sessions() as session:
            day = self._day(session, on)
            if day is None:
                return ()
            before = _terms_before_changes(session, day)
            renamed = [key for key, terms in before.items() if terms["symbol"] == symbol]
            rows = list(
                session.scalars(
                    select(ContractRow).where(ContractRow.symbol == symbol, *_listed(day, on))
                )
            )
            seen = {(r.instrument_key, r.expiry) for r in rows}
            for key in renamed:
                row = None if key in seen else session.get(ContractRow, key)
                if row and row.first_seen <= day <= row.last_seen and row.expiry >= on:
                    rows.append(row)
        found = []
        for row in rows:
            key = (row.instrument_key, row.expiry)
            terms = before.get(key) or {name: getattr(row, name) for name in _TERMS}
            if terms["symbol"] == symbol:
                found.append(Contract(instrument_key=key[0], expiry=key[1], **terms))
        return tuple(sorted(found, key=lambda c: (c.expiry, c.strike or 0, c.kind)))

    def _day(self, session: Session, on: date) -> date | None:
        day = session.scalar(
            select(func.max(UniverseMember.trade_date)).where(UniverseMember.trade_date <= on)
        )
        if day is None or on - day > timedelta(days=self._config.max_age_days):
            return None
        return day

    # Writing

    def save(self, snapshot: Snapshot) -> Saved:
        """All or nothing. Saving the same day again replaces that day."""
        day = snapshot.trade_date
        eligible = snapshot.stocks.keys() - snapshot.ineligible.keys()
        with self._sessions.begin() as session:
            newest = session.scalar(select(func.max(UniverseMember.trade_date)))
            if newest is not None and newest > day:
                raise UniverseError(f"The file is from {day}, but {newest} is already stored.")
            previous = session.scalar(
                select(func.max(UniverseMember.trade_date)).where(UniverseMember.trade_date < day)
            )
            members = {
                m.symbol: m
                for m in session.scalars(
                    select(UniverseMember).where(UniverseMember.trade_date == previous)
                )
            }
            was = {symbol for symbol, m in members.items() if m.eligible}
            self._check_size(len(eligible), len(was))

            session.execute(delete(UniverseMember).where(UniverseMember.trade_date == day))
            session.execute(insert(UniverseMember), _members(snapshot, members, previous))
            changed = _save_contracts(session, snapshot, previous)
            # The same file read twice must not count its problems twice.
            session.execute(
                delete(DataQualityLog).where(
                    DataQualityLog.source == SOURCE, DataQualityLog.at == snapshot.data_ts
                )
            )
            for (issue, subject), count in snapshot.issues.items():
                session.add(
                    DataQualityLog(
                        at=snapshot.data_ts,
                        source=SOURCE,
                        subject=subject[:96],
                        issue=issue,
                        detail={"trade_date": day.isoformat()},
                        count=count,
                    )  # fmt: skip
                )
        totals: Counter[str] = Counter()
        for (issue, _), count in snapshot.issues.items():
            totals[issue] += count
        return Saved(
            trade_date=day,
            eligible=len(eligible),
            contracts=len(snapshot.contracts),
            added=tuple(sorted(eligible - was)) if previous else (),
            removed=tuple(sorted(was - eligible)),
            changed_contracts=changed,
            issues=totals,
        )

    def _check_size(self, count: int, before: int) -> None:
        """NSE changes a few stocks at a time, so a big fall means a broken file."""
        if count < self._config.min_stocks:
            raise UniverseError(f"Only {count} F&O stocks in the file; it looks incomplete.")
        if count < before * (1 - self._config.max_drop_pct / 100):
            raise UniverseError(f"F&O stocks fell from {before} to {count}; not stored.")


def _listed(day: date, on: date) -> tuple[Any, ...]:
    return (ContractRow.first_seen <= day, ContractRow.last_seen >= day, ContractRow.expiry >= on)


def _terms_before_changes(session: Session, day: date) -> dict[tuple[str, date], dict[str, Any]]:
    """For contracts changed after `day`: their terms on `day`. Empty for a live run."""
    out: dict[tuple[str, date], dict[str, Any]] = {}
    newest_first = select(ExternalEvent.payload).where(ExternalEvent.kind == CHANGE)
    for payload in session.scalars(newest_first.order_by(ExternalEvent.data_ts.desc())):
        if date.fromisoformat(payload["changed_on"]) <= day:
            break
        key = (payload["instrument_key"], date.fromisoformat(payload["expiry"]))
        out[key] = payload["before"]
    return out


def _provenance(snapshot: Snapshot) -> dict[str, Any]:
    return {
        "source": SOURCE, "data_ts": snapshot.data_ts, "received_ts": snapshot.received_ts,
        "status": DataStatus.VALID.value,
    }  # fmt: skip


def _members(
    snapshot: Snapshot, before: dict[str, UniverseMember], previous: date | None
) -> list[dict[str, Any]]:
    """Every stock in the file, and every stock ever stored that is no longer in it."""
    common = {"trade_date": snapshot.trade_date, **_provenance(snapshot)}
    rows = [
        {
            **common, "symbol": symbol, "instrument_key": stock.instrument_key,
            "eligible": symbol not in snapshot.ineligible,
            "reason": snapshot.ineligible.get(symbol),
        }
        for symbol, stock in snapshot.stocks.items()
    ]  # fmt: skip
    names = {stock.instrument_key: symbol for symbol, stock in snapshot.stocks.items()}
    for symbol, member in before.items():
        if symbol in snapshot.stocks:
            continue
        if member.instrument_key in names:
            reason = f"Now listed as {names[member.instrument_key]}."
        elif member.eligible:
            reason = f"No F&O contracts since the list of {previous}."
        else:
            reason = member.reason
        rows.append(
            {
                **common, "symbol": symbol, "instrument_key": member.instrument_key,
                "eligible": False, "reason": reason,
            }
        )  # fmt: skip
    return rows


def _save_contracts(session: Session, snapshot: Snapshot, previous: date | None) -> int:
    """Add new contracts, mark the known ones as seen, and record changed terms."""
    day = snapshot.trade_date
    table = ContractRow.__table__
    # A first run of the same day may have stored contracts that a corrected file drops.
    session.execute(delete(ContractRow).where(ContractRow.first_seen == day))
    if previous is not None:
        session.execute(
            update(ContractRow).where(ContractRow.last_seen == day).values(last_seen=previous)
        )
    known = {
        (row.instrument_key, row.expiry): {name: getattr(row, name) for name in _TERMS}
        for row in session.execute(select(table).where(table.c.expiry >= day))
    }
    recorded = set(
        session.scalars(select(ExternalEvent.dedupe_key).where(ExternalEvent.kind == CHANGE))
    )
    stamp = _provenance(snapshot)
    new, seen, events = [], [], []
    changed = 0
    for (key, expiry), contract in snapshot.contracts.items():
        terms = {name: getattr(contract, name) for name in _TERMS}
        old = known.get((key, expiry))
        if old is None:
            new.append(
                {
                    "instrument_key": key, "expiry": expiry, **terms, **stamp,
                    "first_seen": day, "last_seen": day,
                }
            )  # fmt: skip
            continue
        seen.append({"b_key": key, "b_expiry": expiry, "last_seen": day, **terms, **stamp})
        if old == terms:
            continue
        changed += 1
        dedupe = f"{key}|{expiry}|{day}"
        if dedupe not in recorded:
            events.append(
                {
                    **stamp, "kind": CHANGE, "symbol": old["symbol"], "dedupe_key": dedupe,
                    "url": None, "disclosed": True,
                    "payload": {
                        "instrument_key": key, "expiry": expiry.isoformat(),
                        "changed_on": day.isoformat(), "before": old, "after": terms,
                    },
                }
            )  # fmt: skip
    connection = session.connection()
    if new:
        connection.execute(insert(table), new)
    if seen:
        match = (table.c.instrument_key == bindparam("b_key")) & (
            table.c.expiry == bindparam("b_expiry")
        )
        connection.execute(update(table).where(match), seen)
    if events:
        connection.execute(insert(ExternalEvent.__table__), events)
    return changed
