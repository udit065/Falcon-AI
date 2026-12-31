"""Reads what the scanner and paper trading stored. The dashboard and Telegram both use it,
so they always show the same `Signal`. Nothing here writes to the database.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from sqlalchemy import Engine, func, inspect, select, tuple_

from falcon.contracts import Decision, PortfolioRisk, Signal, Timeframe
from falcon.core.clock import IST, now
from falcon.core.db import (
    CandleRow,
    DataQualityLog,
    EntryRow,
    EquityRow,
    EvidenceRow,
    FillRow,
    HaltRow,
    ModelRow,
    PositionRow,
    SignalRow,
    UniverseMember,
    session_factory,
)
from falcon.data.config import load as load_data
from falcon.data.market import DbMarketData
from falcon.learning.config import load as load_learning
from falcon.learning.review import Report, review
from falcon.learning.trades import lessons, signals
from falcon.paper import load as load_paper

SYNTHETIC = "synthetic"  # the source that falcon.testing gives its made-up prices
SCANS = "scan|%"  # the scanner's dedupe keys


def made_up(signals: Sequence[Signal]) -> bool:
    """True if any price behind these signals was invented for a test or a demonstration."""
    return any(
        p.source.startswith(SYNTHETIC) for s in signals for e in s.evidence for p in e.provenance
    )


@dataclass(frozen=True)
class Scan:
    """The newest signal of every stock."""

    as_of: datetime
    signals: tuple[Signal, ...]
    waiting: int
    """Stocks whose signal is still from the scan before, because this one is not done."""

    def of(self, symbol: str) -> Signal | None:
        return next((s for s in self.signals if s.symbol == symbol), None)


@dataclass(frozen=True)
class Position:
    """One paper trade. Money is in rupees, after costs."""

    symbol: str
    contract: str
    option_type: str
    expiry: date
    opened_at: datetime
    closed_at: datetime | None
    quantity_opened: int
    quantity_open: int
    entry_price: float
    stop_loss: float
    realised: float
    """From the part already sold."""
    last_price: float
    last_price_at: datetime
    targets_hit: int
    exit_reason: str | None

    @property
    def unrealised(self) -> float:
        return (self.last_price - self.entry_price) * self.quantity_open


@dataclass(frozen=True)
class Entry:
    """What paper trading did with one BUY signal."""

    symbol: str
    decision: str
    signalled_at: datetime
    outcome: str
    reason: str


@dataclass(frozen=True)
class Model:
    """A trained model, with the first reason why it may not be used, if there is one."""

    id: str
    purpose: str
    about: str
    learnt_until: datetime
    samples: int
    against: str | None
    approved: bool


@dataclass(frozen=True)
class StockList:
    on: date
    eligible: int


class Reader:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        self._sessions = session_factory(engine)

    def ready(self) -> bool:
        """Whether a scan is stored. Also False for a database without tables."""
        return inspect(self._engine).has_table(SignalRow.__tablename__) and bool(self.newest())

    def newest(self) -> datetime | None:
        with self._sessions() as session:
            return session.scalar(
                select(func.max(SignalRow.as_of)).where(SignalRow.dedupe_key.like(SCANS))
            )

    def progress(self) -> tuple[datetime | None, int]:
        """The newest scan and its stocks so far. While a scan runs, the number grows."""
        newest = self.newest()
        with self._sessions() as session:
            count = select(func.count()).where(
                SignalRow.dedupe_key.like(SCANS), SignalRow.as_of == newest
            )
            return newest, session.scalar(count) or 0

    def reasons(self, as_of: datetime) -> list[list[str]]:
        """Why each stock of one scan got its result. Much smaller than the whole signals."""
        with self._sessions() as session:
            rows = session.scalars(
                select(SignalRow.payload).where(
                    SignalRow.dedupe_key.like(SCANS), SignalRow.as_of == as_of
                )
            )
            return [payload["reasons"] for payload in rows]

    def scan(self) -> Scan | None:
        """The scanner stores stocks one at a time, so a scan can be read while it runs.
        Until it is done, the other stocks keep their signal from the scan before it."""
        newest = self.newest()
        if newest is None:
            return None
        scans = SignalRow.dedupe_key.like(SCANS)
        with self._sessions() as session:
            before = session.scalar(
                select(func.max(SignalRow.as_of)).where(scans, SignalRow.as_of < newest)
            )
            times = [newest]
            if before and before.astimezone(IST).date() == newest.astimezone(IST).date():
                times.append(before)
            rows: dict[str, SignalRow] = {}
            for row in session.scalars(
                select(SignalRow)
                .where(scans, SignalRow.as_of.in_(times))
                .order_by(SignalRow.as_of.desc(), SignalRow.symbol)
            ):
                rows.setdefault(row.symbol, row)
            signals = self._whole(session, list(rows.values()))
        return Scan(newest, signals, sum(s.as_of < newest for s in signals))

    def decided(self, decisions: Sequence[Decision], since: datetime) -> tuple[Signal, ...]:
        """Signals with one of these decisions made after `since`, oldest first."""
        with self._sessions() as session:
            rows = session.scalars(
                select(SignalRow)
                .where(
                    SignalRow.decision.in_([d.value for d in decisions]), SignalRow.as_of > since
                )
                .order_by(SignalRow.as_of, SignalRow.symbol)
            ).all()
            return self._whole(session, rows)

    @staticmethod
    def _whole(session, rows: Sequence[SignalRow]) -> tuple[Signal, ...]:
        """Signals are stored without their evidence, which has its own table."""
        found = defaultdict(list)
        keys = [(r.symbol, r.as_of) for r in rows]
        for i in range(0, len(keys), 200):
            for e in session.scalars(
                select(EvidenceRow)
                .where(tuple_(EvidenceRow.symbol, EvidenceRow.as_of).in_(keys[i : i + 200]))
                .order_by(EvidenceRow.id)
            ):
                found[e.symbol, e.as_of].append(e.payload)
        return tuple(
            Signal.model_validate({**r.payload, "evidence": found[r.symbol, r.as_of]}) for r in rows
        )

    def history(self, symbol: str, limit: int = 30) -> list[tuple[datetime, str, float]]:
        """Time, decision and score of a stock's last signals, newest first."""
        with self._sessions() as session:
            rows = session.scalars(
                select(SignalRow)
                .where(SignalRow.symbol == symbol)
                .order_by(SignalRow.as_of.desc())
                .limit(limit)
            )
            return [(r.as_of, r.decision, r.payload["score"]) for r in rows]

    def prices(self, symbol: str, until: datetime, bars: int = 375) -> list[CandleRow]:
        """The last five-minute bars, oldest first. 375 bars are five trading days."""
        with self._sessions() as session:
            key = session.scalar(
                select(UniverseMember.instrument_key)
                .where(UniverseMember.symbol == symbol)
                .order_by(UniverseMember.trade_date.desc())
                .limit(1)
            )
            rows = session.scalars(
                select(CandleRow)
                .where(
                    CandleRow.instrument_key == key,
                    CandleRow.timeframe == Timeframe.M5.value,
                    CandleRow.start < until,
                )
                .order_by(CandleRow.start.desc())
                .limit(bars)
            )
            return list(rows)[::-1]

    def stock_list(self) -> StockList | None:
        with self._sessions() as session:
            day = session.scalar(select(func.max(UniverseMember.trade_date)))
            if day is None:
                return None
            count = session.scalar(
                select(func.count()).where(
                    UniverseMember.trade_date == day, UniverseMember.eligible.is_(True)
                )
            )
            return StockList(day, count or 0)

    def data_problems(self, hours: float = 24) -> list[tuple[str, str, int, datetime]]:
        """Issue, source, how often, and when last."""
        with self._sessions() as session:
            return [
                tuple(row)
                for row in session.execute(
                    select(
                        DataQualityLog.issue,
                        DataQualityLog.source,
                        func.sum(DataQualityLog.count),
                        func.max(DataQualityLog.at),
                    )
                    .where(DataQualityLog.at >= now() - timedelta(hours=hours))
                    .group_by(DataQualityLog.issue, DataQualityLog.source)
                    .order_by(func.sum(DataQualityLog.count).desc())
                )
            ]

    def risk(self) -> PortfolioRisk | None:
        """The paper account as it was last checked."""
        with self._sessions() as session:
            row = session.scalar(select(EquityRow).order_by(EquityRow.at.desc()).limit(1))
            return PortfolioRisk.model_validate(row.payload) if row else None

    def stopped(self) -> str | None:
        """Why the emergency stop is on, or None when it is off."""
        with self._sessions() as session:
            row = session.scalar(select(HaltRow).order_by(HaltRow.id.desc()).limit(1))
            return row.reason if row and row.halted else None

    def positions(self) -> list[Position]:
        """Every paper trade, newest first."""
        with self._sessions() as session:
            fills = defaultdict(list)
            for fill in session.scalars(select(FillRow).order_by(FillRow.at)):
                fills[fill.position_id].append(fill)
            out = []
            for row in session.scalars(
                select(PositionRow).order_by(PositionRow.opened_at.desc())
            ).all():
                sold = [f for f in fills[row.id] if f.side == "CLOSE"]
                state = row.state  # what paper trading itself last knew about the position
                out.append(
                    Position(
                        row.symbol,
                        state["plan"]["contract"]["trading_symbol"],
                        row.option_type,
                        row.expiry,
                        row.opened_at,
                        row.closed_at,
                        row.quantity_opened,
                        row.quantity_open,
                        row.entry_price,
                        row.stop_loss,
                        realised=sum(f.quantity * (f.price - row.entry_price) for f in sold)
                        - sum(f.costs for f in fills[row.id]),
                        last_price=state["last_bid"],
                        last_price_at=datetime.fromisoformat(state["last_bid_at"]),
                        targets_hit=state["targets_hit"],
                        exit_reason=", ".join(dict.fromkeys(f.reason for f in sold)) or None,
                    )  # fmt: skip
                )
            return out

    def entries(self, limit: int = 30) -> list[Entry]:
        """BUY signals and what became of them, newest first."""
        with self._sessions() as session:
            rows = session.execute(
                select(SignalRow, EntryRow)
                .join(EntryRow, EntryRow.signal_id == SignalRow.id)
                .order_by(SignalRow.as_of.desc(), SignalRow.symbol)
                .limit(limit)
            )
            return [Entry(s.symbol, s.decision, s.as_of, e.outcome, e.reason) for s, e in rows]

    def models(self) -> list[Model]:
        """Every trained model, newest first."""
        with self._sessions() as session:
            out = []
            for row in session.scalars(select(ModelRow).order_by(ModelRow.trained_at.desc())):
                report = row.metrics["report"]
                against = report["against"]
                out.append(
                    Model(
                        row.id,
                        row.purpose,
                        report["about"],
                        row.train_until,
                        report["samples"],
                        against[0] if against else None,
                        row.approved_at is not None,
                    )
                )
            return out

    def learned(self, at: datetime, prices: bool = True) -> Report:
        """The learning report. `prices`: also look at what happened after each exit."""
        data = DbMarketData(self._engine, load_data()) if prices else None
        settings = load_learning()
        found = lessons(self._engine, at, settings, load_paper(), data)
        return review(found, signals(self._engine), at, settings)
