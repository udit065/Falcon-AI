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
    EquityRow,
    EvidenceRow,
    FillRow,
    HaltRow,
    PositionRow,
    QuoteRow,
    SignalRow,
    UniverseMember,
    session_factory,
)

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
    last_price: float | None
    last_price_at: datetime | None
    exit_reason: str | None

    @property
    def unrealised(self) -> float | None:
        if self.last_price is None:
            return None
        return (self.last_price - self.entry_price) * self.quantity_open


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
                quote = None
                if row.quantity_open:
                    # What it could be sold for: the bid, or the last trade without one.
                    quote = session.scalar(
                        select(QuoteRow)
                        .where(QuoteRow.instrument_key == row.instrument_key)
                        .order_by(QuoteRow.data_ts.desc())
                        .limit(1)
                    )
                out.append(
                    Position(
                        row.symbol,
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
                        last_price=(quote.bid or quote.ltp) if quote else None,
                        last_price_at=quote.data_ts if quote else None,
                        exit_reason=sold[-1].reason if sold else None,
                    )  # fmt: skip
                )
            return out
