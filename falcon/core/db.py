"""Database schema. SQLite on a laptop, PostgreSQL on a server; same tables.

The whole schema lives here so that pieces share tables rather than each adding
their own. Times are stored in UTC and come back timezone-aware.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

from sqlalchemy import (
    JSON,
    CheckConstraint,
    Date,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    TypeDecorator,
    UniqueConstraint,
    create_engine,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from falcon.core.config import database_url
# ruff: noqa: I001


class UtcDateTime(TypeDecorator[datetime]):
    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("Naive datetime: every timestamp must carry a timezone.")
        return value.astimezone(UTC)

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


class Base(DeclarativeBase):
    type_annotation_map = {datetime: UtcDateTime, dict: JSON, list: JSON}


class Provenanced:
    """Part 6: every external data point carries its source and both timestamps."""

    source: Mapped[str] = mapped_column(String(64))
    data_ts: Mapped[datetime]
    received_ts: Mapped[datetime]
    status: Mapped[str] = mapped_column(String(16))


class UniverseMember(Provenanced, Base):
    """One row per stock per day, kept forever: this prevents survivorship bias."""

    __tablename__ = "universe_member"
    trade_date: Mapped[date] = mapped_column(Date, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    instrument_key: Mapped[str] = mapped_column(String(64))
    eligible: Mapped[bool]
    reason: Mapped[str | None]


class Contract(Provenanced, Base):
    """Lot size belongs to the contract, because NSE changes lots between expiries."""

    __tablename__ = "contract"
    # Exchange tokens are reused after expiry, so the key alone is not unique over time.
    instrument_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    expiry: Mapped[date] = mapped_column(Date, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    kind: Mapped[str] = mapped_column(String(3))
    strike: Mapped[float | None]
    lot_size: Mapped[int]
    tick_size: Mapped[float]
    trading_symbol: Mapped[str] = mapped_column(String(64))
    first_seen: Mapped[date] = mapped_column(Date)
    last_seen: Mapped[date] = mapped_column(Date)
    __table_args__ = (CheckConstraint("kind in ('FUT','CE','PE')", name="contract_kind"),)


class CandleRow(Provenanced, Base):
    __tablename__ = "candle"
    instrument_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    timeframe: Mapped[str] = mapped_column(String(4), primary_key=True)
    start: Mapped[datetime] = mapped_column(primary_key=True)
    open: Mapped[float]
    high: Mapped[float]
    low: Mapped[float]
    close: Mapped[float]
    volume: Mapped[float]
    oi: Mapped[float | None]


class PastBarsRow(Base):
    """All past bars of one option or future in one packed value (falcon/data/past.py).

    Years of 5-minute option bars would need tens of gigabytes as `candle` rows. A row
    without data is a contract that never traded, or that Upstox refused (`problem`).
    """

    __tablename__ = "past_bars"
    instrument_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    timeframe: Mapped[str] = mapped_column(String(4), primary_key=True)
    bars: Mapped[int]
    data: Mapped[bytes | None] = mapped_column(LargeBinary)
    problem: Mapped[str | None]
    received_ts: Mapped[datetime]


class PastStockRow(Base):
    """The past expiries of one share, as answered by Upstox. An empty list: never in F&O."""

    __tablename__ = "past_stock"
    instrument_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32))
    expiries: Mapped[list]
    received_ts: Mapped[datetime]


class PastExpiryRow(Base):
    """One expiry of one stock: whether its option prices have all been loaded."""

    __tablename__ = "past_expiry"
    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    expiry: Mapped[date] = mapped_column(Date, primary_key=True)
    done_at: Mapped[datetime | None]
    # What was loaded, and how prices were rescaled after a split or bonus.
    detail: Mapped[dict]


class QuoteRow(Provenanced, Base):
    """Price, best bid and ask at one moment. Written about once a minute per instrument."""

    __tablename__ = "quote_snapshot"
    instrument_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    # The same column as Provenanced.data_ts, here also part of the key.
    data_ts: Mapped[datetime] = mapped_column(primary_key=True)
    ltp: Mapped[float]
    bid: Mapped[float | None]
    ask: Mapped[float | None]
    bid_qty: Mapped[int | None]
    ask_qty: Mapped[int | None]
    volume: Mapped[float | None]
    oi: Mapped[float | None]
    vwap: Mapped[float | None]


class ChainSnapshot(Provenanced, Base):
    __tablename__ = "chain_snapshot"
    id: Mapped[int] = mapped_column(primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32))
    expiry: Mapped[date] = mapped_column(Date)
    spot: Mapped[float]
    legs: Mapped[list]
    __table_args__ = (Index("ix_chain_lookup", "symbol", "expiry", "data_ts"),)


class EvidenceRow(Base):
    __tablename__ = "evidence"
    id: Mapped[int] = mapped_column(primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32))
    component: Mapped[str] = mapped_column(String(32))
    as_of: Mapped[datetime]
    status: Mapped[str] = mapped_column(String(16))
    payload: Mapped[dict]
    __table_args__ = (Index("ix_evidence_lookup", "symbol", "component", "as_of"),)


class SignalRow(Base):
    __tablename__ = "signal"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    dedupe_key: Mapped[str] = mapped_column(String(160), unique=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    decision: Mapped[str] = mapped_column(String(16))
    as_of: Mapped[datetime] = mapped_column(index=True)
    expires_at: Mapped[datetime]
    payload: Mapped[dict]


class PositionRow(Base):
    """Long option positions only. The constraints make a short position impossible to store."""

    __tablename__ = "paper_position"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    signal_id: Mapped[str] = mapped_column(ForeignKey("signal.id"), unique=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    instrument_key: Mapped[str] = mapped_column(String(64))
    option_type: Mapped[str] = mapped_column(String(2))
    expiry: Mapped[date] = mapped_column(Date)
    lot_size: Mapped[int]
    quantity_opened: Mapped[int]
    quantity_open: Mapped[int]
    entry_price: Mapped[float]
    stop_loss: Mapped[float]
    opened_at: Mapped[datetime]
    closed_at: Mapped[datetime | None]
    state: Mapped[dict]
    __table_args__ = (
        CheckConstraint("option_type in ('CE','PE')", name="position_option_type"),
        CheckConstraint("quantity_opened > 0", name="position_long_only"),
        CheckConstraint(
            "quantity_open >= 0 and quantity_open <= quantity_opened", name="position_no_short"
        ),
    )


class FillRow(Base):
    __tablename__ = "paper_fill"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    position_id: Mapped[str] = mapped_column(ForeignKey("paper_position.id"), index=True)
    side: Mapped[str] = mapped_column(String(5))
    quantity: Mapped[int]
    price: Mapped[float]
    costs: Mapped[float]
    reason: Mapped[str] = mapped_column(String(64))
    at: Mapped[datetime]
    __table_args__ = (
        CheckConstraint("side in ('OPEN','CLOSE')", name="fill_side"),
        CheckConstraint("quantity > 0", name="fill_quantity"),
    )


class EntryRow(Base):
    """What became of each BUY signal in paper trading, so that a trade not made has a reason."""

    __tablename__ = "paper_entry"
    signal_id: Mapped[str] = mapped_column(ForeignKey("signal.id"), primary_key=True)
    at: Mapped[datetime]
    # WAITING can still change; the others are final.
    outcome: Mapped[str] = mapped_column(String(8))
    reason: Mapped[str]
    payload: Mapped[dict]
    __table_args__ = (
        CheckConstraint(
            "outcome in ('WAITING','OPENED','MISSED','REFUSED')", name="entry_outcome"
        ),
    )


class EquityRow(Base):
    """What the paper account was worth, recorded while it is watched."""

    __tablename__ = "paper_equity"
    at: Mapped[datetime] = mapped_column(primary_key=True)
    equity: Mapped[float]
    payload: Mapped[dict]


class HaltRow(Base):
    """The emergency stop. Rows are only added; the newest one says whether trading is on.

    `drawdown_reset` marks the moment the owner accepted a drawdown: the peak is measured
    afresh from there. Ending an emergency stop does not do that by itself.
    """

    __tablename__ = "trading_halt"
    id: Mapped[int] = mapped_column(primary_key=True)
    at: Mapped[datetime]
    halted: Mapped[bool]
    drawdown_reset: Mapped[bool]
    reason: Mapped[str] = mapped_column(String(256))


class ExternalEvent(Provenanced, Base):
    """News, results, corporate actions, deals and flows: one table, told apart by `kind`."""

    __tablename__ = "external_event"
    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(32))
    symbol: Mapped[str | None] = mapped_column(String(32))
    dedupe_key: Mapped[str] = mapped_column(String(160))
    url: Mapped[str | None]
    # True only for a disclosed fact; False for anything Falcon AI inferred.
    disclosed: Mapped[bool]
    payload: Mapped[dict]
    __table_args__ = (
        UniqueConstraint("kind", "dedupe_key", name="event_once"),
        Index("ix_event_lookup", "kind", "symbol", "data_ts"),
    )


class ModelRow(Base):
    __tablename__ = "model_registry"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    purpose: Mapped[str] = mapped_column(String(32))
    trained_at: Mapped[datetime]
    train_until: Mapped[datetime]
    metrics: Mapped[dict]
    # Set by the owner, never by the training job.
    approved_at: Mapped[datetime | None]


class DataQualityLog(Base):
    __tablename__ = "data_quality_log"
    id: Mapped[int] = mapped_column(primary_key=True)
    at: Mapped[datetime] = mapped_column(index=True)
    source: Mapped[str] = mapped_column(String(64))
    subject: Mapped[str] = mapped_column(String(96))
    issue: Mapped[str] = mapped_column(String(32))
    score: Mapped[float | None] = mapped_column(Float)
    detail: Mapped[dict]
    count: Mapped[int] = mapped_column(Integer, default=1)


# Several programs share the SQLite file, and only one can write at a time. The others wait this
# long for their turn; SQLite's own 5 seconds are too short on a busy computer.
LOCK_WAIT_SECONDS = 60


def make_engine(url: str | None = None) -> Engine:
    engine = create_engine(url or database_url())
    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def _pragmas(connection, _record):
            connection.execute(f"PRAGMA busy_timeout={LOCK_WAIT_SECONDS * 1000}")
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA journal_mode=WAL")

    return engine


def create_all(engine: Engine) -> None:
    Base.metadata.create_all(engine)


def session_factory(engine: Engine) -> sessionmaker:
    return sessionmaker(engine, expire_on_commit=False)
