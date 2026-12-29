"""Writes market data. Nothing enters the database without passing a check here."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

from sqlalchemy import Engine, func, select
from sqlalchemy.dialects import postgresql, sqlite

from falcon.contracts import (
    Candle,
    Contract,
    DataStatus,
    Greeks,
    OptionChain,
    OptionLeg,
    Provenance,
    Quote,
    Timeframe,
)
from falcon.core.clock import now
from falcon.core.db import CandleRow, ChainSnapshot, QuoteRow, session_factory
from falcon.data.config import DataConfig
from falcon.data.quality import (
    Issue,
    QualityLog,
    candle_problem,
    chain_score,
    crossed,
    quote_score,
    with_status,
    worst,
)
from falcon.data.sessions import known_at
from falcon.data.upstox import FEED

_VALUES = ("open", "high", "low", "close", "volume", "oi")


@dataclass(frozen=True)
class Saved:
    new: int = 0
    changed: int = 0
    duplicate: int = 0
    rejected: int = 0


class Store:
    def __init__(
        self,
        engine: Engine,
        config: DataConfig,
        log: QualityLog,
        clock: Callable[[], datetime] = now,
    ) -> None:
        self.sessions = session_factory(engine)
        self._insert = postgresql.insert if engine.dialect.name == "postgresql" else sqlite.insert
        self._config = config
        self._log = log
        self._clock = clock

    # Candles

    def save_candles(
        self,
        key: str,
        candles: Sequence[Candle],
        source: str,
        *,
        known: Callable[[str, datetime, Timeframe], datetime] = known_at,
    ) -> Saved:
        """Saving the same bars twice changes nothing.

        The exchange's history replaces bars built from the live feed, and never the
        other way round. All candles in one call must share a timeframe.
        """
        received = self._clock()
        good: dict[datetime, tuple[Candle, datetime]] = {}
        duplicate = rejected = 0
        for candle in candles:
            data_ts = known(key, candle.start, candle.timeframe)
            problem = candle_problem(key, candle, data_ts, received)
            if problem is not None:
                rejected += 1
                # The bar still forming is normal in Upstox's answer for today.
                if problem is not Issue.NOT_CLOSED:
                    self._log.add(problem, source, key, start=candle.start.isoformat())
                continue
            if candle.start in good:
                duplicate += 1
                self._log.add(Issue.DUPLICATE, source, key, start=candle.start.isoformat())
            good[candle.start] = (candle, data_ts)
        if not good:
            return Saved(duplicate=duplicate, rejected=rejected)

        timeframe = candles[0].timeframe
        rows: list[dict[str, Any]] = []
        new = changed = 0
        latest = max(good)
        with self.sessions.begin() as session:
            existing = {
                row.start: row
                for row in session.scalars(
                    select(CandleRow).where(
                        CandleRow.instrument_key == key,
                        CandleRow.timeframe == timeframe.value,
                        CandleRow.start.between(min(good), latest),
                    )
                )
            }
            for start, (candle, data_ts) in good.items():
                old = existing.get(start)
                if old is None:
                    new += 1
                elif old.source != FEED and source == FEED:
                    duplicate += 1
                    continue
                elif old.source == source and all(
                    getattr(old, name) == getattr(candle, name) for name in _VALUES
                ):
                    duplicate += 1
                    # Records that history was asked again up to this moment (see market.py).
                    if start == latest and source != FEED:
                        old.received_ts = received
                    continue
                else:
                    changed += 1
                    self._note_difference(key, old, candle, source)
                rows.append(
                    {
                        "instrument_key": key,
                        "timeframe": timeframe.value,
                        "start": start,
                        **{name: getattr(candle, name) for name in _VALUES},
                        "source": source,
                        "data_ts": data_ts,
                        "received_ts": received,
                        "status": DataStatus.VALID.value,
                    }
                )
            for i in range(0, len(rows), 500):
                statement = self._insert(CandleRow).values(rows[i : i + 500])
                session.execute(
                    statement.on_conflict_do_update(
                        index_elements=["instrument_key", "timeframe", "start"],
                        set_={
                            name: statement.excluded[name]
                            for name in (*_VALUES, "source", "data_ts", "received_ts", "status")
                        },
                    )
                )
        return Saved(new, changed, duplicate, rejected)

    def _note_difference(self, key: str, old: CandleRow, candle: Candle, source: str) -> None:
        gap = max(
            abs(getattr(candle, n) / getattr(old, n) - 1) * 100
            for n in ("open", "high", "low", "close")
        )
        if old.source == source:
            issue = Issue.REVISED
        elif gap > self._config.conflict_pct:
            issue = Issue.CONFLICT
        else:
            return
        self._log.add(
            issue, source, key,
            start=candle.start.isoformat(), was=old.close, now=candle.close, pct=round(gap, 3),
        )  # fmt: skip

    def candle_span(self, key: str, timeframe: Timeframe) -> tuple[datetime, datetime] | None:
        """Start of the first and last bar that came from the exchange's history."""
        with self.sessions() as session:
            first, last = session.execute(
                select(func.min(CandleRow.start), func.max(CandleRow.start)).where(
                    CandleRow.instrument_key == key,
                    CandleRow.timeframe == timeframe.value,
                    CandleRow.source != FEED,
                )
            ).one()
        return (first, last) if first else None

    def closes(self, key: str, timeframe: Timeframe, since: datetime) -> dict[datetime, float]:
        with self.sessions() as session:
            return dict(
                session.execute(
                    select(CandleRow.start, CandleRow.close).where(
                        CandleRow.instrument_key == key,
                        CandleRow.timeframe == timeframe.value,
                        CandleRow.source != FEED,
                        CandleRow.start >= since,
                    )
                ).all()
            )

    # Quotes and chains

    def _future(self, data_ts: datetime, received: datetime, source: str, subject: str) -> bool:
        limit = received + timedelta(seconds=self._config.clock_tolerance_seconds)
        if data_ts <= limit:
            return False
        self._log.add(Issue.FUTURE_TIME, source, subject, data_ts=data_ts.isoformat())
        return True

    def save_quotes(self, quotes: Sequence[Quote]) -> Saved:
        rows = []
        rejected = 0
        for quote in quotes:
            origin = quote.provenance
            if self._future(
                origin.data_ts, origin.received_ts, origin.source, quote.instrument_key
            ):
                rejected += 1
                continue
            status = origin.status
            if crossed(quote.bid, quote.ask):
                status = worst(status, DataStatus.CONFLICTING)
                self._log.add(Issue.CONFLICT, origin.source, quote.instrument_key, why="ask < bid")
            rows.append(
                {
                    **quote.model_dump(exclude={"provenance"}),
                    "source": origin.source,
                    "data_ts": origin.data_ts,
                    "received_ts": origin.received_ts,
                    "status": status.value,
                }
            )
        new = 0
        with self.sessions.begin() as session:
            for i in range(0, len(rows), 500):
                statement = self._insert(QuoteRow).values(rows[i : i + 500])
                new += session.execute(statement.on_conflict_do_nothing()).rowcount
        return Saved(new=new, duplicate=len(rows) - new, rejected=rejected)

    def save_chain(self, chain: OptionChain) -> Saved:
        origin = chain.provenance
        subject = f"{chain.symbol} {chain.expiry}"
        if self._future(origin.data_ts, origin.received_ts, origin.source, subject):
            return Saved(rejected=1)
        with self.sessions.begin() as session:
            seen = session.scalar(
                select(ChainSnapshot.id).where(
                    ChainSnapshot.symbol == chain.symbol,
                    ChainSnapshot.expiry == chain.expiry,
                    ChainSnapshot.data_ts == origin.data_ts,
                )
            )
            if seen is not None:
                return Saved(duplicate=1)
            session.add(
                ChainSnapshot(
                    symbol=chain.symbol,
                    expiry=chain.expiry,
                    spot=chain.spot,
                    legs=[pack_leg(leg) for leg in chain.legs],
                    source=origin.source,
                    data_ts=origin.data_ts,
                    received_ts=origin.received_ts,
                    status=origin.status.value,
                )  # fmt: skip
            )
        return Saved(new=1)


# A chain is stored for every stock every few minutes, so legs are kept as short lists.

_CONTRACT = ("instrument_key", "kind", "strike", "lot_size", "tick_size", "trading_symbol")
_QUOTE = ("ltp", "bid", "ask", "bid_qty", "ask_qty", "volume", "oi", "vwap")
_GREEKS = ("iv", "delta", "gamma", "theta", "vega", "rho", "origin")


def pack_leg(leg: OptionLeg) -> list[Any]:
    return [
        [getattr(leg.contract, name) for name in _CONTRACT],
        [getattr(leg.quote, name) for name in _QUOTE] + [leg.quote.provenance.status.value],
        leg.prev_oi,
        [getattr(leg.greeks, name) for name in _GREEKS] if leg.greeks else None,
    ]


def unpack_leg(
    packed: Sequence[Any], symbol: str, expiry: date, provenance: Provenance
) -> OptionLeg:
    contract, quote, prev_oi, greeks = packed
    known = dict(zip(_CONTRACT, contract, strict=True))
    status = worst(DataStatus(quote[-1]), provenance.status)
    return OptionLeg(
        contract=Contract(symbol=symbol, expiry=expiry, **known),
        quote=Quote(
            instrument_key=known["instrument_key"],
            **dict(zip(_QUOTE, quote[:-1], strict=True)),
            provenance=provenance.model_copy(update={"status": status}),
        ),
        prev_oi=prev_oi,
        greeks=Greeks(**dict(zip(_GREEKS, greeks, strict=True))) if greeks else None,
    )


def score_chain(chain: OptionChain, status: DataStatus) -> OptionChain:
    return with_status(chain, status, chain_score(chain.legs))


def score_quote(quote: Quote, status: DataStatus) -> Quote:
    return with_status(quote, status, quote_score(quote))
