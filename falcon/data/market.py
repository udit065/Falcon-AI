"""MarketData over the database. Live runs and backtests read through this same class."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import date, datetime, timedelta

from sqlalchemy import Engine, select

from falcon.contracts import (
    Candle,
    DataStatus,
    ExternalItem,
    OptionChain,
    Provenance,
    Quote,
    Timeframe,
)
from falcon.core.clock import IST, SESSION_CLOSE, SESSION_OPEN, bar_close
from falcon.core.db import CandleRow, ChainSnapshot, QuoteRow, session_factory
from falcon.core.db import Contract as ContractRow
from falcon.data.config import DataConfig
from falcon.data.external import last_lookup, read_items
from falcon.data.past import PastBars
from falcon.data.quality import freshness, worst
from falcon.data.sessions import FIVE_MINUTES, at, last_trade_time
from falcon.data.store import score_chain, score_quote, unpack_leg
from falcon.data.upstox import FEED

_PER_DAY = {Timeframe.M15: 25, Timeframe.H1: 7, Timeframe.H4: 2}


class DbMarketData:
    """Follows `falcon.contracts.MarketData` and `ExternalData`.

    15-minute, 1-hour and 4-hour bars are built from the stored 5-minute bars, so the
    timeframes can never disagree with each other.
    """

    def __init__(
        self, engine: Engine, config: DataConfig | None = None, past: PastBars | None = None
    ) -> None:
        """`past` adds the packed bars of old contracts, which only backtests need."""
        self._past = past
        self._sessions = session_factory(engine)
        self._config = config or DataConfig()

    # Candles

    def candles(
        self, instrument_key: str, timeframe: Timeframe, as_of: datetime, limit: int
    ) -> Sequence[Candle]:
        if limit <= 0:
            return ()
        if timeframe in (Timeframe.M5, Timeframe.D1):
            rows = self._rows(instrument_key, timeframe, as_of, limit)
            return tuple(_candle(row, timeframe) for row in rows[-limit:])
        need = (limit // _PER_DAY[timeframe] + 2) * 75
        while True:
            rows = self._rows(instrument_key, Timeframe.M5, as_of, need)
            bars = self._resample(instrument_key, rows, timeframe, as_of)
            if len(rows) >= need and rows:
                bars = bars[1:]  # The oldest bar may have been cut by the query.
            if len(bars) >= limit or len(rows) < need:
                return tuple(bars[-limit:])
            need *= 2

    def _rows(self, key: str, timeframe: Timeframe, as_of: datetime, need: int) -> list[CandleRow]:
        """Oldest first; at least `need` rows when that many exist.

        Futures and options trade after 15:30, when the stock does not. Those bars are
        stored but left out here, so that every instrument shares one 09:15 to 15:30 grid.
        """
        extra = (need // 75 + 2) * 3 if timeframe is Timeframe.M5 else 0
        with self._sessions() as session:
            rows = session.scalars(
                select(CandleRow)
                .where(
                    CandleRow.instrument_key == key,
                    CandleRow.timeframe == timeframe.value,
                    CandleRow.data_ts <= as_of,
                )
                .order_by(CandleRow.start.desc())
                .limit(need + extra)
            ).all()
        if self._past is not None and key.startswith("NSE_FO|"):
            packed = self._past.before(key, timeframe, as_of, need + extra)
            both = {r.start: r for r in (*packed, *rows)}  # A bar stored by itself wins.
            rows = [both[start] for start in sorted(both, reverse=True)[: need + extra]]
        rows = [r for r in reversed(rows) if r.start.astimezone(IST).time() < SESSION_CLOSE]
        return rows

    def _resample(
        self, key: str, rows: Sequence[CandleRow], timeframe: Timeframe, as_of: datetime
    ) -> list[Candle]:
        groups: dict[datetime, list[CandleRow]] = defaultdict(list)
        # When the exchange's history was last fetched, per day.
        fetched: dict[date, datetime] = {}
        step = timedelta(minutes=timeframe.minutes)
        for row in rows:
            local = row.start.astimezone(IST)
            opening = at(local.date(), SESSION_OPEN)
            groups[opening + (local - opening) // step * step].append(row)
            if row.source != FEED:
                before = fetched.get(local.date(), row.received_ts)
                fetched[local.date()] = max(before, row.received_ts)
        out = []
        for start, part in groups.items():
            end = bar_close(start, timeframe)
            if end > as_of or not self._complete(key, start, end, part, fetched):
                continue
            out.append(
                Candle(
                    start=start,
                    timeframe=timeframe,
                    open=part[0].open,
                    high=max(r.high for r in part),
                    low=min(r.low for r in part),
                    close=part[-1].close,
                    volume=sum(r.volume for r in part),
                    oi=part[-1].oi,
                )  # fmt: skip
            )
        return out

    @staticmethod
    def _complete(
        key: str,
        start: datetime,
        end: datetime,
        part: Sequence[CandleRow],
        fetched: dict[date, datetime],
    ) -> bool:
        """A bar with a hole in it is left out rather than shown as if it were whole.

        A missing 5-minute bar is a hole, unless the exchange's history was fetched after
        that time: then nothing traded.
        """
        day = start.date()
        have = {r.start for r in part}
        slot, stop = start, min(end, last_trade_time(key, day))
        while slot < stop:
            covered = day in fetched and fetched[day] >= slot + FIVE_MINUTES
            if slot not in have and not covered:
                return False
            slot += FIVE_MINUTES
        return True

    def candle_age(self, instrument_key: str, timeframe: Timeframe, as_of: datetime) -> DataStatus:
        """Whether the newest bar is as new as it should be. For the scanner's health check."""
        stored = Timeframe.D1 if timeframe is Timeframe.D1 else Timeframe.M5
        rows = self._rows(instrument_key, stored, as_of, 1)
        if not rows:
            return DataStatus.UNKNOWN
        if stored is Timeframe.D1:
            allowed = timedelta(days=4)  # A weekend and one holiday.
            old = as_of - rows[-1].data_ts > allowed
            return DataStatus.STALE if old else DataStatus.VALID
        # Two bars: one still forming, and one for the time it takes to arrive.
        return freshness(instrument_key, rows[-1].data_ts, as_of, 600)

    # Quotes

    def quote(self, instrument_key: str, as_of: datetime) -> Quote | None:
        """The newest quote known at `as_of`, from the live feed or from the option chain."""
        with self._sessions() as session:
            row = session.scalars(
                select(QuoteRow)
                .where(
                    QuoteRow.instrument_key == instrument_key,
                    QuoteRow.data_ts <= as_of,
                    QuoteRow.received_ts <= as_of,
                )
                .order_by(QuoteRow.data_ts.desc())
                .limit(1)
            ).first()
            contract = None
            if instrument_key.startswith("NSE_FO|"):
                contract = session.scalars(
                    select(ContractRow)
                    .where(
                        ContractRow.instrument_key == instrument_key,
                        ContractRow.expiry >= as_of.astimezone(IST).date(),
                        ContractRow.kind != "FUT",
                    )
                    .order_by(ContractRow.expiry)
                    .limit(1)
                ).first()
        direct = self._quote(row, as_of) if row else None
        if contract is None:
            return direct
        chain = self.chain(contract.symbol, contract.expiry, as_of)
        if chain is None or (direct and direct.provenance.data_ts >= chain.provenance.data_ts):
            return direct
        for leg in chain.legs:
            if leg.contract.instrument_key == instrument_key:
                return score_quote(leg.quote, leg.quote.provenance.status)
        return direct

    def _quote(self, row: QuoteRow, as_of: datetime) -> Quote:
        status = worst(
            DataStatus(row.status),
            freshness(row.instrument_key, row.data_ts, as_of, self._config.quote_max_age_seconds),
        )
        quote = Quote(
            instrument_key=row.instrument_key, ltp=row.ltp, bid=row.bid, ask=row.ask,
            bid_qty=row.bid_qty, ask_qty=row.ask_qty, volume=row.volume, oi=row.oi, vwap=row.vwap,
            provenance=Provenance(
                source=row.source, data_ts=row.data_ts, received_ts=row.received_ts
            ),
        )  # fmt: skip
        return score_quote(quote, status)

    # Option chains

    def chain(self, symbol: str, expiry: date, as_of: datetime) -> OptionChain | None:
        found = self.chain_history(symbol, expiry, as_of, 1)
        if not found:
            return None
        data_ts = found[0].provenance.data_ts
        fresh = freshness("NSE_FO|", data_ts, as_of, self._config.chain_max_age_seconds)
        return found[0] if fresh is DataStatus.VALID else _aged(found[0], fresh)

    def chain_history(
        self, symbol: str, expiry: date, as_of: datetime, limit: int
    ) -> Sequence[OptionChain]:
        """Oldest first. A status here is from when the snapshot was taken; `chain` adds its age."""
        if limit <= 0:
            return ()
        with self._sessions() as session:
            rows = session.scalars(
                select(ChainSnapshot)
                .where(
                    ChainSnapshot.symbol == symbol,
                    ChainSnapshot.expiry == expiry,
                    ChainSnapshot.data_ts <= as_of,
                    ChainSnapshot.received_ts <= as_of,
                )
                .order_by(ChainSnapshot.data_ts.desc())
                .limit(limit)
            ).all()
        return tuple(_chain(row) for row in reversed(rows))

    # News, results and events

    def external(
        self,
        kind: str,
        symbol: str | None,
        as_of: datetime,
        since: datetime | None = None,
        *,
        backfilled: bool = False,
    ) -> Sequence[ExternalItem]:
        return read_items(self._sessions, kind, symbol, as_of, since, backfilled)

    def external_checked(self, kind: str, symbol: str | None, as_of: datetime) -> datetime | None:
        return last_lookup(self._sessions, kind, symbol, as_of)


def _chain(row: ChainSnapshot) -> OptionChain:
    status = DataStatus(row.status)
    provenance = Provenance(
        source=row.source, data_ts=row.data_ts, received_ts=row.received_ts, status=status
    )
    chain = OptionChain(
        symbol=row.symbol, expiry=row.expiry, spot=row.spot, provenance=provenance,
        legs=tuple(unpack_leg(leg, row.symbol, row.expiry, provenance) for leg in row.legs),
    )  # fmt: skip
    return score_chain(chain, status)


def _aged(chain: OptionChain, status: DataStatus) -> OptionChain:
    """The same chain with every leg's status lowered to at least `status`."""
    legs = tuple(
        leg.model_copy(
            update={
                "quote": score_quote(leg.quote, worst(leg.quote.provenance.status, status)),
            }
        )
        for leg in chain.legs
    )
    aged = chain.model_copy(update={"legs": legs})
    return score_chain(aged, worst(chain.provenance.status, status))


def _candle(row: CandleRow, timeframe: Timeframe) -> Candle:
    return Candle(
        start=row.start.astimezone(IST), timeframe=timeframe, open=row.open, high=row.high,
        low=row.low, close=row.close, volume=row.volume, oi=row.oi,
    )  # fmt: skip
