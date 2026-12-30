"""The market as a backtest may see it.

`GuardedMarket` stands between the engines and any data source, and refuses to hand over
anything from after `as_of`. `RebuiltMarket` adds option prices from stored candles for times
when no option chain was recorded. `AssumedUniverse` fills in stock lists that nobody stored.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Hashable, Sequence
from datetime import date, datetime, timedelta
from typing import Any

from sqlalchemy import Engine, func, select

from falcon.contracts import (
    Candle,
    Contract,
    DataStatus,
    ExternalItem,
    MarketData,
    OptionChain,
    OptionLeg,
    Provenance,
    Quote,
    Stock,
    Timeframe,
    Universe,
)
from falcon.core.clock import IST, SESSION_OPEN
from falcon.core.db import CandleRow, UniverseMember, session_factory
from falcon.core.external import external_data
from falcon.data.past import PastBars
from falcon.data.quality import freshness, quote_score
from falcon.data.sessions import at, known_at
from falcon.universe import StoredUniverse

REBUILT = "rebuilt-from-candles"


class LookAheadError(RuntimeError):
    """The data source answered with something that was not known yet."""


class _Recent:
    """A small cache that forgets what was used longest ago."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._items: OrderedDict[Hashable, Any] = OrderedDict()

    def get(self, key: Hashable, make) -> Any:
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key]
        value = self._items[key] = make()
        if len(self._items) > self._size:
            self._items.popitem(last=False)
        return value


class GuardedMarket:
    """Follows `MarketData`. Answers are kept, because many simulated trades share prices.

    It does not expose what it wraps, so an engine cannot step around the guard.
    """

    def __init__(self, source: MarketData) -> None:
        self._source = source
        self._candles = _Recent(400)
        self._quotes = _Recent(20_000)
        self._chains = _Recent(400)
        self._external = _Recent(400)

    def candles(
        self, instrument_key: str, timeframe: Timeframe, as_of: datetime, limit: int
    ) -> Sequence[Candle]:
        if limit <= 0:
            return ()
        kept = self._candles.get((instrument_key, timeframe, as_of), lambda: [0, ()])
        if kept[0] < limit:  # A longer answer already read serves a shorter question.
            found = self._source.candles(instrument_key, timeframe, as_of, limit)
            if any(c.start >= as_of for c in found):
                raise LookAheadError(f"{instrument_key} {timeframe}: a bar from after {as_of}")
            # The shared clock closes the daily bar at 15:30, but since August 2026 the
            # official close is known only after the closing auction.
            kept[:] = [
                limit,
                tuple(c for c in found if known_at(instrument_key, c.start, timeframe) <= as_of),
            ]
        return kept[1][-limit:]

    def quote(self, instrument_key: str, as_of: datetime) -> Quote | None:
        def read() -> Quote | None:
            found = self._source.quote(instrument_key, as_of)
            if found is not None:
                _check(found.provenance, as_of)
            return found

        return self._quotes.get((instrument_key, as_of), read)

    def chain(self, symbol: str, expiry: date, as_of: datetime) -> OptionChain | None:
        def read() -> OptionChain | None:
            found = self._source.chain(symbol, expiry, as_of)
            if found is not None:
                _check_chain(found, as_of)
            return found

        return self._chains.get((symbol, expiry, as_of), read)

    def chain_history(
        self, symbol: str, expiry: date, as_of: datetime, limit: int
    ) -> Sequence[OptionChain]:
        def read() -> tuple[OptionChain, ...]:
            found = tuple(self._source.chain_history(symbol, expiry, as_of, limit))
            for chain in found:
                _check_chain(chain, as_of)
            return found

        return self._chains.get((symbol, expiry, as_of, limit), read)

    def external(
        self,
        kind: str,
        symbol: str | None,
        as_of: datetime,
        since: datetime | None = None,
        *,
        backfilled: bool = False,
    ) -> Sequence[ExternalItem]:
        def read() -> tuple[ExternalItem, ...]:
            found = tuple(
                external_data(self._source).external(
                    kind, symbol, as_of, since, backfilled=backfilled
                )
            )
            for item in found:
                _check(item.provenance, as_of)
                if not backfilled and item.provenance.received_ts > as_of:
                    raise LookAheadError(f"{kind}: an item that arrived after {as_of}")
            return found

        return self._external.get((kind, symbol, as_of, since, backfilled), read)

    def external_checked(self, kind: str, symbol: str | None, as_of: datetime) -> datetime | None:
        found = external_data(self._source).external_checked(kind, symbol, as_of)
        if found is not None and found > as_of:
            raise LookAheadError(f"{kind}: a look-up from after {as_of}")
        return found


def _check(origin: Provenance, as_of: datetime) -> None:
    if origin.data_ts > as_of:
        raise LookAheadError(f"{origin.source}: data from {origin.data_ts} was read at {as_of}")


def _check_chain(chain: OptionChain, as_of: datetime) -> None:
    _check(chain.provenance, as_of)
    for leg in chain.legs:
        _check(leg.quote.provenance, as_of)


class RebuiltMarket:
    """The stored market, with option quotes and chains made from 5-minute option candles
    where none were recorded at the time.

    A candle has the traded price, volume and open interest, but no bid or ask. They are set
    around the last trade with an assumed spread, and one lot is assumed on each side. The
    source says "rebuilt", so a report can show how much of a result rests on that.
    """

    def __init__(
        self,
        base: MarketData,
        universe: Universe,
        engine: Engine,
        spread_pct: float,
        max_age_minutes: float,
        past: PastBars | None = None,
    ) -> None:
        self._base = base
        self._past = past
        self._universe = universe
        self._sessions = session_factory(engine)
        self._half = spread_pct / 200
        self._max_age = max_age_minutes * 60
        self._days = _Recent(64)
        self._terms = _Recent(200)
        self._symbols: dict[str, str] = {}  # option key to stock symbol

    def candles(self, instrument_key, timeframe, as_of, limit):
        return self._base.candles(instrument_key, timeframe, as_of, limit)

    def quote(self, instrument_key: str, as_of: datetime) -> Quote | None:
        found = self._base.quote(instrument_key, as_of)
        if found is not None and found.provenance.status is DataStatus.VALID:
            return found
        contract = self._contract(instrument_key, as_of.astimezone(IST).date())
        leg = self._leg(contract, as_of) if contract else None
        return leg.quote if leg else found

    def chain(self, symbol: str, expiry: date, as_of: datetime) -> OptionChain | None:
        found = self._base.chain(symbol, expiry, as_of)
        if found is not None and found.provenance.status is DataStatus.VALID:
            return found
        return self._rebuild(symbol, expiry, as_of) or found

    def chain_history(
        self, symbol: str, expiry: date, as_of: datetime, limit: int
    ) -> Sequence[OptionChain]:
        """Recorded chains when there are any, else today's rebuilt ones, 15 minutes apart."""
        found = self._base.chain_history(symbol, expiry, as_of, limit)
        if found:
            return found
        opening = at(as_of.astimezone(IST).date(), SESSION_OPEN)
        step = timedelta(minutes=15)
        count = max(0, (as_of - opening) // step)
        moments = [opening + step * i for i in range(max(1, count - limit + 1), count + 1)]
        chains = (self._rebuild(symbol, expiry, moment) for moment in moments)
        return tuple(c for c in chains if c is not None)

    def external(self, kind, symbol, as_of, since=None, *, backfilled=False):
        return external_data(self._base).external(
            kind, symbol, as_of, since, backfilled=backfilled
        )

    def external_checked(self, kind, symbol, as_of):
        return external_data(self._base).external_checked(kind, symbol, as_of)

    def _listed(self, symbol: str, day: date) -> dict[str, Contract]:
        def read() -> dict[str, Contract]:
            listed = {
                c.instrument_key: c
                for c in self._universe.contracts(symbol, day)
                if c.kind != "FUT"
            }
            self._symbols.update(dict.fromkeys(listed, symbol))
            return listed

        return self._terms.get((symbol, day), read)

    def _contract(self, key: str, day: date) -> Contract | None:
        """Only for options whose stock's chain was read before, which a trade always has."""
        symbol = self._symbols.get(key)
        return self._listed(symbol, day).get(key) if symbol else None

    def _day(
        self, symbol: str, expiry: date, day: date
    ) -> tuple[dict[str, list[CandleRow]], dict[str, float | None]]:
        """The day's bars of every option of one expiry, and the open interest of the day before."""

        def read():
            keys = [k for k, c in self._listed(symbol, day).items() if c.expiry == expiry]
            first = at(day, SESSION_OPEN)
            bars: dict[str, list[CandleRow]] = {}
            five = CandleRow.timeframe == Timeframe.M5.value
            with self._sessions() as session:
                rows = session.scalars(
                    select(CandleRow)
                    .where(
                        CandleRow.instrument_key.in_(keys),
                        five,
                        CandleRow.start >= first,
                        CandleRow.start < first + timedelta(hours=12),
                    )
                    .order_by(CandleRow.start)
                )
                for row in rows:
                    bars.setdefault(row.instrument_key, []).append(row)
                newest = (
                    select(CandleRow.instrument_key, func.max(CandleRow.start).label("start"))
                    .where(
                        CandleRow.instrument_key.in_(keys),
                        five,
                        CandleRow.start < first,
                        CandleRow.start >= first - timedelta(days=7),
                    )
                    .group_by(CandleRow.instrument_key)
                    .subquery()
                )
                before = session.execute(
                    select(CandleRow.instrument_key, CandleRow.oi).join(
                        newest,
                        (CandleRow.instrument_key == newest.c.instrument_key)
                        & (CandleRow.start == newest.c.start),
                    ).where(five)
                ).all()  # fmt: skip
            last_oi = {key: oi for key, oi in before}
            for key in keys if self._past is not None else ():
                packed = self._past.between(
                    key, Timeframe.M5, first - timedelta(days=7), first + timedelta(hours=12)
                )
                today = {r.start: r for r in packed if r.start >= first}
                if today:
                    today |= {r.start: r for r in bars.get(key, ())}
                    bars[key] = [today[start] for start in sorted(today)]
                earlier = [r for r in packed if r.start < first]
                if earlier and key not in last_oi:
                    last_oi[key] = earlier[-1].oi
            return bars, last_oi

        return self._days.get((symbol, expiry, day), read)

    def _leg(self, contract: Contract, as_of: datetime) -> OptionLeg | None:
        day = as_of.astimezone(IST).date()
        bars, before = self._day(contract.symbol, contract.expiry, day)
        known = [b for b in bars.get(contract.instrument_key, ()) if b.data_ts <= as_of]
        if not known:
            return None
        last = known[-1]
        half = max(last.close * self._half, contract.tick_size / 2)
        status = freshness("NSE_FO|", last.data_ts, as_of, self._max_age)
        bid = last.close - half
        quote = Quote(
            instrument_key=contract.instrument_key, ltp=last.close,
            bid=bid if bid > 0 else None, ask=last.close + half,
            bid_qty=contract.lot_size if bid > 0 else None, ask_qty=contract.lot_size,
            volume=sum(b.volume for b in known), oi=last.oi,
            provenance=Provenance(
                source=REBUILT, data_ts=last.data_ts, received_ts=as_of, status=status
            ),
        )  # fmt: skip
        quality = quote.provenance.model_copy(update={"quality": quote_score(quote) / 2})
        return OptionLeg(
            contract=contract, quote=quote.model_copy(update={"provenance": quality}),
            prev_oi=before.get(contract.instrument_key),
        )  # fmt: skip

    def _rebuild(self, symbol: str, expiry: date, as_of: datetime) -> OptionChain | None:
        day = as_of.astimezone(IST).date()
        listed = [c for c in self._listed(symbol, day).values() if c.expiry == expiry]
        legs = tuple(leg for c in listed if (leg := self._leg(c, as_of)) is not None)
        stock = next((s for s in self._stocks(day) if s.symbol == symbol), None)
        if not legs or stock is None:
            return None
        spot = self._base.candles(stock.instrument_key, Timeframe.M5, as_of, 1)
        if not spot or spot[-1].start.astimezone(IST).date() != day:
            return None
        newest = max(leg.quote.provenance.data_ts for leg in legs)
        return OptionChain(
            symbol=symbol, expiry=expiry, spot=spot[-1].close, legs=legs,
            provenance=Provenance(
                source=REBUILT, data_ts=newest, received_ts=as_of,
                status=freshness("NSE_FO|", newest, as_of, self._max_age),
            ),
        )  # fmt: skip

    def _stocks(self, day: date) -> Sequence[Stock]:
        return self._terms.get(day, lambda: self._universe.stocks(day))


class AssumedUniverse:
    """The stored universe, and for earlier days the oldest stored list.

    That is survivorship bias: a stock that NSE has since dropped is missing. It exists to
    look at early results only. `assumed` lets the report say so, and no strategy can
    pass validation on such days.
    """

    def __init__(self, stored: StoredUniverse, engine: Engine) -> None:
        self._stored = stored
        with session_factory(engine)() as session:
            self.first = session.scalar(select(func.min(UniverseMember.trade_date)))

    def assumed(self, on: date) -> bool:
        return self.first is not None and on < self.first

    def stocks(self, on: date) -> Sequence[Stock]:
        return self._stored.stocks(self.first if self.assumed(on) else on)

    def contracts(self, symbol: str, on: date) -> Sequence[Contract]:
        return self._stored.contracts(symbol, self.first if self.assumed(on) else on)
