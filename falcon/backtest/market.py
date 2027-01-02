"""The market as a backtest may see it.

`GuardedMarket` stands between the engines and any data source, and refuses to hand over
anything from after `as_of`. `RebuiltMarket` adds option prices from stored candles for times
when no option chain was recorded. `AssumedUniverse` fills in stock lists that nobody stored.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import numpy as np
from sqlalchemy import Engine, func, select

from falcon.backtest.config import SpreadConfig
from falcon.backtest.stored import Recent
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
_IST_SECONDS = 19_800


class LookAheadError(RuntimeError):
    """The data source answered with something that was not known yet."""


class GuardedMarket:
    """Follows `MarketData`. Answers are kept, because many simulated trades share prices.

    It does not expose what it wraps, so an engine cannot step around the guard.
    """

    def __init__(self, source: MarketData) -> None:
        self._source = source
        self._candles = Recent(400)
        self._quotes = Recent(20_000)
        self._chains = Recent(400)
        self._external = Recent(400)

    def forget(self) -> None:
        """Frees the memory of what the last stock needed. Answers do not change."""
        for kept in (self._candles, self._quotes, self._chains):
            kept.clear()
        if hasattr(self._source, "forget"):
            self._source.forget()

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
            count = len(found)  # Oldest first, so only the last ones can be too new.
            while count and known_at(instrument_key, found[count - 1].start, timeframe) > as_of:
                count -= 1
            kept[:] = [limit, tuple(found[:count])]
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


@dataclass(frozen=True, slots=True)
class _Traded:
    bars: list[tuple[float, float, float | None, datetime]]  # close, volume, interest, known at
    interest_before: float | None
    volume_before: float = 0  # in the last session before


class RebuiltMarket:
    """The stored market, with option quotes and chains made from 5-minute option candles
    where none were recorded at the time.

    A candle has the traded price, volume and open interest, but no bid or ask. They are set
    around the last trade with the spread that options with as much trading usually have
    (`assumed_spread` in config/backtest.yaml), and one lot is assumed on each side. The
    source says "rebuilt", so a report can show how much of a result rests on that.
    """

    def __init__(
        self,
        base: MarketData,
        universe: Universe,
        engine: Engine,
        spread: SpreadConfig,
        max_age_minutes: float,
        past: PastBars | None = None,
    ) -> None:
        self._base = base
        self._past = past
        self._universe = universe
        self._sessions = session_factory(engine)
        self._spread = spread
        self._max_age = max_age_minutes * 60
        self._days = Recent(64)
        self._terms = Recent(200)
        self._symbols: dict[str, str] = {}  # option key to stock symbol

    def forget(self) -> None:
        self._days.clear()
        self._terms.clear()
        self._symbols.clear()
        for part in (self._base, self._universe):
            if hasattr(part, "forget"):
                part.forget()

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

    def _day(self, symbol: str, expiry: date, day: date) -> dict[str, _Traded]:
        """What every option of one expiry traded that day, and its open interest before."""

        def read() -> dict[str, _Traded]:
            keys = [k for k, c in self._listed(symbol, day).items() if c.expiry == expiry]
            opening = at(day, SESSION_OPEN)
            first, week, end = (
                opening, opening - timedelta(days=7), opening + timedelta(hours=12)
            )  # fmt: skip
            c = CandleRow
            query = (
                select(c.instrument_key, c.start, c.close, c.volume, c.oi, c.data_ts)
                .where(
                    c.instrument_key.in_(keys), c.timeframe == Timeframe.M5.value,
                    c.start >= week, c.start < end,
                )
                .order_by(c.start)
            )  # fmt: skip
            bars: dict[str, dict[datetime, tuple]] = {key: {} for key in keys}
            before: dict[str, float | None] = {}
            volumes: dict[str, tuple[date, float]] = {}  # of the last day before, by option
            times: dict[float, tuple[datetime, datetime]] = {}
            with self._sessions() as session:
                for key, start, *values in session.execute(query):
                    if start < first:
                        before[key] = values[2]
                        on = start.astimezone(IST).date()
                        known_on, so_far = volumes.get(key, (on, 0.0))
                        volumes[key] = on, values[1] + (so_far if known_on == on else 0.0)
                    else:
                        bars[key][start] = tuple(values)
            for key in keys if self._past is not None else ():
                table, _ = self._past.table(key, Timeframe.M5)
                low, high = np.searchsorted(table[:, 0], (first.timestamp(), end.timestamp()))
                own = bars[key]
                for start, *_, close, volume, oi in table[low:high].tolist():
                    if start not in times:  # The same for every option.
                        begins = datetime.fromtimestamp(start, UTC)
                        times[start] = begins, known_at(key, begins, Timeframe.M5)
                    begins, known = times[start]
                    if begins not in own:  # A bar stored by itself wins.
                        own[begins] = (close, volume, None if oi != oi else oi, known)
                old = table[np.searchsorted(table[:, 0], week.timestamp()) : low]
                if len(old):
                    dates = (old[:, 0] + _IST_SECONDS) // 86400
                    on = datetime.fromtimestamp(old[-1, 0], IST).date()
                    volume = float(old[dates == dates[-1], 5].sum())
                    # The same bars can be stored in both places, so they are not added up.
                    volumes[key] = max(volumes.get(key, (on, volume)), (on, volume))
                if key not in before and low and table[low - 1, 0] >= week.timestamp():
                    oi = float(table[low - 1, 6])
                    before[key] = None if oi != oi else oi
            # An option that did not trade in the session before has no volume from it.
            session_before = max((on for on, _ in volumes.values()), default=first.date())
            unknown = (None, 0.0)
            return {
                key: _Traded(
                    [own[start] for start in sorted(own)], before.get(key),
                    volume if on == session_before else 0.0,
                )
                for key, own in bars.items()
                for on, volume in (volumes.get(key, unknown),)
            }  # fmt: skip

        return self._days.get((symbol, expiry, day), read)

    def _leg(self, contract: Contract, as_of: datetime) -> OptionLeg | None:
        day = as_of.astimezone(IST).date()
        traded = self._day(contract.symbol, contract.expiry, day).get(contract.instrument_key)
        known = [b for b in traded.bars if b[3] <= as_of] if traded else []
        if not known:
            return None
        price, _, interest, seen = known[-1]
        volume = sum(b[1] for b in known)
        lots = max(volume, traded.volume_before) / contract.lot_size
        minutes = (as_of - at(day, SESSION_OPEN)).total_seconds() / 60
        half = max(
            price * self._spread.percent(lots, minutes) / 200, contract.tick_size / 2
        )
        status = freshness("NSE_FO|", seen, as_of, self._max_age)
        bid = price - half
        quote = Quote(
            instrument_key=contract.instrument_key, ltp=price,
            bid=bid if bid > 0 else None, ask=price + half,
            bid_qty=contract.lot_size if bid > 0 else None, ask_qty=contract.lot_size,
            volume=volume, oi=interest,
            provenance=Provenance(
                source=REBUILT, data_ts=seen, received_ts=as_of, status=status
            ),
        )  # fmt: skip
        quality = quote.provenance.model_copy(update={"quality": quote_score(quote) / 2})
        return OptionLeg(
            contract=contract, quote=quote.model_copy(update={"provenance": quality}),
            prev_oi=traded.interest_before,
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
