"""Fetches and stores what the engine reads. Read-only towards Upstox."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from falcon.contracts import MarketData, Stock, Timeframe
from falcon.core.clock import IST, now
from falcon.data.external import ExternalStore
from falcon.data.quality import Issue, QualityLog
from falcon.data.upstox import UpstoxAuthError, UpstoxClient, UpstoxError
from falcon.institutional import analysis, sources
from falcon.institutional.analysis import Gap
from falcon.institutional.config import InstitutionalConfig


@dataclass
class Collected:
    flow_days: int = 0
    shareholdings: int = 0
    inferred: int = 0
    failed: dict[str, str] = field(default_factory=dict)


class Collector:
    def __init__(
        self,
        client: UpstoxClient,
        store: ExternalStore,
        market: Any,
        log: QualityLog,
        config: InstitutionalConfig,
        clock: Callable[[], datetime] = now,
    ) -> None:
        """`market` follows both `MarketData` and `ExternalData`, as `DbMarketData` does."""
        self._client = client
        self._store = store
        self._market = market
        self._log = log
        self._config = config
        self._clock = clock

    def refresh(self, stocks: Sequence[Stock]) -> Collected:
        """One failure does not stop the rest, except a refused token."""
        out = Collected()
        asks = (
            (sources.FII, "/v2/market/fii", ",".join(sources.FII_SEGMENTS)),
            (sources.DII, "/v2/market/dii", sources.CASH),
        )
        for kind, path, segments in asks:
            try:
                data = self._client.get(path, {"data_type": segments, "interval": "1D"})
                items = sources.flows(kind, data, self._clock(), self._bad)
                if not items:
                    raise UpstoxError(f"{path}: no usable days in the answer")
            except UpstoxAuthError:
                raise
            except UpstoxError as error:
                out.failed[kind] = str(error)
                continue
            saved = self._store.save(kind, None, items)
            out.flow_days += saved.new + saved.changed
        for stock in stocks:
            self._shareholding(stock, out)
            self._footprint(stock, self._market, out)
        return out

    def _bad(self, subject: str, row: Any) -> None:
        self._log.add(Issue.INVALID, "upstox", subject, row=str(row)[:200])

    def _shareholding(self, stock: Stock, out: Collected) -> None:
        moment = self._clock()
        looked = self._market.external_checked(sources.SHAREHOLDING, stock.symbol, moment)
        if looked and moment - looked < timedelta(days=self._config.shareholding_refresh_days):
            return
        isin = stock.instrument_key.partition("|")[2]
        try:
            data = self._client.get(f"/v2/fundamentals/{isin}/share-holdings")
            items = sources.shareholding(stock.symbol, data, self._clock(), self._bad)
            if not items:
                raise UpstoxError("no usable quarter in the answer")
        except UpstoxAuthError:
            raise
        except UpstoxError as error:
            out.failed[f"{sources.SHAREHOLDING} {stock.symbol}"] = str(error)
            return
        self._store.save(sources.SHAREHOLDING, stock.symbol, items)
        out.shareholdings += 1

    def _footprint(self, stock: Stock, market: MarketData, out: Collected) -> None:
        moment = self._clock()
        bars = market.candles(
            stock.instrument_key, Timeframe.D1, moment, self._config.money_flow_sessions
        )
        found = analysis.footprint(bars, moment.astimezone(IST).date(), self._config)
        if isinstance(found, Gap):
            return
        item = sources.inferred(stock.symbol, found, moment)
        self._store.save(sources.INFERRED, stock.symbol, [item])
        out.inferred += 1

    def import_file(
        self, path: Path, kind: str, first: date, through: date, symbols: set[str]
    ) -> tuple[int, list[str]]:
        """Returns how many facts are stored, and the names that are not F&O stocks.

        A corrected file replaces the earlier one: what the same source reported for the same
        period, and no longer lists, is withdrawn.
        """
        moment = self._clock()
        found = sources.read_file(path, kind, first, through, moment)
        origins = {i.provenance.source for items in found.values() for i in items}
        stored = 0
        for symbol in sorted(symbols):
            items = found.get(symbol, [])
            keep = {i.key for i in items}
            gone = [
                i.key for i in self._market.external(kind, symbol, moment)
                if i.key not in keep and i.provenance.source in origins
                and first <= date.fromisoformat(i.payload["date"]) <= through
            ]  # fmt: skip
            if gone:
                self._store.withdraw(kind, symbol, gone)
            if items:
                self._store.save(kind, symbol, items)
                stored += len(items)
        # Last, so that the period never counts as complete before its facts are there.
        note = sources.coverage(kind, first, through, moment)
        self._store.save(note.kind, None, [note])
        return stored, sorted(found.keys() - symbols)
