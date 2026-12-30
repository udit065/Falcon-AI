"""Several made-up stocks as one market, to try the scanner without a token."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from falcon.contracts import Stock
from falcon.testing import FakeMarket


class DemoMarket:
    """Joins `FakeMarket`s, which hold one stock each, behind both interfaces."""

    FALLING = frozenset({"DEMODOWN"})

    def __init__(self, markets: Sequence[FakeMarket]) -> None:
        self.markets = {m.stock.symbol: m for m in markets}
        self.end = max(m.end for m in markets)

    @classmethod
    def sample(cls) -> DemoMarket:
        return cls(
            [
                FakeMarket("DEMOUP", trend=0.004, oi_growth=0.03, seed=1),
                FakeMarket("DEMODOWN", trend=-0.004, oi_growth=0.03, seed=2),
                FakeMarket("DEMOFLAT", seed=3),
                FakeMarket("DEMOWILD", volatility=0.6, seed=4),
                FakeMarket("DEMOSTALE", trend=0.004, stale_minutes=60, seed=5),
                FakeMarket("DEMOEMPTY", missing=frozenset({"candles", "quote", "chain"})),
            ]
        )

    @classmethod
    def trading(cls) -> DemoMarket:
        """For the paper trading demo: short, because the options sit around the first price."""
        kinds = [("DEMOUP", 0.006), ("DEMODOWN", -0.006), ("DEMOSLOW", 0.0), ("DEMOTRAP", -0.004)]
        return cls(
            [
                FakeMarket(name, trend=trend, seed=seed, days=30)
                for seed, (name, trend) in enumerate(kinds, 11)
            ]
        )

    def _of(self, instrument_key: str) -> FakeMarket | None:
        name = instrument_key.partition("|")[2]
        return self.markets.get(name) or self.markets.get(name.rsplit("-", 2)[0])

    def stocks(self, on: date):
        found: list[Stock] = []
        for market in self.markets.values():
            found += market.stocks(on)
        return tuple(found)

    def contracts(self, symbol, on):
        market = self.markets.get(symbol)
        return market.contracts(symbol, on) if market else ()

    def candles(self, instrument_key, timeframe, as_of, limit):
        market = self._of(instrument_key)
        return market.candles(instrument_key, timeframe, as_of, limit) if market else ()

    def quote(self, instrument_key, as_of):
        market = self._of(instrument_key)
        return market.quote(instrument_key, as_of) if market else None

    def chain(self, symbol, expiry, as_of):
        market = self.markets.get(symbol)
        return market.chain(symbol, expiry, as_of) if market else None

    def chain_history(self, symbol, expiry, as_of, limit):
        market = self.markets.get(symbol)
        return market.chain_history(symbol, expiry, as_of, limit) if market else ()
