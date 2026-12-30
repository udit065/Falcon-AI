"""Several made-up stocks in one market, and short ways to build plans and positions."""

from datetime import timedelta

from falcon.contracts import DataStatus, Fill, Position, TradePlan
from falcon.risk.config import load
from falcon.testing import FakeMarket

CONFIG = load()
SECTORS = {"AAA": "it", "BBB": "it", "CCC": "auto", "DDD": "pharma", "EEE": "power", "FFF": "fmcg"}
SEEDS = {name: seed for seed, name in enumerate(SECTORS, 1)}


class Markets:
    """Joins one FakeMarket per stock. `prices` overrides an option's or stock's bid and price;
    `stale` and `gone` break the quotes of the listed instruments."""

    def __init__(self, seeds=None, days=70, **options):
        self.parts = {
            name: FakeMarket(name, days=days, seed=seed, lot_size=100, **options)
            for name, seed in (seeds or SEEDS).items()
        }
        self.prices = {}
        self.stale = set()
        self.gone = set()
        self.end = next(iter(self.parts.values())).end

    def _part(self, key):
        return self.parts[key.split("|")[1].split("-")[0]]

    def stock(self, name):
        return self.parts[name].stock.model_copy(update={"sector": None})

    def option(self, name, kind="CE"):
        """At the money when the market ends."""
        market = self.parts[name]
        spot = market.quote(market.stock.instrument_key, market.end).ltp
        options = [c for c in market.contracts(name, market.end.date()) if c.kind == kind]
        return min(options, key=lambda c: abs(c.strike - spot))

    def candles(self, key, timeframe, as_of, limit):
        return self._part(key).candles(key, timeframe, as_of, limit)

    def quote(self, key, as_of):
        quote = self._part(key).quote(key, as_of)
        if quote is None or key in self.gone:
            return None
        if key in self.prices and as_of.date() == self.end.date():
            price = self.prices[key]
            quote = quote.model_copy(update={"ltp": price, "bid": price, "ask": price})
        if key in self.stale:
            old = quote.provenance.model_copy(update={"status": DataStatus.STALE})
            quote = quote.model_copy(update={"provenance": old})
        return quote

    def chain(self, *_):
        return None

    def chain_history(self, *_):
        return ()


def plan(contract, entry=50.0, stop=40.0, **changes):
    values = dict(
        contract=contract, entry=entry, entry_low=entry, entry_high=entry, stop_loss=stop,
        target1=entry + (entry - stop), target2=entry + 2 * (entry - stop),
        target3=entry + 3 * (entry - stop), risk_reward=2.0, expected_holding="2-3 days",
    )  # fmt: skip
    return TradePlan(**(values | changes))


def position(market, name, kind="CE", quantity=1000, price=50.0, stop=40.0, opened=None, exits=()):
    """`exits` are (quantity, price, time) of the closing fills."""
    opened = opened or market.end - timedelta(hours=2)
    fills = [Fill(id=f"{name}-0", side="OPEN", quantity=quantity, price=price, at=opened)]
    for i, (sold, at_price, at) in enumerate(exits, 1):
        fills.append(Fill(id=f"{name}-{i}", side="CLOSE", quantity=sold, price=at_price, at=at))
    return Position(
        id=name, signal_id=f"s-{name}", stock=market.stock(name),
        contract=market.option(name, kind), stop_loss=stop, fills=tuple(fills),
    )  # fmt: skip
