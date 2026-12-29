"""FakeMarket with the option chain altered, to build the situations the tests need."""

from falcon.contracts import OptionType
from falcon.greeks.pricing import price, years_to_expiry
from falcon.testing import FakeMarket


class Altered(FakeMarket):
    """`change(leg, at_end, chain)` returns the leg to use, or None to drop it."""

    def __init__(self, change, **kwargs):
        super().__init__(**kwargs)
        self.change = change

    def chain(self, symbol, expiry, as_of):
        chain = super().chain(symbol, expiry, as_of)
        if chain is None:
            return None
        legs = (self.change(leg, as_of >= self.end, chain) for leg in chain.legs)
        return chain.model_copy(update={"legs": tuple(x for x in legs if x is not None)})


def requote(leg, **changes):
    return leg.model_copy(update={"quote": leg.quote.model_copy(update=changes)})


def at_price(leg, mid, half=None):
    half = half or max(0.05, mid * 0.004)
    return requote(leg, bid=max(mid - half, 0.05), ask=mid + half, ltp=mid)


def at_iv(leg, chain, iv, spot=None):
    c = leg.contract
    years = years_to_expiry(c.expiry, chain.provenance.data_ts)
    mid = price(OptionType(c.kind), spot or chain.spot, c.strike, years, 0.061, iv)
    return at_price(leg, max(mid, 0.1))
