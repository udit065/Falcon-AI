from datetime import timedelta

import pytest
from pydantic import ValidationError

from falcon.contracts import ContractSelector, OptionType, Timeframe
from falcon.core.config import load
from falcon.greeks.config import GreeksConfig
from falcon.strikes import SELECTOR, StrikeSelector
from falcon.strikes.config import StrikesConfig
from falcon.testing import FakeMarket

CE, PE = OptionType.CE, OptionType.PE


class Altered(FakeMarket):
    """Changes quotes, or drops the leg when `change` returns None."""

    def __init__(self, change, **kwargs):
        super().__init__(**kwargs)
        self.change = change

    def chain(self, symbol, expiry, as_of):
        chain = super().chain(symbol, expiry, as_of)
        if chain is None:
            return None
        legs = []
        for leg in chain.legs:
            update = self.change(leg)
            if update is not None:
                quote = leg.quote.model_copy(update=update)
                legs.append(leg.model_copy(update={"quote": quote}))
        return chain.model_copy(update={"legs": tuple(legs)})


def pick(market, kind=CE, as_of=None, **config):
    selector = StrikeSelector(StrikesConfig(**config), GreeksConfig())
    return selector.pick(market.stock, kind, as_of or market.end, market, market)


def wide(leg, pct):
    half = leg.quote.ltp * pct / 200
    return {"bid": leg.quote.ltp - half, "ask": leg.quote.ltp + half}


def test_follows_the_interface_and_config_file():
    assert isinstance(SELECTOR, ContractSelector)
    assert load("strikes", StrikesConfig) == StrikesConfig()


@pytest.mark.parametrize("kind", [CE, PE])
def test_picks_a_liquid_contract_near_the_money(kind):
    market = FakeMarket()
    result = pick(market, kind)
    leg = result.leg
    assert leg.contract.kind == kind.value and leg.contract in market.contracts(
        "TESTCO", market.end.date()
    )
    assert 0.35 <= abs(leg.greeks.delta) <= 0.75 and leg.greeks.theta < 0
    assert 0.5 <= result.suitability <= 1 and len(result.reasons) >= 5


def test_every_other_contract_has_a_reason():
    market = FakeMarket()
    result = pick(market)
    calls = [c for c in market.contracts("TESTCO", market.end.date()) if c.kind == "CE"]
    assert len(result.rejected) == len(calls) - 1
    assert result.leg.contract.trading_symbol not in result.rejected


@pytest.mark.parametrize("kind", [CE, PE])
def test_never_picks_on_cheapness_alone(kind):
    """Far options are cheap. Making them the most liquid ones must not make them the pick."""
    market = FakeMarket()
    normal = pick(market, kind).leg

    def change(leg):
        cheap = leg.quote.ltp < normal.quote.ltp * 0.5
        lots = 50_000 if cheap else 2_000
        return {"oi": lots * 500.0, "volume": lots * 500.0}

    result = pick(Altered(change), kind)
    cheaper = [
        leg
        for leg in market.chain("TESTCO", market.expiry, market.end).legs
        if leg.contract.kind == kind.value and leg.quote.ltp < result.leg.quote.ltp
    ]
    assert len(cheaper) >= 5
    assert result.leg.contract == normal.contract
    # Even with the delta and time-decay limits opened up, the score itself resists cheap options.
    loose = pick(Altered(change), kind, min_delta=0.05, max_delta=0.95, max_theta_pct=90)
    assert abs(loose.leg.greeks.delta) >= 0.35


def test_a_better_market_wins_between_similar_strikes():
    market = FakeMarket()
    first = pick(market).leg.contract
    result = pick(Altered(lambda leg: wide(leg, 2.9) if leg.contract == first else {}))
    assert result.leg.contract != first
    assert "less suitable" in result.rejected[first.trading_symbol]


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (lambda leg: {"volume": 0.0}, "volume is only"),
        (lambda leg: {"oi": 500.0}, "open interest is only"),
        (lambda leg: {"oi": None}, "unknown"),
        (lambda leg: {"volume": None}, "unknown"),
        (lambda leg: wide(leg, 6), "spread"),
        (lambda leg: {"ask_qty": 1}, "too little quantity"),
    ],
)
def test_no_pick_when_nothing_is_liquid(change, why):
    result = pick(Altered(change))
    assert result.leg is None and result.suitability is None and result.reasons
    assert any(why in reason for reason in result.rejected.values())


@pytest.mark.parametrize("changes", [{"bid": None}, {"ask": None}, {"bid": 90.0, "ask": 80.0}])
def test_no_pick_without_a_two_sided_quote(changes):
    result = pick(Altered(lambda leg: changes))
    assert result.leg is None and result.reasons


def test_missing_and_stale_data_give_no_pick():
    assert pick(FakeMarket(missing=frozenset({"chain"}))).leg is None
    stale = pick(FakeMarket(stale_minutes=30))
    assert stale.leg is None and "STALE" in stale.reasons[0]
    assert pick(Altered(lambda leg: None)).leg is None


def test_a_single_stale_quote_is_left_out():
    market = FakeMarket()
    first = pick(market).leg
    old = first.quote.provenance.model_copy(update={"data_ts": market.end - timedelta(hours=1)})
    result = pick(
        Altered(lambda leg: {"provenance": old} if leg.contract == first.contract else {})
    )
    assert result.leg.contract != first.contract
    assert "STALE" in result.rejected[first.contract.trading_symbol]


@pytest.mark.parametrize(("days", "found"), [(9, False), (10, True), (45, True), (46, False)])
def test_expiry_limits(days, found):
    end = FakeMarket().end.date()
    result = pick(FakeMarket(expiry=end + timedelta(days=days)), max_theta_pct=40)
    assert (result.leg is not None) == found
    if not found:
        assert any("days left" in reason for reason in result.rejected.values())


class TwoExpiries(FakeMarket):
    """A second monthly expiry, with its own liquidity."""

    def __init__(self, near_lots, far_lots):
        super().__init__(expiry=FakeMarket().end.date() + timedelta(days=12))
        self.far = FakeMarket(expiry=self.expiry + timedelta(days=28))
        self.lots = {self.expiry: near_lots, self.far.expiry: far_lots}

    def contracts(self, symbol, on):
        return (*super().contracts(symbol, on), *self._far(symbol, on))

    def _far(self, symbol, on):
        return tuple(
            c.model_copy(update={"instrument_key": c.instrument_key + "-far"})
            for c in self.far.contracts(symbol, on)
        )

    def chain(self, symbol, expiry, as_of):
        near = expiry == self.expiry
        chain = FakeMarket.chain(self.far, symbol, expiry, as_of) if not near else self._near(as_of)
        shares = self.lots[expiry] * 500.0
        legs = []
        for leg in chain.legs:
            key = leg.contract.instrument_key + ("" if near else "-far")
            legs.append(
                leg.model_copy(
                    update={
                        "contract": leg.contract.model_copy(update={"instrument_key": key}),
                        "quote": leg.quote.model_copy(update={"oi": shares, "volume": shares}),
                    }
                )
            )
        return chain.model_copy(update={"legs": tuple(legs)})

    def _near(self, as_of):
        return FakeMarket(expiry=self.expiry).chain("TESTCO", self.expiry, as_of)


def test_expiry_choice_follows_liquidity_and_time_decay():
    liquid = TwoExpiries(near_lots=5000, far_lots=5000)
    assert pick(liquid, max_theta_pct=40).leg.contract.expiry == liquid.far.expiry
    thin = TwoExpiries(near_lots=5000, far_lots=10)
    assert pick(thin, max_theta_pct=40).leg.contract.expiry == thin.expiry


def test_unknown_history_lowers_the_score_and_is_said():
    class NoDaily(FakeMarket):
        def candles(self, instrument_key, timeframe, as_of, limit):
            if timeframe is Timeframe.D1:
                return ()
            return super().candles(instrument_key, timeframe, as_of, limit)

    known, unknown = pick(FakeMarket()), pick(NoDaily())
    assert unknown.suitability < known.suitability
    assert any("UNKNOWN" in reason for reason in unknown.reasons)


def test_nothing_suitable_enough():
    result = pick(FakeMarket(), min_suitability=0.99)
    assert result.leg is None and "suitable enough" in result.reasons[0]
    assert any("below 0.99" in reason for reason in result.rejected.values())


def test_the_same_question_gets_the_same_answer():
    assert pick(FakeMarket()) == pick(FakeMarket())


def test_later_data_changes_nothing():
    long = FakeMarket(days=40)
    early = long.end - timedelta(days=1)

    class Ends(FakeMarket):
        def candles(self, instrument_key, timeframe, as_of, limit):
            assert as_of <= early
            return super().candles(instrument_key, timeframe, as_of, limit)

    assert pick(Ends(days=40), as_of=early) == pick(long, as_of=early)


@pytest.mark.parametrize(
    "bad",
    [
        {"min_delta": 0.6},
        {"holding_days": 12},
        {"good_oi_lots": 50},
        {"weights": {"delta": 0.9}},
    ],
)
def test_inconsistent_settings_are_refused(bad):
    with pytest.raises(ValidationError):
        StrikesConfig(**bad)
