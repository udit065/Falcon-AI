from datetime import date, datetime, time, timedelta

import pytest

from falcon.chain import ChainEngine
from falcon.chain.config import ChainConfig
from falcon.contracts import Bias, Component, DataStatus, EvidenceEngine
from falcon.core.clock import IST
from falcon.core.config import load
from falcon.core.registry import engines
from falcon.testing import FakeMarket

SPOT = 1000.0


class Market(FakeMarket):
    """`change(leg, at, chain)` returns the leg to use, a tuple of legs, or None to drop it.
    `spot(at)` replaces the stock price that the chain reports."""

    def __init__(self, change=None, spot=None, **kwargs):
        super().__init__(**{"volatility": 0.05, "days": 12, **kwargs})
        self.change, self.spot = change, spot

    def chain(self, symbol, expiry, as_of):
        chain = super().chain(symbol, expiry, as_of)
        if chain is None:
            return None
        legs = []
        for leg in chain.legs:
            new = self.change(leg, as_of, chain) if self.change else leg
            legs += [] if new is None else new if isinstance(new, tuple) else [new]
        spot = self.spot(as_of) if self.spot else chain.spot
        return chain.model_copy(update={"legs": tuple(legs), "spot": spot})


def quote(leg, **changes):
    return leg.model_copy(update={"quote": leg.quote.model_copy(update=changes)})


def run(market, as_of=None, **config):
    engine = ChainEngine(ChainConfig(**config))
    return engine.evaluate(market.stock, as_of or market.end, market, market)[0]


def details(market, **config):
    return run(market, **config).metrics["chain"]


END = FakeMarket(days=2).end


def at_end(at):
    return at >= END


def test_registered_with_the_config_file():
    engine = engines()["chain"]
    assert isinstance(engine, EvidenceEngine) and engine.components == (Component.LIQUIDITY,)
    assert load("chain", ChainConfig) == ChainConfig()


# Open interest and PCR


def by_hand(leg, at, chain):
    """Three strikes. Calls 100, 200, 300 and puts 150, 250, 500 thousand at the end."""
    strikes = sorted({x.contract.strike for x in chain.legs})
    middle = min(range(len(strikes)), key=lambda i: abs(strikes[i] - SPOT))
    keep = strikes[middle - 1 : middle + 2]
    if leg.contract.strike not in keep:
        return None
    i, call = keep.index(leg.contract.strike), leg.contract.kind == "CE"
    before = 100_000.0
    after = ((100_000.0, 200_000.0, 300_000.0) if call else (150_000.0, 250_000.0, 500_000.0))[i]
    new = quote(leg, oi=after if at_end(at) else before, volume=1e6 if call else 5e5)
    return new.model_copy(update={"prev_oi": 80_000.0})


def test_pcr_and_oi_change_match_hand_calculation():
    m = details(Market(by_hand, spot=lambda at: SPOT))
    assert (m["ce_oi"], m["pe_oi"]) == (600_000, 900_000)
    assert m["pcr_oi"] == 1.5 and m["pcr_volume"] == 0.5
    assert (m["ce_oi_change"], m["pe_oi_change"]) == (300_000, 600_000)  # in the last hour
    assert (m["ce_oi_change_day"], m["pe_oi_change_day"]) == (360_000, 660_000)  # from prev_oi
    assert m["minutes"] == 60
    assert m["largest_ce_oi_strike"] == m["largest_pe_oi_strike"] == max(
        row["strike"] for row in m["strikes"]
    )
    row = m["strikes"][0]
    assert row["CE"]["oi_change"] == 0 and row["PE"]["oi_change"] == 50_000


def test_a_missing_figure_on_one_side_does_not_move_the_pcr():
    def drop(leg, at, chain):
        lowest = min(x.contract.strike for x in chain.legs)
        gone = leg.contract.kind == "CE" and leg.contract.strike == lowest
        return quote(leg, oi=None if gone else 1e6)

    assert details(Market(drop))["pcr_oi"] == 1.0
    evidence = run(Market(lambda leg, at, _: quote(leg, oi=1e6)
                          if leg.contract.strike < 1010 or leg.contract.kind == "PE"
                          else quote(leg, oi=None)), near_strikes=5)  # fmt: skip
    assert evidence.metrics["chain"]["pcr_oi"] is None
    assert any("PCR is UNKNOWN" in w for w in evidence.warnings)


@pytest.mark.parametrize(
    ("move", "ce", "pe", "expected"),
    [
        (1.01, 1.2, 1.0, "BEARISH"),  # price up, calls written
        (0.99, 1.0, 1.2, "BULLISH"),  # price down, puts written
        (1.01, 1.0, 1.2, None),  # agree
        (0.99, 1.2, 1.0, None),
        (1.001, 1.2, 1.0, None),  # the price barely moved
        (1.01, 1.0, 1.0, None),  # OI did not move
    ],
)
def test_oi_price_divergence(move, ce, pe, expected):
    def change(leg, at, _):
        times = (ce if leg.contract.kind == "CE" else pe) if at_end(at) else 1
        return quote(leg, oi=1e6 * times)

    evidence = run(Market(change, spot=lambda at: SPOT * (move if at_end(at) else 1)))
    assert evidence.metrics["chain"]["divergence"] == expected
    assert any("divergence" in w for w in evidence.warnings) == (expected is not None)
    assert evidence.bias is Bias.NEUTRAL  # reported, never scored here


# Implied volatility


def test_iv_percentile_is_unknown_until_enough_history_is_stored():
    evidence = run(FakeMarket(days=60))
    m = evidence.metrics["chain"]
    assert m["iv_history_days"] == 59 and m["iv_percentile"] is None
    assert any("IV percentile is UNKNOWN: 59 days" in w for w in evidence.warnings)
    assert details(FakeMarket(days=61))["iv_percentile"] is not None


def test_iv_percentile_counts_days_with_a_lower_iv():
    days = {}

    def change(leg, at, _):
        n = days.setdefault(at.date(), len(days))
        iv = 0.30 if at_end(at) else (0.20 if n % 4 else 0.40)
        return leg.model_copy(update={"greeks": leg.greeks.model_copy(update={"iv": iv})})

    m = details(Market(change, days=41), min_iv_history_days=40)
    lower = sum(1 for n in days.values() if n % 4)  # the end day is number 0
    assert m["atm_iv"] == pytest.approx(0.30)
    assert m["iv_percentile"] == pytest.approx(lower / 40 * 100)


def test_iv_missing_from_the_feed_is_unknown():
    evidence = run(Market(lambda leg, *_: leg.model_copy(update={"greeks": None})))
    m = evidence.metrics["chain"]
    assert m["atm_iv"] is None and m["iv_percentile"] is None
    assert m["premium_change_pct"]["CE"] is not None
    assert m["premium_beyond_stock_pct"]["CE"] is None


# Premium momentum and unusual activity


def test_premium_momentum_separates_the_stock_move():
    """Calls gain Rs 10 on Rs 50. The stock moved Rs 10 with delta 0.5: that explains Rs 5."""

    def change(leg, at, _):
        up = at_end(at) and leg.contract.kind == "CE"
        sign = 1 if leg.contract.kind == "CE" else -1
        greeks = leg.greeks.model_copy(update={"delta": 0.5 * sign})
        price = 60.0 if up else 50.0
        return quote(leg, bid=price - 0.1, ask=price + 0.1).model_copy(update={"greeks": greeks})

    m = details(Market(change, spot=lambda at: SPOT + (10 if at_end(at) else 0)))
    assert m["premium_change_pct"] == pytest.approx({"CE": 20.0, "PE": 0.0})
    assert m["premium_beyond_stock_pct"] == pytest.approx({"CE": 10.0, "PE": 10.0})


def unusual(times, days=12):
    def change(leg, at, chain):
        strike = min((x.contract.strike for x in chain.legs), key=lambda s: abs(s - SPOT))
        hit = at_end(at) and leg.contract.strike == strike and leg.contract.kind == "CE"
        return quote(leg, volume=200 * 500.0 * (times if hit else 1), oi=1e6)

    return run(Market(change, spot=lambda at: SPOT, days=days))


def test_unusual_activity():
    found = unusual(4).metrics["chain"]["unusual"]
    assert [(u["type"], u["lots"], u["times_usual"]) for u in found] == [("CE", 800, 4)]
    assert found[0]["volume_to_oi"] == pytest.approx(0.4)
    assert unusual(2.9).metrics["chain"]["unusual"] == []
    evidence = unusual(4, days=3)  # two earlier sessions
    assert evidence.metrics["chain"]["unusual"] is None
    assert any("Unusual activity is UNKNOWN" in w for w in evidence.warnings)


def test_series_shows_the_day_as_it_went():
    series = details(FakeMarket())["series"]
    assert len(series) == 8 and series == sorted(series, key=lambda r: r["at"])
    morning = run(FakeMarket(), datetime.combine(END.date(), time(9, 46), IST))
    assert len(morning.metrics["chain"]["series"]) == 2  # yesterday is left out
    assert morning.metrics["chain"]["ce_oi_change"] is None  # nothing from an hour ago today


# Liquidity


def liquid(spread_pct=0.4, lots=1000.0, depth=5, side=None):
    def change(leg, *_):
        if side and leg.contract.kind != side:
            return leg_with(leg, 0.4, 1000.0, 5)
        return leg_with(leg, spread_pct, lots, depth)

    def leg_with(leg, spread, lots, depth):
        lot = leg.contract.lot_size
        half = 50 * spread / 200
        return quote(
            leg, bid=50 - half, ask=50 + half, oi=lots * lot, volume=lots * lot,
            bid_qty=depth * lot, ask_qty=depth * lot,
        )  # fmt: skip

    return run(Market(change))


def test_liquidity_score():
    assert liquid().strength == pytest.approx(1)
    assert liquid(spread_pct=1.75).strength == pytest.approx(0.5)  # halfway from 0.5 to 3
    assert liquid(spread_pct=4).strength == 0  # high OI cannot make up for it
    assert liquid(lots=100, depth=0.5).strength == pytest.approx(0.1)
    assert liquid().bias is Bias.NEUTRAL


def test_the_worse_side_sets_the_strength_and_both_are_reported():
    evidence = liquid(spread_pct=2.75, side="PE")
    sides = evidence.metrics["liquidity"]
    assert evidence.strength == pytest.approx(sides["PE"]["score"]) == pytest.approx(0.1)
    assert sides["CE"]["score"] == pytest.approx(1)
    assert [w for w in evidence.warnings if "PE liquidity is low" in w]


def test_one_liquid_strike_is_a_thin_market():
    def change(leg, _, chain):
        strike = min((x.contract.strike for x in chain.legs), key=lambda s: abs(s - chain.spot))
        big = quote(leg, oi=1e9, volume=1e9, bid=49.95, ask=50.05, bid_qty=9999, ask_qty=9999)
        return big if leg.contract.strike == strike else quote(big, bid=None)

    assert run(Market(change)).strength == pytest.approx(1 / 3)


def test_morning_volume_is_judged_against_the_time_of_day():
    def change(leg, *_):
        busy = quote(leg, oi=1e9, bid=49.95, ask=50.05, bid_qty=9000, ask_qty=9000)
        return quote(busy, volume=250 * 500.0)

    noon = datetime.combine(END.date(), time(10, 48, 45), IST)  # a quarter of the session
    assert run(Market(change), noon).strength > run(Market(change)).strength


# Missing, stale and duplicate data


def test_missing_data_is_unknown():
    assert run(FakeMarket(missing=frozenset({"chain"}))).status is DataStatus.UNKNOWN
    for gap in ({"bid": None}, {"oi": None}, {"volume": None}):
        evidence = run(Market(lambda leg, *_, gap=gap: quote(leg, **gap)))
        assert evidence.status is DataStatus.UNKNOWN and evidence.strength is None
    calls_only = Market(lambda leg, *_: leg if leg.contract.kind == "CE" else None)
    assert "PE" in run(calls_only).warnings[0]
    assert run(FakeMarket(expiry=END.date() + timedelta(days=5))).status is DataStatus.UNKNOWN


def test_missing_daily_candles_leave_history_unknown():
    class NoDaily(FakeMarket):
        def candles(self, key, timeframe, as_of, limit):
            return () if timeframe == "1d" else super().candles(key, timeframe, as_of, limit)

        def contracts(self, symbol, on):
            return FakeMarket.contracts(FakeMarket(), symbol, on)

    evidence = run(NoDaily())
    assert evidence.status is DataStatus.VALID
    assert evidence.metrics["chain"]["iv_percentile"] is None
    assert evidence.metrics["chain"]["unusual"] is None


def test_stale_data():
    assert run(FakeMarket(stale_minutes=30)).status is DataStatus.STALE

    class Frozen(FakeMarket):
        """The status still says VALID, but the snapshot is old."""

        def chain(self, symbol, expiry, as_of):
            return super().chain(symbol, expiry, min(as_of, self.end - timedelta(hours=2)))

    assert run(Frozen()).status is DataStatus.STALE


def test_stale_and_duplicate_options():
    def stale(leg, *_):
        old = leg.quote.provenance.model_copy(update={"status": DataStatus.STALE})
        return quote(leg, provenance=old)

    assert run(Market(stale)).status is DataStatus.UNKNOWN
    plain = run(Market())
    assert run(Market(lambda leg, *_: (leg, leg))) == plain

    def newer(leg, *_):
        origin = leg.quote.provenance
        old = origin.model_copy(update={"data_ts": origin.data_ts - timedelta(minutes=1)})
        return leg, quote(leg, oi=1.0, provenance=old)

    assert run(Market(newer)) == plain

    def clash(leg, _, chain):
        highest = max(x.contract.strike for x in chain.legs)
        return (leg, quote(leg, oi=1.0)) if leg.contract.strike == highest else leg

    evidence = run(Market(clash))
    assert evidence.status is DataStatus.VALID
    assert any("2 options left out" in w for w in evidence.warnings)


def test_liquidity_and_positioning_can_use_different_expiries():
    near = END.date() + timedelta(days=5)

    class Two(FakeMarket):
        def __init__(self):
            super().__init__()
            self.other = FakeMarket(expiry=near)

        def contracts(self, symbol, on):
            return (*self.other.contracts(symbol, on), *super().contracts(symbol, on))

        def chain(self, symbol, expiry, as_of):
            return self.other.chain(symbol, expiry, as_of) or super().chain(symbol, expiry, as_of)

    metrics = run(Two()).metrics
    assert metrics["chain"]["expiry"] == str(near) and metrics["expiry"] == str(date(2027, 1, 25))


def test_later_data_changes_nothing():
    market = FakeMarket(days=70)
    early = datetime.combine(END.date() - timedelta(days=2), time(13, 7), IST)

    class Cut(FakeMarket):
        def chain(self, symbol, expiry, as_of):
            assert as_of <= early
            return super().chain(symbol, expiry, as_of)

        def candles(self, key, timeframe, as_of, limit):
            assert as_of <= early
            return super().candles(key, timeframe, as_of, limit)

    engine = ChainEngine(ChainConfig())
    engine.evaluate(market.stock, market.end, market, market)  # fills the cache with later days
    first = engine.evaluate(market.stock, early, market, market)[0]
    assert first == run(Cut(days=70), early)
    assert first.metrics["chain"]["iv_history_days"] < 70
