from datetime import date, datetime, time, timedelta

import pytest

from falcon.contracts import Bias, Component, DataStatus, EvidenceEngine, Timeframe
from falcon.core.clock import IST, bar_close
from falcon.core.config import load
from falcon.core.registry import engines
from falcon.futures import FuturesEngine
from falcon.futures.analysis import Buildup, classify
from falcon.futures.config import FuturesConfig
from falcon.testing import FakeMarket

EXPIRIES = (date(2026, 11, 24), date(2026, 12, 29), date(2027, 1, 25), date(2027, 2, 23))


class Months(FakeMarket):
    """Several monthly futures. `oi(expiry, day)` sets OI, `edit(contract, bar)` alters a bar."""

    def __init__(self, oi=lambda expiry, day: 1e6, edit=None, scale=None, **kwargs):
        super().__init__(expiry=EXPIRIES[-1], **{"volatility": 0.02, **kwargs})
        self.oi, self.edit, self.scale = oi, edit, scale or {}

    def contracts(self, symbol, on):
        live = [e for e in EXPIRIES if e >= on][:3]
        base = super()._contract("FUT", None)
        return tuple(
            base.model_copy(update={"instrument_key": f"NSE_FO|{e}", "expiry": e}) for e in live
        )

    def candles(self, instrument_key, timeframe, as_of, limit):
        if not instrument_key.startswith("NSE_FO|"):
            return super().candles(instrument_key, timeframe, as_of, limit)
        expiry = date.fromisoformat(instrument_key.split("|")[1])
        out = []
        for c in super().candles(self.stock.instrument_key, timeframe, as_of, limit):
            on = c.start.astimezone(IST).date()
            if on > expiry:
                continue
            up = self.scale.get(expiry, 1.0)
            prices = {k: getattr(c, k) * up for k in ("open", "high", "low", "close")}
            bar = c.model_copy(update={**prices, "oi": self.oi(expiry, on)})
            bar = self.edit(expiry, bar) if self.edit else bar
            if bar is not None:
                out.append(bar)
        return tuple(out)


def run(market, as_of=None, **config):
    engine = FuturesEngine(FuturesConfig(**config))
    return engine.evaluate(market.stock, as_of or market.end, market, market)[0]


def at(day, hour, minute):
    return datetime.combine(day, time(hour, minute), IST)


def test_registered_with_the_config_file():
    assert isinstance(engines()["futures"], EvidenceEngine)
    assert engines()["futures"].components == (Component.FUTURES_OI,)
    assert load("futures", FuturesConfig) == FuturesConfig()


@pytest.mark.parametrize(
    ("trend", "growth", "kind", "bias"),
    [
        (0.02, 0.05, Buildup.LONG_BUILDUP, Bias.BULLISH),
        (-0.02, 0.05, Buildup.SHORT_BUILDUP, Bias.BEARISH),
        (0.02, -0.05, Buildup.SHORT_COVERING, Bias.BULLISH),
        (-0.02, -0.05, Buildup.LONG_UNWINDING, Bias.BEARISH),
        (0.02, 0.0, Buildup.NONE, Bias.NEUTRAL),
        (0.0, 0.05, Buildup.NONE, Bias.NEUTRAL),
    ],
)
def test_four_buildups(trend, growth, kind, bias):
    evidence = run(FakeMarket(trend=trend, oi_growth=growth, volatility=0.02))
    assert evidence.status is DataStatus.VALID
    assert (evidence.metrics["buildup"], evidence.bias) == (kind.value, bias)
    assert evidence.reasons and evidence.invalidation and evidence.provenance


def test_closing_positions_count_less_than_new_ones():
    new = run(FakeMarket(trend=0.02, oi_growth=0.05, volatility=0.02))
    closing = run(FakeMarket(trend=0.02, oi_growth=-0.05, volatility=0.02))
    assert closing.strength < new.strength * 0.6


def test_classify_needs_both_moves():
    assert classify(0.29, 9, 0.3, 0.5) is Buildup.NONE
    assert classify(9, 0.49, 0.3, 0.5) is Buildup.NONE


def test_hand_checked_numbers():
    """Two months: 1,000,000 + 200,000 becomes 1,020,000 + 240,000, which is +5%."""
    last = FakeMarket().end.date()
    levels = {EXPIRIES[2]: (1_000_000, 1_020_000), EXPIRIES[3]: (200_000, 240_000)}
    market = Months(
        oi=lambda e, d: levels.get(e, (0, 0))[d == last], trend=0.01, scale={EXPIRIES[2]: 1.004}
    )
    evidence = run(market)
    m = evidence.metrics
    assert m["oi"] == 1_260_000 and m["oi_change"] == 60_000
    assert m["oi_change_pct"] == pytest.approx(5.0)
    daily = market.candles(market.stock.instrument_key, Timeframe.D1, market.end, 2)
    assert m["price_change_pct"] == pytest.approx((daily[1].close / daily[0].close - 1) * 100)
    assert m["basis_pct"] == pytest.approx(0.4)
    assert m["basis_fair_pct"] == pytest.approx(0.061 * 32 / 365 * 100)


def test_quiet_volume_weakens_and_busy_volume_does_not_exceed_full_marks():
    last = FakeMarket().end.date()

    def volume(times):
        def edit(_, bar):
            today = bar.start.date() == last
            return bar.model_copy(update={"volume": bar.volume * (times if today else 1)})

        growth = lambda e, d: 1e6 * (1.05 if d == last else 1)  # noqa: E731
        return run(Months(oi=growth, edit=edit, trend=0.02))

    quiet, normal, busy, wild = (volume(x) for x in (0.3, 1, 3, 30))
    assert quiet.strength < normal.strength < busy.strength == pytest.approx(wild.strength)
    assert any("weak confirmation" in w for w in quiet.warnings)


def test_morning_volume_is_compared_with_mornings():
    market = FakeMarket(volatility=0.02)
    assert run(market, at(market.end.date(), 10, 31)).metrics["relative_volume"] == pytest.approx(
        1, abs=0.4
    )


def test_rollover_is_not_a_change_in_open_interest():
    """Positions move from December to January; the total does not change."""
    end = date(2026, 12, 24)

    def oi(expiry, day):
        if day != end:
            return {EXPIRIES[0]: 8e5, EXPIRIES[1]: 1e6, EXPIRIES[2]: 2e5}.get(expiry, 0)
        return {EXPIRIES[1]: 4e5, EXPIRIES[2]: 8e5}.get(expiry, 0)

    evidence = run(Months(oi=oi, trend=0.02, scale={EXPIRIES[2]: 1.006}))
    m = evidence.metrics
    assert m["buildup"] == Buildup.NONE.value and m["oi_change"] == 0
    assert m["rollover_pct"] == pytest.approx(200 / 3)
    assert m["rollover_cost_pct"] == pytest.approx(0.6)
    # Five days before the November expiry: 1.2 of 2.0 million was in later months.
    assert m["rollover_usual_pct"] == pytest.approx(60)
    assert any("Rollover: 67%" in r for r in evidence.reasons)


def test_missing_later_month_near_expiry_is_unknown():
    gone = Months(edit=lambda e, bar: bar if e == EXPIRIES[1] else None, trend=0.02)
    evidence = run(gone)
    assert evidence.status is DataStatus.UNKNOWN and "rollover" in evidence.warnings[0]


def test_a_month_known_only_on_one_side_is_unknown():
    last = FakeMarket().end.date()
    late = Months(edit=lambda e, b: b if e == EXPIRIES[1] or b.start.date() == last else None)
    evidence = run(late)
    assert evidence.status is DataStatus.UNKNOWN and "incomplete" in evidence.warnings[0]


def test_expiry_day_is_unknown():
    market = Months(end=EXPIRIES[1])
    evidence = run(market)
    assert evidence.status is DataStatus.UNKNOWN and "Expiry day" in evidence.warnings[0]


def test_longer_trend_is_unknown_across_an_expiry():
    evidence = run(Months(end=date(2026, 12, 31)))
    assert evidence.status is DataStatus.VALID and evidence.metrics["trend"] is None
    assert any("expired inside it" in w for w in evidence.warnings)


def test_basis_alone_gives_no_direction_and_a_dividend_jump_is_ignored():
    last = FakeMarket().end.date()

    def lift(pct):
        def edit(_, bar):
            up = 1 + pct / 100 if bar.start.date() == last else 1
            return bar.model_copy(
                update={k: getattr(bar, k) * up for k in ("open", "high", "low", "close")}
            )

        return run(Months(edit=edit))

    assert lift(0.8).bias is Bias.NEUTRAL and lift(0.8).metrics["basis_shift_pct"] > 0.7
    jump = lift(1.5)
    assert jump.metrics["basis_shift_pct"] is None and any("dividend" in w for w in jump.warnings)


def test_missing_data_is_unknown():
    assert run(FakeMarket(missing=frozenset({"candles"}))).status is DataStatus.UNKNOWN
    assert run(Months(oi=lambda *_: None)).status is DataStatus.UNKNOWN
    assert run(FakeMarket(days=4)).status is DataStatus.UNKNOWN  # no normal volume yet
    assert run(FakeMarket(days=1)).status is DataStatus.UNKNOWN

    class NoStock(Months):
        def candles(self, key, *rest):
            return super().candles(key, *rest) if key.startswith("NSE_FO|") else ()

    evidence = run(NoStock())
    assert evidence.status is DataStatus.VALID and evidence.metrics["basis_pct"] is None
    assert any("Basis is UNKNOWN" in w for w in evidence.warnings)


def test_stale_data():
    market = FakeMarket(end=date(2026, 12, 18))  # a Friday
    monday = date(2026, 12, 21)
    assert run(market, at(monday, 9, 20)).status is DataStatus.VALID  # no bar is due yet
    assert run(market, at(monday, 11, 0)).status is DataStatus.STALE


def test_duplicate_bars():
    class Twice(Months):
        def candles(self, *args):
            found = super().candles(*args)
            return tuple(c for bar in found for c in (bar, bar))

    assert run(Twice(trend=0.02)) == run(Months(trend=0.02))

    class Clash(Months):
        def candles(self, *args):
            found = super().candles(*args)
            return (*found, found[-1].model_copy(update={"volume": 1.0}))

    assert run(Clash()).status is DataStatus.CONFLICTING


def test_unadjusted_split_is_conflicting():
    last = FakeMarket().end.date()

    def halve(_, bar):
        if bar.start.date() != last:
            return bar
        return bar.model_copy(
            update={k: getattr(bar, k) / 2 for k in ("open", "high", "low", "close")}
        )

    assert run(Months(edit=halve)).status is DataStatus.CONFLICTING


def test_later_data_changes_nothing():
    """A market that ends at `early` and one that goes on give the same evidence."""
    long = FakeMarket(trend=0.01, oi_growth=0.03)
    early = at(long.end.date() - timedelta(days=1), 13, 7)

    class Cut(FakeMarket):
        def candles(self, key, timeframe, as_of, limit):
            assert as_of <= early
            found = super().candles(key, timeframe, as_of, limit)
            assert all(bar_close(c.start, timeframe) <= early for c in found)
            return found

    assert run(long, early) == run(Cut(trend=0.01, oi_growth=0.03), early)
