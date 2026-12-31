"""Each check on a hand-made example, the missing-data paths, and the real engines' metrics."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

from falcon.chain import ENGINE as CHAIN
from falcon.contracts import (
    Bias,
    Candle,
    Component,
    DataStatus,
    Decision,
    Evidence,
    OptionType,
    Provenance,
    ScheduledEvent,
    Signal,
    Timeframe,
    TradePlan,
    TrapDetector,
    TrapKind,
    TrapState,
)
from falcon.core.clock import IST, bar_close
from falcon.core.config import load
from falcon.futures import ENGINE as FUTURES
from falcon.mtf import ENGINE as MTF
from falcon.testing import FakeMarket
from falcon.traps import DETECTOR
from falcon.traps.config import TrapsConfig

CE, PE = OptionType.CE, OptionType.PE
CLEAR, TRAP, UNKNOWN = TrapState.CLEAR, TrapState.TRAP, TrapState.UNKNOWN
K = TrapKind
NOON = datetime(2026, 12, 24, 12, 0, tzinfo=IST)


class Scripted(FakeMarket):
    """A flat market between 998 and 1002, except for the bars a test sets.

    `today` holds (open, high, low, close, volume) for the newest candles of `tf`, oldest first,
    ending at NOON. `iv` replaces the option IV from a date on.
    """

    def __init__(self, tf=Timeframe.M15, today=(), iv_today=None, spread=None, **options):
        super().__init__(days=30, price=1000, **options)
        self.iv_today, self.spread = iv_today, spread
        for frame, bars in self._candles.items():
            self._candles[frame] = [
                Candle(start=c.start, timeframe=frame, open=1000, high=1002, low=998, close=1000,
                       volume=10_000) for c in bars
            ]  # fmt: skip
        series = self._candles[tf]
        end = sum(bar_close(c.start, tf) <= NOON for c in series)
        for i, (o, h, low, c, v) in enumerate(today):
            at = end - len(today) + i
            series[at] = Candle(start=series[at].start, timeframe=tf, open=o, high=h, low=low,
                                close=c, volume=v)  # fmt: skip

    def chain(self, symbol, expiry, as_of):
        found = super().chain(symbol, expiry, as_of)
        if found is None or self.iv_today is None or as_of.date() < NOON.date():
            return found
        legs = tuple(
            leg.model_copy(update={"greeks": leg.greeks.model_copy(update={"iv": self.iv_today})})
            for leg in found.legs
        )
        return found.model_copy(update={"legs": legs})

    def option(self, kind=CE, as_of=NOON):
        leg = min(
            (x for x in self.chain("TESTCO", self.expiry, as_of).legs if x.contract.kind == kind),
            key=lambda x: abs(x.contract.strike - 1000),
        )
        if self.spread:
            q = leg.quote
            ask = q.bid * (1 + self.spread / 100)
            leg = leg.model_copy(update={"quote": q.model_copy(update={"ask": ask})})
        return leg


def check(market, side=CE, as_of=NOON, **extra):
    report = DETECTOR.check(market.stock, side, as_of, market, **extra)
    return report, {f.kind: f for f in report.findings}


def bar(close, high=None, low=None, volume=10_000):
    return 1000, max(1000, close, high or 0), min(1000, close, low or 9999), close, volume


def flip(bars):
    """The same candles upside down around 1000."""
    return [(2000 - o, 2000 - low, 2000 - h, 2000 - c, v) for o, h, low, c, v in bars]


def item(component, status=DataStatus.VALID, as_of=NOON, **metrics):
    if status is not DataStatus.VALID:
        return Evidence.unknown(component, "test", "TESTCO", as_of, "missing", status)
    return Evidence(
        component=component, engine="test", symbol="TESTCO", as_of=as_of, status=status,
        bias=Bias.NEUTRAL, strength=0.0, reasons=("test",), metrics=metrics,
        provenance=(Provenance(source="test", data_ts=as_of, received_ts=as_of),),
    )  # fmt: skip


def signal(market, id="1", decision=Decision.BUY_CE, made=NOON, minutes=30):
    kind = CE if decision is Decision.BUY_CE else PE
    plan = TradePlan(
        contract=market.option(kind).contract, entry=20, entry_low=19.5, entry_high=20.5,
        stop_loss=14, target1=26, target2=32, target3=40, risk_reward=1, expected_holding="3 days",
    )  # fmt: skip
    return Signal(
        id=id, symbol="TESTCO", decision=decision, as_of=made, plan=plan, score=70, coverage=80,
        expires_at=made + timedelta(minutes=minutes), data_quality=1, evidence=(),
        reasons=("test",), invalidation=("test",),
    )  # fmt: skip


def clean(market, **changes):
    """Everything a check needs, with nothing wrong."""
    trend = {tf: {"bias": "BULLISH"} for tf in Timeframe}
    inputs = dict(
        leg=market.option(), signals=(), events=(),
        evidence=(
            item(Component.TREND_STRUCTURE, timeframes=trend),
            item(Component.FUTURES_OI, buildup="LONG BUILDUP"),
            item(Component.LIQUIDITY, chain={"divergence": None, "ce_oi_change": 5.0}),
        ),
    )  # fmt: skip
    return inputs | changes


def test_it_follows_the_shared_interface():
    assert isinstance(DETECTOR, TrapDetector)


def test_a_clean_setup_passes_every_check():
    market = Scripted()
    report, _ = check(market, **clean(market))
    assert {f.state for f in report.findings} == {CLEAR}, report.of(UNKNOWN) + report.of(TRAP)
    assert not report.blocked


# Price: the window is six candles. ATR is close to 4, so 0.1 ATR is about 0.4.

GAVE_BACK = [bar(1006), bar(1007), bar(999)]
WICK = [bar(1000, high=1008), bar(999)]
HELD = [bar(1005, volume=2_000), bar(1006, volume=2_000)]


@pytest.mark.parametrize("side", [CE, PE])
@pytest.mark.parametrize(
    ("bars", "expected"),
    [(GAVE_BACK, "failed"), (WICK, K.LIQUIDITY_SWEEP), (HELD, K.LOW_VOLUME_BREAKOUT)],
)
def test_failed_moves_trap_only_their_own_side(side, bars, expected):
    if expected == "failed":
        expected = K.FAKE_BREAKOUT if side is CE else K.FAILED_BREAKDOWN
    market = Scripted(today=bars if side is CE else flip(bars))
    price = {K.FAKE_BREAKOUT, K.FAILED_BREAKDOWN, K.LIQUIDITY_SWEEP, K.LOW_VOLUME_BREAKOUT}
    _, found = check(market, side)
    assert {k for k in price if found[k].state is TRAP} == {expected}
    assert found[expected].blocks == (expected is not K.LOW_VOLUME_BREAKOUT)
    _, other = check(market, PE if side is CE else CE)
    assert all(other[k].state is CLEAR for k in price)


def test_a_breakout_with_normal_volume_is_clear():
    market = Scripted(today=[bar(1005, volume=15_000), bar(1006, volume=12_000)])
    _, found = check(market)
    assert found[K.LOW_VOLUME_BREAKOUT].state is CLEAR
    assert found[K.LOW_VOLUME_BREAKOUT].metrics["volume_ratio"] == 1.35


def test_a_sweep_that_is_then_broken_is_no_longer_a_trap():
    market = Scripted(today=[*WICK, bar(1009, volume=20_000)])
    report, _ = check(market)
    assert not {K.LIQUIDITY_SWEEP, K.FAKE_BREAKOUT} & {f.kind for f in report.of(TRAP)}


def test_an_old_failure_is_forgotten():
    market = Scripted(today=[*GAVE_BACK, *[bar(1000)] * 6])
    assert check(market)[1][K.FAKE_BREAKOUT].state is CLEAR


def test_missing_candles_today_leave_the_breakout_unknown():
    market = Scripted(today=GAVE_BACK)
    series = market._candles[Timeframe.M15]
    series.remove(next(c for c in series if c.start == NOON - timedelta(minutes=45)))
    assert check(market)[1][K.FAKE_BREAKOUT].state is UNKNOWN


@pytest.mark.parametrize("side", [CE, PE])
def test_vwap_won_and_lost(side):
    below, above = bar(997), bar(1008)
    path = [below] * 6 + [above] * 3 + [below] * 2
    market = Scripted(Timeframe.M5, path if side is CE else flip(path))
    assert check(market, side)[1][K.VWAP_TRAP].state is TRAP
    assert "15 minutes" in check(market, side)[1][K.VWAP_TRAP].detail
    held = Scripted(Timeframe.M5, (path if side is CE else flip(path))[:-2])
    assert check(held, side)[1][K.VWAP_TRAP].state is CLEAR


def test_vwap_whipsaw_traps_both_sides():
    market = Scripted(Timeframe.M5, [bar(997), bar(997), bar(1005)] * 4)
    assert {check(market, s)[1][K.VWAP_TRAP].state for s in (CE, PE)} == {TRAP}


def test_vwap_is_unknown_in_the_first_minutes():
    _, found = check(Scripted(), as_of=NOON.replace(hour=9, minute=30))
    assert found[K.VWAP_TRAP].state is UNKNOWN


def test_later_candles_do_not_change_an_answer():
    whole = FakeMarket(seed=3, days=30)
    for minutes in range(0, 360, 25):
        at = whole.end - timedelta(minutes=minutes)
        cut = FakeMarket(seed=3, days=30)
        for tf, bars in cut._candles.items():
            cut._candles[tf] = [c for c in bars if bar_close(c.start, tf) <= at]
        for side in (CE, PE):
            assert check(whole, side, at)[0] == check(cut, side, at)[0]


# Evidence


def test_open_interest_divergence():
    market = Scripted()

    def state(side, buildup, divergence, change=1.0):
        chain = {"divergence": divergence, "ce_oi_change": change}
        evidence = (item(Component.FUTURES_OI, buildup=buildup),
                    item(Component.LIQUIDITY, chain=chain))  # fmt: skip
        return check(market, side, evidence=evidence)[1][K.OI_DIVERGENCE].state

    assert state(CE, "SHORT COVERING", None) is TRAP
    assert state(PE, "SHORT COVERING", None) is CLEAR
    assert state(PE, "LONG UNWINDING", None) is TRAP
    assert state(CE, "LONG BUILDUP", "BEARISH") is TRAP
    assert state(PE, "LONG BUILDUP", "BULLISH") is TRAP
    assert state(CE, "LONG BUILDUP", None, change=None) is UNKNOWN
    assert state(CE, None, None) is UNKNOWN


def test_timeframe_conflict():
    market = Scripted()

    def finding(**biases):
        frames = {tf[1:]: {"bias": b} for tf, b in biases.items()}
        evidence = (item(Component.TREND_STRUCTURE, timeframes=frames),)
        return check(market, evidence=evidence)[1][K.TIMEFRAME_CONFLICT]

    one = finding(_1d="BEARISH", _4h="BULLISH", _1h="BULLISH")
    assert one.state is TRAP and not one.blocks
    assert finding(_1d="BEARISH", _4h="BEARISH", _1h="BULLISH").blocks
    assert finding(_1d="NEUTRAL", _4h="BULLISH", _1h="BULLISH").state is CLEAR
    assert finding(_4h="BULLISH", _1h="BULLISH").state is UNKNOWN


def test_it_reads_the_metrics_that_the_real_engines_write():
    """Guards the names shared with pieces C and E, which only this test sees together."""
    seen = set()
    for trend, growth in ((0.01, 0.03), (0.01, -0.03), (-0.01, 0.03), (-0.01, -0.03)):
        market = FakeMarket(trend=trend, oi_growth=growth, volatility=0.1)
        evidence = [
            e for engine in (MTF, FUTURES, CHAIN)
            for e in engine.evaluate(market.stock, market.end, market, market)
        ]  # fmt: skip
        for side in (CE, PE):
            _, found = check(market, side, market.end, evidence=evidence)
            assert found[K.TIMEFRAME_CONFLICT].state is (TRAP if (side is CE) == (trend < 0)
                                                         else CLEAR)  # fmt: skip
            assert found[K.OI_DIVERGENCE].state is not UNKNOWN
            if growth < 0 and (side is CE) == (trend > 0):
                assert found[K.OI_DIVERGENCE].state is TRAP
            seen.add(found[K.OI_DIVERGENCE].state)
    assert seen == {TRAP, CLEAR}


# The option


def test_an_iv_spike_and_the_crush_after_it():
    calm, spiked = Scripted(), Scripted(iv_today=0.50)
    _, found = check(calm, leg=calm.option())
    assert found[K.IV_SPIKE].state is found[K.PREMIUM_CRUSH].state is CLEAR
    _, found = check(spiked, leg=spiked.option())
    assert found[K.IV_SPIKE].state is found[K.PREMIUM_CRUSH].state is TRAP
    # 25 points of IV times vega, plus three days of theta, as a share of the ask.
    leg = spiked.option()
    loss = (25 * leg.greeks.vega - 3 * leg.greeks.theta) / leg.quote.ask * 100
    assert found[K.PREMIUM_CRUSH].metrics["loss_pct"] == pytest.approx(loss, abs=0.1)


def test_a_high_iv_percentile_is_a_crush_risk():
    evidence = (item(Component.LIQUIDITY, chain={"iv_percentile": 95.0}),)
    assert check(Scripted(), evidence=evidence)[1][K.PREMIUM_CRUSH].state is TRAP


def test_wide_spread_blocks_and_a_missing_quote_is_not_clear():
    market = Scripted(spread=5)
    found = check(market, leg=market.option())[1][K.WIDE_SPREAD]
    assert found.state is TRAP and found.blocks
    leg = Scripted().option()
    for ask in (None, leg.quote.bid / 2):
        bad = leg.model_copy(update={"quote": leg.quote.model_copy(update={"ask": ask})})
        found = check(Scripted(), leg=bad)[1][K.WIDE_SPREAD]
        assert found.state is UNKNOWN and found.blocks


# Stale, missing, duplicate


def test_stale_inputs_block():
    old = Scripted(stale_minutes=30)
    assert check(old, leg=old.option())[1][K.STALE_DATA].blocks
    market = Scripted()
    for evidence in (
        item(Component.SMC, DataStatus.STALE),
        item(Component.SMC, DataStatus.CONFLICTING),
        item(Component.SMC, as_of=NOON - timedelta(minutes=16)),
    ):
        assert check(market, evidence=(evidence,))[1][K.STALE_DATA].state is TRAP
    old = Evidence.unknown(
        Component.EVENTS_NEWS, "test", "TESTCO", NOON,
        "Company results are old (newest: Jun 2025).", DataStatus.STALE,
    )  # fmt: skip
    said = check(market, evidence=(old,))[1][K.STALE_DATA].detail
    assert said == "Company results are old (newest: Jun 2025)."
    missing = item(Component.SMC, DataStatus.UNKNOWN)
    assert check(market, evidence=(missing,))[1][K.STALE_DATA].state is CLEAR


def test_candles_that_stopped_are_stale():
    market = Scripted()
    cut = NOON - timedelta(minutes=30)
    for tf, bars in market._candles.items():
        market._candles[tf] = [c for c in bars if bar_close(c.start, tf) <= cut]
    report, found = check(market)
    assert found[K.STALE_DATA].state is TRAP and report.blocked
    assert found[K.FAKE_BREAKOUT].state is found[K.VWAP_TRAP].state is UNKNOWN


def test_fridays_close_is_current_on_monday_morning():
    friday = datetime(2026, 12, 18, 15, 30, tzinfo=IST)
    market = Scripted()
    monday = friday.replace(day=21, hour=9, minute=16)
    assert check(market, as_of=monday)[1][K.STALE_DATA].state is CLEAR


def test_repeated_candles_are_dropped_and_different_ones_conflict():
    market = Scripted(today=GAVE_BACK)
    before = check(market)[0]
    series = market._candles[Timeframe.M15]
    at = next(i for i, c in enumerate(series) if c.start == NOON - timedelta(minutes=30))
    series.insert(at, series[at])
    assert check(market)[0] == before
    series[at] = series[at].model_copy(update={"volume": 1.0})
    found = check(market)[1][K.STALE_DATA]
    assert found.blocks and "two different bars" in found.detail


def test_with_no_data_nothing_is_clear_that_needed_data():
    market = Scripted(missing=frozenset({"candles", "quote", "chain"}))
    report, found = check(market)
    clear = {f.kind for f in report.of(CLEAR)}
    # A failed breakdown is not a call buyer's trap, and a setup without an expiry time is new.
    assert clear == {K.FAILED_BREAKDOWN, K.EXPIRED_SIGNAL}
    assert report.blocked and not report.of(TRAP)
    assert found[K.EVENT_RISK].state is UNKNOWN and not found[K.EVENT_RISK].blocks


def test_duplicate_signals():
    market = Scripted()

    def state(*signals, **extra):
        return check(market, signals=signals, **extra)[1][K.DUPLICATE_SIGNAL].state

    early = NOON - timedelta(minutes=10)
    assert state(signal(market, made=early)) is TRAP
    assert state(signal(market, made=early), signal_id="1") is CLEAR  # itself
    assert state(signal(market, made=early, minutes=10)) is CLEAR  # expired just now
    assert state(signal(market, made=early, decision=Decision.BUY_PE)) is CLEAR
    assert state(signal(market, made=NOON + timedelta(minutes=5))) is CLEAR  # not known yet


def test_expired_signals():
    market = Scripted()

    def finding(minutes):
        return check(market, expires_at=NOON + timedelta(minutes=minutes))[1][K.EXPIRED_SIGNAL]

    assert finding(1).state is CLEAR
    assert finding(0).state is TRAP and finding(0).blocks


def test_event_risk():
    market = Scripted()

    def state(days, symbol="TESTCO", known=NOON):
        origin = Provenance(source="test", data_ts=known, received_ts=known)
        on = NOON.date() + timedelta(days=days)
        event = ScheduledEvent(name="Results", on=on, symbol=symbol, provenance=origin)
        return check(market, events=(event,))[1][K.EVENT_RISK].state

    assert state(0) is state(3) is state(1, symbol=None) is TRAP
    assert state(-1) is state(4) is state(1, symbol="OTHER") is CLEAR
    assert state(1, known=NOON + timedelta(hours=1)) is CLEAR  # announced later


# The verdict


def test_several_warnings_together_block():
    market = Scripted(today=HELD, iv_today=0.35)
    trend = {"1d": {"bias": "BEARISH"}, "4h": {"bias": "BULLISH"}, "1h": {"bias": "BULLISH"}}
    good = clean(market)
    report, _ = check(market, **good)
    # The two IV traps have one cause, so this is two warnings, not three.
    kinds = {f.kind for f in report.of(TRAP)}
    assert kinds == {K.LOW_VOLUME_BREAKOUT, K.IV_SPIKE, K.PREMIUM_CRUSH}
    assert not report.blocked
    evidence = (item(Component.TREND_STRUCTURE, timeframes=trend), *good["evidence"][1:])
    report, _ = check(market, **(good | {"evidence": evidence}))
    assert len(report.blockers) == 4


def test_inputs_for_another_stock_side_or_time_are_refused():
    market = Scripted()
    with pytest.raises(ValueError, match="stock or side"):
        check(market, PE, leg=market.option(CE))
    with pytest.raises(ValueError, match="after as_of"):
        check(market, evidence=(item(Component.SMC, as_of=NOON + timedelta(minutes=1)),))


def test_the_documents_own_rules_cannot_be_switched_off():
    values = load("traps", TrapsConfig).model_dump()
    with pytest.raises(ValidationError, match="must block"):
        TrapsConfig(**(values | {"block": values["block"] - {K.STALE_DATA}}))
