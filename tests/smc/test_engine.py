from __future__ import annotations

import json
from datetime import timedelta

import pytest

from falcon.contracts import Bias, Component, DataStatus, EvidenceEngine, Timeframe
from falcon.core.registry import engines
from falcon.smc import ENGINE, SmartMoneyEngine
from falcon.testing.market import FakeMarket


class Edited(FakeMarket):
    """FakeMarket whose candles pass through `edit(candles, timeframe)`."""

    def __init__(self, edit, **options):
        super().__init__(**options)
        self.edit = edit

    def candles(self, instrument_key, timeframe, as_of, limit):
        return self.edit(list(super().candles(instrument_key, timeframe, as_of, limit)), timeframe)


def evaluate(market, as_of=None):
    (evidence,) = ENGINE.evaluate(market.stock, as_of or market.end, market, market)
    return evidence


def test_is_registered():
    assert isinstance(ENGINE, EvidenceEngine)
    assert engines()["smc"] is ENGINE


@pytest.mark.parametrize(("trend", "bias"), [(0.01, Bias.BULLISH), (-0.01, Bias.BEARISH)])
def test_follows_a_clear_trend(trend, bias):
    """Neutral is right during some pullbacks, so this looks at many moments."""
    seen = []
    for seed in range(8):
        market = FakeMarket(trend=trend, seed=seed)
        seen += [evaluate(market, market.end - timedelta(hours=h)) for h in (0, 3, 24)]
    right = [e for e in seen if e.bias is bias]
    wrong = [e for e in seen if e.bias not in (bias, Bias.NEUTRAL)]
    assert len(right) >= 0.7 * len(seen)
    assert len(wrong) <= 0.1 * len(seen)
    for evidence in right:
        assert evidence.component is Component.SMC
        assert evidence.status is DataStatus.VALID
        assert 0 < evidence.strength <= 1
        assert evidence.reasons and evidence.invalidation
        assert set(evidence.metrics["timeframes"]) == {"1d", "4h", "1h", "15m", "5m"}
        json.dumps(evidence.metrics)


def test_every_result_over_time_is_consistent():
    market = FakeMarket(seed=3, days=70)
    seen = set()
    for back in range(0, 60):
        evidence = evaluate(market, market.end - timedelta(minutes=5 * back))
        seen.add(evidence.bias)
        confirms = evidence.metrics["confirms"]
        assert confirms in (None, "CE", "PE")
        if confirms:
            sides = {evidence.metrics["timeframes"][tf]["structure"] for tf in ("4h", "1h")}
            assert sides == {"BULLISH" if confirms == "CE" else "BEARISH"}
        assert all(p.data_ts <= evidence.as_of for p in evidence.provenance)
    assert Bias.UNKNOWN not in seen


def test_a_later_look_does_not_change_what_was_reported():
    market = FakeMarket(seed=5)
    early = evaluate(market, market.end - timedelta(minutes=30))
    late = evaluate(market)

    def ids(evidence):
        events = evidence.metrics["timeframes"]["5m"]["recent_events"]
        return {(e["id"], e["action"], e["detected_at"]) for e in events}

    cut = (market.end - timedelta(minutes=30)).isoformat()
    shared = {e for e in ids(late) if e[2] <= cut}
    assert shared and shared <= ids(early)


def test_missing_data_is_unknown():
    evidence = evaluate(FakeMarket(missing=frozenset({"candles"})))
    assert evidence.status is DataStatus.UNKNOWN
    assert evidence.bias is Bias.UNKNOWN and evidence.strength is None


def test_short_history_is_unknown():
    evidence = evaluate(FakeMarket(days=20))
    assert evidence.status is DataStatus.UNKNOWN
    assert "needed" in evidence.warnings[0]


def test_missing_small_timeframe_only_lowers_coverage():
    market = Edited(lambda bars, tf: [] if tf is Timeframe.M5 else bars, trend=0.01)
    evidence = evaluate(market)
    assert evidence.status is DataStatus.VALID
    assert evidence.metrics["known_weight"] == pytest.approx(0.9)
    assert any("5m candles: none" in w for w in evidence.warnings)


@pytest.mark.parametrize("timeframe", list(Timeframe))
def test_one_stale_timeframe_stops_the_result(timeframe):
    market = Edited(lambda bars, tf: bars[:-1] if tf is timeframe else bars)
    assert evaluate(market, market.end + timedelta(minutes=15)).status is DataStatus.STALE


def test_yesterday_missing_is_stale_before_the_open():
    market = Edited(lambda bars, tf: bars[:-1] if tf is Timeframe.D1 else bars)
    assert evaluate(market, market.end + timedelta(hours=16)).status is DataStatus.STALE
    assert evaluate(FakeMarket(), market.end + timedelta(hours=16)).status is DataStatus.VALID


def test_duplicates_are_dropped_and_change_nothing():
    clean = evaluate(FakeMarket())
    double = evaluate(Edited(lambda bars, tf: bars + bars[-3:]))
    assert (double.bias, double.strength) == (clean.bias, clean.strength)
    assert any("3 duplicate bars" in w for w in double.warnings)


def test_two_versions_of_a_bar_conflict():
    def edit(bars, tf):
        return [*bars, bars[-1].model_copy(update={"volume": 1.0})]

    assert evaluate(Edited(edit)).status is DataStatus.CONFLICTING


def test_missing_bars_are_reported():
    evidence = evaluate(Edited(lambda bars, tf: bars[:-5] + bars[-4:]))
    assert evidence.status is DataStatus.VALID
    assert any("1 bars missing" in w for w in evidence.warnings)
    assert min(p.quality for p in evidence.provenance) < 1


def test_unclosed_bar_is_ignored():
    market = FakeMarket()
    as_of = market.end - timedelta(minutes=2)

    class Leaky(FakeMarket):
        def candles(self, instrument_key, timeframe, _, limit):
            return super().candles(instrument_key, timeframe, self.end, limit)

    evidence = evaluate(Leaky(), as_of)
    assert all(p.data_ts <= as_of for p in evidence.provenance)
    assert evidence.strength == evaluate(market, as_of).strength


def test_settings_reject_weights_that_do_not_add_up():
    values = SmartMoneyEngine().settings.model_dump()
    values["vote_weights"]["zone"] = 0.9
    with pytest.raises(ValueError, match="add up to 1"):
        type(ENGINE.settings).model_validate(values)
