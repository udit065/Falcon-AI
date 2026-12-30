from datetime import date, time

import pytest
from backtest_helpers import config, ist

from falcon.backtest.collect import Collector, failures, trading_days
from falcon.backtest.market import GuardedMarket
from falcon.backtest.runner import _read, _save, fingerprint
from falcon.contracts import Component, OptionType, Timeframe
from falcon.core.db import create_all, make_engine
from falcon.core.registry import engines
from falcon.strikes import SELECTOR
from falcon.testing import FakeMarket

DAY = date(2026, 12, 21)


class UntilNow:
    """The same market, for someone who stopped recording at `end`."""

    def __init__(self, market, end):
        self._market, self._end = market, end

    def candles(self, key, timeframe, as_of, limit):
        return self._market.candles(key, timeframe, min(as_of, self._end), limit)

    def quote(self, key, as_of):
        return self._market.quote(key, as_of) if as_of <= self._end else None

    def chain(self, symbol, expiry, as_of):
        return self._market.chain(symbol, expiry, as_of) if as_of <= self._end else None

    def chain_history(self, symbol, expiry, as_of, limit):
        return self._market.chain_history(symbol, expiry, min(as_of, self._end), limit)


def collector(source, fake, found=None, **changes):
    cfg = config(scan_times=(time(11),), min_scores=(0.0,), min_leads=(0.0,), **changes)
    return Collector(
        GuardedMarket(source), fake, engines() if found is None else found, SELECTOR, cfg
    )


def test_the_real_engines_see_nothing_from_the_future():
    """The same decision, whether or not the market went on afterwards."""
    fake = FakeMarket(trend=0.002, oi_growth=0.02)
    moment = ist(DAY, 11)
    days = trading_days(fake, fake.stocks(DAY), date(2026, 11, 1), fake.end.date())
    whole = collector(fake, fake).setup(fake.stock, moment, days)
    cut = collector(UntilNow(fake, moment), fake).setup(fake.stock, moment, days)
    assert whole.failed == cut.failed == ()
    assert whole.points == cut.points and Component.TREND_STRUCTURE in whole.points
    assert whole.candidates.keys() == cut.candidates.keys() != set()
    for side, candidate in whole.candidates.items():
        assert candidate.contract == cut.candidates[side].contract
        assert candidate.contract.kind == side.value
        assert candidate.outcomes and not cut.candidates[side].outcomes
        assert candidate.outcomes["standard"].entry_at > moment
        assert candidate.outcomes["standard"].prices == "synthetic"


class Broken:
    name, components = "broken", (Component.SMC,)

    def evaluate(self, *_):
        raise RuntimeError("no")


def test_a_broken_engine_is_counted_and_does_not_stop_the_run():
    fake = FakeMarket()
    found = collector(fake, fake, {"broken": Broken()}).day(DAY, [DAY])
    assert len(found) == 1
    assert failures(found) == {"broken": 1}
    assert found[0].points == {} and found[0].candidates == {}


def test_a_stock_without_prices_is_left_out():
    fake = FakeMarket(missing=frozenset({"candles"}))
    assert collector(fake, fake, {}).day(DAY, [DAY]) == []


def test_no_scan_while_the_stock_is_closed():
    fake = FakeMarket()
    assert collector(fake, fake, {}).setup(fake.stock, ist(DAY, 15, 35), [DAY]) is None


def test_trading_days_come_from_prices():
    fake = FakeMarket()
    days = trading_days(fake, fake.stocks(DAY), date(2026, 12, 18), date(2026, 12, 22))
    assert days == [date(2026, 12, 18), date(2026, 12, 21), date(2026, 12, 22)]
    assert OptionType.CE and Timeframe.D1


def test_finished_days_are_kept_and_a_changed_setting_starts_again(tmp_path):
    fake = FakeMarket()
    setups = collector(fake, fake, {}).day(DAY, [DAY])
    _save(tmp_path / "day.jsonl", setups)
    assert _read(tmp_path / "day.jsonl") == setups
    assert not list(tmp_path.glob("*.part"))
    engine = make_engine("sqlite://")
    create_all(engine)
    assert fingerprint(engine, DAY, None, "a") == fingerprint(engine, DAY, None, "a")
    assert fingerprint(engine, DAY, None, "a") != fingerprint(engine, DAY, None, "b")
    engine.dispose()


@pytest.mark.parametrize("name", ["LIVE_TRADING", "REAL_ORDER_EXECUTION"])
def test_refuses_to_start_when_live_trading_is_asked_for(name, monkeypatch):
    from falcon.backtest.__main__ import main
    from falcon.core.safety import SafetyViolation

    monkeypatch.setenv(name, "true")
    with pytest.raises(SafetyViolation):
        main(["run", "--demo"])


def test_a_run_from_the_database_leaves_out_days_without_a_stock_list(
    tmp_path, monkeypatch, capsys
):
    from falcon.backtest.__main__ import main

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'empty.sqlite'}")
    monkeypatch.chdir(tmp_path)
    assert main(["run", "--from", "2026-12-01", "--to", "2026-12-10"]) == 1
    assert "No stored stock list" in capsys.readouterr().out
