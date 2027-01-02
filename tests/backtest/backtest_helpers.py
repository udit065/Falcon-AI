"""Hand-made option prices and setups."""

from datetime import date, datetime, timedelta

from falcon.backtest.collect import Candidate, Setup
from falcon.backtest.config import BacktestConfig, ExitRule, ValidationConfig
from falcon.backtest.trades import Exit, Outcome
from falcon.contracts import (
    Candle,
    Component,
    Contract,
    DataStatus,
    OptionType,
    Provenance,
    Quote,
    Stock,
    Timeframe,
    TradePlan,
)
from falcon.core.clock import IST

MONDAY = date(2026, 12, 14)
KEY = "NSE_FO|1"
STOCK = Stock(symbol="TESTCO", instrument_key="NSE_EQ|1")


def ist(day, hour, minute=0):
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=IST)


def contract(expiry=date(2027, 1, 25), symbol="TESTCO", kind="CE", lot=100):
    return Contract(
        instrument_key=KEY, symbol=symbol, kind=kind, expiry=expiry, strike=1000, lot_size=lot,
        tick_size=0.05, trading_symbol=f"{symbol} 1000 {kind}",
    )  # fmt: skip


def plan(option=None):
    return TradePlan(
        contract=option or contract(), entry=101, entry_low=99, entry_high=103, stop_loss=70.7,
        target1=131.3, target2=161.6, target3=191.9, risk_reward=2, expected_holding="3 days",
    )  # fmt: skip


class Prices:
    """An option whose bid is 99 and ask 101 until told otherwise from a given time on."""

    def __init__(self, changes=(), bars=(), end=None, status=DataStatus.VALID, source="test"):
        self.changes = sorted(changes, key=lambda c: c[0])
        self.bars = {b.start: b for b in bars}
        self.end = end
        self.status = status
        self.source = source
        self.asked = []

    def quote(self, key, as_of):
        self.asked.append(as_of)
        if self.end and as_of > self.end:
            return None
        mid = 100.0
        for moment, price in self.changes:
            if moment <= as_of:
                mid = price
        if mid is None:
            return None
        return Quote(
            instrument_key=key, ltp=mid, bid=mid - 1, ask=mid + 1,
            provenance=Provenance(
                source=self.source, data_ts=as_of, received_ts=as_of, status=self.status
            ),
        )  # fmt: skip

    def chain(self, symbol, expiry, as_of):
        return None

    def candles(self, key, timeframe, as_of, limit):
        closed = [b for s, b in sorted(self.bars.items()) if s + timedelta(minutes=5) <= as_of]
        return tuple(closed[-limit:])


def bar(start, open_, high, low, close):
    return Candle(
        start=start, timeframe=Timeframe.M5, open=open_, high=high, low=low, close=close, volume=1
    )


def config(**changes):
    values = {
        "exits": {"standard": ExitRule()},
        "min_scores": (0.25, 0.65),
        "min_leads": (0.1,),
        **changes,
    }
    return BacktestConfig(**values)


FAST = ValidationConfig(
    train_days=30, test_days=10, gap_days=5, min_train_trades=10, min_test_trades=30,
    min_holdout_trades=10, simulations=300,
)  # fmt: skip


def weekdays(count, first=date(2026, 5, 4)):
    out, day = [], first
    while len(out) < count:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def setup(
    day, result, *, symbol="TESTCO", side=OptionType.CE, share=0.8, days_held=1, hour=11,
    points=None, prices="recorded", traps=(), volume_lots=10_000, assumed=False, regime=(),
    entry=100.0, lot=100, exits=None,
):  # fmt: skip
    """A setup whose trade ends `result` times its risk of 30% of the premium."""
    base = (Component.TREND_STRUCTURE, 15), (Component.PRICE_MOMENTUM, 10), (
        Component.VOLUME_VWAP, 10,
    )  # fmt: skip
    if points is None:
        points = {
            c: (w * share, 0.0) if side is OptionType.CE else (0.0, w * share) for c, w in base
        }
    as_of = ist(day, hour)
    outcome = Outcome(
        entry_at=as_of + timedelta(minutes=5), entry=entry, stop=entry * 0.7,
        lots=1000, booked=(0.0, 1.0, 1.0),
        exits=exits or [
            Exit(
                at=ist(day, 14) + timedelta(days=days_held), price=entry * (1 + 0.3 * result),
                reason="STOP" if result < 0 else "TARGET 2", slips=result < 0,
            )
        ],
        reached_target1=result >= 1,
        reached_target2=result >= 2, marks={day: entry}, prices=prices,
    )  # fmt: skip
    candidate = Candidate(
        contract=contract(symbol=symbol, kind=side.value, lot=lot), volume_lots=volume_lots,
        traps=traps, outcomes={"standard": outcome},
    )
    return Setup(
        symbol=symbol, as_of=as_of, points=points, candidates={side: candidate},
        assumed_universe=assumed, regime=regime,
    )
