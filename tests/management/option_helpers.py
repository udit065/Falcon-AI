"""One option whose prices a test writes down by hand."""

from datetime import date, datetime, timedelta

from falcon.contracts import (
    Candle,
    Contract,
    DataStatus,
    Evidence,
    Greeks,
    OptionChain,
    OptionLeg,
    Provenance,
    Quote,
    Stock,
    Timeframe,
    TradePlan,
)
from falcon.core.clock import IST
from falcon.management import Held, ManagementConfig

EXPIRY = date(2027, 1, 25)
TUE = date(2026, 12, 15)
STOCK = Stock(symbol="TESTCO", instrument_key="NSE_EQ|TESTCO")
CFG = ManagementConfig()


def ist(hour, minute=0, day=TUE):
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=IST)


ENTRY = ist(10)


def option(kind="CE", strike=1000.0, lot=100, expiry=EXPIRY):
    return Contract(
        instrument_key=f"NSE_FO|{kind}", symbol="TESTCO", kind=kind, expiry=expiry, strike=strike,
        lot_size=lot, tick_size=0.05, trading_symbol=f"TESTCO {strike:g} {kind}",
    )  # fmt: skip


def plan(contract=None, **changes):
    """Entry 50, stop 40, targets 60, 70 and 80: R is 10."""
    values = dict(
        contract=contract or option(), entry=50, entry_low=49.5, entry_high=50.5, stop_loss=40,
        target1=60, target2=70, target3=80, risk_reward=2, expected_holding="up to 3 days",
    )  # fmt: skip
    return TradePlan(**(values | changes))


def source(at, status=DataStatus.VALID):
    return Provenance(source="test", data_ts=at, received_ts=at, status=status)


def quote(bid, at=ENTRY, spread=0.5, status=DataStatus.VALID, key="NSE_FO|CE", volume=1e6):
    return Quote(
        instrument_key=key, ltp=bid, bid=bid, ask=bid + spread, volume=volume,
        provenance=source(at, status),
    )  # fmt: skip


def bar(start, low, high, open=None, close=None, timeframe=Timeframe.M5, volume=10):
    open, close = open or high, close or high
    return Candle(start=start, timeframe=timeframe, open=open, high=high, low=low, close=close,
                  volume=volume)  # fmt: skip


def evidence(component, bias, strength, at):
    return Evidence(
        component=component, engine="engine", symbol="TESTCO", as_of=at, status="VALID", bias=bias,
        strength=strength, reasons=("why",), provenance=(source(at),),
    )  # fmt: skip


class Script:
    """`bid` None means no quote. `bars` and `stock_bars` are lists of candles."""

    def __init__(self, bid=None, bars=(), stock=(), iv=0.25, theta=-1.0, contract=None, **changes):
        self.bid, self.bars, self.stock, self.changes = bid, bars, stock, changes
        self.iv, self.theta, self.contract = iv, theta, contract or option()

    def quote(self, key, as_of):
        return None if self.bid is None else quote(self.bid, **({"at": as_of} | self.changes))

    def candles(self, key, timeframe, as_of, limit):
        bars = self.stock if key.startswith("NSE_EQ") else self.bars
        step = timedelta(minutes=5)
        found = [b for b in bars if b.timeframe is timeframe and b.start + step <= as_of]
        return tuple(found[-limit:])

    def chain(self, symbol, expiry, as_of):
        if self.bid is None or self.iv is None:
            return None
        greeks = Greeks(iv=self.iv, delta=0.5, gamma=0.001, theta=self.theta, vega=1,
                        origin="model")  # fmt: skip
        leg = OptionLeg(contract=self.contract, quote=quote(self.bid, at=as_of), greeks=greeks)
        return OptionChain(symbol=symbol, expiry=expiry, spot=1000, legs=(leg,),
                           provenance=source(as_of))  # fmt: skip

    def chain_history(self, *_):
        return ()


def held(lots=3, contract=None, at=ENTRY, **changes):
    values = dict(paid=50, breakeven=50.6, quantity=lots * 100, iv=0.25)
    return Held.bought(STOCK, plan(contract), quote(49.5, at=at), at, **(values | changes))
