"""Deterministic synthetic stock, future and option data behind the real interfaces."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from statistics import NormalDist
from typing import Literal

import numpy as np

from falcon.contracts import (
    Candle,
    Contract,
    DataStatus,
    Greeks,
    OptionChain,
    OptionLeg,
    Provenance,
    Quote,
    Stock,
    Timeframe,
)
from falcon.core.clock import IST, SESSION_OPEN, bar_close

_N = NormalDist()
_START = {
    Timeframe.M5: range(0, 375, 5),
    Timeframe.M15: range(0, 375, 15),
    Timeframe.H1: range(0, 375, 60),
    Timeframe.H4: range(0, 375, 240),
    Timeframe.D1: range(0, 1),
}


class FakeMarket:
    """Implements both MarketData and Universe for one stock.

    trend is the drift per trading day (0.01 is +1%) and oi_growth the daily growth of
    futures open interest, so the two together make each of the four buildup types.
    `missing` drops a kind of data and `stale_minutes` ages quotes and
    chains, to test the failure paths.
    """

    SOURCE = "synthetic"

    def __init__(
        self,
        symbol: str = "TESTCO",
        *,
        days: int = 60,
        trend: float = 0.0,
        volatility: float = 0.25,
        price: float = 1000.0,
        end: date = date(2026, 12, 24),
        expiry: date = date(2027, 1, 25),
        lot_size: int = 500,
        oi_growth: float = 0.0,
        seed: int = 7,
        missing: frozenset[Literal["candles", "quote", "chain"]] = frozenset(),
        stale_minutes: int = 0,
    ) -> None:
        self.stock = Stock(symbol=symbol, instrument_key=f"NSE_EQ|{symbol}", sector="TEST")
        self.volatility = volatility
        self.expiry = expiry
        self.missing = missing
        self.stale = timedelta(minutes=stale_minutes)
        self._lot = lot_size
        self.oi_growth = oi_growth
        rng = np.random.default_rng(seed)
        sessions: list[date] = []
        day = end
        while len(sessions) < days:
            if day.weekday() < 5:
                sessions.append(day)
            day -= timedelta(days=1)
        sessions.reverse()
        self._first = datetime.combine(sessions[0], SESSION_OPEN, IST)
        self.end = datetime.combine(sessions[-1], datetime.min.time(), IST).replace(
            hour=15, minute=30
        )
        n = days * 75
        returns = trend / 75 + rng.normal(0, volatility / math.sqrt(252 * 75), n)
        closes = price * np.exp(np.cumsum(returns))
        opens = np.concatenate([[price], closes[:-1]])
        wick = np.abs(rng.normal(0, volatility / math.sqrt(252 * 75) / 2, (2, n)))
        highs = np.maximum(opens, closes) * (1 + wick[0])
        lows = np.minimum(opens, closes) * (1 - wick[1])
        volumes = rng.integers(5_000, 50_000, n).astype(float)
        base: list[Candle] = []
        for i in range(n):
            start = datetime.combine(sessions[i // 75], SESSION_OPEN, IST) + timedelta(
                minutes=5 * (i % 75)
            )
            base.append(
                Candle(
                    start=start,
                    timeframe=Timeframe.M5,
                    open=opens[i],
                    high=highs[i],
                    low=lows[i],
                    close=closes[i],
                    volume=volumes[i],
                )  # fmt: skip
            )
        self._candles = {tf: self._resample(base, tf) for tf in Timeframe}

    @staticmethod
    def _resample(base: list[Candle], tf: Timeframe) -> list[Candle]:
        if tf is Timeframe.M5:
            return base
        out: list[Candle] = []
        for d in range(0, len(base), 75):
            for offset in _START[tf]:
                part = base[d + offset // 5 : d + min(offset + tf.minutes, 375) // 5]
                out.append(
                    Candle(
                        start=part[0].start,
                        timeframe=tf,
                        open=part[0].open,
                        high=max(c.high for c in part),
                        low=min(c.low for c in part),
                        close=part[-1].close,
                        volume=sum(c.volume for c in part),
                    )  # fmt: skip
                )
        return out

    # Universe

    def stocks(self, on: date) -> Sequence[Stock]:
        return (self.stock,)

    def contracts(self, symbol: str, on: date) -> Sequence[Contract]:
        if symbol != self.stock.symbol or on > self.expiry:
            return ()
        first = self._candles[Timeframe.D1][0].close
        step = max(1, round(first * 0.02 / 5) * 5)
        middle = round(first / step) * step
        out = [self._contract("FUT", None)]
        for k in range(-10, 11):
            for kind in ("CE", "PE"):
                if middle + k * step > 0:
                    out.append(self._contract(kind, float(middle + k * step)))
        return tuple(out)

    def _contract(self, kind: Literal["FUT", "CE", "PE"], strike: float | None) -> Contract:
        label = f"{self.stock.symbol} {strike or ''} {kind} {self.expiry:%d %b %y}".upper()
        return Contract(
            instrument_key=f"NSE_FO|{self.stock.symbol}-{kind}-{strike or 0:g}",
            symbol=self.stock.symbol, kind=kind, expiry=self.expiry, strike=strike,
            lot_size=self._lot, tick_size=0.05, trading_symbol=" ".join(label.split()),
        )  # fmt: skip

    # MarketData

    def candles(
        self, instrument_key: str, timeframe: Timeframe, as_of: datetime, limit: int
    ) -> Sequence[Candle]:
        if "candles" in self.missing or limit <= 0:
            return ()
        closed = [c for c in self._candles[timeframe] if bar_close(c.start, timeframe) <= as_of]
        if instrument_key == f"NSE_FO|{self.stock.symbol}-FUT-0":
            return tuple(self._future_bar(c, timeframe) for c in closed[-limit:])
        return tuple(closed[-limit:]) if instrument_key == self.stock.instrument_key else ()

    def _future_bar(self, bar: Candle, timeframe: Timeframe) -> Candle:
        """The future trades at a fixed 0.5% premium; OI grows by `oi_growth` a day."""
        days = (bar_close(bar.start, timeframe) - self._first).total_seconds() / 86_400
        prices = {k: getattr(bar, k) * 1.005 for k in ("open", "high", "low", "close")}
        return bar.model_copy(
            update={**prices, "volume": bar.volume / 5, "oi": 5e6 * (1 + self.oi_growth) ** days}
        )

    def _spot(self, as_of: datetime) -> tuple[float, datetime] | None:
        last = self.candles(self.stock.instrument_key, Timeframe.M5, as_of, 1)
        return (last[-1].close, bar_close(last[-1].start, Timeframe.M5)) if last else None

    def _provenance(self, data_ts: datetime, as_of: datetime) -> Provenance:
        status = DataStatus.STALE if self.stale else DataStatus.VALID
        return Provenance(
            source=self.SOURCE, data_ts=data_ts - self.stale, received_ts=as_of, status=status
        )

    def quote(self, instrument_key: str, as_of: datetime) -> Quote | None:
        if "quote" in self.missing:
            return None
        spot = self._spot(as_of)
        if spot is None:
            return None
        if instrument_key == self.stock.instrument_key:
            return self._quote(instrument_key, spot[0], self._provenance(spot[1], as_of), 1e6, None)
        for contract in self.contracts(self.stock.symbol, as_of.astimezone(IST).date()):
            if contract.instrument_key == instrument_key:
                return self._price(contract, spot[0], self._provenance(spot[1], as_of), as_of)[0]
        return None

    def chain(self, symbol: str, expiry: date, as_of: datetime) -> OptionChain | None:
        if "chain" in self.missing or symbol != self.stock.symbol or expiry != self.expiry:
            return None
        spot = self._spot(as_of)
        if spot is None:
            return None
        provenance = self._provenance(spot[1], as_of)
        legs = []
        for contract in self.contracts(symbol, as_of.astimezone(IST).date()):
            if contract.kind == "FUT":
                continue
            quote, greeks = self._price(contract, spot[0], provenance, as_of)
            legs.append(
                OptionLeg(
                    contract=contract, quote=quote, prev_oi=(quote.oi or 0) * 0.9, greeks=greeks
                )
            )
        return OptionChain(
            symbol=symbol, expiry=expiry, spot=spot[0], legs=tuple(legs), provenance=provenance
        )

    def chain_history(
        self, symbol: str, expiry: date, as_of: datetime, limit: int
    ) -> Sequence[OptionChain]:
        bars = self.candles(self.stock.instrument_key, Timeframe.M15, as_of, limit)
        chains = (self.chain(symbol, expiry, bar_close(b.start, Timeframe.M15)) for b in bars)
        return tuple(c for c in chains if c is not None)

    @staticmethod
    def _quote(
        key: str, mid: float, provenance: Provenance, volume: float, oi: float | None
    ) -> Quote:
        half = max(0.05, mid * 0.004)
        return Quote(
            instrument_key=key, ltp=mid, bid=max(0.05, mid - half), ask=mid + half, bid_qty=1000,
            ask_qty=1000, volume=volume, oi=oi, provenance=provenance,
        )  # fmt: skip

    def _price(
        self, contract: Contract, spot: float, provenance: Provenance, as_of: datetime
    ) -> tuple[Quote, Greeks | None]:
        expiry_at = datetime.combine(contract.expiry, datetime.min.time(), IST).replace(
            hour=15, minute=30
        )
        years = max((expiry_at - as_of).total_seconds() / 31_536_000, 1e-6)
        rate, sigma = 0.06, self.volatility
        if contract.strike is None:
            bar = self.candles(contract.instrument_key, Timeframe.M5, as_of, 1)[-1]
            return self._quote(contract.instrument_key, bar.close, provenance, 2e5, bar.oi), None
        strike, root = contract.strike, math.sqrt(years)
        d1 = (math.log(spot / strike) + (rate + sigma**2 / 2) * years) / (sigma * root)
        d2 = d1 - sigma * root
        sign = 1 if contract.kind == "CE" else -1
        discount = strike * math.exp(-rate * years)
        mid = sign * (spot * _N.cdf(sign * d1) - discount * _N.cdf(sign * d2))
        activity = math.exp(-(((strike / spot - 1) / 0.06) ** 2))
        theta = -spot * _N.pdf(d1) * sigma / (2 * root) - sign * rate * discount * _N.cdf(sign * d2)
        greeks = Greeks(
            iv=sigma, delta=sign * _N.cdf(sign * d1), gamma=_N.pdf(d1) / (spot * sigma * root),
            theta=theta / 365, vega=spot * _N.pdf(d1) * root / 100,
            rho=sign * strike * years * math.exp(-rate * years) * _N.cdf(sign * d2) / 100,
            origin="model",
        )  # fmt: skip
        quote = self._quote(
            contract.instrument_key, max(mid, 0.05), provenance, 2e5 * activity, 1e6 * activity
        )
        return quote, greeks
