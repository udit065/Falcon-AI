"""The LIQUIDITY evidence, with the whole option chain analysis of Module 7 in its metrics.

Liquidity has no direction, so its bias is always NEUTRAL and `strength` is the quality of
the market, 0 to 1, on the worse of the two sides. `metrics["liquidity"]` has each side,
so a decision to buy calls can use the call side alone.

`metrics["chain"]` holds PCR, OI and its changes, IV and its percentile, premium momentum,
unusual activity and OI-price divergence. They are facts for the trap and decision engines.
They add nothing to the score here: the CHAIN_GREEKS score belongs to the Greeks engine,
and counting the same OI in two components would count it twice.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, timedelta
from weakref import WeakKeyDictionary

from falcon.chain.changes import (
    day_oi_change,
    divergence,
    oi_change,
    premium_momentum,
    unusual_activity,
)
from falcon.chain.config import ChainConfig
from falcon.chain.liquidity import Side, judge
from falcon.chain.snapshot import CE, PAST, PE, Snapshot, mid, oi, read, volume
from falcon.contracts import (
    Bias,
    Component,
    DataStatus,
    Evidence,
    MarketData,
    OptionChain,
    OptionType,
    Provenance,
    Stock,
    Timeframe,
    Universe,
)
from falcon.core.clock import IST, bar_close
from falcon.core.config import load
from falcon.futures.bars import is_stale  # the same piece of the build plan

MAX_HISTORY_GAP = 10  # sessions in a row without a chain: collection had not started yet


def nearest_expiry(symbol: str, on: date, universe: Universe, min_days: int) -> date | None:
    expiries = {c.expiry for c in universe.contracts(symbol, on) if c.kind != "FUT"}
    return min((e for e in expiries if (e - on).days >= min_days), default=None)


class ChainEngine:
    name = "chain"
    components = (Component.LIQUIDITY,)

    def __init__(self, config: ChainConfig | None = None) -> None:
        self._config = config
        # Past closing IVs do not change, so each is read once per data source.
        self._past_iv: WeakKeyDictionary[MarketData, dict[tuple[str, date], float]] = (
            WeakKeyDictionary()
        )

    @property
    def config(self) -> ChainConfig:
        if self._config is None:
            self._config = load("chain", ChainConfig)
        return self._config

    def evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Sequence[Evidence]:
        return (self._evaluate(stock, as_of, data, universe),)

    def _evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Evidence:
        cfg = self.config

        def unknown(why: str, status: DataStatus = DataStatus.UNKNOWN) -> Evidence:
            return Evidence.unknown(
                Component.LIQUIDITY, self.name, stock.symbol, as_of, why, status
            )

        today = as_of.astimezone(IST).date()
        expiry = nearest_expiry(stock.symbol, today, universe, cfg.trade_min_days)
        if expiry is None:
            return unknown("No option contracts are listed with enough time left to trade.")
        chain = data.chain(stock.symbol, expiry, as_of)
        if chain is None:
            return unknown("No option chain.")
        status = self._status(chain, as_of)
        if status is not DataStatus.VALID:
            return unknown(f"The option chain is {status.value}.", status)
        now = read(chain)
        sides = {kind: judge(now, kind, cfg) for kind in OptionType}
        missing = [kind.value for kind, side in sides.items() if side is None]
        if missing:
            return unknown(
                f"No {' or '.join(missing)} near the stock price has a two-sided quote, "
                "volume and open interest."
            )

        warnings = [
            f"{kind.value} liquidity is low ({side.score:.2f})."
            for kind, side in sides.items()
            if side is not None and side.score < cfg.low_liquidity
        ]
        if now.skipped:
            warnings.append(f"{len(now.skipped)} options left out: bad, old or conflicting quotes.")

        provenance = [chain.provenance]
        front = nearest_expiry(stock.symbol, today, universe, cfg.min_days_to_expiry)
        if front == expiry:
            analysed, reading = chain, now
        else:
            analysed = data.chain(stock.symbol, front, as_of) if front else None
            if analysed is not None and self._status(analysed, as_of) is not DataStatus.VALID:
                analysed = None
            reading = read(analysed) if analysed else None
            if analysed is not None:
                provenance.append(analysed.provenance)
        details, notes = None, []
        if analysed is not None and reading is not None and reading.legs:
            details, notes = self._analyse(
                stock, as_of, analysed, reading, data, universe, provenance
            )
        else:
            warnings.append("Chain analysis is UNKNOWN: no usable chain for the nearest expiry.")
        warnings += notes

        call, put = sides[CE], sides[PE]
        assert call is not None and put is not None
        return Evidence(
            component=Component.LIQUIDITY, engine=self.name, symbol=stock.symbol, as_of=as_of,
            status=DataStatus.VALID, bias=Bias.NEUTRAL, strength=min(call.score, put.score),
            reasons=tuple(self._reason(kind, side) for kind, side in ((CE, call), (PE, put))),
            warnings=tuple(warnings),
            invalidation=("The spread widens, or bids disappear.",),
            metrics={
                "expiry": expiry.isoformat(),
                "liquidity": {
                    kind.value: {
                        "score": side.score, "spread_pct": side.spread_pct,
                        "oi_lots": side.oi_lots, "volume_lots": side.volume_lots,
                    }
                    for kind, side in ((CE, call), (PE, put))
                },
                "chain": details,
            },
            provenance=tuple(provenance),
        )  # fmt: skip

    def _status(self, chain: OptionChain, as_of: datetime) -> DataStatus:
        origin = chain.provenance
        if origin.status is not DataStatus.VALID:
            return origin.status
        if origin.data_ts > as_of:
            return DataStatus.CONFLICTING
        old = is_stale(origin.data_ts, as_of, self.config.max_age_minutes)
        return DataStatus.STALE if old else DataStatus.VALID

    @staticmethod
    def _reason(kind: OptionType, side: Side) -> str:
        return (
            f"{kind.value} near the stock price: spread {side.spread_pct:.1f}%, "
            f"{side.oi_lots:,.0f} lots open, {side.volume_lots:,.0f} traded."
        )

    def _analyse(
        self,
        stock: Stock,
        as_of: datetime,
        chain: OptionChain,
        now: Snapshot,
        data: MarketData,
        universe: Universe,
        provenance: list[Provenance],
    ) -> tuple[dict[str, object], list[str]]:
        cfg = self.config
        notes: list[str] = []
        before = self._earlier(stock.symbol, chain.expiry, now.at, data, provenance)
        change = oi_change(before, now, cfg.min_oi_coverage) if before else None
        split = None
        if change is None:
            notes.append(f"OI change over {cfg.lookback_minutes} minutes is UNKNOWN.")
        else:
            split = divergence(change, cfg.min_price_move_pct, cfg.min_oi_change_pct)
            if split:
                side = "call" if split == "BEARISH" else "put"
                notes.append(
                    f"OI-price divergence ({split}): the stock moved {change.spot_pct:+.1f}% "
                    f"while mostly {side} OI was added."
                )
        pcr = now.ratio(oi, cfg.min_oi_coverage)
        if pcr is None:
            notes.append("PCR is UNKNOWN: too few strikes have both call and put OI.")

        daily = data.candles(stock.instrument_key, Timeframe.D1, as_of, cfg.iv_history_days)
        today = now.at.astimezone(IST).date()
        closes = {c.start.astimezone(IST).date(): bar_close(c.start, Timeframe.D1) for c in daily}
        sessions = sorted(d for d in closes if d < today)
        iv = now.atm_iv()
        history = self._iv_history(stock, [closes[d] for d in sessions], data, universe)
        percentile = None
        if iv is None:
            notes.append("ATM IV is UNKNOWN.")
        elif len(history) < cfg.min_iv_history_days:
            notes.append(
                f"IV percentile is UNKNOWN: {len(history)} days stored, "
                f"{cfg.min_iv_history_days} needed."
            )
        else:
            percentile = sum(h < iv for h in history) / len(history) * 100

        past = self._same_time(
            stock.symbol, chain.expiry, now.at, sessions[-cfg.unusual_sessions :], data
        )
        unusual = None
        if len(past) < cfg.min_unusual_sessions:
            notes.append(f"Unusual activity is UNKNOWN: {len(past)} earlier sessions stored.")
        else:
            found = unusual_activity(
                now, past, before, cfg.unusual_multiple, cfg.unusual_min_lots
            )
            unusual = [
                {
                    "strike": u.key[0], "type": u.key[1].value, "lots": u.lots,
                    "times_usual": u.times_usual, "volume_to_oi": u.volume_to_oi,
                    "oi_change_day": u.oi_change, "premium_change_pct": u.premium_change_pct,
                }
                for u in found
            ]  # fmt: skip
            if found:
                top = found[0]
                notes.append(
                    f"Unusual volume in {len(found)} options, most in {top.key[0]:g} "
                    f"{top.key[1].value}: {top.times_usual:.1f} times usual."
                )

        momentum = {
            kind: premium_momentum(before, now, kind, cfg.near_strikes) if before else None
            for kind in OptionType
        }
        return {
            "expiry": chain.expiry.isoformat(), "spot": now.spot,
            "ce_oi": now.total(CE, oi), "pe_oi": now.total(PE, oi),
            "ce_volume": now.total(CE, volume), "pe_volume": now.total(PE, volume),
            "ce_oi_change_day": now.total(CE, day_oi_change),
            "pe_oi_change_day": now.total(PE, day_oi_change),
            "ce_oi_change": change and change.ce, "pe_oi_change": change and change.pe,
            "spot_change_pct": change and change.spot_pct,
            "minutes": (now.at - before.at).total_seconds() / 60 if before else None,
            "pcr_oi": pcr, "pcr_volume": now.ratio(volume, cfg.min_oi_coverage),
            "largest_ce_oi_strike": now.largest_oi(CE), "largest_pe_oi_strike": now.largest_oi(PE),
            "atm_iv": iv, "iv_percentile": percentile, "iv_history_days": len(history),
            "premium_change_pct": {k.value: m and m.change_pct for k, m in momentum.items()},
            "premium_beyond_stock_pct": {
                k.value: m and m.beyond_stock_pct for k, m in momentum.items()
            },
            "divergence": split, "unusual": unusual,
            "strikes": self._table(now, before),
            "series": self._series(stock.symbol, chain.expiry, as_of, now, data),
        }, notes  # fmt: skip

    def _earlier(
        self, symbol: str, expiry: date, at: datetime, data: MarketData, used: list[Provenance]
    ) -> Snapshot | None:
        """The chain one lookback ago. None if what was stored then is much older than that."""
        span = timedelta(minutes=self.config.lookback_minutes)
        chain = data.chain(symbol, expiry, at - span)
        if chain is None or chain.provenance.status not in PAST:
            return None
        if at - chain.provenance.data_ts > 2 * span:
            return None
        used.append(chain.provenance)
        return read(chain, PAST)

    def _same_time(
        self, symbol: str, expiry: date, at: datetime, sessions: Sequence[date], data: MarketData
    ) -> list[Snapshot]:
        """The chain at this time of day on earlier sessions."""
        limit = timedelta(minutes=self.config.max_age_minutes)
        out = []
        for day in sessions:
            moment = datetime.combine(day, at.astimezone(IST).time(), IST)
            chain = data.chain(symbol, expiry, moment)
            if chain is None or chain.provenance.status not in PAST:
                continue
            if moment - chain.provenance.data_ts <= limit:
                out.append(read(chain, PAST))
        return out

    def _table(self, now: Snapshot, before: Snapshot | None) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for strike in now.near(self.config.strikes_shown):
            row: dict[str, object] = {"strike": strike}
            for kind in OptionType:
                leg = now.legs.get((strike, kind))
                old = before.legs.get((strike, kind)) if before else None
                if leg is None:
                    row[kind.value] = None
                    continue
                q = leg.quote
                known = old is not None and old.quote.oi is not None and q.oi is not None
                row[kind.value] = {
                    "oi": q.oi, "oi_change_day": day_oi_change(leg),
                    "oi_change": q.oi - old.quote.oi if known else None,  # type: ignore[operator, union-attr]
                    "volume": q.volume, "iv": leg.greeks and leg.greeks.iv,
                    "premium": mid(leg), "spread_pct": q.spread_pct,
                }  # fmt: skip
            rows.append(row)
        return rows

    def _series(
        self, symbol: str, expiry: date, as_of: datetime, now: Snapshot, data: MarketData
    ) -> list[dict[str, object]]:
        """Today's newest snapshots, oldest first, so that a reader sees the direction."""
        cfg = self.config
        found: dict[datetime, Snapshot] = {}
        for chain in data.chain_history(symbol, expiry, as_of, cfg.trend_snapshots):
            at = chain.provenance.data_ts
            same_day = at.astimezone(IST).date() == now.at.astimezone(IST).date()
            if chain.provenance.status in PAST and same_day and at <= as_of:
                found[at] = read(chain, PAST)
        return [
            {
                "at": at.isoformat(), "spot": s.spot, "ce_oi": s.total(CE, oi),
                "pe_oi": s.total(PE, oi), "pcr_oi": s.ratio(oi, cfg.min_oi_coverage),
                "atm_iv": s.atm_iv(),
            }
            for at, s in sorted(found.items())
        ]  # fmt: skip

    def _iv_history(
        self, stock: Stock, closes: Sequence[datetime], data: MarketData, universe: Universe
    ) -> list[float]:
        """At-the-money IV at each past close, from the chain as it was known then."""
        cache: dict[tuple[str, date], float]
        try:
            cache = self._past_iv.setdefault(data, {})
        except TypeError:  # a data source that cannot be a weak key is simply not cached
            cache = {}
        out: list[float] = []
        gap = 0
        for close in reversed(closes):
            key = (stock.symbol, close.astimezone(IST).date())
            iv = cache.get(key)
            if iv is None:
                iv = self._closing_iv(stock.symbol, close, data, universe)
            if iv is None:
                gap += 1
                if gap >= MAX_HISTORY_GAP:
                    break
                continue
            cache[key] = iv
            out.append(iv)
            gap = 0
        return out

    def _closing_iv(
        self, symbol: str, close: datetime, data: MarketData, universe: Universe
    ) -> float | None:
        day = close.astimezone(IST).date()
        expiry = nearest_expiry(symbol, day, universe, self.config.min_days_to_expiry)
        chain = data.chain(symbol, expiry, close) if expiry else None
        if chain is None or chain.provenance.status not in PAST:
            return None
        if chain.provenance.data_ts.astimezone(IST).date() != day:
            return None
        return read(chain, PAST).atm_iv()
