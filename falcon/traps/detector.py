"""Module 19: reasons not to buy a call or a put, each with a written rule.

The detector answers all 14 checks of the document for one stock, one side and one moment:

- TRAP: the rule was met. The ones listed under `block` in config/traps.yaml stop the setup, and
  so do too many of the others together.
- UNKNOWN: the data to answer is missing. It is never shown as CLEAR.
- CLEAR: the data was there and the rule was not met.

A failed move traps only the buyers of its own direction: a fake breakout hurts call buyers and a
failed breakdown put buyers. Price rules are computed here. Timeframe, open interest and IV
percentile facts come from the metrics of the evidence, so they are not worked out twice.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from statistics import median
from typing import Any

from falcon.contracts import (
    Component,
    DataStatus,
    Decision,
    Evidence,
    MarketData,
    OptionChain,
    OptionLeg,
    OptionType,
    Provenance,
    ScheduledEvent,
    Signal,
    Stock,
    Timeframe,
    TrapFinding,
    TrapKind,
    TrapReport,
    TrapState,
)
from falcon.core.clock import IST, bar_close
from falcon.core.config import load as load_config
from falcon.traps.bars import Bars, is_old, load
from falcon.traps.config import TrapsConfig
from falcon.traps.price import Breaks, find_breaks, read_vwap, volume_ratio

CLEAR, TRAP, UNKNOWN = TrapState.CLEAR, TrapState.TRAP, TrapState.UNKNOWN
PAST = (DataStatus.VALID, DataStatus.STALE)  # an earlier chain is old by intention
LARGER = ("1d", "4h", "1h")
BUY = {OptionType.CE: Decision.BUY_CE, OptionType.PE: Decision.BUY_PE}


@dataclass(frozen=True)
class Answer:
    state: TrapState
    detail: str
    metrics: Mapping[str, Any] | None = None
    blocks: bool = False
    """Stops the setup whatever the configuration says about this kind of trap."""


@dataclass(frozen=True)
class Volatility:
    now: float
    usual: float
    sessions: int


class FalseSignalDetector:
    def __init__(self, config: TrapsConfig | None = None) -> None:
        self._config = config

    @property
    def config(self) -> TrapsConfig:
        if self._config is None:
            self._config = load_config("traps", TrapsConfig)
        return self._config

    def check(
        self,
        stock: Stock,
        option_type: OptionType,
        as_of: datetime,
        data: MarketData,
        *,
        evidence: Sequence[Evidence] = (),
        leg: OptionLeg | None = None,
        signals: Sequence[Signal] | None = None,
        events: Sequence[ScheduledEvent] | None = None,
        signal_id: str | None = None,
        expires_at: datetime | None = None,
    ) -> TrapReport:
        """See `falcon.contracts.TrapDetector`. Raises only when the inputs are for another
        stock, another side or a later time, never for missing data."""
        if any(e.symbol != stock.symbol or e.as_of > as_of for e in evidence):
            raise ValueError("Evidence is for another stock, or from after as_of.")
        if leg and (leg.contract.symbol, leg.contract.kind) != (stock.symbol, option_type.value):
            raise ValueError("The option is for another stock or side.")

        cfg = self.config
        side = 1 if option_type is OptionType.CE else -1
        m15 = load(data, stock.instrument_key, Timeframe.M15, as_of,
                   25 * (cfg.volume_sessions + 2), cfg.grace_minutes)  # fmt: skip
        m5 = load(data, stock.instrument_key, Timeframe.M5, as_of, 150, cfg.grace_minutes)
        breaks = find_breaks(m15, side, cfg) if m15.items else None
        chain = data.chain(stock.symbol, leg.contract.expiry, as_of) if leg else None
        iv = self._volatility(leg, chain, m15, as_of, data)

        answers = {
            TrapKind.FAKE_BREAKOUT: self._failed(1, side, breaks, m15),
            TrapKind.FAILED_BREAKDOWN: self._failed(-1, side, breaks, m15),
            TrapKind.VWAP_TRAP: self._vwap(side, m5),
            TrapKind.LIQUIDITY_SWEEP: self._sweep(side, breaks, m15),
            TrapKind.OI_DIVERGENCE: self._oi(side, evidence),
            TrapKind.LOW_VOLUME_BREAKOUT: self._volume(side, breaks, m15),
            TrapKind.TIMEFRAME_CONFLICT: self._timeframes(side, evidence),
            TrapKind.IV_SPIKE: self._iv_spike(iv),
            TrapKind.PREMIUM_CRUSH: self._crush(leg, iv, evidence),
            TrapKind.WIDE_SPREAD: self._spread(leg),
            TrapKind.STALE_DATA: self._stale(as_of, (m15, m5), evidence, leg, chain),
            TrapKind.EXPIRED_SIGNAL: self._expired(as_of, expires_at, leg),
            TrapKind.DUPLICATE_SIGNAL: self._duplicate(
                stock, option_type, as_of, signals, signal_id
            ),
            TrapKind.EVENT_RISK: self._event(stock, as_of, events),
        }
        return TrapReport(
            symbol=stock.symbol, option_type=option_type, as_of=as_of,
            findings=self._findings(answers),
        )  # fmt: skip

    def _findings(self, answers: Mapping[TrapKind, Answer]) -> tuple[TrapFinding, ...]:
        cfg = self.config

        def blocks(kind: TrapKind, a: Answer) -> bool:
            listed = {TRAP: cfg.block, UNKNOWN: cfg.block_if_unknown, CLEAR: ()}[a.state]
            return a.blocks or kind in listed

        soft = [k for k, a in answers.items() if a.state is TRAP and not blocks(k, a)]
        # High IV shows up in both option checks, so it counts as one warning.
        same = {TrapKind.IV_SPIKE, TrapKind.PREMIUM_CRUSH} <= set(soft)
        together = len(soft) - same > cfg.max_warnings
        return tuple(
            TrapFinding(
                kind=kind, state=a.state, detail=a.detail, metrics=dict(a.metrics or {}),
                blocks=blocks(kind, a) or (together and kind in soft),
            )
            for kind, a in answers.items()
        )  # fmt: skip

    # Price and volume

    @staticmethod
    def _no_breaks(bars: Bars) -> Answer:
        return Answer(UNKNOWN, bars.problem or "Too little history, or candles missing today.")

    def _failed(self, move: int, side: int, breaks: Breaks | None, bars: Bars) -> Answer:
        name = "breakout" if move > 0 else "breakdown"
        if move != side:
            return Answer(CLEAR, f"A failed {name} would not trap this side.")
        if breaks is None:
            return self._no_breaks(bars)
        if not breaks.failed:
            return Answer(CLEAR, f"No failed {name} in the last {self.config.window} candles.")
        level = breaks.failed[0]
        beyond, back = ("above", "below") if move > 0 else ("below", "above")
        return Answer(
            TRAP,
            f"15m closed {beyond} the {level.name} {level.price:.2f}, then closed back {back} it.",
            {"levels": {x.name: x.price for x in breaks.failed}, "close": bars.items[-1].close},
        )

    def _sweep(self, side: int, breaks: Breaks | None, bars: Bars) -> Answer:
        if breaks is None:
            return self._no_breaks(bars)
        if not breaks.swept:
            return Answer(CLEAR, "No recent sweep against this side.")
        level = breaks.swept[0]
        word = "above" if side > 0 else "below"
        return Answer(
            TRAP,
            f"A 15m wick went {word} the {level.name} {level.price:.2f} without a close past it.",
            {"levels": {x.name: x.price for x in breaks.swept}, "close": bars.items[-1].close},
        )

    def _volume(self, side: int, breaks: Breaks | None, bars: Bars) -> Answer:
        if breaks is None:
            return self._no_breaks(bars)
        name = "breakout" if side > 0 else "breakdown"
        if not breaks.held:
            return Answer(CLEAR, f"No {name} is in progress.")
        newest = max(breaks.held, key=lambda b: b.start)
        ratio = volume_ratio(bars, newest.start, self.config)
        if ratio is None:
            return Answer(UNKNOWN, f"The usual volume is unknown, so the {name} is unconfirmed.")
        found = {"volume_ratio": round(ratio, 2), "level": newest.level.name}
        state = TRAP if ratio < self.config.min_volume_ratio else CLEAR
        return Answer(
            state, f"Volume in the {name} is {ratio:.1f} times usual for the time of day.", found
        )

    def _vwap(self, side: int, bars: Bars) -> Answer:
        cfg = self.config
        vwap = read_vwap(bars, cfg) if bars.items else None
        if vwap is None:
            return Answer(UNKNOWN, bars.problem or "Too few 5m candles today for a VWAP.")
        found = {"vwap": round(vwap.price, 2), "crosses": vwap.crosses}
        if side in vwap.lost:
            won, gone = ("above", "below") if side > 0 else ("below", "above")
            return Answer(
                TRAP,
                f"Price moved {won} VWAP for {vwap.lost[side] * 5} minutes, then back {gone} it.",
                found,
            )
        if vwap.crosses >= cfg.vwap_whipsaw:
            return Answer(TRAP, f"Price crossed VWAP {vwap.crosses} times in the last "
                                f"{cfg.vwap_window * 5} minutes.", found)  # fmt: skip
        return Answer(CLEAR, "No failed move around VWAP.", found)

    # Evidence from other engines

    @staticmethod
    def _metrics(evidence: Sequence[Evidence], component: Component) -> Mapping[str, Any] | None:
        valid = [
            e for e in evidence if e.component is component and e.status is DataStatus.VALID
        ]  # fmt: skip
        return max(valid, key=lambda e: e.as_of).metrics if valid else None

    def _oi(self, side: int, evidence: Sequence[Evidence]) -> Answer:
        futures = self._metrics(evidence, Component.FUTURES_OI) or {}
        chain = (self._metrics(evidence, Component.LIQUIDITY) or {}).get("chain") or {}
        buildup = futures.get("buildup")
        against, closing = (
            ("BEARISH", "SHORT_COVERING") if side > 0 else ("BULLISH", "LONG_UNWINDING")
        )
        found = {"buildup": buildup, "chain_divergence": chain.get("divergence")}
        traps = []
        if _plain(buildup) == _plain(closing):
            move = "rising" if side > 0 else "falling"
            traps.append(f"The future is {move} while open interest falls: old positions closing")
        if chain.get("divergence") == against:
            kind = "calls" if side > 0 else "puts"
            traps.append(f"Option open interest was added mostly in {kind}, against the move")
        if traps:
            return Answer(TRAP, "; ".join(traps) + ".", found)
        missing = [] if buildup else ["futures open interest"]
        if chain.get("ce_oi_change") is None:
            missing.append("the option chain's recent change")
        if missing:
            return Answer(UNKNOWN, f"Not known: {' and '.join(missing)}.", found)
        return Answer(CLEAR, "Open interest does not contradict the price.", found)

    def _timeframes(self, side: int, evidence: Sequence[Evidence]) -> Answer:
        metrics = self._metrics(evidence, Component.TREND_STRUCTURE) or {}
        frames = metrics.get("timeframes") or {}
        biases = {tf: frames[tf].get("bias") for tf in LARGER if tf in frames}
        wrong = "BEARISH" if side > 0 else "BULLISH"
        against = [tf for tf, bias in biases.items() if bias == wrong]
        if against:
            return Answer(
                TRAP, f"The trend is {wrong.lower()} on {', '.join(against)}.", {"biases": biases},
                blocks=len(against) >= self.config.timeframe_block,
            )  # fmt: skip
        missing = [tf for tf in LARGER if biases.get(tf) in (None, "UNKNOWN")]
        if missing:
            return Answer(UNKNOWN, f"No trend for {', '.join(missing)}.", {"biases": biases})
        return Answer(CLEAR, "No larger timeframe is against this side.", {"biases": biases})

    # The option

    def _volatility(
        self, leg: OptionLeg | None, chain: OptionChain | None, bars: Bars, as_of: datetime,
        data: MarketData,
    ) -> Volatility | None:  # fmt: skip
        """At-the-money IV now, against its median at the closes of the last few sessions."""
        cfg = self.config
        if leg is None or chain is None or self._chain_problem(chain, as_of):
            return None
        now = atm_iv(chain)
        if now is None or not bars.items:
            return None
        today = as_of.astimezone(IST).date()
        past = []
        for session in [d for d in bars.sessions() if d < today][-cfg.iv_sessions :]:
            close = bar_close(bars.on(session)[-1].start, bars.timeframe)
            old = data.chain(leg.contract.symbol, leg.contract.expiry, close)
            if old is None or old.provenance.status not in PAST:
                continue
            if old.provenance.data_ts.astimezone(IST).date() == session:
                past.append(atm_iv(old))
        known = [x for x in past if x is not None]
        if len(known) < cfg.min_iv_sessions:
            return None
        return Volatility(now, median(known), len(known))

    def _iv_spike(self, iv: Volatility | None) -> Answer:
        if iv is None:
            return Answer(UNKNOWN, "No option chosen, or too few earlier option chains stored.")
        cfg = self.config
        spike = iv.now >= iv.usual * cfg.iv_spike_ratio and (
            iv.now - iv.usual >= cfg.iv_spike_points
        )
        return Answer(
            TRAP if spike else CLEAR,
            f"At-the-money IV is {iv.now:.0%}; the median of the last {iv.sessions} closes is "
            f"{iv.usual:.0%}.",
            {"atm_iv": iv.now, "usual_iv": iv.usual},
        )

    def _crush(
        self, leg: OptionLeg | None, iv: Volatility | None, evidence: Sequence[Evidence]
    ) -> Answer:
        """What the buyer loses if IV returns to usual while the stock stands still."""
        cfg = self.config
        chain = (self._metrics(evidence, Component.LIQUIDITY) or {}).get("chain") or {}
        percentile = chain.get("iv_percentile")
        found: dict[str, Any] = {"iv_percentile": percentile}
        if percentile is not None and percentile >= cfg.crush_iv_percentile:
            return Answer(
                TRAP, f"IV is higher than on {percentile:.0f}% of past days, so it may fall.", found
            )
        greeks = leg.greeks if leg else None
        ask = leg.quote.ask if leg else None
        if greeks is None or ask is None or iv is None:
            return Answer(UNKNOWN, "Needs an option with an ask price, Greeks and past IV.", found)
        fall = max(0.0, iv.now - iv.usual) * 100 * greeks.vega
        decay = max(0.0, -greeks.theta) * cfg.holding_days
        loss = (fall + decay) / ask * 100
        found |= {
            "loss_pct": round(loss, 1), "from_iv": round(fall, 2), "from_time": round(decay, 2)
        }  # fmt: skip
        return Answer(
            TRAP if loss >= cfg.max_crush_pct else CLEAR,
            f"If IV returns to usual and the stock stands still for {cfg.holding_days:g} days, "
            f"the premium loses about {loss:.0f}%.",
            found,
        )

    def _spread(self, leg: OptionLeg | None) -> Answer:
        if leg is None:
            return Answer(UNKNOWN, "No option was chosen.")
        spread = leg.quote.spread_pct
        if spread is None:
            return Answer(UNKNOWN, "The option has no valid bid and ask.")
        limit = self.config.max_spread_pct
        return Answer(
            TRAP if spread > limit else CLEAR,
            f"The bid/ask spread is {spread:.1f}% of the premium; the limit is {limit:g}%.",
            {"spread_pct": round(spread, 2)},
        )

    # Time, duplicates and events

    def _chain_problem(self, chain: OptionChain, as_of: datetime) -> str | None:
        return self._origin_problem("option chain", chain.provenance, as_of)

    def _origin_problem(self, name: str, origin: Provenance, as_of: datetime) -> str | None:
        if origin.status is not DataStatus.VALID:
            return f"{name} is {origin.status.value}"
        if origin.data_ts > as_of:
            return f"{name} is dated after the decision"
        if is_old(origin.data_ts, as_of, self.config.max_age_minutes):
            return f"{name} is from {origin.data_ts.astimezone(IST):%d %b %H:%M}"
        return None

    def _stale(
        self, as_of: datetime, bars: Sequence[Bars], evidence: Sequence[Evidence],
        leg: OptionLeg | None, chain: OptionChain | None,
    ) -> Answer:  # fmt: skip
        """Any old or conflicting input is enough: the document allows no new signal from it."""
        bad = (DataStatus.STALE, DataStatus.CONFLICTING)
        problems = [b.problem for b in bars if b.status in bad]
        limit = timedelta(minutes=self.config.max_age_minutes)
        for e in evidence:
            if e.status in bad:
                # The engine's own words say what is old; the component's name alone does not.
                said = " ".join(e.warnings).rstrip(".")
                problems.append(said or f"{e.component.value} is {e.status.value}")
            elif as_of - e.as_of > limit:
                problems.append(f"{e.component.value} was worked out at "
                                f"{e.as_of.astimezone(IST):%d %b %H:%M}")  # fmt: skip
        if leg:
            problems.append(self._origin_problem("option quote", leg.quote.provenance, as_of))
        if chain:
            problems.append(self._chain_problem(chain, as_of))
        found = [p for p in problems if p]
        if found:
            return Answer(TRAP, "; ".join(found) + ".", {"problems": found})
        missing = [b.problem for b in bars if not b.items]
        if missing:
            return Answer(UNKNOWN, "; ".join(missing) + ".")
        return Answer(CLEAR, "Every input is recent.")

    @staticmethod
    def _expired(as_of: datetime, expires_at: datetime | None, leg: OptionLeg | None) -> Answer:
        if leg and leg.contract.expiry < as_of.astimezone(IST).date():
            return Answer(TRAP, f"The option expired on {leg.contract.expiry:%d %b %Y}.")
        if expires_at is None:
            return Answer(CLEAR, "This is a new setup.")
        when = f"{expires_at.astimezone(IST):%d %b %H:%M}"
        if as_of >= expires_at:
            return Answer(TRAP, f"The signal expired at {when}.")
        return Answer(CLEAR, f"The signal is valid until {when}.")

    @staticmethod
    def _duplicate(
        stock: Stock, option_type: OptionType, as_of: datetime, signals: Sequence[Signal] | None,
        signal_id: str | None,
    ) -> Answer:  # fmt: skip
        if signals is None:
            return Answer(UNKNOWN, "Earlier signals were not looked up.")
        live = [
            s for s in signals
            if s.symbol == stock.symbol and s.decision is BUY[option_type] and s.id != signal_id
            and s.as_of <= as_of < s.expires_at
        ]  # fmt: skip
        if live:
            first = min(live, key=lambda s: s.as_of)
            return Answer(
                TRAP,
                f"The same signal was given at {first.as_of.astimezone(IST):%d %b %H:%M} and "
                "is still valid.",
                {"signal_id": first.id},
            )
        return Answer(CLEAR, "No valid signal for this stock and side exists.")

    def _event(
        self, stock: Stock, as_of: datetime, events: Sequence[ScheduledEvent] | None
    ) -> Answer:
        if events is None:
            return Answer(UNKNOWN, "The event calendar was not looked up.")
        today = as_of.astimezone(IST).date()
        last = today + timedelta(days=self.config.event_days)
        # Only what was already known then, so that a backtest does not see the future calendar.
        known = [
            e for e in events
            if e.symbol in (None, stock.symbol) and today <= e.on <= last
            and max(e.provenance.data_ts, e.provenance.received_ts) <= as_of
        ]  # fmt: skip
        if known:
            known.sort(key=lambda e: e.on)
            names = ", ".join(f"{e.name} on {e.on:%d %b}" for e in known)
            return Answer(TRAP, f"Coming up: {names}.", {"events": len(known)})
        return Answer(CLEAR, f"No known event in the next {self.config.event_days} days.")


def _plain(name: object) -> str:
    return str(name or "").upper().replace(" ", "_")


def atm_iv(chain: OptionChain) -> float | None:
    """The mean IV of the call and put nearest the stock price, or None without both."""
    ivs: dict[float, dict[str, float]] = {}
    for leg in chain.legs:
        if leg.greeks and leg.contract.strike:
            ivs.setdefault(leg.contract.strike, {})[leg.contract.kind] = leg.greeks.iv
    both = [strike for strike, sides in ivs.items() if len(sides) == 2]
    if not both:
        return None
    nearest = min(both, key=lambda strike: abs(strike - chain.spot))
    return sum(ivs[nearest].values()) / 2
