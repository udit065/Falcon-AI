"""Module 20: one decision for one stock, with its reasons and what would invalidate it.

A new setup passes these steps in order, and stops at the first that fails:

1. Score. The evidence is added up with the document's weights. Too little valid data, a low
   score or no clear direction is NO TRADE.
2. Contract. Without a suitable liquid option it is NO TRADE.
3. Traps. A blocking trap is NO TRADE. If the only one is that the same signal is still valid,
   it stays WATCH, because the setup itself is good.
4. Plan. Entry, stop and targets. A poor reward for the risk is NO TRADE.
5. BUY. Needs every condition of `_not_yet`: a tested minimum score, market hours, approval by
   the portfolio risk check, and a calibrated probability. If any is missing it is WATCH, and
   the signal says which.

For an option already held, `review` says HOLD or EXIT. EXIT only closes it.

The engine never fetches or stores anything itself, so backtests and live runs use it alike.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Protocol

from falcon.contracts import (
    Bias,
    ContractPick,
    ContractSelector,
    DataStatus,
    Decision,
    Evidence,
    MarketData,
    OptionType,
    Probability,
    ScheduledEvent,
    Signal,
    Stock,
    Timeframe,
    TradePlan,
    TrapDetector,
    TrapKind,
    TrapReport,
    TrapState,
    Universe,
)
from falcon.core.clock import IST
from falcon.decision.config import DecisionConfig, load
from falcon.decision.plan import Setup, build, usual_range
from falcon.decision.score import Rating, rate

SIDE = {OptionType.CE: Bias.BULLISH, OptionType.PE: Bias.BEARISH}
BUY = {OptionType.CE: Decision.BUY_CE, OptionType.PE: Decision.BUY_PE}


class RiskCheck(Protocol):
    def __call__(self, stock: Stock, plan: TradePlan, as_of: datetime) -> Sequence[str]:
        """Module 21: why this trade must not be opened now. Empty means it may."""
        ...


class ProbabilityModel(Protocol):
    def __call__(
        self, stock: Stock, plan: TradePlan, evidence: Sequence[Evidence], as_of: datetime
    ) -> Probability | None:
        """Module 18. None means UNKNOWN."""
        ...


@dataclass(frozen=True)
class Outcome:
    """The signal, and what it was made from."""

    signal: Signal
    rating: Rating
    pick: ContractPick | None = None
    traps: TrapReport | None = None
    failures: dict[str, Exception] = field(default_factory=dict)
    """The parts that raised an error. Each one prevents a BUY."""


class DecisionEngine:
    def __init__(
        self,
        selector: ContractSelector,
        traps: TrapDetector,
        config: DecisionConfig | None = None,
        *,
        risk: RiskCheck | None = None,
        probability: ProbabilityModel | None = None,
    ) -> None:
        self._selector = selector
        self._traps = traps
        self.config = config or load()
        self._risk = risk
        self._probability = probability

    def decide(
        self,
        stock: Stock,
        as_of: datetime,
        evidence: Sequence[Evidence],
        data: MarketData,
        universe: Universe,
        *,
        signal_id: str,
        signals: Sequence[Signal] | None = None,
        events: Sequence[ScheduledEvent] | None = None,
        problems: Sequence[str] = (),
    ) -> Outcome:
        """`signals` and `events` mean the same as in `TrapDetector.check`. `problems` are
        reasons for NO TRADE that the caller already knows."""
        cfg = self.config
        rating = rate(evidence)
        side = rating.direction
        warnings = [f"{e.component}: {w}" for e in evidence for w in e.warnings]
        failures: dict[str, Exception] = {}
        pick: ContractPick | None = None
        report: TrapReport | None = None

        def finish(
            decision: Decision, reasons: Sequence[str], setup: Setup | None = None,
            chance: Probability | None = None,
        ) -> Outcome:  # fmt: skip
            signal = self._signal(
                stock, as_of, evidence, rating.score, rating.coverage, side, signal_id,
                decision, reasons, warnings, setup, chance,
            )  # fmt: skip
            return Outcome(signal, rating, pick, report, failures)

        against = [*problems, *self._weak(rating)]
        if against or side is None:
            return finish(Decision.NO_TRADE, against)

        try:
            pick = self._selector.pick(stock, side, as_of, data, universe)
        except Exception as error:
            failures["strikes"] = error
            return finish(
                Decision.NO_TRADE, [f"Strike selection failed ({type(error).__name__})."]
            )
        if pick.leg is None:
            return finish(Decision.NO_TRADE, [f"No suitable {side} contract: {pick.reasons[0]}"])

        try:
            report = self._traps.check(
                stock, side, as_of, data, evidence=evidence, leg=pick.leg, signals=signals,
                events=events, signal_id=signal_id,
            )  # fmt: skip
        except Exception as error:
            failures["traps"] = error
            return finish(Decision.NO_TRADE, [f"The trap checks failed ({type(error).__name__})."])
        for finding in report.findings:
            if finding.state is not TrapState.CLEAR:
                warnings.append(f"{finding.state} {finding.kind}: {finding.detail}")
        repeated = [f.detail for f in report.blockers if f.kind is TrapKind.DUPLICATE_SIGNAL
                    and f.state is TrapState.TRAP]  # fmt: skip
        if len(report.blockers) > len(repeated):
            return finish(
                Decision.NO_TRADE,
                [f"Blocked by {f.kind} ({f.state}): {f.detail}" for f in report.blockers],
            )

        bars = data.candles(stock.instrument_key, Timeframe.M5, as_of, 1)
        if not bars:
            return finish(Decision.NO_TRADE, ["The stock price is UNKNOWN."])
        daily = data.candles(
            stock.instrument_key, Timeframe.D1, as_of, cfg.plan.range_days + 1
        )  # fmt: skip
        setup = build(
            pick.leg, bars[-1].close, usual_range(daily, cfg.plan.range_days), cfg.plan
        )  # fmt: skip
        if isinstance(setup, str):
            return finish(Decision.NO_TRADE, [f"No trade plan: {setup}"])

        chance = None
        if self._probability:
            try:
                chance = self._probability(stock, setup.plan, evidence, as_of)
            except Exception as error:
                failures["probability"] = error
        if chance is None:
            warnings.append("The probability of reaching the targets is UNKNOWN.")
        elif not chance.calibrated:
            warnings.append("The probabilities are not validated on past trades.")
        waiting = [
            *repeated,
            *self._not_yet(stock, side, as_of, rating, setup.plan, chance, signals, failures),
        ]
        reasons = [
            f"{SIDE[side]} evidence {rating.score:.1f}, opposite "
            f"{rating.score - rating.lead:.1f}, with {rating.coverage:.0f} of 100 points covered.",
            f"Contract{' to watch' if waiting else ''}: {pick.leg.contract.trading_symbol}.",
            *setup.reasons,
            *(f"Not a BUY: {why}" for why in waiting),
            *pick.reasons,
        ]
        return finish(Decision.WATCH if waiting else BUY[side], reasons, setup, chance)

    def review(
        self,
        entry: Signal,
        stock: Stock,
        as_of: datetime,
        evidence: Sequence[Evidence],
        data: MarketData,
        *,
        signal_id: str,
        exits: Sequence[str] = (),
    ) -> Outcome:
        """HOLD or EXIT for the open position that `entry`, a BUY signal, started.

        It checks the option's expiry, the plan's stop and last target, and whether the
        evidence has turned. `exits` are the exit reasons of the trade management engine
        (Module 22), such as a trailing stop. Without a price or evidence it says HOLD and
        warns, because closing on missing data would be a guess.
        """
        side = next((s for s, d in BUY.items() if d is entry.decision), None)
        if side is None or entry.plan is None:
            raise ValueError("Only a position opened by a BUY signal can be reviewed.")
        if entry.symbol != stock.symbol or as_of < entry.as_of:
            raise ValueError("The position is for another stock, or opened after as_of.")
        cfg, plan = self.config, entry.plan
        rating = rate(evidence)
        own, other = rating.bullish, rating.bearish
        if side is OptionType.PE:
            own, other = other, own
        warnings = [f"{e.component}: {w}" for e in evidence for w in e.warnings]
        reasons = list(exits)

        if as_of.astimezone(IST).date() >= plan.contract.expiry:
            reasons.append(f"The option expires on {plan.contract.expiry:%d %b %Y}.")
        quote = data.quote(plan.contract.instrument_key, as_of)
        price = quote.bid if quote and quote.provenance.status is DataStatus.VALID else None
        if price is None:
            warnings.append(
                "The option's selling price is UNKNOWN or STALE: stop and targets not checked."
            )
        elif price <= plan.stop_loss:
            reasons.append(f"The option sells at {price:.2f}; the stop is {plan.stop_loss:.2f}.")
        elif price >= plan.target3:
            reasons.append(f"The option sells at {price:.2f}; target 3 is {plan.target3:.2f}.")
        if rating.coverage < cfg.watch_min_coverage:
            warnings.append(
                f"Only {rating.coverage:.0f} of 100 points had valid data, so whether the "
                "reasons for the trade still hold is UNKNOWN."
            )
        elif other - own >= cfg.exit_min_lead and other > own:
            reasons.append(f"The evidence turned: {other:.1f} against, {own:.1f} for the trade.")

        decision = Decision.EXIT if reasons else Decision.HOLD
        if not reasons:
            sells = f"The option sells at {price:.2f}. " if price is not None else ""
            reasons = [f"{sells}Evidence {own:.1f} for the trade, {other:.1f} against."]
        reasons.append(f"Position: {plan.contract.trading_symbol}, bought around {plan.entry:.2f}.")
        signal = self._signal(
            stock, as_of, evidence, own, rating.coverage, side, signal_id, decision, reasons,
            warnings, Setup(plan, (), entry.invalidation), None,
        )  # fmt: skip
        return Outcome(signal, rating)

    def _weak(self, rating: Rating) -> list[str]:
        cfg = self.config
        why = []
        if rating.coverage < cfg.watch_min_coverage:
            why.append(
                f"Only {rating.coverage:.0f} of 100 points had valid data; "
                f"{cfg.watch_min_coverage:.0f} needed."
            )
        if rating.score < cfg.watch_min_score:
            why.append(f"Score {rating.score:.1f} is below {cfg.watch_min_score:g}.")
        if rating.direction is None or rating.lead < cfg.watch_min_lead:
            why.append(
                f"No clear direction: {rating.bullish:.1f} bullish, {rating.bearish:.1f} bearish."
            )
        return why

    def _not_yet(
        self,
        stock: Stock,
        side: OptionType,
        as_of: datetime,
        rating: Rating,
        plan: TradePlan,
        chance: Probability | None,
        signals: Sequence[Signal] | None,
        failures: dict[str, Exception],
    ) -> list[str]:
        """Why a good setup is not a BUY. Every missing safeguard counts as a reason."""
        cfg = self.config
        why = []
        if cfg.min_buy_score is None:
            why.append("no minimum score has been proven by backtests yet.")
        elif rating.score < cfg.min_buy_score:
            why.append(f"score {rating.score:.1f} is below {cfg.min_buy_score:g}.")
        if rating.lead < cfg.buy_min_lead:
            why.append(f"it leads by {rating.lead:.1f} points; {cfg.buy_min_lead:g} needed.")
        if rating.coverage < cfg.buy_min_coverage:
            why.append(
                f"only {rating.coverage:.0f} of 100 points had valid data; "
                f"{cfg.buy_min_coverage:g} needed."
            )
        local = as_of.astimezone(IST)
        if local.weekday() >= 5 or not cfg.entry_from <= local.time() <= cfg.entry_until:
            why.append(
                f"new trades start only from {cfg.entry_from:%H:%M} to {cfg.entry_until:%H:%M}."
            )
        opposite = BUY[OptionType.PE if side is OptionType.CE else OptionType.CE]
        if any(
            s.symbol == stock.symbol and s.decision is opposite and s.as_of <= as_of < s.expires_at
            for s in signals or ()
        ):
            why.append(f"a {opposite} signal for this stock is still valid.")
        if self._risk is None:
            why.append("portfolio risk was not checked.")
        else:
            try:
                why += [f"risk: {reason}" for reason in self._risk(stock, plan, as_of)]
            except Exception as error:
                failures["risk"] = error
                why.append(f"the risk check failed ({type(error).__name__}).")
        if chance is None:
            why.append("the probability of success is UNKNOWN.")
        elif not chance.calibrated:
            why.append("its probability is not validated on past trades.")
        elif chance.expected_pnl_per_lot <= 0:
            why.append(f"it expects to lose {-chance.expected_pnl_per_lot:.0f} rupees a lot.")
        return why

    def _signal(
        self,
        stock: Stock,
        as_of: datetime,
        evidence: Sequence[Evidence],
        score: float,
        coverage: float,
        side: OptionType | None,
        signal_id: str,
        decision: Decision,
        reasons: Sequence[str],
        warnings: Sequence[str],
        setup: Setup | None,
        chance: Probability | None,
    ) -> Signal:
        support = [e for e in evidence if side and e.bias is SIDE[side]]
        qualities = [
            p.quality
            for e in evidence
            if e.status is DataStatus.VALID
            for p in e.provenance
            if p.quality is not None
        ]
        return Signal(
            id=signal_id,
            symbol=stock.symbol,
            decision=decision,
            as_of=as_of,
            expires_at=as_of + timedelta(minutes=self.config.signal_valid_minutes),
            score=score,
            coverage=coverage,
            data_quality=min(qualities, default=None),
            plan=setup.plan if setup else None,
            probability=chance,
            evidence=tuple(evidence),
            reasons=(*reasons, *(f"{e.component}: {r}" for e in support for r in e.reasons)),
            risk_warnings=tuple(warnings),
            invalidation=(
                *(setup.invalidation if setup else ()),
                *(f"{e.component}: {x}" for e in support for x in e.invalidation),
            ),
        )
