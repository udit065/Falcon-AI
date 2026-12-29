"""Entry, stop and targets for one option, as option premiums.

The stop and targets start from moves of the stock, measured in its usual daily range: the
median true range, which one gap or split cannot distort. Delta and gamma turn a stock move
into a premium move, with IV held constant. Targets also lose the time decay of the whole
holding period; the stop does not, because it can be hit at once.

The buyer pays the ask and would sell at the bid, so the stop and targets are bid prices.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

from falcon.contracts import Candle, OptionLeg, OptionType, TradePlan
from falcon.decision.config import PlanConfig


@dataclass(frozen=True)
class Setup:
    plan: TradePlan
    reasons: tuple[str, ...]
    invalidation: tuple[str, ...]


def usual_range(daily: Sequence[Candle], days: int) -> float | None:
    """The median true range of the last `days` daily bars, or None with too few."""
    if len(daily) <= days:
        return None
    pairs = zip(daily[-days - 1 : -1], daily[-days:], strict=True)
    return median(max(b.high, a.close) - min(b.low, a.close) for a, b in pairs) or None


def _tick(price: float, tick: float, up: bool) -> float:
    steps = price / tick
    steps = math.ceil(steps - 1e-6) if up else math.floor(steps + 1e-6)
    return round(steps * tick, 4)


def build(leg: OptionLeg, spot: float, daily_range: float | None, cfg: PlanConfig) -> Setup | str:
    """The plan, or why there is none."""
    quote, greeks, contract = leg.quote, leg.greeks, leg.contract
    if daily_range is None:
        return "The stock's usual daily range is UNKNOWN, so no stop can be set."
    if quote.bid is None or quote.ask is None or quote.ask < quote.bid or greeks is None:
        return "The option has no valid bid and ask, or no Greeks."
    tick, delta, gamma = contract.tick_size, abs(greeks.delta), max(greeks.gamma, 0.0)
    decay = max(-greeks.theta, 0.0) * cfg.holding_days

    def premium_move(stock_move: float) -> float:
        """Positive moves are our way. An option never moves more than the stock."""
        slope = min(max(delta + gamma * stock_move / 2, 0.0), 1.0)
        return slope * stock_move

    entry = _tick(quote.ask, tick, up=True)
    low = _tick(quote.bid, tick, up=False)
    high = max(entry, _tick(entry * (1 + cfg.max_chase_pct / 100), tick, up=False))
    against = daily_range * cfg.stop_ranges
    wanted = quote.bid + premium_move(-against)
    limit = entry * (1 - cfg.max_loss_pct / 100)
    stop = _tick(max(wanted, limit), tick, up=True)
    room = cfg.min_stop_spreads * max(quote.ask - quote.bid, tick)
    if quote.bid - stop < room:
        return f"The stop {stop:.2f} is too close to the bid {quote.bid:.2f} for this spread."
    moves = [daily_range * n for n in cfg.target_ranges]
    targets = [_tick(quote.bid + premium_move(m) - decay, tick, up=False) for m in moves]
    if not high < targets[0] < targets[1] < targets[2]:
        return "Spread and time decay would eat the gain at target 1."
    reward = (targets[1] - high) / (high - stop)
    if reward < cfg.min_risk_reward:
        return (
            f"The reward at target 2 is only {reward:.2f} times the risk; "
            f"{cfg.min_risk_reward:g} needed."
        )

    side = 1 if contract.kind == OptionType.CE else -1
    plan = TradePlan(
        contract=contract, entry=entry, entry_low=low, entry_high=high, stop_loss=stop,
        target1=targets[0], target2=targets[1], target3=targets[2],
        risk_reward=round(reward, 2), expected_holding=f"up to {cfg.holding_days:g} days",
    )  # fmt: skip
    beyond = "below" if side > 0 else "above"
    return Setup(
        plan,
        reasons=(
            f"Entry {low:.2f} to {high:.2f}, stop {stop:.2f}, targets "
            f"{targets[0]:.2f}, {targets[1]:.2f} and {targets[2]:.2f} (option premium).",
            f"The stock usually moves {daily_range:.2f} a day. Targets assume "
            f"{', '.join(f'{n:g}' for n in cfg.target_ranges)} such moves our way with IV "
            f"unchanged; the reward at target 2 is {reward:.2f} times the risk.",
            *(
                [f"The stop is limited to a loss of {cfg.max_loss_pct:g}% of the premium."]
                if limit > wanted
                else []
            ),
        ),
        invalidation=(
            f"The option can be sold only at {stop:.2f} or less.",
            f"The stock trades {beyond} {spot - side * against:.2f}.",
        ),
    )
