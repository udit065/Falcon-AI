"""The performance table of Part 8 of the requirement document. Everything is net of costs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import date

from pydantic import BaseModel

from falcon.backtest.portfolio import Trade, daily_equity
from falcon.contracts import OptionType


class Metrics(BaseModel):
    """None means it cannot be calculated from these trades."""

    trades: int
    win_rate: float | None = None
    profit_factor: float | None = None
    net: float = 0
    costs: float = 0
    expectancy: float | None = None  # rupees a trade
    expectancy_r: float | None = None  # in units of the planned risk
    average_win: float | None = None
    average_loss: float | None = None
    risk_reward: float | None = None  # average win / average loss, as achieved
    exits: dict[str, int] = {}  # what closed the last part of each trade


class Summary(Metrics):
    max_drawdown: float = 0
    max_drawdown_pct: float = 0
    by_side: dict[str, Metrics] = {}
    by_regime: dict[str, Metrics] = {}


def measure(trades: Sequence[Trade]) -> Metrics:
    if not trades:
        return Metrics(trades=0)
    nets = [t.net for t in trades]
    wins, losses = [n for n in nets if n > 0], [-n for n in nets if n <= 0]
    exits: dict[str, int] = defaultdict(int)
    for t in trades:
        exits[t.why] += 1
    win = sum(wins) / len(wins) if wins else None
    loss = sum(losses) / len(losses) if losses else None
    return Metrics(
        trades=len(trades), win_rate=len(wins) / len(trades),
        profit_factor=sum(wins) / sum(losses) if sum(losses) > 0 else None,
        net=sum(nets), costs=sum(t.costs for t in trades),
        expectancy=sum(nets) / len(nets), expectancy_r=sum(t.r for t in trades) / len(trades),
        average_win=win, average_loss=loss,
        risk_reward=win / loss if win and loss else None, exits=dict(exits),
    )  # fmt: skip


def drawdown(equity: Sequence[float], start: float) -> tuple[float, float]:
    """The largest fall from a peak, in rupees and as a percentage of that peak."""
    peak, worst, share = start, 0.0, 0.0
    for value in equity:
        peak = max(peak, value)
        worst = max(worst, peak - value)
        share = max(share, (peak - value) / peak)
    return worst, share * 100


def summarise(trades: Sequence[Trade], days: Sequence[date], capital: float) -> Summary:
    fall, share = drawdown(daily_equity(trades, days, capital), capital)
    regimes: dict[str, list[Trade]] = defaultdict(list)
    for trade in trades:
        for label in trade.regime or ("UNKNOWN",):
            regimes[label].append(trade)
    return Summary(
        **measure(trades).model_dump(), max_drawdown=fall, max_drawdown_pct=share,
        by_side={s.value: measure([t for t in trades if t.side is s]) for s in OptionType},
        by_regime={name: measure(part) for name, part in sorted(regimes.items())},
    )  # fmt: skip
