"""Decides whether a strategy has evidence behind it.

1. The last part of the days is the holdout. Nothing is chosen with it, and it is used once.
2. Walk-forward on the rest: thresholds are chosen on the training days and used on the next
   test days, again and again. Only the test days count.
3. A block bootstrap gives the range of results that luck alone could explain.
4. A module proves itself only if it beats the base strategy on the same test days.

A verdict is SUPPORTED only when nothing speaks against it. Every reason against is listed.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from pydantic import BaseModel

from falcon.backtest.collect import Setup
from falcon.backtest.config import BacktestConfig
from falcon.backtest.metrics import Metrics, Summary, measure, summarise
from falcon.backtest.portfolio import Choice, Scenario, Trade, run
from falcon.backtest.strategies import BASE, STRATEGIES, Strategy
from falcon.contracts import INITIAL_WEIGHTS
from falcon.core.clock import IST


@dataclass(frozen=True)
class Fold:
    train: tuple[date, ...]
    test: tuple[date, ...]


@dataclass(frozen=True)
class Split:
    folds: tuple[Fold, ...]
    develop: tuple[date, ...]  # everything before the holdout, less the gap
    holdout: tuple[date, ...]


def split(days: Sequence[date], cfg: BacktestConfig) -> Split:
    v = cfg.validation
    cut = len(days) - max(1, math.ceil(len(days) * v.holdout_share))
    before = days[: max(0, cut)]
    folds = []
    start = 0
    while start + v.train_days + v.gap_days < len(before):
        first_test = start + v.train_days + v.gap_days
        folds.append(
            Fold(
                tuple(before[start : start + v.train_days]),
                tuple(before[first_test : first_test + v.test_days]),
            )
        )
        start += v.test_days
    return Split(
        tuple(folds), tuple(before[: max(0, len(before) - v.gap_days)]), tuple(days[max(0, cut) :])
    )


class Range(BaseModel):
    """A bootstrap interval around a mean."""

    low: float
    mean: float
    high: float


class MonteCarlo(BaseModel):
    expectancy_r: Range
    chance_of_loss: float  # share of resampled histories that end below the start
    drawdown_typical_pct: float
    drawdown_bad_pct: float  # exceeded in 5% of the resampled histories


class FoldResult(BaseModel):
    train_from: date
    test_from: date
    test_to: date
    min_score: float | None  # None: training chose nothing, so nothing was traded
    min_lead: float | None
    exit: str | None
    train: Metrics
    test: Metrics


class Sensitivity(BaseModel):
    min_score: float
    min_lead: float
    exit: str
    trades: int
    expectancy_r: float | None
    net: float


class StrategyReport(BaseModel):
    name: str
    weight: float
    missing: list[str]  # components that never had data
    folds: list[FoldResult]
    out_of_sample: Summary
    stressed: Metrics  # the same trades with more slippage
    lower_spread: Metrics  # the same trades with the lower and the higher assumed spread
    higher_spread: Metrics
    monte_carlo: MonteCarlo | None
    holdout: Summary
    chosen: dict[str, float | str] | None  # from all days before the holdout
    sensitivity: list[Sensitivity]
    skipped: dict[str, int]
    supported: bool
    against: list[str]
    module: str | None  # what it adds to the base strategy
    module_verdict: str | None
    module_gain: Range | None  # rupees a day more than the base strategy


def by_days(setups: Sequence[Setup], days: Sequence[date]) -> list[Setup]:
    wanted = set(days)
    return [s for s in setups if s.as_of.astimezone(IST).date() in wanted]


def choices(cfg: BacktestConfig) -> list[Choice]:
    return [Choice(*x) for x in itertools.product(cfg.min_scores, cfg.min_leads, cfg.exits)]


def _quality(trades: Sequence[Trade], cfg: BacktestConfig) -> float | None:
    """How far the average result is above zero, in standard errors: a high average from a
    few lucky trades scores low. None when there are too few trades to choose by."""
    if len(trades) < cfg.validation.min_train_trades:
        return None
    r = np.array([t.r for t in trades])
    spread = r.std(ddof=1)
    if spread < 1e-9:
        return float(np.sign(r.mean())) * 1e6
    return float(r.mean() / spread * math.sqrt(len(r)))


def choose(
    setups: Sequence[Setup], strategy: Strategy, cfg: BacktestConfig
) -> tuple[Choice, list[Trade]] | None:
    """The best thresholds on these setups, or None if none of them made money."""
    best = None
    for choice in choices(cfg):
        trades = run(setups, strategy, choice, cfg).trades
        quality = _quality(trades, cfg)
        if quality is not None and quality > 0 and (best is None or quality > best[0]):
            best = (quality, choice, trades)
    return (best[1], best[2]) if best else None


def _blocks(size: int, cfg: BacktestConfig, rng: np.random.Generator) -> np.ndarray:
    """Row per simulated history: indices of days, taken in runs of neighbouring days."""
    v = cfg.validation
    length = min(v.block_days, size)
    count = math.ceil(size / length)
    starts = rng.integers(0, size, (v.simulations, count))
    index = (starts[:, :, None] + np.arange(length)) % size
    return index.reshape(v.simulations, -1)[:, :size]


def monte_carlo(
    trades: Sequence[Trade], days: Sequence[date], cfg: BacktestConfig
) -> MonteCarlo | None:
    if len(trades) < 2 or not days:
        return None
    v, capital = cfg.validation, cfg.portfolio.capital
    place = {d: i for i, d in enumerate(days)}
    r_sum, count, net = (np.zeros(len(days)) for _ in range(3))
    for t in trades:
        i = place[t.day]
        r_sum[i] += t.r
        count[i] += 1
        net[i] += t.net
    index = _blocks(len(days), cfg, np.random.default_rng(v.seed))
    traded = count[index].sum(axis=1)
    keep = traded > 0
    means = r_sum[index].sum(axis=1)[keep] / traded[keep]
    equity = capital + np.cumsum(net[index], axis=1)
    peak = np.maximum(np.maximum.accumulate(equity, axis=1), capital)
    falls = ((peak - equity) / peak).max(axis=1) * 100
    tail = (1 - v.confidence) * 100
    return MonteCarlo(
        expectancy_r=Range(
            low=float(np.percentile(means, tail)), mean=float(r_sum.sum() / count.sum()),
            high=float(np.percentile(means, 100 - tail)),
        ),
        chance_of_loss=float((equity[:, -1] < capital).mean()),
        drawdown_typical_pct=float(np.median(falls)),
        drawdown_bad_pct=float(np.percentile(falls, 95)),
    )  # fmt: skip


def daily_net(trades: Sequence[Trade], days: Sequence[date]) -> np.ndarray:
    place = {d: i for i, d in enumerate(days)}
    out = np.zeros(len(days))
    for t in trades:
        out[place[t.day]] += t.net
    return out


def compare(
    trades: Sequence[Trade], base: Sequence[Trade], days: Sequence[date], cfg: BacktestConfig,
    comparisons: int,
) -> tuple[str, Range | None]:  # fmt: skip
    """Whether a module beats the base strategy on the same days.

    With several modules tried, one of them looks good by luck more often. The confidence
    asked of each is raised for that (Bonferroni).
    """
    v = cfg.validation
    if min(len(trades), len(base)) < v.min_test_trades:
        return "NOT ENOUGH TRADES", None
    gain = daily_net(trades, days) - daily_net(base, days)
    means = gain[_blocks(len(days), cfg, np.random.default_rng(v.seed))].mean(axis=1)
    tail = (1 - v.confidence) / comparisons * 100
    found = Range(
        low=float(np.percentile(means, tail)), mean=float(gain.mean()),
        high=float(np.percentile(means, 100 - tail)),
    )  # fmt: skip
    if found.low > 0:
        return "IMPROVES", found
    return ("WORSE" if found.high < 0 else "NOT PROVEN"), found


@dataclass
class _Walked:
    folds: list[FoldResult]
    trades: list[Trade]
    stressed: list[Trade]
    lower: list[Trade]
    higher: list[Trade]
    skipped: dict[str, int]


def _walk(setups: Sequence[Setup], strategy: Strategy, plan: Split, cfg: BacktestConfig) -> _Walked:
    """Each test period starts with the full capital, so one lucky early period does not
    make every later trade bigger."""
    out = _Walked([], [], [], [], [], {})
    for fold in plan.folds:
        # The gap is longer than any holding time, so a training trade has ended before the
        # test starts. One that waited for a price longer than that is dropped.
        opening = fold.test[0]
        train = [s for s in by_days(setups, fold.train) if _ended_before(s, opening)]
        found = choose(train, strategy, cfg)
        test: list[Trade] = []
        if found:
            test_setups = by_days(setups, fold.test)
            result = run(test_setups, strategy, found[0], cfg)
            test = result.trades
            out.trades += test
            for kept, costs in (
                (out.stressed, Scenario(slippage=cfg.validation.stress_slippage)),
                (out.lower, Scenario(spread=cfg.assumed_spread.lower)),
                (out.higher, Scenario(spread=cfg.assumed_spread.higher)),
            ):
                kept += run(test_setups, strategy, found[0], cfg, costs).trades
            for why, count in result.skipped.items():
                out.skipped[why] = out.skipped.get(why, 0) + count
        choice = found[0] if found else None
        out.folds.append(
            FoldResult(
                train_from=fold.train[0], test_from=fold.test[0], test_to=fold.test[-1],
                min_score=choice and choice.min_score, min_lead=choice and choice.min_lead,
                exit=choice and choice.exit,
                train=measure(found[1] if found else []), test=measure(test),
            )
        )  # fmt: skip
    return out


def _ended_before(setup: Setup, day: date) -> bool:
    return all(
        o.exit_at.astimezone(IST).date() < day
        for c in setup.candidates.values()
        for o in c.outcomes.values()
    )


def _against(
    strategy: Strategy, walked: _Walked, luck: MonteCarlo | None, holdout: Metrics,
    stressed: Metrics, missing: Sequence[str], setups: Sequence[Setup], cfg: BacktestConfig,
    picked: bool,
) -> list[str]:  # fmt: skip
    v, why = cfg.validation, []
    count = len(walked.trades)
    prices = {o.prices for s in setups for c in s.candidates.values() for o in c.outcomes.values()}
    if "synthetic" in prices:
        why.append("The prices are made up. This run tests the software, not the strategy.")
    if any(s.assumed_universe for s in setups):
        why.append(
            "Some days use a later stock list, so stocks that NSE dropped are missing "
            "(survivorship bias)."
        )
    if picked:
        why.append("The stocks were picked by hand, which can favour those that did well since.")
    if not walked.folds:
        why.append(
            f"Too few trading days: walk-forward needs more than {v.train_days + v.gap_days} "
            "before the holdout."
        )
    if strategy.adds and strategy.adds.value in missing:
        why.append(f"{strategy.adds.value} never had data, so this is only the base strategy.")
    if count < v.min_test_trades:
        why.append(f"Only {count} out-of-sample trades; {v.min_test_trades} needed.")
    if luck is None or luck.expectancy_r.low <= 0:
        why.append("Out-of-sample results are not clearly above zero after costs.")
    if stressed.expectancy_r is None or stressed.expectancy_r <= 0:
        why.append(f"Does not survive {v.stress_slippage:g} times the slippage.")
    if holdout.trades < v.min_holdout_trades:
        why.append(f"Only {holdout.trades} trades in the holdout; {v.min_holdout_trades} needed.")
    elif (holdout.expectancy_r or 0) <= 0:
        why.append("Lost money in the holdout, the days that nothing was chosen with.")
    return why


def validate(
    setups: Sequence[Setup], days: Sequence[date], cfg: BacktestConfig, picked: bool = False
) -> list[StrategyReport]:
    """One report per strategy, all on the same days. `picked`: someone named the stocks."""
    plan = split(days, cfg)
    tested = [d for fold in plan.folds for d in fold.test]
    develop, held = by_days(setups, plan.develop), by_days(setups, plan.holdout)
    develop = [s for s in develop if _ended_before(s, plan.holdout[0])] if plan.holdout else develop
    alive = {c for s in setups for c in s.points}
    modules = sum(s is not BASE for s in STRATEGIES)
    walks = {s.name: _walk(setups, s, plan, cfg) for s in STRATEGIES}
    capital = cfg.portfolio.capital
    reports = []
    for strategy in STRATEGIES:
        walked = walks[strategy.name]
        missing = sorted(c.value for c in strategy.components - alive)
        found = choose(develop, strategy, cfg)
        choice = found[0] if found else None
        final = run(held, strategy, choice, cfg).trades if choice else []
        holdout, stressed = summarise(final, plan.holdout, capital), measure(walked.stressed)
        luck = monte_carlo(walked.trades, tested, cfg)
        verdict, gain = None, None
        if strategy.adds and strategy.adds.value in missing:
            verdict = "NO DATA"
        elif strategy is not BASE:
            verdict, gain = compare(
                walked.trades, walks[BASE.name].trades, tested, cfg, modules
            )
        table = []
        for option in choices(cfg):
            m = measure(run(develop, strategy, option, cfg).trades)
            table.append(
                Sensitivity(
                    min_score=option.min_score, min_lead=option.min_lead, exit=option.exit,
                    trades=m.trades, expectancy_r=m.expectancy_r, net=m.net,
                )
            )  # fmt: skip
        against = _against(
            strategy, walked, luck, holdout, stressed, missing, setups, cfg, picked
        )
        reports.append(
            StrategyReport(
                name=strategy.name, weight=strategy.weight, missing=missing, folds=walked.folds,
                out_of_sample=summarise(walked.trades, tested, capital), stressed=stressed,
                lower_spread=measure(walked.lower), higher_spread=measure(walked.higher),
                monte_carlo=luck, holdout=holdout,
                chosen=choice and {
                    "min_score": choice.min_score, "min_lead": choice.min_lead,
                    "exit": choice.exit,
                },
                sensitivity=table, skipped=walked.skipped, supported=not against, against=against,
                module=strategy.adds.value if strategy.adds else None,
                module_verdict=verdict, module_gain=gain,
            )
        )  # fmt: skip
    return reports


def suggested_score(reports: Sequence[StrategyReport]) -> float | None:
    """The lowest total score, out of 100, that the complete strategy supports for a BUY.
    None unless it passed every test: the decision engine then stays at WATCH."""
    complete = next((r for r in reports if r.weight == sum(INITIAL_WEIGHTS.values())), None)
    if complete is None or not complete.supported or not complete.chosen:
        return None
    return round(float(complete.chosen["min_score"]) * complete.weight, 1)
