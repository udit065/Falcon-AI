"""Turns the setups of a backtest into training samples.

Only trades that the decision engine would have shown are used: the stronger side, above its
WATCH thresholds and not blocked by a trap. One stock gives at most one sample per day and
side, because later scans of that day repeat the same trade.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

import numpy as np

from falcon.ai.models import Dataset
from falcon.backtest.collect import Setup
from falcon.backtest.config import BacktestConfig
from falcon.backtest.portfolio import bought_sold, round_trip_cost
from falcon.backtest.trades import Outcome, Why
from falcon.contracts import INITIAL_WEIGHTS, OptionType
from falcon.core.clock import IST
from falcon.decision.config import DecisionConfig
from falcon.probability.features import FEATURES, features

VERSION = 1

# Every trade ends in exactly one of these, so the chances always fit together.
CLASSES = (
    "target 2", "target 1, then stopped", "target 1, then closed", "stopped", "closed in between",
)  # fmt: skip
EVENTS = {"target 1": (0, 1, 2), "target 2": (0,), "the stop": (1, 3)}


def ending(outcome: Outcome) -> int:
    if outcome.reached_target2:
        return 0
    stopped = outcome.why is Why.STOP
    if outcome.reached_target1:
        return 1 if stopped else 2
    return 3 if stopped else 4


def side_of(setup: Setup, cfg: DecisionConfig) -> OptionType | None:
    """The side that the decision engine would have watched, if any."""
    call = sum(p[0] for p in setup.points.values())
    put = sum(p[1] for p in setup.points.values())
    coverage = sum(INITIAL_WEIGHTS[c] for c in setup.points)
    if coverage < cfg.watch_min_coverage or max(call, put) < cfg.watch_min_score:
        return None
    if call == put or abs(call - put) < cfg.watch_min_lead:
        return None
    return OptionType.CE if call > put else OptionType.PE


def build(setups: Sequence[Setup], cfg: BacktestConfig, decision: DecisionConfig) -> Dataset:
    rows, seen = [], set()
    for setup in sorted(setups, key=lambda s: (s.as_of, s.symbol)):
        side = side_of(setup, decision)
        candidate = setup.candidates.get(side) if side else None
        if side is None or candidate is None or candidate.traps or not candidate.contract:
            continue
        outcome = candidate.outcomes.get(cfg.standard_exit)
        day = setup.as_of.astimezone(IST).date()
        # A trade whose prices simply ended says nothing about how it would have ended.
        if outcome is None or outcome.why is Why.DATA_END or (setup.symbol, day, side) in seen:
            continue
        seen.add((setup.symbol, day, side))
        lot, risk = candidate.contract.lot_size, outcome.entry - outcome.stop
        buy, sell = bought_sold(outcome, cfg.slippage_pct)
        # For one lot, where the fixed brokerage weighs most.
        net = (sell - buy) * lot - round_trip_cost(cfg, outcome, buy, sell, lot)
        rows.append(
            (
                features(setup.points, side, day, candidate.contract.expiry), ending(outcome),
                day.toordinal(), outcome.exit_at.astimezone(IST).date().toordinal(),
                net / (risk * lot), (outcome.exit - outcome.entry) / risk,
                (outcome.exit_at - outcome.entry_at).total_seconds() / 86_400,
            )
        )  # fmt: skip
    x, y, day, end, r, move, held = zip(*rows, strict=True) if rows else [()] * 7
    return Dataset(
        x=np.array(x, dtype=float).reshape(len(rows), len(FEATURES)), y=np.array(y, dtype=int),
        day=np.array(day, dtype=int), end=np.array(end, dtype=int), features=FEATURES,
        classes=CLASSES,
        values={"r": np.array(r, dtype=float), "move_r": np.array(move, dtype=float),
                "days": np.array(held, dtype=float)},
    )  # fmt: skip


def version(cfg: BacktestConfig, decision: DecisionConfig) -> int:
    """Changes with the trade plan, the exit, the costs or the WATCH thresholds: the chances
    of a model hold only for the trades it was trained on."""
    costs = cfg.model_dump(
        mode="json", exclude={"exits", "portfolio", "validation", "min_scores", "min_leads"}
    )
    watch = decision.model_dump(mode="json", include={
        "plan", "watch_min_score", "watch_min_lead", "watch_min_coverage"})  # fmt: skip
    exit_rule = cfg.exits[cfg.standard_exit].model_dump(mode="json")
    parts = json.dumps([VERSION, costs, watch, exit_rule], sort_keys=True)
    return int(hashlib.sha256(parts.encode()).hexdigest()[:12], 16)
