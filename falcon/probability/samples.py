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
from falcon.backtest.portfolio import close_out
from falcon.backtest.trades import Outcome
from falcon.contracts import INITIAL_WEIGHTS, OptionType
from falcon.core.clock import IST
from falcon.decision.config import DecisionConfig
from falcon.probability.features import FEATURES, features

VERSION = 2

# Every trade ends in exactly one of these, so the chances always fit together.
# After target 1 the stop is raised, so "stopped" is only a trade that never got there.
CLASSES = ("target 2", "target 1, then closed", "stopped", "closed in between")
EVENTS = {"target 1": (0, 1), "target 2": (0,), "the stop": (2,)}


def ending(outcome: Outcome) -> int:
    if outcome.reached_target2:
        return 0
    if outcome.reached_target1:
        return 1
    return 2 if outcome.stopped else 3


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
        if outcome is None or outcome.ran_out or (setup.symbol, day, side) in seen:
            continue
        seen.add((setup.symbol, day, side))
        lot, risk = candidate.contract.lot_size, outcome.entry - outcome.stop
        # For one lot, where the fixed brokerage weighs most. It is sold in one piece.
        closed = close_out(cfg, outcome, 1, lot)
        ((_, exit),) = outcome.sold(1)
        rows.append(
            (
                features(setup.points, side, day, candidate.contract.expiry), ending(outcome),
                day.toordinal(), exit.at.astimezone(IST).date().toordinal(),
                closed.net / (risk * lot), (exit.price - outcome.entry) / risk,
                (exit.at - outcome.entry_at).total_seconds() / 86_400,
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
        mode="json",
        exclude={"exits", "management", "portfolio", "validation", "min_scores", "min_leads"},
    )
    watch = decision.model_dump(mode="json", include={
        "plan", "watch_min_score", "watch_min_lead", "watch_min_coverage"})  # fmt: skip
    rule = cfg.exits[cfg.standard_exit]
    exit_rule = [rule.stop_scale, rule.management(cfg.management).model_dump(mode="json")]
    parts = json.dumps([VERSION, costs, watch, exit_rule], sort_keys=True)
    return int(hashlib.sha256(parts.encode()).hexdigest()[:12], 16)
