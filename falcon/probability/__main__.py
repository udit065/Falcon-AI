"""Trains and judges the model behind the chances of reaching the targets or the stop.

    python -m falcon.probability train --from 2026-12-29   on stored prices
    python -m falcon.probability train --demo              made-up stocks, nothing is stored

It replays the past like `python -m falcon.backtest run` and shares its finished days.
Approve a validated model with `python -m falcon.ai approve MODEL`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from falcon.ai.__main__ import SURVIVORS, SYNTHETIC, keep, line
from falcon.ai.card import card
from falcon.ai.config import ValidationConfig
from falcon.ai.config import load as load_ai
from falcon.ai.store import ModelStore
from falcon.ai.validate import Question, validate
from falcon.backtest.collect import Setup
from falcon.backtest.config import BacktestConfig
from falcon.backtest.config import load as load_backtest
from falcon.core.config import load_env
from falcon.core.db import create_all, make_engine
from falcon.core.safety import assert_paper_only
from falcon.decision.config import DecisionConfig
from falcon.decision.config import load as load_decision
from falcon.probability.engine import PURPOSE
from falcon.probability.features import rule_score
from falcon.probability.samples import EVENTS, build, version

QUESTION = Question(
    purpose=PURPOSE, about="how a planned option trade ends", rule=rule_score, events=EVENTS,
    # Three calendar days of holding, never more than three sessions.
    horizon=3, needs_skill=False, result="r",
)  # fmt: skip


def judge(
    setups: Sequence[Setup], cfg: BacktestConfig, decision: DecisionConfig,
    rules: ValidationConfig, threads: int = 0,
):  # fmt: skip
    prices = [
        o.prices for s in setups for c in s.candidates.values() for o in c.outcomes.values()
    ]
    problems, warnings = [], []
    if "synthetic" in prices:
        problems.append(SYNTHETIC)
    if any(s.assumed_universe for s in setups):
        problems.append(SURVIVORS)
    if rebuilt := prices.count("rebuilt"):
        warnings.append(
            f"{rebuilt / len(prices):.0%} of the option prices were rebuilt with an assumed spread."
        )
    data = build(setups, cfg, decision)
    return validate(
        data, QUESTION, rules, threads=threads, problems=problems, warnings=warnings
    )


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falcon.probability")
    train = parser.add_subparsers(dest="command", required=True).add_parser("train")
    train.add_argument("--from", dest="first", type=date.fromisoformat)
    train.add_argument("--to", dest="last", type=date.fromisoformat, help="learn nothing later")
    train.add_argument("--workers", type=int, default=0, help="0 is automatic")
    train.add_argument("--demo", action="store_true", help="made-up stocks, nothing is stored")
    train.add_argument(
        "--assume-universe", action="store_true",
        help="use the oldest stored stock list for earlier days; the result is biased",
    )  # fmt: skip
    options = parser.parse_args(arguments)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    load_env()
    assert_paper_only()
    cfg, decision, ai = load_backtest(), load_decision(), load_ai()
    if options.demo:
        from falcon.probability.demo import demo_setups

        print("DEMO: these trades are made up. Nothing is stored.")
        report, _ = judge(demo_setups(), cfg, decision, ai.validation, ai.threads)
        print(card(report, None))
        return 0
    if options.first is None:
        parser.error("--from is needed")

    from falcon.backtest.runner import stored_setups

    setups, days = stored_setups(
        options.first, options.last, Path("var/backtests/cache"),
        assume_universe=options.assume_universe, workers=options.workers,
        report=lambda text: print(text, file=sys.stderr, flush=True),
    )  # fmt: skip
    if not days:
        print("No stored stock list or prices for these days. See the README.")
        return 1
    engine = make_engine()
    try:
        create_all(engine)
        report, model = judge(setups, cfg, decision, ai.validation, ai.threads)
        store = ModelStore(engine)
        print(line(report, keep(store, report, model, version(cfg, decision))))
        for why in report.against:
            print(f"- {why}")
    finally:
        engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
