"""Trains and judges the prediction models. Nothing here can trade.

    python -m falcon.ai train --from 2026-12-29            every task, on stored prices
    python -m falcon.ai train --from 2026-12-29 --task direction
    python -m falcon.ai train --demo                       made-up stocks, nothing is stored
    python -m falcon.ai list                               every model and its verdict
    python -m falcon.ai approve MODEL                      let a validated model be used
    python -m falcon.ai withdraw MODEL                     stop using it

`approve` and `withdraw` also serve the models of `python -m falcon.probability`. Only the
owner approves a model. Keep var/models private: it is made from Upstox data.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from datetime import date, datetime, time

from sqlalchemy import Engine, select

from falcon.ai.card import card
from falcon.ai.config import AiConfig, load
from falcon.ai.dataset import build
from falcon.ai.demo import FIRST, demo_market
from falcon.ai.features import VERSION
from falcon.ai.models import Dataset
from falcon.ai.store import ModelStore
from falcon.ai.tasks import TASKS, Task
from falcon.ai.validate import Question, Report, validate
from falcon.contracts import Timeframe
from falcon.core.clock import IST, now
from falcon.core.config import load as load_config
from falcon.core.config import load_env
from falcon.core.db import CandleRow, create_all, make_engine, session_factory
from falcon.core.safety import assert_paper_only
from falcon.data.sessions import at

SYNTHETIC = "The prices are made up. This run tests the software, not the model."
SURVIVORS = (
    "Some days use a later stock list, so stocks that NSE dropped are missing "
    "(survivorship bias)."
)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falcon.ai")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--from", dest="first", type=date.fromisoformat)
    train.add_argument("--to", dest="last", type=date.fromisoformat, help="learn nothing later")
    train.add_argument("--task", action="append", choices=list(TASKS), help="can be repeated")
    train.add_argument("--demo", action="store_true", help="made-up stocks, nothing is stored")
    train.add_argument(
        "--assume-universe", action="store_true",
        help="use the oldest stored stock list for earlier days; the result is biased",
    )  # fmt: skip
    commands.add_parser("list")
    for name in ("approve", "withdraw"):
        commands.add_parser(name).add_argument("model")
    options = parser.parse_args(arguments)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    load_env()
    assert_paper_only()
    if options.command != "train":
        return _registry(options)
    tasks = [TASKS[n] for n in dict.fromkeys(options.task or TASKS)]
    if options.demo:
        return _demo(tasks)
    if options.first is None:
        parser.error("--from is needed")
    return _train(options, tasks)


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _progress(done: int, total: int) -> None:
    if done % 20 == 0 or done == total:
        _say(f"Read {done} of {total} instruments.")


def question(task: Task) -> Question:
    return Question(
        purpose=task.name, about=task.about, rule=task.rule,
        events={c: (i,) for i, c in enumerate(task.classes)}, horizon=task.horizon,
    )  # fmt: skip


def judge(
    datasets: dict[str, Dataset], cfg: AiConfig, store: ModelStore | None,
    problems: Sequence[str],
) -> list[tuple[Report, str | None]]:  # fmt: skip
    out = []
    for name, data in datasets.items():
        _say(f"Training {name} on {len(data)} samples.")
        report, model = validate(
            data, question(TASKS[name]), cfg.validation, threads=cfg.threads, problems=problems
        )
        saved = keep(store, report, model, VERSION)
        print(line(report, saved))
        out.append((report, saved))
    return out


def keep(store: ModelStore | None, report: Report, model, version: int) -> str | None:
    """Stores the model and writes its report beside it."""
    if store is None or model is None:
        return None
    saved = store.save(report, model, version, now())
    (store.folder / f"{saved}.md").write_text(card(report, saved), encoding="utf-8")
    return saved


def line(report: Report, saved: str | None) -> str:
    verdict = "VALIDATED" if report.validated else f"NOT VALIDATED: {report.against[0]}"
    return f"{saved or report.purpose}  {report.chosen or '-'}  {verdict}"


def sources(engine: Engine, keys: Sequence[str]) -> set[str]:
    with session_factory(engine)() as session:
        query = select(CandleRow.source).where(CandleRow.instrument_key.in_(keys)).distinct()
        return set(session.scalars(query))


def _train(options, tasks: Sequence[Task]) -> int:
    from falcon.backtest.collect import trading_days
    from falcon.backtest.market import AssumedUniverse
    from falcon.contracts import Stock
    from falcon.data.config import load as load_data_config
    from falcon.data.market import DbMarketData
    from falcon.sector.config import SectorConfig
    from falcon.universe import StoredUniverse

    cfg, engine = load(), make_engine()
    create_all(engine)
    try:
        data = DbMarketData(engine, load_data_config())
        stored = StoredUniverse(engine)
        universe = AssumedUniverse(stored, engine) if options.assume_universe else stored
        moment = now()
        end = min(moment, at(options.last, time(23, 59))) if options.last else moment
        benchmark = load_config("sector", SectorConfig).benchmark
        span = range(options.first.toordinal(), end.astimezone(IST).date().toordinal() + 1)
        listed = {d: universe.stocks(d) for d in map(date.fromordinal, span) if d.weekday() < 5}
        known: dict[str, Stock] = {s.instrument_key: s for own in listed.values() for s in own}
        calendar = set(trading_days(data, list(known.values()), options.first, end.date()))
        own: dict[str, list[date]] = {key: [] for key in known}
        for day in sorted(calendar):
            for stock in listed.get(day, ()):
                own[stock.instrument_key].append(day)
        about_stocks = [t for t in tasks if not t.index]
        problems = {False: [], True: []}
        if options.assume_universe and any(universe.assumed(d) for d in calendar):
            problems[False].append(SURVIVORS)
        for index, keys in ((False, list(own)), (True, [benchmark])):
            if "synthetic" in sources(engine, keys):
                problems[index].insert(0, SYNTHETIC)
        store, results = ModelStore(engine), []
        if about_stocks and own:
            found = build(data, own, end, cfg, about_stocks, _progress)
            results += judge(found, cfg, store, problems[False])
        market = [t for t in tasks if t.index]
        if market:
            bars = {date.fromordinal(d) for d in span if date.fromordinal(d).weekday() < 5}
            found = build(data, {benchmark: sorted(bars)}, end, cfg, market)
            results += judge(found, cfg, store, problems[True])
        if not results:
            print("No stored stock list for these days. See the README.")
            return 1
        print(f"Reports: {store.folder}. Nothing is used before you approve it.")
        return 0
    finally:
        engine.dispose()


def _demo(tasks: Sequence[Task]) -> int:
    print("DEMO: these stocks and prices are made up. Nothing is stored.")
    cfg, market = load(), demo_market()
    days = [
        c.start.astimezone(IST).date() for m in list(market.markets.values())[:1]
        for c in m.candles(m.stock.instrument_key, Timeframe.D1, market.end, 999)
    ]  # fmt: skip
    own = {s.instrument_key: [d for d in days if d >= FIRST] for s in market.stocks(days[-1])}
    judge(build(market, own, market.end, cfg, [t for t in tasks if not t.index]), cfg, None,
          [SYNTHETIC])  # fmt: skip
    return 0


def _registry(options) -> int:
    engine = make_engine()
    try:
        create_all(engine)
        store = ModelStore(engine)
        if options.command == "approve":
            why = store.approve(options.model, now())
            print(f"Refused: {why}" if why else f"{options.model} is used from the next scan on.")
            return 1 if why else 0
        if options.command == "withdraw":
            done = store.withdraw(options.model)
            print(f"{options.model} is no longer used." if done else "There is no such model.")
            return 0 if done else 1
        rows = store.rows()
        for row in rows:
            state = f"approved {_when(row.approved_at)}" if row.approved_at else "not approved"
            print(f"{line(Report.model_validate(row.metrics['report']), row.id)}  [{state}]")
        if not rows:
            print("No model has been trained yet.")
        return 0
    finally:
        engine.dispose()


def _when(moment: datetime) -> str:
    return f"{moment.astimezone(IST):%d %b %Y %H:%M}"


if __name__ == "__main__":
    raise SystemExit(main())
