"""What the closed paper trades teach. It reads and reports; it cannot change anything.

    python -m falcon.learning report          the stored paper trades
    python -m falcon.learning report --demo   made-up trades, no token or data needed

The report is also written to var/learning. Keep it private: it is made with market data that
Upstox does not allow to be shown to others.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from falcon.core.clock import IST, now
from falcon.core.config import load_env
from falcon.core.db import create_all, make_engine
from falcon.core.safety import assert_paper_only
from falcon.data.config import load as load_data
from falcon.data.market import DbMarketData
from falcon.learning import demo
from falcon.learning.config import load
from falcon.learning.report import render
from falcon.learning.review import review
from falcon.learning.trades import lessons, signals
from falcon.paper import load as load_paper

_DEMO_TRADES = 200


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falcon.learning")
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("report")
    report.add_argument("--demo", action="store_true", help="made-up trades, nothing is kept")
    report.add_argument("--out", type=Path, default=Path("var/learning"))
    options = parser.parse_args(arguments)
    load_env()
    assert_paper_only()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    # The demo never touches the real database.
    engine = make_engine("sqlite://" if options.demo else None)
    try:
        create_all(engine)
        cfg, moment = load(), now()
        if options.demo:
            print("DEMO: these trades are made up. Two patterns are hidden in them.\n")
            moment = demo.fill(engine, _DEMO_TRADES)
        try:
            found = lessons(
                engine, moment, cfg, load_paper(),
                None if options.demo else DbMarketData(engine, load_data()),
            )  # fmt: skip
        except ValueError as error:
            print(f"PROBLEM: a stored trade cannot be read, so there is no report.\n{error}",
                  file=sys.stderr)  # fmt: skip
            return 1
        text = render(review(found, signals(engine), moment, cfg))
        print(text)
        if not options.demo:
            options.out.mkdir(parents=True, exist_ok=True)
            file = options.out / f"report-{moment.astimezone(IST):%Y%m%d-%H%M}.txt"
            file.write_text(text + "\n", encoding="utf-8")
            print(f"\nSaved as {file}")
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
