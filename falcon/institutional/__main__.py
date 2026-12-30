"""Institutional activity from the command line.

    python -m falcon.institutional refresh          FII, DII and shareholding from Upstox
    python -m falcon.institutional show RELIANCE    what is known about one stock
    python -m falcon.institutional import deal deals.csv --from 2026-12-01 --through 2026-12-30

Run `refresh` each evening after `python -m falcon.data history`, and again in the morning if
the evening's numbers were not out yet.

`import` takes `deal`, `insider_trade` or `pledge`, from a CSV file that you have the right to
use. Upstox does not offer these. NSE's terms forbid using its website content for simulated
trading, and BSE forbids copying its data without written consent. The file must hold every
such disclosure of the period for all F&O stocks. Columns:

    deal           date,symbol,deal,party,party_type,side,quantity,price,source
    insider_trade  date,symbol,party,party_type,side,quantity,price,source
    pledge         date,symbol,pledged_pct,source      (share of the promoters' holding)

`url` and `published` are optional. `deal` is bulk or block, `side` is BUY or SELL, and
`party_type` is fii, dii, mutual_fund, insurance, promoter, other or unknown.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from falcon.core.clock import IST, now
from falcon.core.config import load_env
from falcon.core.db import create_all, make_engine, session_factory
from falcon.core.safety import assert_paper_only
from falcon.data.config import load as load_data_config
from falcon.data.external import ExternalStore
from falcon.data.market import DbMarketData
from falcon.data.quality import QualityLog
from falcon.data.upstox import UpstoxClient, UpstoxError
from falcon.institutional import ENGINE
from falcon.institutional.collect import Collector
from falcon.institutional.config import load
from falcon.institutional.sources import DEAL, INSIDER, PLEDGE, FileProblem
from falcon.universe import StoredUniverse


def describe(evidence) -> str:
    strength = "" if evidence.strength is None else f", strength {evidence.strength:.2f}"
    lines = [f"{evidence.symbol}: {evidence.status}, {evidence.bias}{strength}"]
    if evidence.metrics:
        lines.append("Disclosed:")
        lines += [f"  {text}" for text in evidence.reasons]
        radar = evidence.metrics["disclosed"]["radar"]
        lines.append(f"  Radar: {', '.join(radar) or 'nothing repeated'}")
        guess = evidence.metrics["inferred"]
        lines.append("Inferred (not disclosed by anyone, not in the score):")
        lines.append(f"  {guess.get('label') or json.dumps(guess)}")
    lines += [f"Note: {text}" for text in evidence.warnings]
    return "\n".join(lines)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falcon.institutional")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("refresh")
    commands.add_parser("show").add_argument("symbol", type=str.upper)
    load_file = commands.add_parser("import")
    load_file.add_argument("kind", choices=(DEAL, INSIDER, PLEDGE))
    load_file.add_argument("file", type=Path)
    load_file.add_argument("--from", dest="first", type=date.fromisoformat, required=True)
    load_file.add_argument("--through", type=date.fromisoformat, required=True)
    options = parser.parse_args(arguments)
    load_env()
    assert_paper_only()
    engine = make_engine()
    data_config = load_data_config()
    log = QualityLog(session_factory(engine))
    client = UpstoxClient(data_config, log)
    try:
        create_all(engine)
        market, universe = DbMarketData(engine, data_config), StoredUniverse(engine)
        moment = now()
        stocks = universe.stocks(moment.astimezone(IST).date())
        if not stocks:
            print("No stock list: run `python -m falcon.universe refresh`.", file=sys.stderr)
            return 2
        if options.command == "show":
            stock = next((s for s in stocks if s.symbol == options.symbol), None)
            if stock is None:
                print(f"{options.symbol} is not in the F&O stock list.", file=sys.stderr)
                return 2
            print(describe(ENGINE.evaluate(stock, moment, market, universe)[0]))
            return 0
        collector = Collector(client, ExternalStore(engine, data_config, log), market, log, load())
        if options.command == "import":
            stored, unknown = collector.import_file(
                options.file, options.kind, options.first, options.through,
                {s.symbol for s in stocks},
            )  # fmt: skip
            print(f"{stored} disclosures stored.")
            if unknown:
                print(f"Left out, not F&O stocks: {', '.join(unknown)}")
            return 0
        done = collector.refresh(stocks)
        print(
            f"{done.flow_days} new or changed FII and DII entries, {done.shareholdings} "
            f"shareholdings, {done.inferred} inferred readings."
        )
        for what, why in done.failed.items():
            print(f"PROBLEM: {what}: {why}", file=sys.stderr)
        return 1 if done.failed else 0
    except (UpstoxError, FileProblem, OSError) as error:
        print(error, file=sys.stderr)
        return 2
    finally:
        log.flush()
        client.close()
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
