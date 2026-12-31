"""Company results from the command line. Reads only; there is nothing here that can trade.

    python -m falcon.fundamentals refresh [SYMBOL ...]     look up results at Upstox, once a day
    python -m falcon.fundamentals show SYMBOL              what is known about one company
    python -m falcon.fundamentals note SYMBOL 2026-12 FIELD VALUE --source WHERE

`note` adds what Upstox does not have, in crore rupees: estimate_net_profit, estimate_revenue,
ebitda, debt and order_book, or a text for segments and guidance.

Upstox shows four quarters. Growth needs the same quarter of the year before, so start the
daily refresh before new results come out: then the older quarter is already stored.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from datetime import date, timedelta

from falcon.contracts import ExternalItem, Provenance, Stock
from falcon.core.clock import IST, now
from falcon.core.config import load_env
from falcon.core.safety import assert_paper_only
from falcon.data.__main__ import App
from falcon.data.external import ExternalStore
from falcon.data.market import DbMarketData
from falcon.data.quality import Issue
from falcon.data.upstox import UpstoxAuthError, UpstoxError
from falcon.fundamentals import reports, upstox
from falcon.fundamentals.config import load
from falcon.fundamentals.engine import FundamentalsEngine
from falcon.fundamentals.reports import NOTE_NUMBERS, NOTE_TEXTS, NOTES


def each_stock(app: App, symbols: list[str], work: Callable[[Stock], None]) -> int:
    """`work` for the wanted stocks, or for all. One failure does not stop the others."""
    stocks = app.stocks()
    if not stocks:
        print("Run `python -m falcon.universe refresh` first.", file=sys.stderr)
        return 2
    if unknown := sorted(set(symbols) - stocks.keys()):
        print(f"Not in the F&O stock list: {', '.join(unknown)}", file=sys.stderr)
        return 2
    wanted = {s: stocks[s] for s in symbols} if symbols else stocks
    failed = []
    for symbol, key in wanted.items():
        try:
            work(Stock(symbol=symbol, instrument_key=key))
        except UpstoxAuthError:
            raise
        except (UpstoxError, AttributeError, KeyError, TypeError, ValueError) as error:
            # The last four mean an answer of an unexpected shape.
            app.log.add(Issue.INVALID, "upstox", symbol, problem=type(error).__name__)
            failed.append(symbol)
            print(f"{symbol}: {error or type(error).__name__}", file=sys.stderr)
    print(f"{len(wanted) - len(failed)} of {len(wanted)} stocks up to date.")
    return 1 if failed else 0


def _refresh(app: App, symbols: list[str]) -> int:
    store = ExternalStore(app.engine, app.config, app.log)
    data, cfg = DbMarketData(app.engine, app.config), load()
    after = timedelta(days=cfg.refresh_details_days)

    def work(stock: Stock) -> None:
        def bad(what: str) -> None:
            app.log.add(Issue.INVALID, upstox.SOURCE, stock.symbol, what=what[:100])

        def late(end: date) -> bool:
            return reports.late(end, None, now().astimezone(IST).date(), cfg)

        for end in upstox.refresh(stock, app.client, store, data, now(), after, late, bad):
            print(f"{stock.symbol}: new results for {end:%b %Y}")

    return each_stock(app, symbols, work)


def _show(app: App, symbol: str) -> int:
    data = DbMarketData(app.engine, app.config)
    key = app.stocks().get(symbol)
    if key is None:
        print(f"Not in the F&O stock list: {symbol}", file=sys.stderr)
        return 2
    stock = Stock(symbol=symbol, instrument_key=key)
    (found,) = FundamentalsEngine().evaluate(stock, now(), data, None)
    print(f"{symbol}: {found.status}, {found.bias}", *found.reasons, *found.warnings, sep="\n")
    print(json.dumps(found.metrics, indent=2))
    return 0


def _note(app: App, options: argparse.Namespace) -> int:
    end = upstox.period_end(f"{options.period:%b %Y}")
    value = options.value
    if options.field in NOTE_NUMBERS:
        value = upstox.number(value)
        if value is None:
            print(f"{options.field} needs a number in crore rupees.", file=sys.stderr)
            return 2
    at = now()
    symbol = options.symbol.upper()
    item = ExternalItem(
        kind=NOTES, key=f"{end}|{options.field}", symbol=symbol, disclosed=False,
        payload={
            "period": str(end), "field": options.field, "value": value, "from": options.source,
        },
        provenance=Provenance(source="owner", data_ts=at, received_ts=at),
    )  # fmt: skip
    ExternalStore(app.engine, app.config, app.log).save(NOTES, symbol, [item])
    print(f"Saved for {symbol}, quarter to {end:%b %Y}: {options.field} = {value}")
    return 0


def _month(text: str) -> date:
    return date.fromisoformat(f"{text}-01")


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falcon.fundamentals")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("refresh").add_argument("symbols", nargs="*", type=str.upper)
    commands.add_parser("show").add_argument("symbol", type=str.upper)
    note = commands.add_parser("note")
    note.add_argument("symbol")
    note.add_argument("period", type=_month, help="the quarter's last month, such as 2026-12")
    note.add_argument("field", choices=(*NOTE_NUMBERS, *NOTE_TEXTS))
    note.add_argument("value")
    note.add_argument("--source", required=True, help="where the figure comes from")
    options = parser.parse_args(arguments)
    load_env()
    assert_paper_only()
    app = App()
    try:
        if options.command == "refresh":
            return _refresh(app, options.symbols)
        if options.command == "show":
            return _show(app, options.symbol)
        return _note(app, options)
    except UpstoxError as error:
        print(error, file=sys.stderr)
        return 2
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
