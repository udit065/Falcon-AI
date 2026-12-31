"""News from the command line.

    python -m falcon.news refresh         look for company and world news once
    python -m falcon.news run             the same every hour; leave it running
    python -m falcon.news show [STOCK]    stored news that still counts, with its classes

Company news needs the Upstox token and the stock list of `falcon.universe refresh`.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta

from falcon.contracts import Stock
from falcon.core.clock import IST, now
from falcon.core.config import load_env
from falcon.core.db import create_all, make_engine, session_factory
from falcon.core.safety import SafetyViolation, assert_paper_only
from falcon.data.config import load as load_data_config
from falcon.data.external import ExternalStore
from falcon.data.market import DbMarketData
from falcon.data.quality import QualityLog
from falcon.data.upstox import UpstoxAuthError, UpstoxClient, UpstoxError
from falcon.global_markets.web import PublicWeb, WebError
from falcon.news import ENGINE
from falcon.news.engine import affected
from falcon.news.sources import (
    COMPANY_NEWS,
    STOCKS_A_REQUEST,
    WORLD_NEWS,
    Incomplete,
    company_news,
    federal_reserve,
    gdelt,
    with_shares,
)


def refresh_companies(store: ExternalStore, client: UpstoxClient, keys: dict[str, str]) -> bool:
    if not keys:
        print("Company news: no stock list. Run `python -m falcon.universe refresh`.",
              file=sys.stderr)  # fmt: skip
        return False
    found, failed, symbols = {}, 0, sorted(keys)
    for i in range(0, len(symbols), STOCKS_A_REQUEST):
        part = {s: keys[s] for s in symbols[i : i + STOCKS_A_REQUEST]}
        try:
            found |= company_news(client, ENGINE.config, part, now())
        except UpstoxAuthError as error:
            print(f"Company news: {error}", file=sys.stderr)
            return False
        except (UpstoxError, Incomplete) as error:
            print(f"Company news of {len(part)} stocks: {error}", file=sys.stderr)
            failed += len(part)
    new = sum(store.save(COMPANY_NEWS, s, items).new for s, items in with_shares(found).items())
    print(f"Company news: {new} new, {len(found)} of {len(keys)} stocks looked up")
    return not failed


def refresh_world(store: ExternalStore, web: PublicWeb, last: datetime | None = None) -> bool:
    good = True
    try:
        items = gdelt(web, ENGINE.config, now(), last)
    except WebError as error:  # Not stored: half a look-up would pass for a whole one.
        print(f"World news: {error}", file=sys.stderr)
        return False
    try:
        items += federal_reserve(web, ENGINE.config, now())
    except WebError as error:
        print(f"Federal Reserve press releases: {error}", file=sys.stderr)
        good = False
    print(f"World news: {store.save(WORLD_NEWS, None, items).new} new. Source: The GDELT Project "
          "(https://www.gdeltproject.org)")  # fmt: skip
    return good


def show(data: DbMarketData, symbol: str | None) -> int:
    as_of = now()
    if symbol:
        stock = Stock(symbol=symbol, instrument_key=f"NSE_EQ|{symbol}")
        found = ENGINE.evaluate(stock, as_of, data, None)[0]  # type: ignore[arg-type]
        strength = "" if found.strength is None else f", strength {found.strength:.2f}"
        print(f"{symbol}: {found.bias} ({found.status}){strength}")
        for line in found.warnings:
            print(f"  {line}")
        for row in found.metrics["news"]:
            print(f"  {row['sentiment']}, {row['impact']}, {row['duration']}, "
                  f"{row['reliability']}, {row['topic']}: {row['headline']}")  # fmt: skip
        return 0
    told = ENGINE.world(as_of, data)
    print(f"{len(told)} world stories count now.")
    for story, _ in sorted(told, key=lambda x: x[0].published, reverse=True):
        stocks = affected(story, ENGINE.config, ENGINE.sectors)
        print(f"{story.published.astimezone(IST):%d %b %H:%M}  {story.headline}")
        print(f"    {story.sentiment}, {story.impact}, {story.duration}, {story.reliability}, "
              f"{ENGINE.config.topics[story.main.topic].label}")  # fmt: skip
        for word in ("POSITIVE", "NEGATIVE"):
            names = [s for s, effect in stocks.items() if effect == word]
            if names:
                more = f" and {len(names) - 8} more" if len(names) > 8 else ""
                print(f"    {word.capitalize()} for {', '.join(names[:8])}{more}")
    return 0


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falcon.news")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("refresh")
    commands.add_parser("run")
    commands.add_parser("show").add_argument("symbol", nargs="?", type=str.upper)
    options = parser.parse_args(arguments)
    load_env()
    assert_paper_only()
    engine = make_engine()
    log = client = web = None
    try:
        create_all(engine)
        config = load_data_config()
        if options.command == "show":
            return show(DbMarketData(engine, config), options.symbol)
        log = QualityLog(session_factory(engine))
        client = UpstoxClient(config, log, first=True)  # Scans wait for it.
        web = PublicWeb(ENGINE.config.request_timeout_seconds)
        store = ExternalStore(engine, config, log)
        while True:
            keys = stock_keys(engine)
            last = DbMarketData(engine, config).external_checked(WORLD_NEWS, None, now())
            # Both run, whatever happens to the first.
            good = [refresh_companies(store, client, keys), refresh_world(store, web, last)]
            log.flush()
            if options.command == "refresh":
                return 0 if all(good) else 1
            _wait_until(now() + timedelta(minutes=ENGINE.config.refresh_minutes))
    except SafetyViolation as error:
        print(error, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    finally:
        for thing in (client, web):
            if thing is not None:
                thing.close()
        engine.dispose()


def _wait_until(moment: datetime) -> None:
    """In short steps: one long sleep can stand still while the computer sleeps."""
    while (left := (moment - now()).total_seconds()) > 0:
        time.sleep(min(left, 30))


def stock_keys(engine) -> dict[str, str]:
    """Symbol to instrument key, from the newest stored stock list."""
    from falcon.universe import StoredUniverse

    stocks = StoredUniverse(engine).stocks(now().astimezone(IST).date())
    return {s.symbol: s.instrument_key for s in stocks}


if __name__ == "__main__":
    raise SystemExit(main())
