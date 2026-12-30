"""Foreign markets from the command line.

    python -m falcon.global_markets refresh        download closes and economic figures
    python -m falcon.global_markets show [STOCK]   what is stored, and what it means for a stock

Run `refresh` before the market opens: New York closes at 01:30 or 02:30 in India, and the US
yields follow by 05:00. Closes need the Upstox token; the figures come from public sites.
"""

from __future__ import annotations

import argparse
import sys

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
from falcon.global_markets import ENGINE
from falcon.global_markets.readings import Reading
from falcon.global_markets.sources import CLOSE, FIGURES, MACRO, closes
from falcon.global_markets.web import PublicWeb, WebError

# The words that the sources ask for.
NOTICE = (
    "Sources: US Treasury, ECB, US Bureau of Labor Statistics, Federal Reserve Bank of New York. "
    "BLS.gov cannot vouch for the data or analyses derived from these data after the data have "
    "been retrieved from BLS.gov. The Effective Federal Funds Rate data is subject to the Terms "
    "of Use posted at newyorkfed.org. The New York Fed is not responsible for publication of this "
    "data by Falcon AI, does not sanction or endorse it, and has no liability for your use."
)


def refresh(store: ExternalStore, client: UpstoxClient, web: PublicWeb) -> int:
    """One source that fails does not stop the others."""
    cfg, failed = ENGINE.config, 0
    for name, instrument in cfg.instruments.items():
        try:
            saved = store.save(CLOSE, None, closes(client, cfg, name, now()))
            print(f"{instrument.label}: {saved.new} new")
        except UpstoxAuthError as error:
            print(f"Foreign closes: {error}", file=sys.stderr)
            failed += 1
            break
        except UpstoxError as error:
            print(f"{instrument.label}: {error}", file=sys.stderr)
            failed += 1
    for label, load in FIGURES.items():
        try:
            items = load(web, cfg, now())
            if not items:
                raise WebError("the answer holds no figures.")
            print(f"{label}: {store.save(MACRO, None, items).new} new")
        except WebError as error:
            print(f"{label}: {error}", file=sys.stderr)
            failed += 1
    return 1 if failed else 0


def show(data: DbMarketData, symbol: str | None) -> int:
    as_of = now()
    world = ENGINE.world(as_of, data)
    print(f"Foreign markets as known on {as_of.astimezone(IST):%d %b %Y %H:%M} IST")
    for reading in world.drivers.values():
        if isinstance(reading, Reading):
            print(f"  {reading.say(ENGINE.config.trend_sessions)}")
        else:
            print(f"  {reading.status.value}  {reading.why}")
    for line in (*world.events, *world.policy):
        print(f"  {line}")
    print(f"  Not known: {'; '.join(world.missing)}.")
    if world.figures:
        print(NOTICE)
    if symbol:
        stock = Stock(symbol=symbol, instrument_key=f"NSE_EQ|{symbol}")
        found = ENGINE.evaluate(stock, as_of, data, None)[0]  # type: ignore[arg-type]
        print(f"{symbol}: {found.bias}, strength {found.strength}")
        for line in (*found.reasons, *found.warnings):
            print(f"  {line}")
    return 0


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falcon.global_markets")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("refresh")
    commands.add_parser("show").add_argument("symbol", nargs="?", type=str.upper)
    options = parser.parse_args(arguments)
    load_env()
    assert_paper_only()
    engine = make_engine()
    try:
        create_all(engine)
        config = load_data_config()
        if options.command == "show":
            try:
                return show(DbMarketData(engine, config), options.symbol)
            except SafetyViolation as error:
                print(error, file=sys.stderr)
                return 2
        log = QualityLog(session_factory(engine))
        client, web = UpstoxClient(config, log), PublicWeb(ENGINE.config.request_timeout_seconds)
        try:
            return refresh(ExternalStore(engine, config, log), client, web)
        finally:
            log.flush()
            client.close()
            web.close()
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
