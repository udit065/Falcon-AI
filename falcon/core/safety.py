"""Safety rules from Parts 2 and 10 of the requirement document.

These are constants, not settings: no config file or environment variable can
turn them off. Changing this file needs the owner's approval.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Final

LIVE_TRADING: Final = False

INDEX_UNDERLYINGS: Final = frozenset(
    {
        "NIFTY", "NIFTY 50", "BANKNIFTY", "NIFTY BANK", "FINNIFTY", "NIFTY FIN SERVICE",
        "MIDCPNIFTY", "NIFTY MID SELECT", "NIFTYNXT50", "NIFTY NEXT 50",
        "SENSEX", "BANKEX", "SENSEX50", "INDIA VIX", "INDIAVIX",
    }
)  # fmt: skip

# Only these Upstox GET paths may be called. Order, portfolio, GTT, funds and
# payout paths are absent on purpose.
UPSTOX_ALLOWED_PREFIXES: Final = (
    "/v2/option/",
    "/v2/market-quote/",
    "/v3/market-quote/",
    "/v2/historical-candle/",
    "/v3/historical-candle/",
    "/v2/expired-instruments/",
    "/v2/market/",
    "/v2/instruments/",
    "/v2/news",
    "/v2/fundamentals/",
    "/v3/feed/market-data-feed",
)


class SafetyViolation(RuntimeError):
    """Raised when code tries to do something the safety rules forbid."""


def assert_paper_only(env: Mapping[str, str] | None = None) -> None:
    """Call at the start of every entry point. Refuses to run if live trading is asked for."""
    env = os.environ if env is None else env
    for name in ("LIVE_TRADING", "REAL_ORDER_EXECUTION"):
        if env.get(name, "").strip().lower() not in ("", "0", "false", "no", "off"):
            raise SafetyViolation(f"{name} is set, but Falcon AI is paper trading only.")


def assert_tradeable_underlying(symbol: str) -> None:
    if symbol.strip().upper() in INDEX_UNDERLYINGS:
        raise SafetyViolation(f"{symbol} is an index: context only, never a signal or a trade.")


def assert_read_only_request(method: str, path: str) -> None:
    """Every Upstox request must pass through this check."""
    if method.upper() != "GET":
        raise SafetyViolation(f"{method} {path}: only GET requests to Upstox are allowed.")
    if ".." in path or "%" in path.split("?")[0].replace("%7C", "").replace("%20", ""):
        raise SafetyViolation(f"{path}: unexpected characters in the path.")
    if not path.startswith(UPSTOX_ALLOWED_PREFIXES):
        raise SafetyViolation(f"{path} is not on the read-only market data list.")
