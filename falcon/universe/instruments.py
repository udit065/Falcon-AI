"""Reads the daily Upstox instrument file, which is public and needs no token."""

from __future__ import annotations

import gzip
import json
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from falcon.contracts import Contract, Stock
from falcon.core.clock import IST, now
from falcon.core.safety import SafetyViolation
from falcon.universe.config import UniverseConfig

SOURCE = "upstox-instruments"


class UniverseError(RuntimeError):
    """The instrument file could not be used. Whatever was stored before stays as it was."""


@dataclass(frozen=True)
class InstrumentFile:
    content: bytes
    data_ts: datetime
    received_ts: datetime

    @property
    def trade_date(self) -> date:
        """The file's own date in India, so an old file can never pass as today's."""
        return self.data_ts.astimezone(IST).date()


@dataclass
class Snapshot:
    """The stock F&O market on one day. A stock with a reason is not eligible."""

    trade_date: date
    data_ts: datetime
    received_ts: datetime
    stocks: dict[str, Stock] = field(default_factory=dict)
    ineligible: dict[str, str] = field(default_factory=dict)
    contracts: dict[tuple[str, date], Contract] = field(default_factory=dict)
    issues: Counter[tuple[str, str]] = field(default_factory=Counter)


def download(config: UniverseConfig, client: httpx.Client | None = None) -> InstrumentFile:
    own = client or httpx.Client(timeout=config.timeout_seconds, follow_redirects=False)
    try:
        for attempt in range(1, config.attempts + 1):
            try:
                response = own.get(config.url)
                response.raise_for_status()
                break
            except httpx.HTTPError as error:
                status = getattr(getattr(error, "response", None), "status_code", 500)
                if attempt == config.attempts or (status < 500 and status != 429):
                    raise UniverseError(
                        f"Could not download the instrument file: {error}"
                    ) from error
                time.sleep(2**attempt)
        try:
            data_ts = parsedate_to_datetime(response.headers["last-modified"])
        except (KeyError, ValueError) as error:
            raise UniverseError("The instrument file came without a date.") from error
        if data_ts.tzinfo is None:
            raise UniverseError("The instrument file's date has no timezone.")
        return InstrumentFile(response.content, data_ts, now())
    finally:
        if client is None:
            own.close()


def parse(file: InstrumentFile) -> Snapshot:
    """Keep stock futures and options only, and check each one.

    A record that fails a check is left out and counted, never repaired.
    """
    if file.data_ts > file.received_ts:
        raise UniverseError("The instrument file is dated in the future.")
    try:
        records = json.loads(gzip.decompress(file.content))
    except (OSError, EOFError, ValueError) as error:
        raise UniverseError(f"The instrument file is damaged: {error}") from error
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise UniverseError("The instrument file does not have the expected layout.")

    snapshot = Snapshot(file.trade_date, file.data_ts, file.received_ts)
    shares = {r.get("instrument_key") for r in records if r.get("segment") == "NSE_EQ"}
    underlying: dict[str, set[str]] = {}
    clashes: set[tuple[str, date]] = set()
    for record in records:
        if record.get("segment") != "NSE_FO" or record.get("underlying_type") == "INDEX":
            continue
        name = str(record.get("trading_symbol") or record.get("instrument_key"))
        try:
            contract, share = _contract(record)
        except SafetyViolation:
            snapshot.issues["INDEX_CONTRACT", name] += 1
            continue
        except (KeyError, TypeError, ValueError, OverflowError, OSError):
            snapshot.issues["INVALID", name] += 1
            continue
        if contract.expiry < snapshot.trade_date:
            snapshot.issues["EXPIRED", contract.symbol] += 1
            continue
        key = (contract.instrument_key, contract.expiry)
        known = snapshot.contracts.get(key)
        if known is not None:
            snapshot.issues["DUPLICATE" if known == contract else "CONFLICT", name] += 1
            if known != contract:
                clashes.add(key)
        else:
            snapshot.contracts[key] = contract
        underlying.setdefault(contract.symbol, set()).add(share)
    for key in clashes:
        del snapshot.contracts[key]

    kinds: dict[str, set[str]] = {}
    for contract in snapshot.contracts.values():
        kinds.setdefault(contract.symbol, set()).add(contract.kind)
    for symbol, keys in underlying.items():
        share = min(keys)
        snapshot.stocks[symbol] = Stock(symbol=symbol, instrument_key=share)
        if len(keys) > 1:
            snapshot.ineligible[symbol] = "Its contracts point to more than one share."
        elif share not in shares:
            snapshot.ineligible[symbol] = "Its share is not in the NSE cash market list."
        elif not {"CE", "PE"} <= kinds.get(symbol, set()):
            snapshot.ineligible[symbol] = "It has no usable call and put options."
    return snapshot


def _contract(record: Mapping[str, Any]) -> tuple[Contract, str]:
    """The contract and its share. `tick_size` is in paise and `expiry` in milliseconds."""
    share = str(record["underlying_key"])
    if record["underlying_type"] != "EQUITY" or not share.startswith("NSE_EQ|"):
        raise ValueError("Not a stock contract.")
    if not str(record["instrument_key"]).startswith("NSE_FO|"):
        raise ValueError("Not an F&O instrument.")
    kind = record["instrument_type"]
    contract = Contract(
        instrument_key=record["instrument_key"],
        symbol=record["underlying_symbol"],
        kind=kind,
        expiry=datetime.fromtimestamp(record["expiry"] / 1000, IST).date(),
        strike=None if kind == "FUT" else record["strike_price"],
        lot_size=record["lot_size"],
        tick_size=record["tick_size"] / 100,
        trading_symbol=record["trading_symbol"],
    )
    return contract, share
