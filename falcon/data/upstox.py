"""Read-only Upstox client. The only place that knows the Upstox address.

Every request goes through `_fetch`, which applies the safety check, the rate limits and
the retry rules. The token is only ever in the request header, never in an error or a log.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote as url_quote
from urllib.parse import urlsplit

import httpx
from pydantic import ValidationError

from falcon.contracts import (
    Candle,
    Contract,
    DataStatus,
    Greeks,
    OptionChain,
    OptionLeg,
    Provenance,
    Quote,
    Timeframe,
)
from falcon.core.clock import IST, SESSION_OPEN, now
from falcon.core.config import secret
from falcon.core.safety import SafetyViolation, assert_read_only_request
from falcon.data.config import DataConfig
from falcon.data.quality import Issue, QualityLog
from falcon.data.ratelimit import RateLimiter, SharedRateLimiter
from falcon.data.sessions import at, is_derivative

BASE = "https://api.upstox.com"
HISTORY = "upstox-history"
QUOTES = "upstox-quote"
CHAIN = "upstox-chain"
FEED = "upstox-live"

# Longest range per request: one month for 5-minute bars and a decade for daily bars.
INTRADAY_SPAN = timedelta(days=27)
_CHUNK = {Timeframe.M5: INTRADAY_SPAN, Timeframe.D1: timedelta(days=3650)}
_UNIT = {Timeframe.M5: "minutes/5", Timeframe.D1: "days/1"}


class UpstoxError(RuntimeError):
    """The request was refused. Trying again will not help."""


class UpstoxAuthError(UpstoxError):
    """The token is missing, wrong or expired."""


class UpstoxUnavailable(UpstoxError):
    """Upstox did not answer properly after several attempts."""

REQUEST_COUNT = Path("var") / "upstox_requests.sqlite"  # beside the default database


def _positive(value: Any) -> float | None:
    """Upstox sends 0 where there is no price, so 0 means missing."""
    return float(value) if value and float(value) > 0 else None


def _count(value: Any) -> int | None:
    return int(value) if value is not None else None


class UpstoxClient:
    def __init__(
        self,
        config: DataConfig,
        log: QualityLog,
        *,
        token: str | None = None,
        transport: httpx.BaseTransport | None = None,
        limiter: RateLimiter | None = None,
        live: bool = False,
        first: bool = False,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], datetime] = now,
    ) -> None:
        # In a cloud session the network proxy adds the token, and none is visible here.
        token = token or secret("UPSTOX_ANALYTICS_TOKEN")
        self._has_token = bool(token)
        headers = {"Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._config = config
        self._log = log
        self._sleep = sleep
        self._clock = clock
        limits = (
            (config.requests_per_second, 1),
            (config.requests_per_minute, 60),
            (config.requests_per_30_minutes, 1800),
        )
        if limiter is None and transport is None:
            limiter = SharedRateLimiter(
                REQUEST_COUNT, limits, live=live, first=first,
                background=config.background_requests_per_30_minutes,
                beside_live=config.background_requests_beside_live,
                market_closed=config.background_requests_market_closed,
            )  # fmt: skip
        # A transport of one's own does not reach Upstox, so it has nothing to share.
        self._limiter = limiter or RateLimiter(limits)
        self._http = httpx.Client(
            base_url=BASE,
            headers=headers,
            timeout=config.request_timeout_seconds,
            follow_redirects=False,
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()
        self._limiter.close()

    def get(self, path: str, params: Mapping[str, str] | None = None) -> Any:
        """The `data` of any allowed read-only path, with the checks and limits of all others."""
        return self._get(path, params)

    def get_page(
        self, path: str, params: Mapping[str, str] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        """`data` and the page information of a paged answer, which is empty if there is none."""
        body = self._fetch(path, params)
        metadata = body.get("metadata")
        page = metadata.get("page") if isinstance(metadata, dict) else None
        return body["data"], page if isinstance(page, dict) else {}

    def _get(self, path: str, params: Mapping[str, str] | None = None) -> Any:
        return self._fetch(path, params)["data"]

    def _fetch(self, path: str, params: Mapping[str, str] | None) -> dict[str, Any]:
        assert_read_only_request("GET", path)
        problem = ""
        for attempt in range(self._config.request_attempts):
            if attempt:
                self._sleep(min(2.0**attempt, 30.0))
            self._limiter.acquire(past=path.startswith("/v2/expired-instruments/"))
            try:
                response = self._http.get(path, params=params)
            except httpx.ProxyError as error:  # The network settings block this address.
                raise UpstoxError(f"{path}: the network refused the connection.") from error
            except httpx.TransportError as error:
                problem = type(error).__name__
                self._log.add(Issue.API_FAILURE, "upstox", path[:96], problem=problem)
                continue
            if response.status_code == 200:
                try:
                    body = response.json()
                except ValueError:
                    body = None
                if isinstance(body, dict) and body.get("status") == "success" and "data" in body:
                    return body
                problem = "unreadable answer"
            else:
                problem = f"HTTP {response.status_code}"
            self._log.add(Issue.API_FAILURE, "upstox", path[:96], problem=problem)
            if response.status_code in (401, 403):
                problem = f"{problem} {_error_code(response)}".rstrip()
                advice = (
                    "Check or renew the Analytics Token."
                    if self._has_token
                    else "No token was found here: set UPSTOX_ANALYTICS_TOKEN (see .env.example)."
                )
                raise UpstoxAuthError(f"{path}: {problem}. {advice}")
            if response.status_code == 429:
                pause = _retry_after(response)
                self._limiter.pause(pause)
                self._sleep(pause)
            elif response.status_code < 500 and response.status_code != 200:
                raise UpstoxError(f"{path}: {problem} {_error_code(response)}".rstrip())
        raise UpstoxUnavailable(f"{path}: {problem} after {self._config.request_attempts} tries")

    # Candles

    def history(self, key: str, timeframe: Timeframe, first: date, last: date) -> list[Candle]:
        """Oldest first. Yesterday and earlier; use `today` for the running day."""
        out: list[Candle] = []
        for chunk in self.history_chunks(key, timeframe, first, last):
            out.extend(chunk)
        return out

    def history_chunks(self, key: str, timeframe: Timeframe, first: date, last: date):
        """One list per request, so that a long download can be saved as it goes."""
        start = first
        while start <= last:
            end = min(start + _CHUNK[timeframe], last)
            path = f"/v3/historical-candle/{_escape(key)}/{_UNIT[timeframe]}/{end}/{start}"
            yield self._candles(key, timeframe, self._get(path))
            start = end + timedelta(days=1)

    def today(self, key: str, timeframe: Timeframe) -> list[Candle]:
        """The running day, including the bar that is still forming."""
        path = f"/v3/historical-candle/intraday/{_escape(key)}/{_UNIT[timeframe]}"
        return self._candles(key, timeframe, self._get(path))

    def _candles(self, key: str, timeframe: Timeframe, data: Any) -> list[Candle]:
        out: dict[datetime, Candle] = {}
        for row in (data or {}).get("candles") or []:
            try:
                start = datetime.fromisoformat(row[0])
                if timeframe is Timeframe.D1:  # Upstox stamps daily bars at midnight.
                    start = at(start.astimezone(IST).date(), SESSION_OPEN)
                candle = Candle(
                    start=start, timeframe=timeframe, open=row[1], high=row[2], low=row[3],
                    close=row[4], volume=row[5],
                    oi=row[6] if is_derivative(key) and len(row) > 6 else None,
                )  # fmt: skip
            except (ValidationError, ValueError, TypeError, IndexError):
                self._log.add(Issue.INVALID, HISTORY, key, row=str(row)[:200])
                continue
            out[candle.start] = candle
        return [out[start] for start in sorted(out)]

    # Contracts that have expired (Upstox Plus). Their keys end in the expiry date.

    def past_expiries(self, underlying_key: str) -> list[date]:
        """Every past expiry of a share that Upstox knows. Empty if it never had options."""
        params = {"instrument_key": underlying_key}
        try:
            found = self._get("/v2/expired-instruments/expiries", params)
        except UpstoxAuthError:
            raise
        except UpstoxError as error:
            if "UDAPI100011" in str(error):  # "Invalid instrument key": it has no contracts.
                return []
            raise
        return sorted(date.fromisoformat(day) for day in found or [])

    def past_contracts(self, underlying_key: str, expiry: date, kind: str) -> list[dict[str, Any]]:
        """`kind` is "option" or "future". Upstox's own records, unchecked."""
        params = {"instrument_key": underlying_key, "expiry_date": str(expiry)}
        return self._get(f"/v2/expired-instruments/{kind}/contract", params) or []

    def past_candles(
        self, expired_key: str, timeframe: Timeframe, first: date, last: date
    ) -> list[Candle]:
        """One request. `expired_key` is such as NSE_FO|125966|23-11-2026."""
        unit = {Timeframe.M5: "5minute", Timeframe.D1: "day"}[timeframe]
        path = f"/v2/expired-instruments/historical-candle/{_escape(expired_key)}"
        return self._candles(expired_key, timeframe, self._get(f"{path}/{unit}/{last}/{first}"))

    # Quotes

    def quotes(self, keys: Sequence[str]) -> dict[str, Quote]:
        """Up to 500 instruments a request. Instruments without a price are left out."""
        out: dict[str, Quote] = {}
        for i in range(0, len(keys), 500):
            part = keys[i : i + 500]
            data = self._get("/v2/market-quote/quotes", {"instrument_key": ",".join(part)})
            received = self._clock()
            for item in (data or {}).values():
                key = str(item.get("instrument_token"))
                try:
                    out[key] = _parse_quote(key, item, received)
                except (ValidationError, ValueError, TypeError, KeyError, IndexError):
                    self._log.add(Issue.INVALID, QUOTES, key)
        return out

    # Option chain

    def chain(
        self, symbol: str, underlying_key: str, expiry: date, contracts: Mapping[str, Contract]
    ) -> OptionChain | None:
        """`contracts` maps instrument keys to the known contracts of this expiry.

        Lot sizes are never guessed: a leg without a known contract is skipped and logged.
        The answer carries no time of its own, so the time it arrived is used.
        """
        data = self._get(
            "/v2/option/chain", {"instrument_key": underlying_key, "expiry_date": str(expiry)}
        )
        received = self._clock()
        provenance = Provenance(source=CHAIN, data_ts=received, received_ts=received)
        legs: list[OptionLeg] = []
        spot = None
        for row in data or []:
            spot = spot or _positive(row.get("underlying_spot_price"))
            for side, kind in (("call_options", "CE"), ("put_options", "PE")):
                item = row.get(side) or {}
                key = item.get("instrument_key")
                if not key:
                    continue
                known = contracts.get(key)
                if known is None or (known.kind, known.strike, known.expiry, known.symbol) != (
                    kind, float(row["strike_price"]), expiry, symbol,
                ):  # fmt: skip
                    self._log.add(Issue.UNKNOWN_CONTRACT, CHAIN, f"{symbol} {expiry}", key=key)
                    continue
                try:
                    leg = _parse_leg(known, item, provenance)
                except (ValidationError, ValueError, TypeError):
                    self._log.add(Issue.INVALID, CHAIN, key)
                    continue
                if leg is not None:
                    legs.append(leg)
        if spot is None or not legs:
            return None
        return OptionChain(
            symbol=symbol, expiry=expiry, spot=spot, legs=tuple(legs), provenance=provenance
        )

    # Live feed

    def feed_url(self) -> str:
        """A one-time websocket address. It contains a login code, so never log it."""
        data = self._get("/v3/feed/market-data-feed/authorize") or {}
        url = data.get("authorized_redirect_uri") or data.get("authorizedRedirectUri") or ""
        parts = urlsplit(url)
        host = parts.hostname or ""
        if parts.scheme != "wss" or not host.endswith(".upstox.com"):
            raise SafetyViolation("Upstox returned an unexpected live feed address.")
        if "market-data-feed" not in parts.path and "market-data-feeder" not in parts.path:
            raise SafetyViolation("The live feed address is not a market data feed.")
        return url


def _escape(key: str) -> str:
    return url_quote(key, safe="")


def _retry_after(response: httpx.Response) -> float:
    try:
        return min(max(float(response.headers.get("Retry-After", 30)), 1.0), 300.0)
    except ValueError:
        return 30.0


def _error_code(response: httpx.Response) -> str:
    try:
        return str(response.json()["errors"][0]["errorCode"])[:40]
    except (ValueError, KeyError, IndexError, TypeError):
        return ""


def _parse_quote(key: str, item: Mapping[str, Any], received: datetime) -> Quote:
    depth = item.get("depth") or {}
    buy, sell = (depth.get("buy") or [{}])[0], (depth.get("sell") or [{}])[0]
    bid, ask = _positive(buy.get("price")), _positive(sell.get("price"))
    return Quote(
        instrument_key=key,
        ltp=item["last_price"],
        bid=bid,
        ask=ask,
        bid_qty=_count(buy.get("quantity")) if bid else None,
        ask_qty=_count(sell.get("quantity")) if ask else None,
        volume=item.get("volume"),
        oi=item.get("oi") if is_derivative(key) else None,
        vwap=_positive(item.get("average_price")),
        provenance=Provenance(
            source=QUOTES,
            data_ts=datetime.fromisoformat(item["timestamp"]),
            received_ts=received,
        ),
    )


def _parse_leg(
    contract: Contract, item: Mapping[str, Any], provenance: Provenance
) -> OptionLeg | None:
    market = item.get("market_data") or {}
    ltp = _positive(market.get("ltp"))
    if ltp is None:  # Never traded, so there is no premium to show.
        return None
    bid, ask = _positive(market.get("bid_price")), _positive(market.get("ask_price"))
    if bid and ask and ask < bid:
        provenance = provenance.model_copy(update={"status": DataStatus.CONFLICTING})
    return OptionLeg(
        contract=contract,
        quote=Quote(
            instrument_key=contract.instrument_key,
            ltp=ltp,
            bid=bid,
            ask=ask,
            bid_qty=_count(market.get("bid_qty")) if bid else None,
            ask_qty=_count(market.get("ask_qty")) if ask else None,
            volume=market.get("volume"),
            oi=market.get("oi"),
            provenance=provenance,
        ),
        prev_oi=market.get("prev_oi"),
        # The chain gives IV in percent (50.78); the live feed gives a fraction (0.5078).
        greeks=parse_greeks(item.get("option_greeks") or {}, iv_divisor=100),
    )


def parse_greeks(values: Mapping[str, Any], iv_divisor: float) -> Greeks | None:
    """None when Upstox has no IV, or sends values that cannot be right."""
    iv = _positive(values.get("iv"))
    if iv is None:
        return None
    try:
        return Greeks(
            iv=iv / iv_divisor,
            delta=values["delta"],
            gamma=values["gamma"],
            theta=values["theta"],
            vega=values["vega"],
            rho=values.get("rho"),
            origin="exchange_feed",
        )
    except (ValidationError, KeyError):
        return None
