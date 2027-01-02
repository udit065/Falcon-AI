"""Downloads foreign closes and economic figures as external items.

A New York close is known around 02:30 the next morning in India, while `core.clock` calls
every daily candle final at 15:30 IST. So foreign prices are not stored as candles but as
items stamped with the time at which that market really closed.
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from typing import Any, Protocol
from urllib.parse import quote
from zoneinfo import ZoneInfo

from falcon.contracts import ExternalItem, Provenance
from falcon.core.clock import IST
from falcon.global_markets.config import GlobalConfig, Instrument
from falcon.global_markets.web import PublicWeb, WebError, dig, parse_xml

# Until January 2027 the kind was "global_close". Those rows have wrong dates and are not read.
CLOSE = "global_session_close"
MACRO = "macro"
NEW_YORK = ZoneInfo("America/New_York")
_HOUR = timedelta(hours=1)
_HOURLY_DAYS = 80

_TREASURY = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
_NY_FED = "https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json"
_BLS = "https://api.bls.gov/publicAPI/v1/timeseries/data/CUUR0000SA0"
_ECB = "https://data-api.ecb.europa.eu/service/data/FM/D.U2.EUR.4F.KR.DFR.LEV"


class Upstox(Protocol):
    def get(self, path: str, params: Any = None) -> Any: ...


def number(value: Any) -> float | None:
    """None for a gap, which these sites write as an empty text, a dash or null."""
    try:
        found = float(value)
    except (TypeError, ValueError):
        return None
    return found if math.isfinite(found) else None


# Prices


def known_from(instrument: Instrument, day: date, delay_minutes: int) -> datetime:
    """When the close of that market's own `day` could be known here."""
    close = datetime.combine(day, instrument.closes, ZoneInfo(instrument.zone))
    return (close + timedelta(minutes=delay_minutes)).astimezone(IST)


def closes(
    client: Upstox, config: GlobalConfig, name: str, received: datetime
) -> list[ExternalItem]:
    """The closes of one instrument, built from its hourly prices, whose times are right.

    Upstox's daily candles carry wrong dates: Tokyo's are a trading day early, Monday's Brent
    and USD/INR have the weekend's date, and the Dow's Monday often replaces its Friday. Read
    as they are, they would show a close before it happened. So a daily candle only completes a
    session that the hourly prices show and whose end they do not have yet, as in the morning
    after a New York session.
    """
    instrument = config.instruments[name]
    zone, delay = ZoneInfo(instrument.zone), timedelta(minutes=config.close_delay_minutes)
    last = received.astimezone(IST).date()
    first = last - timedelta(days=config.history_days)
    sessions: dict[date, list[tuple[datetime, list[float]]]] = {}
    end = last
    while end >= first:  # Upstox gives at most a quarter of hourly prices at a time.
        start = max(first, end - timedelta(days=_HOURLY_DAYS - 1))
        for begins, prices in _candles(client, instrument, "hours/1", start, end):
            local = begins.astimezone(zone)
            day = local.date()
            if local >= datetime.combine(day, instrument.closes, zone) + delay:
                day += timedelta(days=1)  # Brent and USD/INR go on in the next day's session.
            while day.weekday() > 4:
                day += timedelta(days=1)
            sessions.setdefault(day, []).append((begins, prices))
        end = start - timedelta(days=1)
    daily: dict[date, float] | None = None
    out: list[ExternalItem] = []
    for day, bars in sorted(sessions.items()):
        if len({price for _, prices in bars for price in prices}) == 1:
            continue  # A holiday: only the old price was repeated.
        begins, prices = max(bars)
        known, close = known_from(instrument, day, config.close_delay_minutes), prices[3]
        ended = begins + _HOUR
        over = datetime.combine(day, instrument.closes, zone)
        if over.astimezone(IST).date() >= last and ended < over:
            # The newest hours are not out yet, so the last price here is not the close.
            if daily is None:
                week = last - timedelta(days=7)
                candles = _candles(client, instrument, "days/1", week, last)
                daily = {at.date(): found[3] for at, found in candles}
            if day not in daily:
                continue
            close = daily[day]
        else:
            known = max(known, ended.astimezone(IST))
        if known > received:
            continue
        out.append(
            ExternalItem(
                kind=CLOSE, key=f"{name}|{day}", disclosed=True,
                payload={"instrument": name, "day": str(day), "close": close},
                provenance=Provenance(source="upstox-history", data_ts=known, received_ts=received),
            )
        )  # fmt: skip
    return out


def _candles(
    client: Upstox, instrument: Instrument, unit: str, first: date, last: date
) -> list[tuple[datetime, list[float]]]:
    """Start and open, high, low, close of each candle. Broken ones are left out."""
    # "^" stays as it is: the read-only check refuses percent codes that it does not know.
    key = quote(instrument.key, safe="^")
    data = client.get(f"/v3/historical-candle/{key}/{unit}/{last}/{first}")
    out = []
    for row in (data or {}).get("candles") or []:
        try:
            begins, prices = datetime.fromisoformat(row[0]), [number(v) for v in row[1:5]]
        except (TypeError, ValueError, IndexError):
            continue
        if begins.tzinfo and len(prices) == 4 and all(p is not None and p > 0 for p in prices):
            out.append((begins, prices))
    return out


# Economic figures


def _figure(
    series: str, period: str, value: float, source: str, published: datetime | None,
    received: datetime, url: str,
) -> ExternalItem:  # fmt: skip
    """Without a publication time, the time of arrival counts, which is never too early."""
    return ExternalItem(
        kind=MACRO, key=f"{series}|{period}", disclosed=True, url=url,
        payload={"series": series, "period": period, "value": value},
        provenance=Provenance(
            source=source, data_ts=min(published or received, received), received_ts=received
        ),
    )  # fmt: skip


def us_yields(web: PublicWeb, config: GlobalConfig, received: datetime) -> list[ExternalItem]:
    """US Treasury par yields, usually published by 18:00 in New York."""
    today = received.astimezone(NEW_YORK).date()
    month, months = today.replace(day=1), []
    for _ in range(math.ceil(config.history_days / 30) + 1):
        months.append(f"{month:%Y%m}")
        month = (month - timedelta(days=1)).replace(day=1)
    out: list[ExternalItem] = []
    for name in reversed(months):
        root = parse_xml(
            web.text(
                _TREASURY,
                {"data": "daily_treasury_yield_curve", "field_tdr_date_value_month": name},
                every=1,
            )
        )
        for entry in root.iter("{http://www.w3.org/2005/Atom}entry"):
            fields = {e.tag.rpartition("}")[2]: (e.text or "").strip() for e in entry.iter()}
            value = number(fields.get("BC_10YEAR"))
            try:
                day = date.fromisoformat(fields.get("NEW_DATE", "")[:10])
            except ValueError:
                continue
            if value is not None:
                published = datetime.combine(day, time(18), NEW_YORK)
                item = _figure(
                    "us_10y", str(day), value, "us-treasury", published, received, _TREASURY
                )
                out.append(item)
    return out


def fed_range(web: PublicWeb, config: GlobalConfig, received: datetime) -> list[ExternalItem]:
    """The Federal Reserve's target range, which the New York Fed prints beside its daily rate."""
    today = received.astimezone(NEW_YORK).date()
    first = today - timedelta(days=config.history_days)
    text = web.text(_NY_FED, {"startDate": str(first), "endDate": str(today)})
    out = []
    for row in _rows(_json(text), "refRates"):
        upper, day = number(row.get("targetRateTo")), str(row.get("effectiveDate"))
        if upper is not None and _is_date(day):
            out.append(_figure("fed_upper", day, upper, "ny-fed", None, received, _NY_FED))
    return out


def ecb_deposit(web: PublicWeb, config: GlobalConfig, received: datetime) -> list[ExternalItem]:
    first = received.date() - timedelta(days=config.history_days)
    text = web.text(_ECB, {"format": "csvdata", "startPeriod": str(first)})
    out = []
    for row in csv.DictReader(io.StringIO(text)):
        day, value = str(row.get("TIME_PERIOD")), number(row.get("OBS_VALUE"))
        # The ECB lists days ahead of a change that it has already announced.
        if value is not None and _is_date(day) and date.fromisoformat(day) <= received.date():
            out.append(_figure("ecb_deposit", day, value, "ecb", None, received, _ECB))
    return out


def us_prices(web: PublicWeb, config: GlobalConfig, received: datetime) -> list[ExternalItem]:
    """The US consumer price index, not seasonally adjusted, as used for yearly inflation."""
    answer = _json(web.text(_BLS))
    if dig(answer, "status") != "REQUEST_SUCCEEDED":
        # Without a key, everyone behind one internet address shares a small daily allowance.
        raise WebError(f"refused: {clean_line(answer.get('message'))}")
    results = dig(answer, "Results")
    if isinstance(results, list):  # Version 1 of the address wraps it in a list.
        results = dig(results, 0)
    out = []
    for series in _rows(results, "series"):
        for row in _rows(series, "data"):
            value, period = number(row.get("value")), str(row.get("period"))
            if value is None or period not in {f"M{m:02d}" for m in range(1, 13)}:
                continue
            month = f"{row.get('year')}-{period[1:]}"
            out.append(_figure("us_cpi", month, value, "us-bls", None, received, _BLS))
    return out


FIGURES: dict[str, Callable[[PublicWeb, GlobalConfig, datetime], list[ExternalItem]]] = {
    "US Treasury yields": us_yields,
    "US Federal Reserve rate": fed_range,
    "European Central Bank rate": ecb_deposit,
    "US consumer prices": us_prices,
}


def clean_line(message: Any) -> str:
    """A site's own error text, safe to print."""
    return "".join(c if c.isprintable() else " " for c in str(message))[:200]


def _json(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError as error:
        raise WebError("The answer is not JSON.") from error


def _rows(data: Any, name: str) -> list[dict[str, Any]]:
    rows = dig(data, name)
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def _is_date(text: str) -> bool:
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return True
