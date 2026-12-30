"""Downloads news as external items. Every text from outside is cleaned first and stays data.

- Company news comes from Upstox, asked for by stock. The other categories of that address read
  the account's positions and holdings, so they are not used.
- World news comes from the files of GDELT, which lists articles of news sites worldwide, and from
  the US Federal Reserve's own press releases.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any, Protocol
from urllib.parse import urlsplit

from falcon.contracts import ExternalItem, Provenance
from falcon.global_markets.web import PublicWeb, WebError, parse_xml
from falcon.news.config import NewsConfig
from falcon.news.stories import host_of, outlet, views_of
from falcon.news.words import MAX_SUMMARY, clean

COMPANY_NEWS = "news"
WORLD_NEWS = "world_news"
STOCKS_A_REQUEST = 30

_UPSTOX = "/v2/news"
_GDELT = "https://data.gdeltproject.org/gdeltv3/gal"
_QUARTER = timedelta(minutes=15)
_FED = "https://www.federalreserve.gov/feeds/press_monetary.xml"
_MAX_URL = 1000


class Incomplete(RuntimeError):
    """Not everything could be read, so this must not count as a successful look-up."""


class Upstox(Protocol):
    def get_page(self, path: str, params: Any = None) -> tuple[Any, dict[str, Any]]: ...


def _link(url: object) -> str | None:
    """Only ordinary web links are kept, so that nothing else can ever be opened from here."""
    text = url.strip() if isinstance(url, str) else ""
    return text if len(text) <= _MAX_URL and host_of(text) else None


def _key(url: str | None, heading: str) -> str:
    """The same address with other tracking marks is the same article."""
    if url:
        parts = urlsplit(url)
        text = f"{host_of(url)}{parts.path.rstrip('/')}"
    else:
        text = heading.lower()
    return hashlib.sha256(text.encode()).hexdigest()[:40]


# Company news


def company_news(
    client: Upstox, config: NewsConfig, keys: Mapping[str, str], received: datetime
) -> dict[str, list[ExternalItem]]:
    """News of the last seven days for up to 30 stocks. `keys` maps symbols to instrument keys.

    A stock without news gets an empty list. That is an answer, unlike a stock left out.
    """
    if len(keys) > STOCKS_A_REQUEST:
        raise ValueError(f"Upstox takes {STOCKS_A_REQUEST} stocks a request.")
    symbols = {key: symbol for symbol, key in keys.items()}
    raw: dict[str, list[dict[str, Any]]] = {symbol: [] for symbol in keys}
    page, pages = 1, 1
    while page <= pages:
        data, info = client.get_page(
            _UPSTOX,
            {
                "category": "instrument_keys", "instrument_keys": ",".join(keys.values()),
                "page_number": str(page), "page_size": str(config.upstox_page_size),
            },
        )  # fmt: skip
        if data and not isinstance(data, dict):
            raise Incomplete("Upstox sent the news in an unexpected shape.")
        for name, articles in (data or {}).items():
            symbol = symbols.get(str(name).replace(":", "|"))
            if symbol is None or not isinstance(articles, list):
                raise Incomplete("Upstox sent news for something that was not asked for.")
            raw[symbol] += [a for a in articles if isinstance(a, dict)]
        total = info.get("total_pages")
        pages = total if isinstance(total, int) else 1
        if pages > config.upstox_max_pages:
            raise Incomplete(f"Upstox has {pages} pages of news for {len(keys)} stocks.")
        page += 1
    out: dict[str, dict[str, ExternalItem]] = {symbol: {} for symbol in keys}
    for symbol, articles in raw.items():
        for article in articles:
            item = _company_item(symbol, article, received)
            if item is not None:
                out[symbol][item.key] = item
    return {symbol: list(items.values()) for symbol, items in out.items()}


def _company_item(
    symbol: str, article: Mapping[str, Any], received: datetime
) -> ExternalItem | None:
    heading = clean(article.get("heading"))
    try:
        published = datetime.fromtimestamp(int(article["published_time"]) / 1000, UTC)
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return None  # Without a time it cannot be told from outdated news.
    if not heading:
        return None
    url = _link(article.get("article_link"))
    return ExternalItem(
        kind=COMPANY_NEWS, key=_key(url, heading), symbol=symbol, disclosed=False, url=url,
        payload={"heading": heading, "summary": clean(article.get("summary"), MAX_SUMMARY)},
        provenance=Provenance(source="upstox-news", data_ts=published, received_ts=received),
    )  # fmt: skip


def with_shares(news: Mapping[str, list[ExternalItem]]) -> dict[str, list[ExternalItem]]:
    """Adds how many stocks each article was listed for; a round-up says little about each."""
    counts = Counter(item.key for items in news.values() for item in items)
    return {
        symbol: [
            i.model_copy(update={"payload": {**i.payload, "shared_with": counts[i.key]}})
            for i in items
        ]
        for symbol, items in news.items()
    }


# World news


def gdelt(
    web: PublicWeb, config: NewsConfig, received: datetime, last: datetime | None = None
) -> list[ExternalItem]:
    """World headlines of the listed sites since the `last` look-up, at most `gdelt_hours` back.

    GDELT publishes the articles it found as one file a minute, a few files each quarter of an
    hour. Only listed sites are kept: their number stays readable and their source is known.
    """
    end = _quarter(received - timedelta(minutes=config.gdelt_wait_minutes))
    start = received - timedelta(hours=config.gdelt_hours)
    if last is not None:
        # Two quarters again, for files that came late.
        start = max(start, last - timedelta(minutes=config.gdelt_wait_minutes + 45))
    quarter, missing = _quarter(start), 0
    out: dict[str, ExternalItem] = {}
    while quarter <= end:
        files = _gdelt_files(web, quarter)
        missing += not files
        for lines in files:
            for item in _gdelt_items(lines, config, received):
                known = out.get(item.key)
                if known is None or item.provenance.data_ts < known.provenance.data_ts:
                    out[item.key] = item
        quarter += _QUARTER
    if missing > config.gdelt_missing_quarters:
        raise WebError(f"GDELT has no files for {missing} quarters of an hour.")
    return list(out.values())


def _quarter(moment: datetime) -> datetime:
    utc = moment.astimezone(UTC)
    return utc.replace(minute=utc.minute // 15 * 15, second=0, microsecond=0)


def _gdelt_files(web: PublicWeb, quarter: datetime) -> list[tuple[datetime, str]]:
    """The files come in the first minutes; the others are tried only when those have none."""
    for minutes in (range(1, 4), (0, *range(4, 15))):
        found = []
        for minute in minutes:
            at = quarter + timedelta(minutes=minute)
            text = web.unpacked(f"{_GDELT}/{at:%Y%m%d%H%M}00.gal.json.gz")
            if text is not None:
                found.append((at, text))
        if found:
            return found
    return []


def _gdelt_items(
    file: tuple[datetime, str], config: NewsConfig, received: datetime
) -> Iterator[ExternalItem]:
    seen, text = file
    lines = [line for line in text.split("\n") if line.strip()]
    broken = 0
    for line in lines:
        try:
            # GDELT leaves some control characters in its texts.
            article = json.loads(line, strict=False)
        except ValueError:
            broken += 1
            continue
        item = _gdelt_item(article, seen, config, received)
        if item is not None:
            yield item
    if broken * 10 > len(lines):
        raise WebError("GDELT sent a file that cannot be read.")


def _gdelt_item(
    article: Any, seen: datetime, config: NewsConfig, received: datetime
) -> ExternalItem | None:
    if not isinstance(article, dict) or article.get("lang") != "en":
        return None
    url = _link(article.get("url"))
    if url is None or outlet(host_of(url), (*config.official, *config.trusted)) is None:
        return None
    heading = clean(article.get("title"))
    if not heading or not views_of(heading, config):
        return None
    try:
        published = datetime.fromisoformat(str(article.get("date")))
    except ValueError:
        published = seen
    if published.tzinfo is None:
        published = seen
    # Some sites give their local time as UTC. No article is newer than the file that lists it.
    return _world_item(heading, url, "gdelt", min(published, seen), received)


def _world_item(
    heading: str, url: str, source: str, published: datetime, received: datetime
) -> ExternalItem:
    return ExternalItem(
        kind=WORLD_NEWS, key=_key(url, heading), disclosed=source != "gdelt", url=url,
        payload={"heading": heading},
        provenance=Provenance(source=source, data_ts=published, received_ts=received),
    )  # fmt: skip


def federal_reserve(web: PublicWeb, config: NewsConfig, received: datetime) -> list[ExternalItem]:
    out = []
    for entry in parse_xml(web.text(_FED)).iter("item"):
        heading, url = clean(entry.findtext("title")), _link(entry.findtext("link"))
        try:
            published = parsedate_to_datetime((entry.findtext("pubDate") or "").strip())
        except ValueError:
            continue
        if published.tzinfo and url and heading and views_of(heading, config):
            out.append(_world_item(heading, url, "us-federal-reserve", published, received))
    return out
