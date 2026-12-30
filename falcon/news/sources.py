"""Downloads news as external items. Every text from outside is cleaned first and stays data.

- Company news comes from Upstox, asked for by stock. The other categories of that address read
  the account's positions and holdings, so they are not used.
- World news comes from GDELT, which lists articles of news sites worldwide, and from the US
  Federal Reserve's own press releases.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol
from urllib.parse import urlsplit

from falcon.contracts import ExternalItem, Provenance
from falcon.global_markets.web import PublicWeb, WebError, parse_xml
from falcon.news.config import NewsConfig
from falcon.news.stories import host_of, views_of
from falcon.news.words import MAX_SUMMARY, clean, untokenized

COMPANY_NEWS = "news"
WORLD_NEWS = "world_news"
STOCKS_A_REQUEST = 30

_UPSTOX = "/v2/news"
_GDELT = "https://api.gdeltproject.org/api/v2/doc/doc"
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


def gdelt(web: PublicWeb, config: NewsConfig, received: datetime) -> list[ExternalItem]:
    """Articles that fit a topic. All searches must succeed, or the look-up was incomplete."""
    out: dict[str, ExternalItem] = {}
    for query in config.gdelt_queries:
        text = web.text(
            _GDELT,
            {
                "query": f"{query} sourcelang:english", "mode": "artlist", "format": "json",
                "timespan": config.gdelt_timespan, "maxrecords": str(config.gdelt_records),
                "sort": "hybridrel",
            },
            every=config.gdelt_seconds_between,
        )  # fmt: skip
        try:
            # GDELT leaves some control characters in its texts, and reports errors as plain text.
            body = json.loads(text, strict=False)
        except ValueError as error:
            raise WebError(f"GDELT did not send JSON: {clean(text, 100)}") from error
        articles = body.get("articles", []) if isinstance(body, dict) else None
        if not isinstance(articles, list):
            raise WebError("GDELT sent an unexpected shape.")
        for article in articles:
            item = _gdelt_item(article, config, received)
            if item is not None:
                known = out.get(item.key)
                if known is None or item.provenance.data_ts < known.provenance.data_ts:
                    out[item.key] = item
    return list(out.values())


def _gdelt_item(article: Any, config: NewsConfig, received: datetime) -> ExternalItem | None:
    if not isinstance(article, dict):
        return None
    heading, url = untokenized(clean(article.get("title"))), _link(article.get("url"))
    try:
        seen = datetime.strptime(str(article.get("seendate")), "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
    except ValueError:
        return None
    if not heading or url is None or not views_of(heading, config):
        return None
    return _world_item(heading, url, "gdelt", seen, received)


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
