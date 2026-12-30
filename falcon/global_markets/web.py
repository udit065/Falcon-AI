"""Reads the few public sites that pieces 13 and 14 use. Nothing secret is ever sent.

Everything that comes back is untrusted: it is size-limited here and parsed as data only.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
import zlib
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

import httpx

# Sites whose terms allow this use. The reasons are in docs/DATA_SOURCES.md.
ALLOWED_HOSTS = frozenset(
    {
        "home.treasury.gov", "markets.newyorkfed.org", "api.bls.gov", "data-api.ecb.europa.eu",
        "www.federalreserve.gov", "data.gdeltproject.org",
    }
)  # fmt: skip
MAX_BYTES = 5_000_000
MAX_UNPACKED = 60_000_000
# A site that says "too many requests" is left alone for longer than one that merely failed.
BUSY_SECONDS = 60.0


class WebError(RuntimeError):
    """The site did not give a usable answer."""


class PublicWeb:
    def __init__(
        self,
        timeout: float = 20,
        *,
        attempts: int = 3,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._attempts = attempts
        self._sleep = sleep
        self._monotonic = monotonic
        self._last: dict[str, float] = {}
        self._http = httpx.Client(
            timeout=timeout, follow_redirects=False, transport=transport,
            headers={"User-Agent": "falcon-ai"},
        )  # fmt: skip

    def close(self) -> None:
        self._http.close()

    def text(self, url: str, params: Mapping[str, str] | None = None, every: float = 0) -> str:
        """`every` is the least number of seconds between two requests to that site."""
        body = self._get(url, params, every)
        assert body is not None
        return body.decode("utf-8-sig", errors="replace")

    def unpacked(self, url: str) -> str | None:
        """A gzip file as text, or None when the site has no such file."""
        body = self._get(url, None, 0, may_be_missing=True)
        if body is None:
            return None
        reader = zlib.decompressobj(zlib.MAX_WBITS | 16)
        try:
            plain = reader.decompress(body, MAX_UNPACKED)
        except zlib.error as error:
            raise WebError(f"{urlsplit(url).netloc}: the file cannot be unpacked.") from error
        if reader.unconsumed_tail or not reader.eof:
            raise WebError(f"{urlsplit(url).netloc}: the file is too large or cut off.")
        return plain.decode("utf-8-sig", errors="replace")

    def _get(
        self, url: str, params: Mapping[str, str] | None, every: float, may_be_missing: bool = False
    ) -> bytes | None:
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.netloc not in ALLOWED_HOSTS:
            raise WebError(f"{parts.netloc} is not on the list of allowed sites.")
        host, problem, wait = parts.netloc, "", 0.0
        for attempt in range(self._attempts):
            if attempt:
                self._sleep(wait or 5.0 * 2**attempt)
            if every and host in self._last:
                self._sleep(max(0.0, self._last[host] + every - self._monotonic()))
            self._last[host] = self._monotonic()
            wait = 0.0
            try:
                with self._http.stream("GET", url, params=params) as response:
                    if response.status_code == 200:
                        return self._body(host, response)
                    if response.status_code == 404 and may_be_missing:
                        return None
                    problem = f"HTTP {response.status_code}"
            except httpx.ProxyError as error:
                raise WebError(f"{host}: the network refused the connection.") from error
            except httpx.RequestError as error:
                problem = type(error).__name__
                continue
            if response.status_code == 429:
                wait = BUSY_SECONDS
            elif response.status_code < 500:
                break
        raise WebError(f"{host}: {problem}.")

    @staticmethod
    def _body(host: str, response: httpx.Response) -> bytes:
        body = bytearray()
        for chunk in response.iter_bytes():
            body += chunk
            if len(body) > MAX_BYTES:
                raise WebError(f"{host}: the answer is too large.")
        return bytes(body)


def parse_xml(text: str) -> ET.Element:
    """Refuses documents that define entities, which can blow up or read local files."""
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise WebError("The XML has a document type, which is not accepted.")
    try:
        return ET.fromstring(text)
    except ET.ParseError as error:
        raise WebError("The XML cannot be read.") from error


def dig(data: Any, *path: str | int) -> Any:
    """`data[a][b]...`, with a WebError instead of a crash when the shape is different."""
    try:
        for step in path:
            data = data[step]
    except (KeyError, IndexError, TypeError) as error:
        raise WebError("The answer has an unexpected shape.") from error
    return data
