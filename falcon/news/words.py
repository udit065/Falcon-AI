"""Cleans untrusted text and matches it against word lists. Nothing here interprets the text."""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Sequence

MAX_HEADING = 300
MAX_SUMMARY = 600
_TAG = re.compile(r"<[^<>]{0,500}>")
_GAP = r"(?:\W+\w+){0,5}?\W+"
_STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or says said that the this to "
    "was were will with after over amid new".split()
)


def clean(text: object, limit: int = MAX_HEADING) -> str:
    """One line of plain text: no HTML, no control or invisible characters, not too long."""
    if not isinstance(text, str):
        return ""
    # Entities first, so that an escaped tag is removed as well.
    plain = _TAG.sub(" ", html.unescape(text[: limit * 10]))
    plain = "".join(
        " " if unicodedata.category(c) in ("Cc", "Zl", "Zp") else c
        for c in plain if unicodedata.category(c) not in ("Cf", "Cs", "Co", "Cn")
    )  # fmt: skip
    plain = " ".join(unicodedata.normalize("NFKC", plain).split())
    return plain if len(plain) <= limit else plain[: limit - 1].rstrip() + "…"


def untokenized(title: str) -> str:
    """GDELT puts spaces around marks: "U . S . - China talks" becomes "U.S.-China talks"."""
    title = re.sub(r"\b([A-Z]) \. (?=[A-Z] ?\.)", r"\1.", title)
    title = re.sub(r"\b([A-Z]\.[A-Z]) \.", r"\1.", title)
    title = re.sub(r"\b([Dd]e) - (?=\w)", r"\1-", title)
    return re.sub(r" ([,.;:?!%’'])", r"\1", title)


def _word(text: str) -> str:
    free = text.endswith("*")
    return re.escape(text.rstrip("*")) + (r"\w*" if free else "")


def _token(token: str) -> str:
    group = re.fullmatch(r"\(([^()]+)\)(\*?)", token)
    if not group:
        return _word(token)
    return "(?:" + "|".join(_word(w + group[2]) for w in group[1].split("|")) + ")"


def _pattern(phrase: str) -> str:
    out = ""
    joint = ""
    for token in phrase.split():
        if token == "..":
            joint = _GAP
            continue
        out += (joint if out else "") + _token(token)
        joint = r"[\s-]+"
    if not out:
        raise ValueError(f"The phrase {phrase!r} is empty.")
    # "De-escalation" is not an escalation.
    body = rf"(?<!\w)(?<!\bde-){out}(?!\w)"
    # Capitals only: "US" must not match "us".
    return body if phrase.isupper() else f"(?i:{body})"


class Words:
    def __init__(self, phrases: Sequence[str]) -> None:
        self._regex = re.compile("|".join(map(_pattern, phrases))) if phrases else None

    def found(self, text: str) -> str | None:
        """The first match as it stands in the text, or None."""
        match = self._regex.search(text) if self._regex else None
        return match.group() if match else None


def terms(headline: str) -> frozenset[str]:
    """The words that tell one headline from another."""
    words = re.findall(r"\w+", headline.lower())
    return frozenset(w for w in words if w not in _STOP and (len(w) > 1 or w.isdigit()))


def likeness(a: frozenset[str], b: frozenset[str]) -> float:
    """Shared words as a part of all words of both."""
    return len(a & b) / len(a | b) if a and b else 0.0
