"""From single articles to stories: duplicates removed, sources checked, classes assigned."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from urllib.parse import urlsplit

from falcon.contracts import ExternalItem, Provenance
from falcon.core.clock import IST, SESSION_CLOSE, SESSION_OPEN
from falcon.news.config import Duration, Impact, NewsConfig, Turn
from falcon.news.words import likeness, terms

COMPANY = "company"


def host_of(url: str | None) -> str:
    """The site of a link, or an empty text. Taken from the link itself, never from the text."""
    try:
        parts = urlsplit(url or "")
        host = (parts.hostname or "").lower()
    except ValueError:
        return ""
    # A name before "@" is a login, a known trick to make a link look like another site's.
    if parts.scheme not in ("http", "https") or parts.username is not None:
        return ""
    return host


def outlet(host: str, listed: Sequence[str]) -> str | None:
    """Which listed site this is. "reuters.com.example.org" is not reuters.com."""
    return next((site for site in listed if host == site or host.endswith("." + site)), None)


@dataclass(frozen=True)
class View:
    """What one topic makes of a headline."""

    topic: str
    turn: Turn


@dataclass(frozen=True)
class Story:
    headline: str
    url: str | None
    published: datetime  # the first time anyone carried it
    views: tuple[View, ...]
    impact: Impact
    duration: Duration
    verified: bool
    outlets: tuple[str, ...]
    copies: int
    round_up: bool
    provenance: Provenance = field(repr=False)

    @property
    def main(self) -> View:
        return next((v for v in self.views if v.turn is not Turn.NEUTRAL), self.views[0])

    @property
    def sentiment(self) -> str:
        """For Indian shares in general, or for the company itself in company news."""
        return {Turn.WORSE: "NEGATIVE", Turn.BETTER: "POSITIVE"}.get(self.main.turn, "NEUTRAL")

    @property
    def reliability(self) -> str:
        return "VERIFIED" if self.verified else "UNVERIFIED"


# Classes


def views_of(headline: str, config: NewsConfig) -> tuple[View, ...]:
    """The world topics of a headline, in the order of the config. Empty when none fits."""
    lists = config.lists
    out = []
    doubtful = _doubtful(headline, config)
    for name, topic in config.topics.items():
        if not lists[f"{name}.words"].found(headline):
            continue
        if not all(lists[f"{name}.also.{i}"].found(headline) for i in range(len(topic.also))):
            continue
        worse = lists[f"{name}.worse"].found(headline) or lists["critical"].found(headline)
        better = lists[f"{name}.better"].found(headline)
        turn = topic.usual
        if doubtful or (worse and better):
            turn = Turn.NEUTRAL
        elif worse or better:
            turn = Turn.WORSE if worse else Turn.BETTER
        out.append(View(name, turn))
    return tuple(out)


def _doubtful(headline: str, config: NewsConfig) -> bool:
    """A question or a denial says nothing certain about the direction."""
    return "?" in headline or config.lists["denial"].found(headline) is not None


def company_view(headline: str, summary: str, config: NewsConfig) -> tuple[View, Impact]:
    """The headline decides; the summary is read only when the headline has no known word."""
    for text in (headline, summary):
        hits = {
            side: next(
                (i for i in reversed(Impact) if (w := config.lists.get(f"{side}.{i}"))
                 and w.found(text)), None,
            )
            for side in ("positive", "negative")
        }  # fmt: skip
        found = [i for i in hits.values() if i]
        if not found:
            continue
        strongest = max(found, key=list(Impact).index)
        if len(found) == 2 or _doubtful(headline, config):
            return View(COMPANY, Turn.NEUTRAL), strongest
        return View(COMPANY, Turn.BETTER if hits["positive"] else Turn.WORSE), strongest
    return View(COMPANY, Turn.NEUTRAL), Impact.LOW


# Stories


def _turns(item: ExternalItem, config: NewsConfig, company: bool) -> set[Turn]:
    headline = str(item.payload.get("heading") or "")
    if company:
        summary = str(item.payload.get("summary") or "")
        return {company_view(headline, summary, config)[0].turn}
    return {v.turn for v in views_of(headline, config)}


def _opposite(a: set[Turn], b: set[Turn]) -> bool:
    return (Turn.WORSE in a and Turn.BETTER in b) or (Turn.BETTER in a and Turn.WORSE in b)


def group(
    items: Sequence[ExternalItem], config: NewsConfig, company: bool
) -> list[list[ExternalItem]]:
    """Articles about the same thing, each group oldest first.

    A headline is compared with the first of each story, so that a chain of small changes
    does not join everything. A repeat after `same_story_hours` starts a new story, and so does
    a reversal: "US lifts tariffs" is no copy of "US imposes tariffs", however alike.
    """
    window = timedelta(hours=config.same_story_hours)
    groups: list[tuple[frozenset[str], set[Turn], list[ExternalItem]]] = []
    for item in sorted(items, key=lambda i: (i.provenance.data_ts, i.key)):
        words = terms(str(item.payload.get("heading") or ""))
        if not words:
            continue
        turns = _turns(item, config, company)
        for first, before, members in groups:
            if item.provenance.data_ts - members[0].provenance.data_ts > window:
                continue
            if _opposite(turns, before):
                continue
            same_link = item.url is not None and any(m.url == item.url for m in members)
            if same_link or likeness(words, first) >= config.same_story:
                members.append(item)
                break
        else:
            groups.append((words, turns, [item]))
    return [members for _, _, members in groups]


def stories(items: Sequence[ExternalItem], config: NewsConfig, company: bool) -> list[Story]:
    out = []
    for members in group(items, config, company):
        story = _story(members, config, company)
        if story is not None:
            out.append(story)
    return out


def _story(members: Sequence[ExternalItem], config: NewsConfig, company: bool) -> Story | None:
    hosts = [host_of(m.url) for m in members]
    official = [outlet(h, config.official) for h in hosts]
    # bbc.com and bbc.co.uk are one outlet, which cannot confirm itself.
    names = {site.split(".")[0]: site for h in hosts if (site := outlet(h, config.trusted))}
    known = set(names.values())
    # The best source speaks for the story: official, then a known outlet, then the first.
    best = next((m for m, o in zip(members, official, strict=True) if o), None) or next(
        (m for m, h in zip(members, hosts, strict=True) if outlet(h, config.trusted)), members[0]
    )
    headline = str(best.payload["heading"])
    if company:
        view, impact = company_view(headline, str(best.payload.get("summary") or ""), config)
        views, duration = (view,), Duration.INTRADAY
    else:
        views = views_of(headline, config)
        if not views:
            return None
        topics = [config.topics[v.topic] for v in views]
        impact = max((t.impact for t in topics), key=list(Impact).index)
        duration = max((t.duration for t in topics), key=list(Duration).index)
    verified = any(official) or len(known) >= config.verified_outlets
    if any(v.turn is Turn.WORSE for v in views) and config.lists["critical"].found(headline):
        impact = Impact.CRITICAL
    elif len(known) >= config.raise_impact_outlets:
        impact = impact.step(1)
    if config.lists["unsure"].found(headline):
        impact = impact.step(-1)
    if not verified and list(Impact).index(impact) > list(Impact).index(Impact.MEDIUM):
        impact = Impact.MEDIUM
    if impact is Impact.LOW:
        duration = Duration.IMMEDIATE
    elif impact in (Impact.HIGH, Impact.CRITICAL):
        duration = Duration.MULTI_SESSION
    shared = max((m.payload.get("shared_with") or 1 for m in members), default=1)
    return Story(
        headline=headline, url=best.url, published=members[0].provenance.data_ts, views=views,
        impact=impact, duration=duration, verified=verified,
        outlets=tuple(sorted(known | {o for o in official if o})), copies=len(members),
        round_up=company and shared >= config.round_up_from, provenance=members[0].provenance,
    )  # fmt: skip


# Time


def _session_at_or_after(moment: datetime) -> datetime:
    """`moment` itself while the market trades, else the next opening. Holidays are not known
    here, so after one the news counts for a little less long than it could."""
    local = moment.astimezone(IST)
    if local.weekday() < 5 and local.time() < SESSION_CLOSE:
        return max(local, datetime.combine(local.date(), SESSION_OPEN, IST))
    day = local.date() + timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return datetime.combine(day, SESSION_OPEN, IST)


def valid_until(story: Story, config: NewsConfig) -> datetime:
    """News from outside trading hours starts to count when the market can first react."""
    start = _session_at_or_after(story.published)
    day, close = start.date(), time(SESSION_CLOSE.hour, SESSION_CLOSE.minute)
    if story.duration is Duration.IMMEDIATE:
        end = start + timedelta(hours=config.immediate_hours)
        return min(end, datetime.combine(day, close, IST))
    if story.duration is Duration.MULTI_SESSION:
        for _ in range(config.multi_session_days - 1):
            day += timedelta(days=1)
            while day.weekday() >= 5:
                day += timedelta(days=1)
    return datetime.combine(day, close, IST)


def freshness_weight(story: Story, as_of: datetime, config: NewsConfig) -> float:
    """1 when it comes out, falling evenly to `end_weight`, then 0: outdated news is dropped."""
    end = valid_until(story, config)
    if not story.published <= as_of <= end:
        return 0.0
    whole = (end - story.published).total_seconds()
    passed = (as_of - story.published).total_seconds() / whole if whole > 0 else 0.0
    return 1 - (1 - config.end_weight) * passed
