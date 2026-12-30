"""The company events of Module 12, and how a headline is recognised as one."""

from __future__ import annotations

import re
from enum import StrEnum


class EventType(StrEnum):
    BOARD_MEETING = "board_meeting"
    RESULTS = "results"
    ORDER_WIN = "order_win"
    ORDER_CANCELLATION = "order_cancellation"
    MERGER = "merger"
    ACQUISITION = "acquisition"
    DEMERGER = "demerger"
    DIVIDEND = "dividend"
    SPLIT = "split"
    BONUS = "bonus"
    RIGHTS = "rights"
    PROMOTER_CHANGE = "promoter_change"
    REGULATORY = "regulatory"
    LEGAL = "legal"
    OTHER = "other"

    @property
    def label(self) -> str:
        return self.value.replace("_", " ")


# What a type usually means for the stock: +1 good, -1 bad. The others need a judgement.
USUAL = {EventType.ORDER_WIN: 1, EventType.ORDER_CANCELLATION: -1}

_NOT_A_FACT = re.compile(
    r"\?|\b(may|might|could|likely|plans?|planning|considers?|in talks|reportedly|rumou?rs?"
    r"|den(y|ies|ied)|expected|expects|seeks?|eyes|stocks to (watch|buy)|not"
    r"|(zero|no|nil) observations)\b", re.I,
)  # fmt: skip
_REGULATOR = (
    r"(sebi|rbi|us ?fda|fda|cci|irdai|trai|dgca|cbi|enforcement directorate|income[- ]tax"
    r"|gst|regulator|competition commission|drug controller|customs)"
)
_ORDER = r"(orders?|contracts?|letters? of (award|intent)|loa)"
_RULES: tuple[tuple[EventType, int, str], ...] = (
    # The first rule that fits wins, so bad news about an order comes before good news.
    (EventType.ORDER_CANCELLATION, -1,
     rf"\b{_ORDER}\b.*\b(cancel\w*|terminat\w*|scrap(ped|s)?)\b"
     rf"|\b(cancel\w*|terminat\w*|scrap(ped|s)?|loses?|lost)\b.*\b{_ORDER}\b"),
    (EventType.REGULATORY, -1,
     rf"\b{_REGULATOR}\b.*\b(penalt(y|ies)|fines?|fined|bans?|banned|bars|barred|raids?|searches"
     r"|warning letter|show[- ]cause|import alert|form 483|observations|demand|notice)\b"
     rf"|\b(penalt(y|ies)|fined|raids?|warning letter|show[- ]cause|import alert|form 483)\b.*"
     rf"\b{_REGULATOR}\b"),
    (EventType.REGULATORY, 1,
     rf"\b{_REGULATOR}\b.*\b(approv(al|es|ed)|nod|clears|cleared|clearance)\b"
     rf"|\b(approval|nod|clearance)\b.*\b{_REGULATOR}\b"),
    (EventType.PROMOTER_CHANGE, -1,
     r"\bpromoters?\b.*\b(sells?|sold|offloads?|offloaded|pares?|trims?|cuts?|pledges?|pledged)\b"),
    (EventType.PROMOTER_CHANGE, 1,
     r"\bpromoters?\b.*\b(buys?|bought|raises?|raised|increases?|increased|hikes?|hiked)\b"),
    (EventType.DEMERGER, 0, r"\bdemerge\w*\b|\bspin[- ]?offs?\b"),
    (EventType.MERGER, 0, r"\bmerge(r|rs|s|d)?\b|\bamalgamation\b"),
    (EventType.ACQUISITION, 0, r"\bacqui(re|res|red|ring|sition|sitions)\b|\btakeover\b"),
    (EventType.LEGAL, 0,
     r"\b(lawsuits?|sues|sued|court|tribunal|nclt|nclat|arbitration|insolvency)\b"),
    (EventType.ORDER_WIN, 1,
     rf"\b(bags?|bagged|wins?|won|secures?|secured|receives?|received|gets|awarded)\b.*\b{_ORDER}\b"),
)  # fmt: skip
_COMPILED = tuple((kind, sign, re.compile(rule, re.I)) for kind, sign, rule in _RULES)


def classify(heading: str) -> tuple[EventType, int] | None:
    """The type and direction of a headline, or None when it is not clearly such an event.

    Rumours, plans, questions and denials are left out. This reads words, not meaning, so the
    result is never more than an unverified hint that the price has to confirm.
    """
    if _NOT_A_FACT.search(heading):
        return None
    for kind, sign, rule in _COMPILED:
        if rule.search(heading):
            return kind, sign
    return None
