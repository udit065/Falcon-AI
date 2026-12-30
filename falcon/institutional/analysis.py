"""The readings behind the evidence. Each takes items that were known at the time and returns
what they say, or a `Gap` with the reason why they say nothing."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from falcon.contracts import Candle, DataStatus, ExternalItem
from falcon.core.clock import IST
from falcon.institutional.config import InstitutionalConfig
from falcon.institutional.sources import (
    HOLDERS,
    INSTITUTION_TYPES,
    INSTITUTIONS,
    OPTIONS,
)


@dataclass(frozen=True)
class Gap:
    why: str
    status: DataStatus = DataStatus.UNKNOWN


@dataclass(frozen=True)
class Reading:
    score: float
    """-1 (institutions sell) to +1 (they buy)."""
    reason: str
    metrics: dict[str, Any]
    used: tuple[ExternalItem, ...]
    radar: tuple[str, ...] = ()
    warnings: tuple[str, ...] = field(default=())


def disclosed(items: Sequence[ExternalItem]) -> list[ExternalItem]:
    """The only way into the score: an inference can never pass as a disclosure."""
    return [i for i in items if i.disclosed and i.provenance.status is DataStatus.VALID]


def missed_weekdays(day: date, today: date) -> int:
    """Weekdays after `day` and before `today`. Holidays count too, which is the safe side."""
    days = (today - day).days
    return sum((day + timedelta(days=i)).weekday() < 5 for i in range(1, days))


def _day(item: ExternalItem) -> date:
    return date.fromisoformat(item.payload["date"])


def recent(
    items: Sequence[ExternalItem], segment: str, today: date, cfg: InstitutionalConfig
) -> list[ExternalItem] | Gap:
    """One segment's days, oldest first."""
    found = sorted((i for i in items if i.payload["segment"] == segment), key=_day)
    if not found:
        return Gap("no data")
    if missed_weekdays(_day(found[-1]), today) > cfg.max_missed_weekdays:
        return Gap(f"the newest is from {_day(found[-1]):%d %b %Y}", DataStatus.STALE)
    return found


def flow(
    who: str, items: Sequence[ExternalItem], segment: str, today: date, cfg: InstitutionalConfig
) -> Reading | Gap:
    """Net buying as a share of all their trading, over the last sessions."""
    days = recent(items, segment, today, cfg)
    if isinstance(days, Gap):
        return days
    days = days[-cfg.flow_sessions :]
    # Days that were never stored would otherwise stretch the period without a word.
    absent = missed_weekdays(_day(days[0]), _day(days[-1])) + 2 - len(days)
    if len(days) < cfg.min_flow_sessions:
        return Gap(f"only {len(days)} sessions are stored")
    if absent > cfg.max_missed_weekdays:
        return Gap(f"{absent} days are missing between {_day(days[0])} and {_day(days[-1])}")
    buy = sum(i.payload["buy_crore"] for i in days)
    sell = sum(i.payload["sell_crore"] for i in days)
    net = buy - sell
    pct = net / (buy + sell) * 100
    latest = days[-1].payload["buy_crore"] - days[-1].payload["sell_crore"]
    verb = "bought" if net >= 0 else "sold"
    return Reading(
        math.tanh(pct / cfg.flow_scale_pct),
        f"{who} {verb} Rs {abs(net):,.0f} crore of shares net in {len(days)} sessions to "
        f"{_day(days[-1]):%d %b} (whole market).",
        {
            "through": _day(days[-1]).isoformat(), "sessions": len(days),
            "net_crore": round(net, 2), "net_pct_of_trading": round(pct, 2),
            "latest_net_crore": round(latest, 2),
        },
        tuple(days),
    )  # fmt: skip


def _long_pct(item: ExternalItem) -> float:
    p = item.payload
    return p["long"] / (p["long"] + p["short"]) * 100


def futures_position(
    items: Sequence[ExternalItem], segment: str, today: date, cfg: InstitutionalConfig
) -> Reading | Gap:
    """The change in the share of FII futures that are long. The level itself says little,
    because FIIs also hold futures against shares they own."""
    days = recent(items, segment, today, cfg)
    if isinstance(days, Gap):
        return days
    span = days[-cfg.position_sessions - 1 :]
    if len(span) <= cfg.position_sessions:
        return Gap(f"only {len(span)} sessions are stored")
    absent = missed_weekdays(_day(span[0]), _day(span[-1])) + 2 - len(span)
    if absent > cfg.max_missed_weekdays:
        return Gap(f"{absent} days are missing between {_day(span[0])} and {_day(span[-1])}")
    now, change = _long_pct(span[-1]), _long_pct(span[-1]) - _long_pct(span[0])
    name = "stock" if "STOCK" in segment else "index"
    return Reading(
        math.tanh(change / cfg.position_scale_points),
        f"{now:.1f}% of FII {name} futures are long, {change:+.1f} points in "
        f"{cfg.position_sessions} sessions (whole market).",
        {
            "through": _day(span[-1]).isoformat(), "long_pct": round(now, 2),
            "change_points": round(change, 2),
        },
        (span[0], span[-1]),
    )  # fmt: skip


def option_position(
    items: Sequence[ExternalItem], today: date, cfg: InstitutionalConfig
) -> dict[str, Any]:
    """Shown only. Written options may hedge anything, so they do not enter the score."""
    out = {}
    for segment in OPTIONS:
        days = recent(items, segment, today, cfg)
        if not isinstance(days, Gap):
            p = days[-1].payload
            out[segment.partition("|")[2].lower()] = {
                "through": p["date"],
                "net_calls": p["call_long"] - p["call_short"],
                "net_puts": p["put_long"] - p["put_short"],
            }
    return out


def _months(period: str) -> int:
    year, month = map(int, period.split("-"))
    return year * 12 + month


def _period_end(period: str) -> date:
    year, month = divmod(_months(period), 12)  # The month after, counted from 0.
    return date(year, month + 1, 1) - timedelta(days=1)


def _held(item: ExternalItem) -> float:
    return sum(item.payload[h] for h in INSTITUTIONS)


def ownership(
    items: Sequence[ExternalItem], today: date, cfg: InstitutionalConfig
) -> Reading | Gap:
    """FIIs, mutual funds and other DIIs together, against the quarter before."""
    if not items:
        return Gap("no data")
    quarters = sorted(items, key=lambda i: i.payload["period"])
    end = _period_end(quarters[-1].payload["period"])
    if (today - end).days > cfg.max_ownership_age_days:
        return Gap(f"the newest is from {end:%b %Y}", DataStatus.STALE)
    if len(quarters) < 2:
        return Gap("only one quarter is stored")
    for item in quarters[-2:]:
        p = item.payload
        absent = [h for h in HOLDERS if h not in p]
        if absent:
            return Gap(f"{p['period']} lacks {', '.join(absent)}")
        total = sum(p[h] for h in HOLDERS)
        if abs(total - 100) > cfg.ownership_total_tolerance:
            return Gap(f"{p['period']} adds up to {total:.1f}%", DataStatus.CONFLICTING)
    last, before = quarters[-1], quarters[-2]
    if _months(last.payload["period"]) - _months(before.payload["period"]) != 3:
        return Gap(f"no quarter before {last.payload['period']}")
    change = _held(last) - _held(before)
    if abs(change) > cfg.max_ownership_change_points:
        return Gap(
            f"a change of {change:+.1f} points is probably a merger or an error",
            DataStatus.CONFLICTING,
        )
    radar, warnings = [], []
    earlier = None
    if len(quarters) > 2 and all(h in quarters[-3].payload for h in INSTITUTIONS):
        third = quarters[-3]
        if _months(before.payload["period"]) - _months(third.payload["period"]) == 3:
            earlier = _held(before) - _held(third)
    if earlier is not None and min(change, earlier) > 0:
        radar.append("improving ownership")
    if earlier is not None and max(change, earlier) < 0:
        radar.append("falling ownership")
    promoters = last.payload["promoters"] - before.payload["promoters"]
    if promoters <= -1:
        warnings.append(f"Promoters cut their holding by {-promoters:.1f} points in the quarter.")
    return Reading(
        math.tanh(change / cfg.ownership_scale_points),
        f"Institutions held {_held(last):.1f}% at the end of {end:%b %Y}, {change:+.2f} points in "
        "the quarter.",
        {
            "period": last.payload["period"], "institutions_pct": round(_held(last), 2),
            "change_points": round(change, 2),
            "changes": {
                h: round(last.payload[h] - before.payload[h], 2)
                for h in HOLDERS
            },
            "promoters_pct": last.payload["promoters"],
        },
        (before, last), tuple(radar), tuple(warnings),
    )  # fmt: skip


def covered_since(
    notes: Sequence[ExternalItem], today: date, cfg: InstitutionalConfig
) -> date | Gap:
    """The first day of the unbroken period, up to now, that the owner's files cover."""
    periods = sorted(
        (date.fromisoformat(n.payload["through"]), date.fromisoformat(n.payload["from"]))
        for n in notes
    )
    if not periods:
        return Gap("no file was imported; Upstox does not offer them")
    through, first = periods.pop()
    if (today - through).days > cfg.max_deal_age_days:
        return Gap(f"the imported files end on {through:%d %b %Y}", DataStatus.STALE)
    for end, start in reversed(periods):
        if end >= first - timedelta(days=1):
            first = min(first, start)
    return first


def _value(item: ExternalItem) -> float:
    p = item.payload
    return p["quantity"] * p["price"] * (1 if p["side"] == "BUY" else -1)


def deals(
    items: Sequence[ExternalItem], since: date | Gap, turnover: float | None, today: date,
    cfg: InstitutionalConfig,
) -> Reading | Gap:  # fmt: skip
    """Bulk and block deals of known institutions, against a usual day's trading. Buying and
    selling by one party cancel out, so quick traders in and out do not count as buyers."""
    if isinstance(since, Gap):
        return since
    start = today - timedelta(days=cfg.deal_days)
    found = [i for i in items if start <= _day(i) <= today]
    warnings = []
    if since > start:
        warnings.append(f"Bulk and block deals are known only since {since:%d %b %Y}.")
    known = [i for i in found if i.payload["party_type"] in INSTITUTION_TYPES]
    others = len(found) - len(known)
    if others:
        warnings.append(f"{others} deal(s) by others or unnamed types are not counted.")
    if known and turnover is None:
        return Gap("the stock's usual trading is UNKNOWN, so deals cannot be weighed")
    by_day: dict[date, float] = defaultdict(float)
    for item in known:
        by_day[_day(item)] += _value(item)
    net = sum(by_day.values())
    radar = []
    if sum(v > 0 for v in by_day.values()) >= cfg.repeated_days:
        radar.append("repeated disclosed buying")
    if sum(v < 0 for v in by_day.values()) >= cfg.repeated_days:
        radar.append("repeated disclosed selling")
    if known:
        verb = "bought" if net >= 0 else "sold"
        reason = (
            f"Institutions {verb} Rs {abs(net) / 1e7:,.1f} crore net in {len(known)} disclosed "
            f"bulk or block deals over {cfg.deal_days} days."
        )
    else:
        reason = f"No bulk or block deal by an institution in {cfg.deal_days} days."
    return Reading(
        math.tanh(net / turnover / cfg.deal_scale) if known and turnover else 0.0,
        reason,
        {"net_crore": round(net / 1e7, 2), "deals": len(known), "not_counted": others},
        tuple(known), tuple(radar), tuple(warnings),
    )  # fmt: skip


def insiders(
    items: Sequence[ExternalItem], since: date | Gap, today: date, cfg: InstitutionalConfig
) -> dict[str, Any] | Gap:
    """Shown only: insiders are not institutions."""
    if isinstance(since, Gap):
        return since
    start = today - timedelta(days=cfg.deal_days)
    found = [i for i in items if start <= _day(i) <= today]
    return {
        "since": max(start, since).isoformat(), "trades": len(found),
        "net_crore": round(sum(map(_value, found)) / 1e7, 2),
    }  # fmt: skip


def pledge(items: Sequence[ExternalItem], since: date | Gap) -> dict[str, Any] | Gap:
    """Shown only, with a warning when more of the promoters' shares are pledged."""
    if isinstance(since, Gap):
        return since
    if not items:
        return {"pledged_pct": None, "change_points": None}
    days = sorted(items, key=_day)
    last = days[-1].payload["pledged_pct"]
    change = round(last - days[-2].payload["pledged_pct"], 2) if len(days) > 1 else None
    return {
        "through": days[-1].payload["date"], "pledged_pct": last, "change_points": change,
    }  # fmt: skip


def usual_turnover(bars: Sequence[Candle], cfg: InstitutionalConfig) -> float | None:
    """Rupees traded on a usual day."""
    values = sorted(b.close * b.volume for b in bars[-cfg.turnover_sessions :])
    if len(values) < cfg.turnover_sessions or not values[len(values) // 2]:
        return None
    return values[len(values) // 2]


def footprint(
    bars: Sequence[Candle], today: date, cfg: InstitutionalConfig
) -> dict[str, Any] | Gap:
    """What price and volume suggest (Chaikin money flow): closes near the day's high on heavy
    volume look like accumulation. Nobody disclosed it, and it cannot tell who traded."""
    bars = bars[-cfg.money_flow_sessions :]
    if len(bars) < cfg.money_flow_sessions:
        return Gap(f"only {len(bars)} daily candles")
    last = bars[-1].start.astimezone(IST).date()
    if missed_weekdays(last, today) > cfg.max_missed_weekdays:
        return Gap(f"the newest daily candle is from {last:%d %b %Y}", DataStatus.STALE)
    volume = sum(b.volume for b in bars)
    if not volume:
        return Gap("no volume")
    money = sum(
        (2 * b.close - b.high - b.low) / (b.high - b.low) * b.volume for b in bars if b.high > b.low
    )
    value = money / volume
    label = "no clear sign"
    if abs(value) >= cfg.money_flow_limit:
        label = "accumulation" if value > 0 else "distribution"
    return {
        "label": label, "money_flow": round(value, 3), "sessions": len(bars),
        "through": last.isoformat(), "method": "Chaikin money flow",
    }  # fmt: skip
