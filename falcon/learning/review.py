"""What the closed paper trades teach, and what they do not.

- Below `min_trades` trades or `min_weeks` weeks the report shows numbers and concludes nothing.
- A group (a stock, a regime, ...) is compared with all other trades, only when both have
  enough trades and weeks. The more groups are compared, the clearer a difference must be,
  because one of many looks special by luck.
- A suggestion names something to test. Nothing here can change a rule, a limit, a weight or a
  model, and what was found in these trades still has to hold on other days.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import datetime
from enum import StrEnum
from statistics import mean

from pydantic import AwareDatetime, BaseModel

from falcon.core.clock import IST
from falcon.learning.config import LearningConfig
from falcon.learning.stats import Range, average, difference
from falcon.learning.trades import Lesson, Signals
from falcon.management import Reason
from falcon.paper.journal import Summary, summary


class Verdict(StrEnum):
    TOO_FEW = "NOT ENOUGH TRADES"
    UNCLEAR = "NO CLEAR DIFFERENCE"
    BETTER = "BETTER THAN THE REST"
    WORSE = "WORSE THAN THE REST"


class Group(BaseModel):
    name: str
    trades: int
    win_rate: float
    false_rate: float
    average_r: float
    net: float
    against_rest: Range | None = None  # R a trade, compared with all other trades
    own: Range | None = None  # R a trade
    verdict: Verdict = Verdict.TOO_FEW


class Profile(BaseModel):
    """What winning or losing trades looked like, on average."""

    trades: int
    r: float | None = None
    peak_r: float | None = None
    days_held: float | None = None
    score: float | None = None
    reached_target1: float | None = None  # share


class ExitQuality(BaseModel):
    reason: str
    trades: int
    average_r: float
    peak_r: float
    followed: int  # trades whose option prices of the next trading day are stored
    held_on_r: Range | None = None  # what one more day would have added
    missed_target1: tuple[int, int] = (0, 0)  # reached it after the exit, of how many known
    too_early: bool = False


class Fading(BaseModel):
    recent: int
    earlier: int
    recent_r: float | None = None
    earlier_r: float | None = None
    change: Range | None = None
    verdict: Verdict = Verdict.TOO_FEW


class ModelCheck(BaseModel):
    """Whether the chance of reaching target 1 was right, for the newest model used."""

    model_id: str
    trades: int
    predicted: float
    happened: float
    gap: Range | None = None
    off: bool = False


class Suggestion(BaseModel):
    subject: str
    finding: str
    test: str


class Report(BaseModel):
    at: AwareDatetime
    trades: int
    set_aside: int
    weeks: int
    enough: bool
    against: list[str]  # why nothing can be concluded yet
    summary: Summary
    overall: Range | None
    winners: Profile
    losers: Profile
    false_signals: int
    signals: dict[str, int]
    groups: dict[str, list[Group]]
    exits: list[ExitQuality]
    fading: Fading
    model: ModelCheck | None
    suggestions: list[Suggestion]


SIDE, STOCK, REGIME = "Side", "Stock", "Market regime"
SUPPORT, SCORE = "Evidence that supported the trade", "Score"
UNKNOWN = "UNKNOWN"


def review(
    found: Sequence[Lesson], signals: Signals, now: datetime, cfg: LearningConfig
) -> Report:
    used = [x for x in found if x.usable]
    weeks = len({x.week for x in used})
    against = []
    if len(used) < cfg.min_trades:
        against.append(f"{len(used)} closed trades; {cfg.min_trades} needed.")
    if weeks < cfg.min_weeks:
        against.append(f"Trades from {weeks} separate weeks; {cfg.min_weeks} needed.")
    enough = not against
    tail = (1 - cfg.confidence) / 2
    groups = _groups(used, cfg, enough)
    exits = _exits(used, cfg, enough)
    fading = _fading(used, now, cfg, enough)
    model = _model(used, cfg, enough)
    overall = _average(used, _r, tail) if enough else None
    report = Report(
        at=now, trades=len(used), set_aside=len(found) - len(used), weeks=weeks, enough=enough,
        against=against, summary=summary([x.trade for x in used]), overall=overall,
        winners=_profile([x for x in used if x.won]),
        losers=_profile([x for x in used if not x.won]),
        false_signals=sum(x.false_signal for x in used), signals=signals.outcomes,
        groups=groups, exits=exits, fading=fading, model=model, suggestions=[],
    )  # fmt: skip
    if enough:
        report.suggestions = _suggest(report)
    return report


def _r(x: Lesson) -> float:
    return x.trade.r


def _average(
    trades: Sequence[Lesson], value: Callable[[Lesson], float], tail: float
) -> Range | None:
    return average([value(x) for x in trades], [x.week for x in trades], tail) if trades else None


def _solid(trades: Sequence[Lesson], cfg: LearningConfig) -> bool:
    return len(trades) >= cfg.min_group_trades and len({x.week for x in trades}) >= cfg.min_weeks


def _band(score: float, width: int) -> str:
    low = min(int(score // width) * width, 100 - width)
    return f"{low} to {low + width}"


def _groups(
    used: Sequence[Lesson], cfg: LearningConfig, enough: bool
) -> dict[str, list[Group]]:
    """Each table with its groups. A comparison leaves out trades for which it is unknown
    whether they belong to the group."""
    tables: dict[str, dict[str, tuple[list[Lesson], list[Lesson]]]] = {}

    def table(title: str, labels: Callable[[Lesson], Sequence[str]]) -> None:
        inside = defaultdict(list)
        for x in used:
            for label in labels(x) or (UNKNOWN,):
                inside[label].append(x)
        known = [x for x in used if labels(x)]
        tables[title] = {
            name: (own, [x for x in known if name not in labels(x)])
            for name, own in sorted(inside.items())
        }

    table(SIDE, lambda x: (f"BUY {x.trade.option_type}",))
    table(REGIME, lambda x: x.regime)
    table(SCORE, lambda x: () if x.score is None else (_band(x.score, cfg.score_band),))
    components = sorted({c for x in used for c in x.supported})
    tables[SUPPORT] = {
        c.value: (
            [x for x in used if x.supported.get(c) is True],
            [x for x in used if x.supported.get(c) is False],
        )
        for c in components
    }
    table(STOCK, lambda x: (x.trade.symbol,))

    pairs = [
        (own, rest) for rows in tables.values() for name, (own, rest) in rows.items()
        if name != UNKNOWN and _solid(own, cfg) and _solid(rest, cfg)
    ]  # fmt: skip
    tail = (1 - cfg.confidence) / 2 / max(1, len(pairs))
    out = {}
    for title, rows in tables.items():
        out[title] = [
            _group(name, own, rest, cfg, tail, enough and name != UNKNOWN)
            for name, (own, rest) in rows.items()
            if own
        ]
        if title == STOCK:
            out[title].sort(key=lambda g: (-g.trades, g.name))
    return out


def _group(
    name: str, own: Sequence[Lesson], rest: Sequence[Lesson], cfg: LearningConfig, tail: float,
    compare: bool,
) -> Group:  # fmt: skip
    group = Group(
        name=name, trades=len(own), win_rate=mean(x.won for x in own),
        false_rate=mean(x.false_signal for x in own), average_r=mean(_r(x) for x in own),
        net=sum(x.trade.net for x in own),
    )  # fmt: skip
    if compare and _solid(own, cfg) and _solid(rest, cfg):
        group.own = _average(own, _r, tail)
        group.against_rest, group.verdict = _compare(own, rest, tail)
    return group


def _compare(
    own: Sequence[Lesson], rest: Sequence[Lesson], tail: float
) -> tuple[Range | None, Verdict]:
    both = [*own, *rest]
    inside = [True] * len(own) + [False] * len(rest)
    gap = difference([_r(x) for x in both], inside, [x.week for x in both], tail)
    if gap is None:
        return None, Verdict.TOO_FEW
    return gap, (
        Verdict.BETTER if gap.low > 0 else Verdict.WORSE if gap.high < 0 else Verdict.UNCLEAR
    )


def _profile(trades: Sequence[Lesson]) -> Profile:
    if not trades:
        return Profile(trades=0)
    scores = [x.score for x in trades if x.score is not None]
    held = [(x.trade.closed_at - x.trade.opened_at).total_seconds() / 86400 for x in trades]
    return Profile(
        trades=len(trades), r=mean(map(_r, trades)), peak_r=mean(x.peak_r for x in trades),
        days_held=mean(held), score=mean(scores) if scores else None,
        reached_target1=mean(x.targets_hit > 0 for x in trades),
    )  # fmt: skip


def _exits(used: Sequence[Lesson], cfg: LearningConfig, enough: bool) -> list[ExitQuality]:
    by_reason = defaultdict(list)
    for x in used:
        by_reason[x.exit].append(x)
    known = {k: [x for x in v if x.after.held_on_r is not None] for k, v in by_reason.items()}
    tested = sum(_solid(v, cfg) for v in known.values())
    tail = (1 - cfg.confidence) / 2 / max(1, tested)
    out = []
    for reason, trades in sorted(by_reason.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        followed = known[reason]
        seen = [x.after.reached_target1 for x in trades if x.after.reached_target1 is not None]
        more = None
        if enough and _solid(followed, cfg):
            more = _average(followed, lambda x: x.after.held_on_r or 0.0, tail)
        out.append(
            ExitQuality(
                reason=reason, trades=len(trades), average_r=mean(map(_r, trades)),
                peak_r=mean(x.peak_r for x in trades), followed=len(followed), held_on_r=more,
                missed_target1=(sum(seen), len(seen)), too_early=more is not None and more.low > 0,
            )
        )  # fmt: skip
    return out


def _fading(
    used: Sequence[Lesson], now: datetime, cfg: LearningConfig, enough: bool
) -> Fading:
    """The last weeks of the calendar, so that a quiet time is not hidden by older trades."""
    this_week = (now.astimezone(IST).date().toordinal() - 1) // 7
    recent = [x for x in used if x.week > this_week - cfg.recent_weeks]
    earlier = [x for x in used if x.week <= this_week - cfg.recent_weeks]
    out = Fading(
        recent=len(recent), earlier=len(earlier),
        recent_r=mean(map(_r, recent)) if recent else None,
        earlier_r=mean(map(_r, earlier)) if earlier else None,
    )  # fmt: skip
    if enough and _solid(recent, cfg) and _solid(earlier, cfg):
        out.change, out.verdict = _compare(recent, earlier, (1 - cfg.confidence) / 2)
    return out


def _model(used: Sequence[Lesson], cfg: LearningConfig, enough: bool) -> ModelCheck | None:
    judged = [x for x in used if x.probability and x.probability.calibrated]
    if not judged:
        return None
    newest = max(judged, key=lambda x: x.trade.opened_at).probability.model_id
    own = [x for x in judged if x.probability.model_id == newest]
    check = ModelCheck(
        model_id=newest or "without a name", trades=len(own),
        predicted=mean(x.probability.target1 for x in own),
        happened=mean(x.targets_hit > 0 for x in own),
    )  # fmt: skip
    if enough and _solid(own, cfg):
        check.gap = _average(
            own, lambda x: (x.targets_hit > 0) - x.probability.target1, (1 - cfg.confidence) / 2
        )
        check.off = check.gap is not None and (check.gap.low > 0 or check.gap.high < 0)
    return check


# Suggestions

_BACKTEST = (
    "Test it with `python -m falcon.backtest run` on days outside these trades. Change it only "
    "if that agrees and you approve."
)
_MORE_PAPER = (
    "Backtests do not have this exit, so they cannot test it. See whether it holds in the next "
    "paper trades before you decide."
)
_NOT_IN_BACKTESTS = (Reason.MOMENTUM, Reason.INVALID, Reason.EVIDENCE)
_EXIT_SETTINGS = {
    Reason.STOP: "a wider stop (the backtest's wide_stop)",
    Reason.BREAKEVEN: "a later breakeven stop (breakeven_r)",
    Reason.TRAILING: "a looser trailing stop (trail_r)",
    Reason.TARGET_1: "selling later (the backtest's sell_late)",
    Reason.TARGET_2: "selling later (the backtest's sell_late)",
    Reason.TARGET_3: "a further third target (target_ranges)",
    Reason.TIME: "a longer holding time (the backtest's longer_hold)",
    Reason.IV: "a larger allowed fall in IV (max_iv_drop_pct)",
    Reason.THETA: "a larger allowed time decay (max_daily_theta_pct)",
    Reason.MOMENTUM: "a stricter momentum exit (exhaustion_strength)",
    Reason.INVALID: "a stricter setup exit (invalidation_strength)",
    Reason.EVIDENCE: "a stricter evidence exit (exit_min_lead)",
}


def _span(r: Range) -> str:
    return f"{r.mean:+.2f}R (between {r.low:+.2f} and {r.high:+.2f})"


def _suggest(report: Report) -> list[Suggestion]:
    out = []
    whole = report.overall
    if whole and whole.high < 0:
        out.append(
            Suggestion(
                subject="All trades",
                finding=f"They lose money after charges: {_span(whole)} each.",
                test="Consider the emergency stop (`python -m falcon.pipeline halt \"why\"`) until "
                "backtests show why. That is your decision.",
            )
        )  # fmt: skip
    if report.fading.verdict is Verdict.WORSE:
        out.append(
            Suggestion(
                subject="The strategy is fading",
                finding=f"Trades of the last weeks differ from earlier ones by "
                f"{_span(report.fading.change)} each.",
                test="Run the backtest again up to today and compare. Consider the emergency stop "
                "(`python -m falcon.pipeline halt \"why\"`) meanwhile. That is your decision.",
            )
        )  # fmt: skip
    for title, groups in report.groups.items():
        for g in groups:
            text = _group_idea(title, g)
            if text:
                finding = f"{g.trades} trades, {_span(g.against_rest)} each against the rest."
                out.append(
                    Suggestion(subject=f"{title}: {g.name}", finding=finding,
                               test=f"{text} {_BACKTEST}")
                )  # fmt: skip
    for e in report.exits:
        idea = _EXIT_SETTINGS.get(e.reason)
        if e.too_early and idea:
            out.append(
                Suggestion(
                    subject=f"Exit: {e.reason}",
                    finding=f"{e.followed} trades: one more day would have added "
                    f"{_span(e.held_on_r)} each.",
                    test=f"Idea: {idea}. "
                    f"{_MORE_PAPER if e.reason in _NOT_IN_BACKTESTS else _BACKTEST}",
                )
            )  # fmt: skip
    if report.model and report.model.off:
        m = report.model
        out.append(
            Suggestion(
                subject=f"Probability model {m.model_id}",
                finding=f"It expected target 1 in {m.predicted:.0%} of {m.trades} trades; it was "
                f"reached in {m.happened:.0%}.",
                test="Withdraw it (`python -m falcon.ai withdraw MODEL`) or train a new one. A "
                "new model is used only after it is validated on later days and you approve it.",
            )
        )  # fmt: skip
    return out


def _group_idea(title: str, g: Group) -> str | None:
    if title == SUPPORT and g.verdict is Verdict.BETTER:
        return "Idea: a higher weight for this evidence."
    if g.verdict is not Verdict.WORSE:
        return None
    if title == SUPPORT:
        return "Idea: a lower weight for this evidence."
    if g.own is None or g.own.high >= 0:
        return None  # Worse than the rest, but not shown to lose money.
    if title == SCORE:
        return "Idea: a higher minimum score for a BUY (min_buy_score)."
    return "Idea: leaving these trades out."
