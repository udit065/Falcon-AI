"""The learning report as plain text."""

from __future__ import annotations

from falcon.core.clock import IST
from falcon.learning.review import STOCK, UNKNOWN, Fading, Profile, Report, Verdict
from falcon.risk import rupees

_STOCKS_SHOWN = 15


def _share(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def _r(value: float | None) -> str:
    return "-" if value is None else f"{value:+.2f}"


def render(report: Report) -> str:
    s = report.summary
    out = [f"LEARNING FROM PAPER TRADES, {report.at.astimezone(IST):%d %b %Y %H:%M} IST", ""]
    if report.enough:
        out.append(f"Built on {report.trades} closed trades from {report.weeks} weeks.")
    else:
        out.append("NOT ENOUGH TRADES YET: nothing can be concluded.")
        out += [f"  {why}" for why in report.against]
        if report.trades:
            out.append("The numbers below only describe these few trades. They may be luck.")
    if report.set_aside:
        out.append(f"{report.set_aside} trades that a corporate action ended are left out.")
    if report.signals:
        counts = ", ".join(f"{n} {name.lower()}" for name, n in report.signals.items())
        out.append(f"BUY signals so far: {counts}.")
    if not report.trades:
        return "\n".join(out)

    out += [
        "", "ALL TRADES, after charges",
        f"  Result {rupees(s.net)}, of which charges {rupees(s.costs)}. "
        f"Won {_share(s.win_rate)}, average {_r(s.average_r)}R a trade.",
    ]  # fmt: skip
    if report.overall:
        o = report.overall
        says = (
            "above zero" if o.low > 0 else "below zero" if o.high < 0 else "not clearly above zero"
        )
        out.append(f"  The true average is likely {o.low:+.2f}R to {o.high:+.2f}R: {says}.")
    out.append(
        f"  False signals (lost without reaching target 1): {report.false_signals} of "
        f"{report.trades}."
    )
    out += ["", f"WINNERS AND LOSERS {'Trades':>12} {'Result R':>9} {'Best R':>7} {'Days':>5} "
            f"{'Score':>6} {'Target 1':>9}"]  # fmt: skip
    out += [_profile("Winning", report.winners), _profile("Losing", report.losers)]

    for title, groups in report.groups.items():
        if not groups:
            continue
        out += ["", f"{title.upper():<34} {'Trades':>6} {'Won':>5} {'False':>6} {'Avg R':>6}"]
        shown = groups[:_STOCKS_SHOWN] if title == STOCK else groups
        for g in shown:
            alone = g.trades == report.trades or g.name == UNKNOWN  # Nothing to compare with.
            verdict = f"  {g.verdict}" if report.enough and not alone else ""
            out.append(
                f"  {g.name:<32} {g.trades:>6} {_share(g.win_rate):>5} {_share(g.false_rate):>6} "
                f"{_r(g.average_r):>6}{verdict}"
            )
        if len(shown) < len(groups):
            out.append(f"  and {len(groups) - len(shown)} more stocks with fewer trades")

    out += ["", f"{'EXITS':<34} {'Trades':>6} {'Avg R':>6} {'Best R':>7}  One more day (R)"]
    for e in report.exits:
        if e.held_on_r:
            more = f"{e.held_on_r.low:+.2f} to {e.held_on_r.high:+.2f}"
            more += "  SOLD TOO EARLY" if e.too_early else "  no clear gain"
        else:
            more = f"known for {e.followed}, too few" if e.followed else "UNKNOWN"
        hit, known = e.missed_target1
        if known:
            more += f"; target 1 came after the exit in {hit} of {known}"
        out.append(f"  {e.reason:<32} {e.trades:>6} {_r(e.average_r):>6} {_r(e.peak_r):>7}  {more}")

    out += ["", "IS IT GETTING WORSE?", f"  {_fading(report.fading)}"]
    if report.model:
        m = report.model
        says = "too few trades to judge" if m.gap is None else "OFF" if m.off else "no clear error"
        out += [
            "", "PROBABILITY MODEL",
            f"  {m.model_id}: expected target 1 in {m.predicted:.0%}, happened in "
            f"{m.happened:.0%} of {m.trades} trades: {says}.",
        ]  # fmt: skip

    if report.enough:
        out += ["", "SUGGESTIONS (nothing was changed; each is an idea to test, not a proof)"]
        for i, x in enumerate(report.suggestions, 1):
            out += [f"  {i}. {x.subject}. {x.finding}", f"     {x.test}"]
        if not report.suggestions:
            out.append("  None. No difference is clear enough to act on.")
    return "\n".join(out)


def _profile(name: str, p: Profile) -> str:
    days = "-" if p.days_held is None else f"{p.days_held:.1f}"
    score = "-" if p.score is None else f"{p.score:.0f}"
    return (
        f"  {name:<16} {p.trades:>12} {_r(p.r):>9} {_r(p.peak_r):>7} {days:>5} {score:>6} "
        f"{_share(p.reached_target1):>9}"
    )


def _fading(f: Fading) -> str:
    counts = f"Recent weeks {_r(f.recent_r)}R ({f.recent}), before {_r(f.earlier_r)}R ({f.earlier})"
    says = {
        Verdict.TOO_FEW: "too few trades to say",
        Verdict.UNCLEAR: "no clear change",
        Verdict.WORSE: "YES, clearly worse",
        Verdict.BETTER: "no, better than before",
    }[f.verdict]
    return f"{counts}: {says}."
