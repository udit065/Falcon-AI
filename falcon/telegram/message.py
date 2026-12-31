"""The text of an alert. Everything in it comes from the stored `Signal`."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from html import escape

from falcon.contracts import Component, Decision, Signal
from falcon.dashboard.views import missing_for_buy, readable, risks, when
from falcon.data.sessions import market_open

MAX_LENGTH = 4096  # Telegram's limit, counted after the HTML is read
MAX_LINE = 220
HEAD = {
    Decision.BUY_CE: "🟢 BUY CE",
    Decision.BUY_PE: "🔴 BUY PE",
    Decision.HOLD: "🔵 HOLD",
    Decision.EXIT: "🟠 EXIT",
    Decision.WATCH: "👀 WATCH (not a buy signal)",
}


def _listed(title: str, lines: Sequence[str], limit: int) -> list[str]:
    if not lines:
        return []
    shown = [readable(x) for x in lines[:limit]]
    out = [
        f"\n<b>{title}</b>",
        *(f"• {escape(x if len(x) <= MAX_LINE else x[: MAX_LINE - 1] + '…')}" for x in shown),
    ]
    if len(lines) > limit:
        out.append(f"• and {len(lines) - limit} more in the dashboard")
    return out


def _times(signal: Signal) -> str:
    made = f"Made {when(signal.as_of)}"
    if market_open(signal.as_of):
        return f"{made}, valid until {when(signal.expires_at)} IST."
    return f"{made} IST. The market is closed: these are closing prices, and they will change."


def text(signal: Signal, max_lines: int = 5, made_up: bool = False) -> str:
    """Telegram HTML. It always says that this is a paper trade, and when it expires."""
    out = ["🧪 <b>MADE-UP EXAMPLE, not a real stock</b>"] if made_up else []
    out.append(f"<b>{HEAD[signal.decision]}: {escape(signal.symbol)}</b>")
    plan = signal.plan
    if plan:
        c = plan.contract
        out += [
            f"Option: <b>{c.strike:g} {c.kind}</b>, expiry {c.expiry:%d %b %Y}, lot {c.lot_size}",
        ]
        if signal.decision in (Decision.HOLD, Decision.EXIT):
            out.append(f"Bought around: {plan.entry:.2f}, stop {plan.stop_loss:.2f}")
        else:
            out += [
                f"Entry: <b>{plan.entry_low:.2f} to {plan.entry_high:.2f}</b>",
                f"Stop loss: <b>{plan.stop_loss:.2f}</b>",
                f"Targets: <b>{plan.target1:.2f} / {plan.target2:.2f} / {plan.target3:.2f}</b>",
                f"Hold: {escape(plan.expected_holding)}",
            ]
    out.append(
        f"Confidence score: {signal.score:.0f} of 100 (not a chance of profit), "
        f"with data for {signal.coverage:.0f}%"
    )
    chance = signal.probability
    if chance and chance.calibrated:
        out.append(
            f"Probability: target 1 {chance.target1:.0%}, target 2 {chance.target2:.0%}, "
            f"stop {chance.stop_loss:.0%}"
        )
    else:
        out.append("Probability: UNKNOWN, not tested yet")
    missing = missing_for_buy(signal)
    if signal.decision is Decision.WATCH:
        out += _listed("Why it is not a BUY", missing, max_lines)
    # The evidence first: the other reasons mostly repeat the prices above.
    reasons = [r for r in signal.reasons if not r.startswith("Not a BUY: ")]
    reasons.sort(key=lambda r: r.partition(":")[0] not in set(Component))
    out += _listed("Reasons", reasons, max_lines)
    out += _listed("Risks", risks(signal), max_lines)
    out += _listed("Forget it if", signal.invalidation, max_lines)
    out.append(f"\n{_times(signal)}\nPaper trade only. Falcon places no orders.")
    return "\n".join(out)


def old_news(as_of: datetime, blocked: int) -> str:
    """Otherwise a quiet phone would look as if the scan had found nothing."""
    stocks = "1 stock was" if blocked == 1 else f"{blocked} stocks were"
    return (
        "<b>⚠️ This scan is not complete: its news was too old</b>\n"
        f"Scan of {when(as_of)} IST. {stocks} blocked because the news was looked up too long "
        "ago, so good setups may be missing from this scan."
    )


def fitted(signal: Signal, max_lines: int = 5, made_up: bool = False) -> str:
    """Shorter lists until the alert fits. Prices are never cut."""
    for lines in range(max_lines, 0, -1):
        found = text(signal, lines, made_up)
        if len(found) <= MAX_LENGTH:
            return found
    raise ValueError(f"The alert for {signal.symbol} is too long.")


def _brief(signal: Signal) -> str:
    head = f"<b>{escape(signal.symbol)}</b>"
    plan, chance = signal.plan, signal.probability
    if plan:
        c = plan.contract
        head += f" {c.strike:g} {c.kind}, {c.expiry:%d %b}"
    head += f" (score {signal.score:.0f})"
    if plan:
        head += (
            f"\nEntry {plan.entry_low:.2f} to {plan.entry_high:.2f}, stop {plan.stop_loss:.2f}, "
            f"targets {plan.target1:.2f} / {plan.target2:.2f} / {plan.target3:.2f}"
        )
    if chance and chance.calibrated:
        head += f"\nProbability: target 1 {chance.target1:.0%}, stop {chance.stop_loss:.0%}"
    return head


def watch_list(signals: Sequence[Signal]) -> list[tuple[str, list[Signal]]]:
    """All setups on watch from one scan, best score first, each text with what it holds.
    More than one text only when Telegram's limit asks for it."""
    ranked = sorted(signals, key=lambda s: (-s.score, s.symbol))
    count = f"{len(ranked)} new setup{'s' if len(ranked) > 1 else ''}"
    start = f"<b>👀 WATCH: {count} (not buy signals)</b>"
    end = (
        "\nThe score is out of 100 and not a chance of profit. "
        + ("" if any(s.probability and s.probability.calibrated for s in ranked)
           else "Probability: UNKNOWN, not tested yet. ")
        + "Reasons and risks are in the dashboard.\n"
        f"{_times(ranked[0])}\n"
        "Paper trade only. Falcon places no orders."
    )  # fmt: skip
    parts: list[list[Signal]] = [[]]
    size = room = MAX_LENGTH - len(start) - len(end) - 10
    for signal in ranked:
        length = len(_brief(signal)) + 2
        if parts[-1] and length > size:
            parts.append([])
            size = room
        parts[-1].append(signal)
        size -= length
    return [("\n\n".join([start, *map(_brief, part)]) + "\n" + end, part) for part in parts]
