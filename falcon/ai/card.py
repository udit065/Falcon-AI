"""The written report of one training run, kept beside the model."""

from __future__ import annotations

from falcon.ai.validate import Report, Tested


def card(report: Report, model_id: str | None) -> str:
    verdict = "VALIDATED" if report.validated else "NOT VALIDATED"
    lines = [
        f"# {report.purpose}: {verdict}",
        "",
        f"Predicts {report.about}.",
        "",
        f"- Model: {model_id or 'none was stored'}",
        f"- Samples: {report.samples}, from {report.data_from} to {report.data_until}",
        f"- Holdout from: {report.holdout_from or '-'}",
        f"- Chosen: {report.chosen or '-'}, against the baseline {report.baseline or '-'}",
        "",
    ]
    if report.against:
        lines += ["## Why it must not be used", "", *(f"- {x}" for x in report.against), ""]
    else:
        lines += ["It still does nothing until the owner approves it.", ""]
    if report.warnings:
        lines += ["## Warnings", "", *(f"- {x}" for x in report.warnings), ""]
    lines += ["## How often each outcome happened", "", "| Outcome | Share |", "|---|---|"]
    lines += [f"| {c} | {share:.1%} |" for c, share in report.frequencies.items()]
    if report.losses:
        lines += [
            "", "## All candidates on days they had not seen", "",
            "Log loss: lower is better.", "", "| Candidate | Log loss |", "|---|---|",
            *(f"| {n} | {v:.4f} |" for n, v in sorted(report.losses.items(), key=lambda i: i[1])),
        ]  # fmt: skip
    for name, tested in (("Walk-forward", report.walk_forward), ("Holdout", report.holdout)):
        if tested:
            lines += ["", f"## {name}", "", *_tested(tested)]
    if report.folds:
        lines += [
            "", "## Test periods", "", "| Trained until | Tested | Samples | Gain |",
            "|---|---|---|---|",
            *(
                f"| {f.train_until} | {f.test_from} to {f.test_to} | {f.test_samples} "
                f"| {f.gain:+.4f} |"
                for f in report.folds
            ),
        ]  # fmt: skip
    lines += ["", f"Features: {', '.join(report.features)}", ""]
    return "\n".join(lines)


def _tested(tested: Tested) -> list[str]:
    lines = [f"{tested.samples} predictions on {tested.days} days."]
    if tested.gain:
        g = tested.gain
        span = f"{g.low:+.4f} to {g.high:+.4f}"
        lines += ["", f"Gain over the baseline: {g.mean:+.4f} (range {span})."]
    if tested.promised is not None and tested.earned:
        e = tested.earned
        lines += [
            "",
            f"Expected result per trade {tested.promised:+.2f} R; it made {e.mean:+.2f} R "
            f"(range {e.low:+.2f} to {e.high:+.2f}). R is the planned risk.",
        ]
    lines += ["", "| Outcome | Predicted | Happened | Samples |", "|---|---|---|---|"]
    for name, found in tested.reliability.items():
        lines += [
            f"| {name} | {b.predicted:.0%} | {b.actual:.0%} | {b.samples} |" for b in found.bins
        ]
    return lines
