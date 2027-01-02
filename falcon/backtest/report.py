"""Writes the backtest report: a Markdown page to read and a JSON file with everything."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from falcon.backtest.collect import Setup, failures
from falcon.backtest.config import BacktestConfig, SpreadConfig
from falcon.backtest.metrics import Metrics
from falcon.backtest.validate import StrategyReport, suggested_score
from falcon.contracts import INITIAL_WEIGHTS, Component


class Report(BaseModel):
    first: date
    last: date
    days: int
    setups: int
    stocks: int
    simulated: int
    not_traded: dict[str, int]
    prices: dict[str, int]
    data_share: dict[str, float]  # per component, the share of setups that had valid data
    assumed_universe_setups: int
    failed_engines: dict[str, int]
    config: BacktestConfig
    strategies: list[StrategyReport]
    suggested_min_buy_score: float | None
    scope: str | None = None  # which stocks it says something about, if not all


def build(
    setups: Sequence[Setup], days: Sequence[date], cfg: BacktestConfig,
    strategies: list[StrategyReport], scope: str | None = None,
) -> Report:  # fmt: skip
    candidates = [c for s in setups for c in s.candidates.values()]
    standard = [c.outcomes[cfg.standard_exit] for c in candidates if c.outcomes]
    total = max(1, len(setups))
    return Report(
        first=days[0], last=days[-1], days=len(days), setups=len(setups),
        stocks=len({s.symbol for s in setups}), simulated=len(standard),
        not_traded=Counter(c.why_not for c in candidates if c.why_not),
        prices=Counter(o.prices for o in standard),
        data_share={c.value: sum(c in s.points for s in setups) / total for c in Component},
        assumed_universe_setups=sum(s.assumed_universe for s in setups),
        failed_engines=failures(setups), config=cfg, strategies=strategies,
        suggested_min_buy_score=suggested_score(strategies), scope=scope,
    )  # fmt: skip


def _n(value: float | None, form: str = ".2f") -> str:
    return "-" if value is None else format(value, form)


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return [
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
        *("| " + " | ".join(row) + " |" for row in rows),
        "",
    ]


_HEAD = ("Trades", "Win rate", "Profit factor", "Net Rs", "Rs a trade", "R a trade")


def _cells(m: Metrics) -> tuple[str, ...]:
    return (
        str(m.trades), _n(m.win_rate, ".0%"), _n(m.profit_factor), _n(m.net, ",.0f"),
        _n(m.expectancy, ",.0f"), _n(m.expectancy_r, "+.2f"),
    )  # fmt: skip


def markdown(report: Report) -> str:
    passed = [s.name for s in report.strategies if s.supported]
    score = report.suggested_min_buy_score
    out = [
        "# Falcon AI backtest",
        "",
        f"{report.first:%d %b %Y} to {report.last:%d %b %Y}: {report.days} trading days, "
        f"{report.stocks} stocks, {report.setups} setups, {report.simulated} simulated trades.",
        "",
        f"**Supported by out-of-sample evidence: {', '.join(passed) if passed else 'none'}.**",
        "",
        f"Suggested minimum score for a BUY: {score:g} of 100."
        if score is not None
        else "Suggested minimum score for a BUY: none. The decision engine should stay at WATCH.",
        "",
        *([report.scope, ""] if report.scope else []),
        "Results are net of brokerage, taxes, exchange charges, the bid/ask spread and slippage. "
        "Past results do not promise future ones. R is the planned loss at the stop.",
        "",
        "## Strategies, out of sample",
        "",
    ]
    out += _table(
        ("Strategy", *_HEAD, "Worst fall", "Verdict"),
        [
            (s.name, *_cells(s.out_of_sample), f"{s.out_of_sample.max_drawdown_pct:.1f}%",
             "SUPPORTED" if s.supported else "NOT SUPPORTED")
            for s in report.strategies
        ],
    )  # fmt: skip
    out += ["## Does each module improve on the base strategy?", ""]
    out += _table(
        ("Strategy", "Verdict", "Gain a day, Rs (likely range)"),
        [
            (s.name, s.module_verdict,
             f"{s.module_gain.mean:,.0f} ({s.module_gain.low:,.0f} to {s.module_gain.high:,.0f})"
             if s.module_gain else "-")
            for s in report.strategies if s.module_verdict
        ],
    )  # fmt: skip
    for s in report.strategies:
        out += _strategy(s)
    out += ["## Data behind this run", ""]
    out += _table(
        ("Component", "Weight", "Setups with valid data"),
        [
            (name, str(INITIAL_WEIGHTS[Component(name)]), f"{share:.0%}")
            for name, share in report.data_share.items()
        ],
    )
    prices = ", ".join(f"{count} {kind}" for kind, count in report.prices.items()) or "none"
    out.append(f"- Option prices behind the simulated trades: {prices}.")
    out.append(
        "- Trades are closed by the paper trading rules: part sales at the targets, breakeven and "
        "trailing stops, time, expiry, and at the scan times IV and time decay. Exits because "
        "momentum, the setup or the evidence turned are not simulated, so paper trades can end "
        "earlier than these."
    )
    if report.prices.get("rebuilt"):
        out += _assumed(report.config.assumed_spread)
    if report.assumed_universe_setups:
        out.append(
            f"- {report.assumed_universe_setups} setups use a later stock list (survivorship bias)."
        )
    out += [f"- Not traded, {why}: {count}." for why, count in report.not_traded.items()]
    out += [f"- PROBLEM: {name} failed {n} times." for name, n in report.failed_engines.items()]
    return "\n".join(out) + "\n"


def _assumed(spread: SpreadConfig) -> list[str]:
    rows = sorted(spread.by_lots.items())
    table = ", ".join(f"{pct:g}% from {lots:,} lots" for lots, pct in rows)
    return [
        "- ASSUMPTION: rebuilt prices come from traded prices, and their bid/ask spread was not "
        "recorded. It is set by how much the option traded, today so far or in the session "
        f"before: {table}, and {spread.opening_times:g} times that in the first "
        f"{spread.opening_minutes} minutes of a day. These figures come from few recorded days "
        "(see config/backtest.yaml), so other months can have been dearer or cheaper.",
        f"- The rows with a lower and a higher spread price the same setups with "
        f"{spread.lower:g} and {spread.higher:g} times that spread. The option chosen and the time "
        "of each sale stay as they were. The number of lots follows the risk limits again, so a "
        "few trades can be smaller, larger, added or left out.",
    ]


def _strategy(s: StrategyReport) -> list[str]:
    out = [f"## {s.name}", ""]
    out += [f"- {reason}" for reason in s.against] or ["- Nothing speaks against it in this test."]
    if s.missing:
        out.append(f"- Components without any data: {', '.join(s.missing)}.")
    if s.monte_carlo:
        m = s.monte_carlo
        r = m.expectancy_r
        out.append(
            f"- Monte Carlo: {r.mean:+.2f} R a trade, likely range {r.low:+.2f} to {r.high:+.2f}. "
            f"Chance of ending with a loss {m.chance_of_loss:.0%}. Worst fall: typically "
            f"{m.drawdown_typical_pct:.1f}%, in bad cases {m.drawdown_bad_pct:.1f}% or more."
        )
    if s.chosen:
        c = s.chosen
        out.append(
            f"- Chosen before the holdout: score {c['min_score']:.0%}, lead {c['min_lead']:.0%} "
            f"of the strategy's weight, exit {c['exit']}."
        )
    out.append("")
    parts = [
        ("Out of sample", s.out_of_sample), ("With more slippage", s.stressed),
        ("With a lower spread", s.lower_spread), ("With a higher spread", s.higher_spread),
        ("Holdout", s.holdout),
        *((f"{side} only", m) for side, m in s.out_of_sample.by_side.items()),
        *((f"Regime: {label}", m) for label, m in s.out_of_sample.by_regime.items()),
    ]  # fmt: skip
    if any(m.trades for _, m in parts):
        out += _table(("", *_HEAD), [(name, *_cells(m)) for name, m in parts])
        a = s.out_of_sample
        out += [
            f"Average win Rs {_n(a.average_win, ',.0f')}, average loss "
            f"Rs {_n(a.average_loss, ',.0f')}, achieved reward to risk {_n(a.risk_reward)}.",
            "",
            "What closed the trades: "
            + (", ".join(f"{why.lower()} {n}" for why, n in sorted(a.exits.items())) or "-")
            + ".",
            "",
        ]
    if s.folds:
        out += ["Walk-forward:", ""]
        out += _table(
            ("Test period", "Score", "Lead", "Exit", "Train R", "Test trades", "Test R"),
            [
                (f"{f.test_from:%d %b %Y} to {f.test_to:%d %b %Y}", _n(f.min_score, ".0%"),
                 _n(f.min_lead, ".0%"), f.exit or "no trades", _n(f.train.expectancy_r, "+.2f"),
                 str(f.test.trades), _n(f.test.expectancy_r, "+.2f"))
                for f in s.folds
            ],
        )  # fmt: skip
    tried = [x for x in s.sensitivity if x.trades]
    if tried:
        good = sum(x.net > 0 for x in tried)
        out += [
            f"Parameter sensitivity: {good} of {len(tried)} settings with trades made money "
            "before the holdout. One good setting among many bad ones is luck.",
            "",
        ]
    return out


def write(report: Report, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(report.model_dump_json(indent=1), encoding="utf-8")
    page = folder / "report.md"
    page.write_text(markdown(report), encoding="utf-8")
    return page
