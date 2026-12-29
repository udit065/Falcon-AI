"""The strategies that Module 23 asks to compare, and how each reads the evidence.

Each strategy is a set of scoring components with the document's weights. Its score is a
share of its own weight, so a strategy with fewer components is not judged against points it
can never get. A component without data still adds nothing: that part is never rescaled.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from falcon.contracts import INITIAL_WEIGHTS, Component, OptionType

C = Component


@dataclass(frozen=True)
class Strategy:
    name: str
    components: frozenset[Component]
    adds: Component | None = None  # what it tests on top of the base strategy
    traps: bool = False  # leave out trades that the trap checks block

    @property
    def weight(self) -> float:
        return sum(INITIAL_WEIGHTS[c] for c in self.components)


@dataclass(frozen=True)
class View:
    side: OptionType | None
    score: float
    lead: float
    coverage: float


_BASE = frozenset({C.TREND_STRUCTURE, C.PRICE_MOMENTUM, C.VOLUME_VWAP})


def _with(name: str, component: Component) -> Strategy:
    return Strategy(f"Falcon + {name}", _BASE | {component}, component)


BASE = Strategy("Falcon base", _BASE)
COMPLETE = Strategy("Complete Falcon", frozenset(Component), traps=True)
STRATEGIES = (
    BASE,
    _with("SMC", C.SMC),
    _with("Futures OI", C.FUTURES_OI),
    _with("Options Chain", C.CHAIN_GREEKS),
    _with("Market Regime", C.REGIME),
    _with("Institutional Intelligence", C.INSTITUTIONAL),
    _with("News Intelligence", C.EVENTS_NEWS),
    _with("AI Model", C.AI_MODEL),
    Strategy("Falcon + Trap Filter", _BASE, traps=True),
    COMPLETE,
)


def judge(points: Mapping[Component, tuple[float, float]], strategy: Strategy) -> View:
    used = {c: p for c, p in points.items() if c in strategy.components}
    ce, pe = sum(p[0] for p in used.values()), sum(p[1] for p in used.values())
    side = None if ce == pe else OptionType.CE if ce > pe else OptionType.PE
    return View(
        side, max(ce, pe) / strategy.weight, abs(ce - pe) / strategy.weight,
        sum(INITIAL_WEIGHTS[c] for c in used) / strategy.weight,
    )  # fmt: skip
