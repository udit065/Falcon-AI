"""Made-up trades to try the training without data. A model from them can never be approved.

By default a higher score makes a target more likely, which real scores have not shown.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Literal

import numpy as np

from falcon.backtest.collect import Candidate, Setup
from falcon.backtest.trades import Exit, Outcome
from falcon.contracts import INITIAL_WEIGHTS, Component, Contract, OptionType
from falcon.core.clock import IST

ENDINGS = (  # why it ended, exit as a multiple of the entry, target 1 reached, target 2 reached
    ("TARGET 2", 1.6, True, True),
    ("TRAILING STOP", 1.15, True, False),
    ("STOP", 0.7, False, False),
    ("TIME", 0.95, False, False),
)


def true_chances(share: float, edge: float) -> np.ndarray:
    """`share` is the part of the points that the trade has; 0.6 is an average trade."""
    tilt = edge * (share - 0.6)
    weights = np.array([0.25 + tilt, 0.20, 0.40 - tilt, 0.15]).clip(0.01)
    return weights / weights.sum()


def demo_setups(
    *, days: int = 160, per_day: int = 12, edge: float = 0.6, seed: int = 5,
    first: date = date(2026, 5, 4), prices: Literal["recorded", "synthetic"] = "synthetic",
    drift: float = 0.0,
) -> list[Setup]:  # fmt: skip
    """`drift` makes good trades rarer over time, so that old frequencies stop being true."""
    rng = np.random.default_rng(seed)
    used = [c for c in INITIAL_WEIGHTS if c not in (Component.AI_MODEL, Component.INSTITUTIONAL)]
    sessions = [d for i in range(days * 2) if (d := first + timedelta(days=i)).weekday() < 5]
    out = []
    for number, day in enumerate(sessions[:days]):
        as_of = datetime.combine(day, time(10, 30), IST)
        for i in range(per_day):
            side = OptionType.CE if rng.random() < 0.5 else OptionType.PE
            share = float(rng.uniform(0.35, 0.85))
            chances = true_chances(share - drift * number / days, edge)
            why, multiple, one, two = ENDINGS[rng.choice(4, p=chances)]
            entry, symbol = float(rng.uniform(20, 80)), f"DEMO{i}"
            contract = Contract(
                instrument_key=f"NSE_FO|{symbol}", symbol=symbol, kind=side.value,
                expiry=day + timedelta(days=int(rng.integers(8, 35))), strike=1000, lot_size=500,
                tick_size=0.05, trading_symbol=f"{symbol} 1000 {side}",
            )  # fmt: skip
            outcome = Outcome(
                entry_at=as_of + timedelta(minutes=5), entry=entry, stop=entry * 0.7,
                lots=1, booked=(0.33, 0.67, 1.0),
                exits=(
                    Exit(
                        at=as_of + timedelta(days=int(rng.integers(0, 4)), minutes=10),
                        price=entry * multiple, reason=why, slips=why != "TARGET 2",
                    ),
                ),
                reached_target1=one, reached_target2=two, marks={day: entry}, prices=prices,
            )  # fmt: skip
            points = {c: (INITIAL_WEIGHTS[c] * share, 0.0) for c in used}
            if side is OptionType.PE:
                points = {c: (0.0, p[0]) for c, p in points.items()}
            out.append(
                Setup(
                    symbol=symbol, as_of=as_of, points=points,
                    candidates={
                        side: Candidate(
                            contract=contract, volume_lots=1000, outcomes={"standard": outcome}
                        )
                    },
                )
            )  # fmt: skip
    return out
