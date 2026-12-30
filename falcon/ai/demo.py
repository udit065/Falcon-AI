"""Made-up stocks to try the training without data. A model from them can never be approved."""

from __future__ import annotations

from datetime import date

from falcon.pipeline.demo import DemoMarket
from falcon.testing import FakeMarket


def demo_market(stocks: int = 6, days: int = 160) -> DemoMarket:
    return DemoMarket(
        [
            FakeMarket(f"DEMO{i}", days=days, trend=(i % 3 - 1) * 0.002, seed=i + 1)
            for i in range(stocks)
        ]
    )


FIRST = date(2026, 1, 1)
