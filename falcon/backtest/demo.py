"""Made-up stocks for trying a backtest without data. The results mean nothing."""

from __future__ import annotations

from falcon.pipeline.demo import DemoMarket
from falcon.testing import FakeMarket


def demo_market() -> tuple[DemoMarket, DemoMarket]:
    market = DemoMarket(
        [
            FakeMarket("DEMOUP", trend=0.002, oi_growth=0.02, seed=1),
            FakeMarket("DEMODOWN", trend=-0.002, oi_growth=0.02, seed=2),
            FakeMarket("DEMOFLAT", seed=3),
        ]
    )
    return market, market
