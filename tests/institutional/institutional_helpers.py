"""Made-up answers in the layout of Upstox's documentation. No real numbers."""

import json
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import httpx

from falcon.core.clock import IST
from falcon.core.db import create_all, make_engine, session_factory
from falcon.data.config import DataConfig
from falcon.data.external import ExternalStore
from falcon.data.market import DbMarketData
from falcon.data.quality import QualityLog
from falcon.data.upstox import UpstoxClient
from falcon.institutional.collect import Collector
from falcon.institutional.config import InstitutionalConfig
from falcon.testing import FakeMarket

FAKE = FakeMarket(days=60)  # Ends on Thursday 24 December 2026.
STOCK = FAKE.stock
TODAY = date(2026, 12, 24)
EVENING = datetime(2026, 12, 24, 20, 0, tzinfo=IST)
CASH, STOCK_FUTURES = "NSE_EQ|CASH", "NSE_FO|STOCK_FUTURES"


def weekdays(count, end=TODAY):
    out = []
    while len(out) < count:
        if end.weekday() < 5:
            out.append(end)
        end -= timedelta(days=1)
    return out  # Newest first, like Upstox.


def row(day, buy=10_000.0, sell=10_000.0, **held):
    names = (
        "buy_contracts", "sell_contracts", "oi_contracts", "oi_amount", "total_long_contracts",
        "total_short_contracts", "total_call_long_contracts", "total_put_long_contracts",
        "total_call_short_contracts", "total_put_short_contracts",
    )  # fmt: skip
    midnight = datetime(day.year, day.month, day.day, tzinfo=IST)
    return {
        "time_stamp": int(midnight.timestamp() * 1000), "buy_amount": buy, "sell_amount": sell,
        **dict.fromkeys(names, 0), **held,
    }  # fmt: skip


def fii(buy=12_000.0, sell=10_000.0, drift=1.0, days=30, end=TODAY):
    """`drift` is how many points more of the futures are long each day."""
    listed = weekdays(days, end)
    return {
        CASH: [row(d, buy, sell) for d in listed],
        STOCK_FUTURES: [
            row(d, total_long_contracts=5000 - round(100 * drift * i),
                total_short_contracts=5000 + round(100 * drift * i))
            for i, d in enumerate(listed)
        ],
    }  # fmt: skip


def dii(buy=12_000.0, sell=10_000.0, days=30, end=TODAY):
    return {CASH: [row(d, buy * 1e7, sell * 1e7) for d in weekdays(days, end)]}  # In rupees.


def holdings(steps=(0.0, 1.0, 2.0), periods=("Mar 2026", "Jun 2026", "Sep 2026")):
    """Institutions gain `steps` points, and small holders lose them."""
    base = {"promoters": 50.0, "fii": 18.0, "other_dii": 10.0, "mutual_funds": 10.0,
            "retail_and_other": 12.0}  # fmt: skip
    move = {"fii": 1, "retail_and_other": -1}
    return [
        {"category": holder, "history": [
            {"period": p, "value": round(value + move.get(holder, 0) * s, 2)}
            for p, s in reversed(list(zip(periods, steps, strict=True)))
        ]}
        for holder, value in base.items()
    ]  # fmt: skip


class Desk:
    """A database filled through the real client, collector and store."""

    def __init__(self, tmp_path):
        self.now = EVENING
        self.answers = {"fii": fii(), "dii": dii(), "share-holdings": holdings()}
        self.asked = []
        self.engine = make_engine(f"sqlite:///{tmp_path / 'falcon.sqlite'}")
        create_all(self.engine)
        config = DataConfig(request_attempts=1)
        self.log = QualityLog(session_factory(self.engine))
        self.db = DbMarketData(self.engine, config)
        self.store = ExternalStore(self.engine, config, self.log, lambda: self.now)
        self.client = UpstoxClient(
            config, self.log, token="x", transport=httpx.MockTransport(self._answer),
            sleep=lambda _: None, clock=lambda: self.now,
        )  # fmt: skip
        self.data = SimpleNamespace(
            candles=FAKE.candles, quote=FAKE.quote, chain=FAKE.chain,
            chain_history=FAKE.chain_history, external=self.db.external,
            external_checked=self.db.external_checked,
        )  # fmt: skip
        self.collector = Collector(
            self.client, self.store, self.data, self.log, InstitutionalConfig(), lambda: self.now
        )

    def _answer(self, request):
        assert request.method == "GET"
        self.asked.append(request)
        answer = self.answers[request.url.path.rpartition("/")[2]]
        if isinstance(answer, int):
            return httpx.Response(answer, json={"status": "error"})
        return httpx.Response(200, content=json.dumps({"status": "success", "data": answer}))

    def refresh(self):
        return self.collector.refresh([STOCK])
