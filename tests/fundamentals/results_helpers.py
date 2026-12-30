"""Made-up companies. No real figures and no downloaded data."""

from datetime import date, datetime

import httpx

from falcon.contracts import Candle, ExternalItem, Provenance, Stock
from falcon.core.clock import IST
from falcon.testing import FakeMarket, WithExternal

STOCK = Stock(symbol="TESTCO", instrument_key="NSE_EQ|TESTCO")
LABELS = ("Dec 2026", "Sep 2026", "Jun 2026", "Mar 2026", "Dec 2025")
END = date(2026, 12, 31)


def ist(day, hour=0, minute=0):
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=IST)


class Jump(FakeMarket):
    """A calm stock that moves by `jump` (0.05 is +5%) at the open of the day `on`."""

    def __init__(self, on, jump, *, end=date(2027, 1, 29), calm=0.15, seed=1, **more):
        super().__init__(
            "TESTCO", days=80, end=end, expiry=date(2027, 2, 23), volatility=calm, seed=seed, **more
        )  # fmt: skip
        factor = 1 + jump
        self._candles = {
            tf: [_scaled(c, factor) if c.start.date() >= on else c for c in bars]
            for tf, bars in self._candles.items()
        }


def _scaled(c: Candle, factor: float) -> Candle:
    return c.model_copy(
        update={k: getattr(c, k) * factor for k in ("open", "high", "low", "close")}
    )


def item(kind, key, payload, at, symbol="TESTCO", **more):
    return ExternalItem(
        kind=kind, key=key, symbol=symbol, disclosed=True, payload=payload,
        provenance=Provenance(source="test", data_ts=at, received_ts=at), **more,
    )  # fmt: skip


def quarter(end, revenue, profit, seen, before=None, basis="consolidated"):
    payload = {
        "period": str(end), "basis": basis, "first_seen": seen.isoformat(),
        "not_before": before and before.isoformat(), "revenue": revenue, "net_profit": profit,
        "profit_before_tax": profit * 1.3,
    }  # fmt: skip
    return item("results", f"{basis}|{end}", payload, seen)


def series(values, labels=LABELS):
    return [{"value": v, "period": p} for v, p in zip(values, labels, strict=False)]


def quarterly(revenue, profit, labels=LABELS):
    return {
        "type": "consolidated", "time_period": "quarterly", "units_in": "crore",
        "income_statement": [
            {"category": "revenue", "history": series(revenue, labels)},
            {"category": "operating_profit", "history": series([p * 1.3 for p in profit], labels)},
            {"category": "net_profit", "history": series(profit, labels)},
        ],
    }  # fmt: skip


def yearly():
    labels = ("Mar 2026", "Mar 2025")
    return {
        "time_period": "yearly",
        "income_statement": [
            {"category": "revenue", "history": series([4000, 3600], labels)},
            {"category": "net_profit", "history": series([420, 350], labels)},
        ],
        "full_statement": [{"particular": "EPS - Basic", "history": series([42, 35], labels)}],
    }


class Site:
    """Answers like Upstox. `quarters` is what it shows now for each basis."""

    def __init__(self):
        self.quarters = {}
        self.actions = []
        self.paths = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, request.url.params
        self.paths.append(path.rsplit("/", 1)[1])
        labels = ("Mar 2026", "Mar 2025")
        if path.endswith("corporate-actions"):
            data = self.actions
        elif path.endswith("income-statement"):
            data = (
                self.quarters.get(params["type"], {"time_period": "quarterly"})
                if params["time_period"] == "quarterly" else yearly()
            )  # fmt: skip
        elif path.endswith("balance-sheet"):
            data = {"history": [{"total_asset": 9, "total_liability": 4, "period": "Mar 2026"}]}
        elif path.endswith("cash-flow"):
            data = {"cash_flow": [{"category": "operating", "history": series([500, 400], labels)}]}
        else:
            data = [{"name": "P/E", "company_value": "20.15", "sector_value": "-"}]
        return httpx.Response(200, json={"status": "success", "data": data})


def market(jump=0.0, on=date(2027, 1, 13), items=(), checked=None, **more):
    return WithExternal(Jump(on, jump, **more), items, checked)


