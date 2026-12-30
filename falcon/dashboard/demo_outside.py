"""Made-up news, results, company events, foreign markets, big-investor figures, AI models and
past trades for the demonstration. Used only by `demo`. Nothing here describes a real company,
fund or event, and every link goes to example.com, which is reserved for examples.
"""

from __future__ import annotations

import zlib
from collections.abc import Collection, Mapping, Sequence
from datetime import date, datetime, time, timedelta
from typing import Any

import numpy as np
from sqlalchemy import Engine, select

from falcon.ai.models import Fitted
from falcon.ai.store import Loaded
from falcon.ai.tasks import TASKS, rule_trend
from falcon.ai.validate import Report
from falcon.contracts import (
    Contract,
    Evidence,
    ExternalItem,
    Probability,
    Provenance,
    Stock,
    TradePlan,
)
from falcon.core.clock import IST
from falcon.core.db import Contract as ContractRow
from falcon.core.db import ModelRow, PositionRow, session_factory
from falcon.dashboard.read import SYNTHETIC
from falcon.events.calendar import ANNOUNCEMENTS
from falcon.events.upstox import ACTIONS
from falcon.fundamentals.upstox import RESULTS, period_end
from falcon.global_markets.config import load as load_world
from falcon.global_markets.sources import CLOSE, MACRO
from falcon.institutional import sources
from falcon.learning.demo import add
from falcon.news.sources import COMPANY_NEWS, WORLD_NEWS
from falcon.paper import PaperStore

SITE = "https://example.com/made-up/"
QUARTERS = ("Sep 2025", "Dec 2025", "Mar 2026", "Jun 2026", "Sep 2026")
HOLDING = ("Mar 2026", "Jun 2026", "Sep 2026")

# stock: sales and profit growth in %, change of institutions' share, funds' last deals in crore
COMPANIES: dict[str, tuple[float, float, float, float]] = {
    "DEMOSTEEL": (14, 32, 1.1, 60), "DEMOPHARMA": (9, 12, 0.4, 0), "DEMOMOTORS": (18, 41, 1.6, 85),
    "DEMOPOWER": (-6, -28, -1.4, -70), "DEMOCEMENT": (-3, -15, -0.6, 0),
    "DEMOBANK": (7, 5, 0.1, 0), "DEMOTECH": (11, 16, 0.8, 0), "DEMOFOODS": (2, -4, -0.2, 0),
}  # fmt: skip
WORLD = (
    ("Example: made-up storm disrupts shipping route through the Suez Canal", 5),
    ("Example: crude oil prices jump after pipeline attack", 9),
    ("Example: ceasefire talks make progress in the Middle East", 11),
    ("Example: new tariffs announced on steel imports", 28),
)
COMPANY = {
    "DEMOSTEEL": "DEMOSTEEL wins large order from a made-up customer",
    "DEMOPOWER": "Regulator imposes penalty on DEMOPOWER in made-up case",
    "DEMOTECH": "DEMOTECH profit rises in made-up quarter",
}


def _item(kind: str, key: str, symbol: str | None, payload: dict[str, Any], at: datetime,
          **more: Any) -> ExternalItem:  # fmt: skip
    return ExternalItem(
        kind=kind, key=key, symbol=symbol, payload=payload,
        provenance=Provenance(source=SYNTHETIC, data_ts=at, received_ts=at),
        **{"disclosed": True, **more},
    )  # fmt: skip


def outside(
    stocks: Collection[Stock], end: datetime
) -> tuple[list[ExternalItem], dict[tuple[str, str | None], datetime]]:
    """Everything that was found, and when each kind was looked up."""
    today, early = end.astimezone(IST).date(), end - timedelta(hours=8)
    items = [*_flows(today, early), *_world(today, end)]
    checked: dict[tuple[str, str | None], datetime] = {(WORLD_NEWS, None): early}
    for stock in stocks:
        if stock.symbol not in COMPANIES:
            continue
        items += _company(stock.symbol, today, end)
        for kind in (RESULTS, ACTIONS, COMPANY_NEWS):
            checked[kind, stock.symbol] = early
        # The looks that must be recent are repeated through the day.
    for key in ((WORLD_NEWS, None), *((COMPANY_NEWS, s) for s in COMPANIES)):
        checked[key] = end - timedelta(minutes=75)
    return items, checked


def _weekdays(count: int, end: date) -> list[date]:
    days = [end - timedelta(days=i) for i in range(count * 2)]
    return [d for d in days if d.weekday() < 5][:count][::-1]


def _flows(today: date, at: datetime) -> list[ExternalItem]:
    rng = np.random.default_rng(7)
    out = []
    for i, day in enumerate(_weekdays(31, today)[:-1]):  # Today's come out in the evening.
        told = min(at, datetime.combine(day, time(20), IST))
        fii, dii = rng.normal(700, 500), rng.normal(300, 400)
        long = 90_000 + 700 * i
        for kind, segment, more in (
            (sources.FII, sources.CASH, {"buy_crore": 11_000 + fii, "sell_crore": 11_000}),
            (sources.DII, sources.CASH, {"buy_crore": 9_000 + dii, "sell_crore": 9_000}),
            (sources.FII, sources.STOCK_FUTURES,
             {"buy_crore": 9_000, "sell_crore": 9_000, "long": long, "short": 100_000}),
            (sources.FII, sources.INDEX_FUTURES,
             {"buy_crore": 4_000, "sell_crore": 4_000, "long": 50_000 + 300 * i, "short": 90_000}),
        ):  # fmt: skip
            payload = {"segment": segment, "date": str(day), **more}
            out.append(_item(kind, f"{segment}|{day}", None, payload, told))
    first = today - timedelta(days=60)
    for kind in (sources.DEAL, sources.PLEDGE, sources.INSIDER):
        out.append(sources.coverage(kind, first, today - timedelta(days=1), at))
    return out


def _company(symbol: str, today: date, end: datetime) -> list[ExternalItem]:
    sales, profit, change, deals = COMPANIES[symbol]
    seed = zlib.crc32(symbol.encode()) % 7
    old = datetime.combine(today - timedelta(days=50), time(18), IST)
    morning = end - timedelta(hours=8)
    out = []
    for i, label in enumerate(QUARTERS):
        last, grown = period_end(label), i == len(QUARTERS) - 1
        assert last is not None
        revenue = 1000 + 150 * seed + (0 if grown else 15 * i)
        own = revenue * 0.12
        # The newest quarter came out two days ago, so that the market's answer is still fresh.
        seen = datetime.combine(today - timedelta(days=2), time(18), IST) if grown else old
        payload = {
            "period": str(last), "basis": "consolidated", "first_seen": seen.isoformat(),
            "not_before": (seen - timedelta(days=1)).isoformat(),
            "revenue": revenue * (1 + sales / 100 if grown else 1),
            "net_profit": own * (1 + profit / 100 if grown else 1),
        }  # fmt: skip
        out.append(_item(RESULTS, f"consolidated|{last}", symbol, payload, seen))
    for i, label in enumerate(HOLDING):
        month = f"{period_end(label):%Y-%m}"
        shares = {
            "promoters": 48.0 + seed, "fii": 17.0 + change * i, "other_dii": 9.0,
            "mutual_funds": 11.0, "retail_and_other": 15.0 - seed - change * i,
        }  # fmt: skip
        out.append(_item(sources.SHAREHOLDING, month, symbol, {"period": month, **shares}, old))
    if deals:
        for n, day in enumerate(_weekdays(4, today - timedelta(days=1))):
            payload = {
                "date": str(day), "deal": "block", "party": f"EXAMPLE FUND {n + 1}",
                "party_type": "mutual_fund", "side": "BUY" if deals > 0 else "SELL",
                "quantity": abs(deals) / 4 * 1e7 / 500, "price": 500.0, "source": SYNTHETIC,
            }  # fmt: skip
            told = datetime.combine(day, time(19), IST)
            out.append(_item(sources.DEAL, f"{day}|{n}", symbol, payload, told))
    label = "accumulation" if change > 0.5 else "distribution" if change < -0.5 else "no clear sign"
    through = _weekdays(2, today)[0]
    guess = {
        "label": label, "money_flow": change / 6, "sessions": 20, "through": str(through),
        "method": "made up",
    }  # fmt: skip
    out.append(sources.inferred(symbol, guess, datetime.combine(through, time(18), IST)))
    if seed % 2:
        payload = {
            "type": "dividend", "name": "Dividend", "date": str(today + timedelta(days=6 + seed)),
            "announced": str(today - timedelta(days=3)), "amount": 40.0, "ratio": None,
            "text": "Made-up dividend of Rs 40 a share",
        }  # fmt: skip
        out.append(_item(ACTIONS, "dividend", symbol, payload, old))
    if symbol == "DEMOMOTORS":
        payload = {
            "type": "board_meeting", "date": str(today + timedelta(days=9)),
            "text": "Made-up board meeting", "sign": 0, "verified": True,
        }  # fmt: skip
        out.append(_item(ANNOUNCEMENTS, "board", symbol, payload, old, url=f"{SITE}board"))
    if symbol in COMPANY:
        payload = {"heading": COMPANY[symbol], "summary": "", "shared_with": 1}
        out.append(
            _item(COMPANY_NEWS, "news", symbol, payload, morning, disclosed=False,
                  url=f"{SITE}{symbol.lower()}")
        )  # fmt: skip
    return out


def _world(today: date, end: datetime) -> list[ExternalItem]:
    out = [
        _item(WORLD_NEWS, f"world-{i}", None, {"heading": text}, end - timedelta(hours=hours),
              disclosed=False, url=f"{SITE}world-{i}")
        for i, (text, hours) in enumerate(WORLD)
    ]  # fmt: skip
    days = _weekdays(80, today)[:-1]
    for name in load_world().instruments:
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        path = 1000 * np.exp(np.cumsum(rng.normal(0.0004, 0.008, len(days))))
        for day, close in zip(days, path, strict=True):
            payload = {"instrument": name, "day": str(day), "close": float(close)}
            told = datetime.combine(day + timedelta(days=1), time(4), IST)
            out.append(_item(CLOSE, f"{name}|{day}", None, payload, told))
    steps = np.random.default_rng(3).normal(0, 0.04, len(days))
    figures = [("us_10y", str(d), 4 + float(s)) for d, s in zip(days, steps.cumsum(), strict=True)]
    figures += [("fed_upper", str(d), 4.0) for d in days]
    figures += [("ecb_deposit", str(d), 2.0) for d in days]
    month = today.replace(day=1)
    for back in range(1, 16):
        month = (month - timedelta(days=1)).replace(day=1)
        figures.append(("us_cpi", f"{month:%Y-%m}", 330 - 0.8 * back))
    for series, period, value in figures:
        day = period if len(period) == 10 else f"{period}-28"
        told = min(end, datetime.combine(date.fromisoformat(day), time(23), IST))
        payload = {"series": series, "period": period, "value": value}
        out.append(_item(MACRO, f"{series}|{period}", None, payload, told))
    return out


# AI and probability


class Models:
    """Two invented models in place of trained ones. Trained on made-up prices, a real one
    never passes its tests, so the pages would have nothing to show."""

    def usable(self, purposes: Collection[str], as_of: datetime, *_: Any) -> dict[str, Any]:
        found: dict[str, Any] = dict.fromkeys(purposes, "no approved model")
        for name in ("direction", "trend"):
            task = TASKS[name]
            count = len(task.features)
            # The rule gives -4 (falling) to 4 (rising).
            groups = {
                n: np.array([0.33 - n * 0.05, 0.34, 0.33 + n * 0.05]) for n in range(-4, 5)
            }  # fmt: skip
            fitted = Fitted(
                name="made up", features=task.features, classes=task.classes,
                base=np.array([0.33, 0.34, 0.33]), samples=2400, low=np.full(count, -np.inf),
                high=np.full(count, np.inf), rule=rule_trend, groups=groups,
            )  # fmt: skip
            report = _report(name, as_of.date(), None)
            found[name] = Loaded(f"made-up-{name}", report, fitted, as_of - timedelta(days=30))
        return found


def _report(name: str, until: date, against: str | None) -> Report:
    task = TASKS[name]
    return Report(
        purpose=name, about=task.about, classes=list(task.classes), features=list(task.features),
        data_from=until - timedelta(days=700), data_until=until, holdout_from=None, samples=2400,
        frequencies={}, losses={}, baseline=None, chosen=None, folds=[], walk_forward=None,
        holdout=None, against=[against] if against else [],
    )  # fmt: skip


def save_models(engine: Engine, at: datetime) -> None:
    learnt = at - timedelta(days=30)
    with session_factory(engine).begin() as session:
        for name, against in (
            ("direction", None), ("trend", None),
            ("reversal", "made up: it did no better than a simple rule"),
        ):  # fmt: skip
            report = _report(name, learnt.date(), against)
            session.add(
                ModelRow(
                    id=f"made-up-{name}", purpose=name, trained_at=learnt, train_until=learnt,
                    metrics={"report": report.model_dump(mode="json")},
                    approved_at=None if against else learnt,
                )
            )  # fmt: skip


def chance(
    stock: Stock, plan: TradePlan, evidence: Sequence[Evidence], as_of: datetime
) -> Probability:
    """Invented numbers that differ a little for each stock."""
    first = 0.42 + zlib.crc32(stock.symbol.encode()) % 15 / 100
    risk = (plan.entry - plan.stop_loss) * plan.contract.lot_size
    expected = first * 1.6 - (1 - first)
    return Probability(
        target1=first, target2=first - 0.14, stop_loss=0.92 - first,
        expected_pnl_per_lot=round(expected * risk, 2), expected_holding_days=2.4,
        calibrated=True, sample_size=640, expectancy_r=expected, model_id="made-up-probability",
    )  # fmt: skip


# Trades


def past_trades(engine: Engine, names: Mapping[str, str], before: date, count: int = 130) -> None:
    """Closed trades, five a week until `before`. `names` gives each stock its option type.
    Trades in a sideways market do badly, so that the learning page has something to find."""
    rng, store = np.random.default_rng(24), PaperStore(engine)
    monday = before - timedelta(days=before.weekday() + 7 * (count // 5))
    symbols = list(names)
    for i in range(count):
        opened = datetime.combine(
            monday + timedelta(days=7 * (i // 5) + i % 5), time(10, 30), IST
        )  # fmt: skip
        sideways, smc = bool(rng.random() < 0.4), bool(rng.random() < 0.5)
        # Closed the same day, or the next one at the same hours, which is never a Saturday.
        quick = float(rng.random() * 0.13) + (0.77 if i % 5 < 4 and rng.random() < 0.4 else 0)
        won = bool(rng.random() < 0.66 + (0.08 if smc else -0.08) - (0.4 if sideways else 0))
        symbol = symbols[i % len(symbols)]
        add(
            engine, store, i, opened, won=won, smc=smc, score=int(rng.integers(50, 80)),
            regime="SIDEWAYS" if sideways else "BULLISH", quick=quick,
            symbol=symbol, kind=names[symbol],
        )  # fmt: skip
    # The account is only valued when the contract of every trade is known.
    with session_factory(engine).begin() as session:
        for row in session.scalars(select(PositionRow)).all():
            seen = {"first_seen": row.opened_at.date(), "last_seen": row.closed_at.date()}
            session.merge(
                ContractRow(
                    **Contract.model_validate(row.state["plan"]["contract"]).model_dump(), **seen,
                    source=SYNTHETIC, data_ts=row.opened_at, received_ts=row.opened_at,
                    status="VALID",
                )
            )  # fmt: skip
