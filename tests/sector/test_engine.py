import json
from datetime import datetime, timedelta

import numpy as np
import pytest
import yaml
from market_helpers import CLOSE, Market, bar, compound, path
from pydantic import ValidationError

from falcon.contracts import Bias, Component, DataStatus, Timeframe
from falcon.core import config
from falcon.core.clock import IST
from falcon.data.config import load as load_data
from falcon.regime.config import RegimeConfig
from falcon.sector.config import SectorConfig
from falcon.sector.engine import SectorEngine, rotation
from falcon.sector.series import Series, load
from falcon.sector.strength import Break, Phase, find_break, relative

NIFTY = "NSE_INDEX|Nifty 50"
IT = "NSE_INDEX|Nifty IT"
CFG = SectorConfig(
    sectors={
        "it": {"index": IT, "stocks": ["AAA", "BBB", "CCC", "DDD"]},
        "power": {"stocks": ["PPP", "QQQ", "RRR"]},
        "metals": {"index": "NSE_INDEX|Nifty Metal", "stocks": ["MMM"]},
    }
)
STOCKS = ["AAA", "BBB", "CCC", "DDD", "PPP", "QQQ", "RRR", "MMM", "ZZZ"]


def market(sector=0.003, edit=None, nifty=0.0005, **drifts):
    """AAA leads its sector and DDD trails it unless told otherwise."""
    drift = {"AAA": 0.004, "BBB": 0.001, "CCC": -0.001, "DDD": -0.004} | drifts
    closes = {NIFTY: path(130, nifty, seed=1), IT: path(130, sector, seed=2)}
    closes["NSE_INDEX|Nifty Metal"] = path(130, -0.003, seed=3)
    for i, name in enumerate(STOCKS):
        base = sector if name in "AAABBBCCCDDD" else 0.0
        closes[f"NSE_EQ|{name}"] = path(130, base + drift.get(name, 0.0), seed=10 + i)
    for key, change in (edit or {}).items():
        closes[key] = change(closes[key])
    return Market(closes, STOCKS)


def run(m, symbol="AAA", as_of=CLOSE):
    stock = next(s for s in m.listed if s.symbol == symbol)
    (evidence,) = SectorEngine(CFG).evaluate(stock, as_of, m, m)
    return evidence


def test_leader_of_a_leading_sector_is_bullish():
    e = run(market())
    assert e.component is Component.REGIME and e.bias is Bias.BULLISH and e.strength > 0.6
    m = e.metrics
    assert (m["phase"], m["role"], m["stock_rank"], m["sector_rank"]) == ("LEADING", "LEADER", 1, 1)
    assert m["leaders"] == ["AAA", "BBB"] and m["sectors_ranked"] == 3 and e.invalidation
    json.dumps(m)


def test_laggard_of_a_falling_sector_is_bearish():
    e = run(market(sector=-0.003), "DDD")
    assert e.bias is Bias.BEARISH and e.metrics["role"] == "LAGGARD"
    assert e.metrics["phase"] == "LAGGING"


def test_laggard_in_a_strong_sector_is_warned_about():
    e = run(market(sector=0.006), "DDD")
    assert e.metrics["role"] == "LAGGARD"
    assert e.strength < run(market(sector=0.006)).strength
    if e.bias is Bias.BULLISH:
        assert any("lags its sector" in w for w in e.warnings)


def test_falling_less_than_the_market_is_not_bullish():
    e = run(market(sector=-0.002, nifty=-0.012, AAA=0.006))
    assert e.metrics["sector_vs_market_score"] > 0.5 and e.metrics["sector_trend"] < 0
    assert e.bias is not Bias.BULLISH


@pytest.mark.parametrize(
    ("long", "short", "phase"),
    [
        (0.003, 0.003, Phase.LEADING), (0.003, -0.003, Phase.WEAKENING),
        (-0.003, -0.003, Phase.LAGGING), (-0.003, 0.003, Phase.IMPROVING),
    ],
)  # fmt: skip
def test_rotation_phases(long, short, phase):
    line = 100 * np.exp(np.cumsum([0, *[long] * 60, *[short] * 10]))
    days = tuple(datetime(2026, 1, 1).date() + timedelta(days=i) for i in range(71))  # noqa: DTZ001
    flat = Series("m", days, np.full(71, 100.0), CLOSE)
    own = Series("s", days, line, CLOSE)
    r = relative(own, flat, 60, 10, 0.9)
    assert r.phase is phase
    # 50 days one way and 10 the other, worked out by hand.
    assert r.long_pct == pytest.approx((np.exp(50 * long + 10 * short) - 1) * 100)
    assert r.short_pct == pytest.approx((np.exp(10 * short) - 1) * 100)
    assert relative(own, flat, 60, 10, 0.9, back=10).short_pct == pytest.approx(
        (np.exp(10 * long) - 1) * 100
    )


def test_breakout_must_hold():
    def look(*tail):
        closes = np.array([100.0, 101.0] * 25 + list(tail))
        days = tuple(CLOSE.date() - timedelta(days=len(closes) - i) for i in range(len(closes)))
        return find_break(Series("x", days, closes, CLOSE), 20, 3, 0.25)

    assert look(100, 104) == (Break.BREAKOUT, 101.0)
    assert look(104, 100.5) == (Break.NONE, None)  # Failed: back under the old high.
    assert look(100, 97) == (Break.BREAKDOWN, 100.0)
    assert look(100, 101.1) == (Break.NONE, None)  # Inside the buffer.


def test_sector_without_an_index_uses_its_stocks():
    m = market(PPP=0.004, QQQ=0.004, RRR=0.004)
    e = run(m, "PPP")
    assert e.status is DataStatus.VALID and e.metrics["sector_source"] == "power basket"
    del m.closes["NSE_EQ|QQQ"]
    assert run(Market(m.closes, STOCKS), "PPP").status is DataStatus.UNKNOWN


def test_missing_data_is_unknown():
    assert "no sector" in run(market(), "ZZZ").warnings[0]
    for key in (NIFTY, IT, "NSE_EQ|AAA"):
        m = market()
        del m.closes[key]
        e = run(m)
        assert e.status is DataStatus.UNKNOWN and e.strength is None and key in e.warnings[0]
    short = market(edit={"NSE_EQ|AAA": lambda c: c[-30:]})
    assert run(short).status is DataStatus.UNKNOWN


def test_split_is_a_conflict_and_does_not_touch_the_others():
    m = overnight(market(edit={"NSE_EQ|AAA": lambda c: compound(c, -5, np.log(0.5))}))
    assert run(m).status is DataStatus.CONFLICTING
    e = run(m, "BBB")
    assert e.status is DataStatus.VALID and e.metrics["stocks_ranked"] == 3
    assert any("1 stocks" in w for w in e.warnings)


class Edited(Market):
    def __init__(self, source, change):
        super().__init__(source.closes, STOCKS)
        self.change = change

    def candles(self, key, timeframe, as_of, limit):
        return self.change(key, timeframe, list(super().candles(key, timeframe, as_of, limit)))


def overnight(source):
    """The same closes, but a fall of a quarter or more is there from the opening on."""

    def change(key, tf, bars):
        return [bar(b.start, tf, b.close, b.close) if b.close < b.open * 0.75 else b for b in bars]

    return Edited(source, change)


def test_a_crash_during_the_session_is_not_a_split():
    """As PB Fintech on 24 September 2026: 10% lower at the opening, 36% at the close."""
    m = market(edit={"NSE_EQ|AAA": lambda c: compound(c, -5, np.log(0.64))})

    def change(key, tf, bars):
        return [
            bar(b.start, tf, b.open * 0.9, b.close) if b.close < b.open * 0.75 else b for b in bars
        ]

    assert run(Edited(m, change)).status is DataStatus.VALID
    assert run(overnight(m)).status is DataStatus.CONFLICTING


def test_stale_and_duplicate_candles():
    def cut(target):
        def change(key, tf, bars):
            old = [b for b in bars if b.start.date() < CLOSE.date()]
            return old if key == target else bars

        return Edited(market(), change)

    assert run(cut("NSE_EQ|AAA")).status is DataStatus.STALE
    assert run(cut(IT)).status is DataStatus.STALE
    assert run(cut(NIFTY)).status is DataStatus.STALE
    assert run(Edited(market(), lambda k, tf, bars: bars + bars[-2:])) == run(market())

    def clash(key, tf, bars):
        if key == "NSE_EQ|AAA" and tf is Timeframe.D1:
            b = bars[-1]
            return [*bars, bar(b.start, tf, b.open, b.close * 1.01)]
        return bars

    assert run(Edited(market(), clash)).status is DataStatus.CONFLICTING


def test_today_counts_before_the_daily_bar_exists():
    """During the day the last price comes from the 15-minute bars, up to that moment only."""
    m = market(edit={"NSE_EQ|AAA": lambda c: compound(c, -1, 0.05)})
    noon = CLOSE.replace(hour=12, minute=5)
    s = load(m, "NSE_EQ|AAA", noon, 100)
    assert s.days[-1] == CLOSE.date() and s.end == CLOSE.replace(hour=12, minute=0)
    before, close = m.closes["NSE_EQ|AAA"][-2:]
    assert s.last == pytest.approx(before + (close - before) * 11 / 25)
    e = run(m, as_of=noon)
    assert e.status is DataStatus.VALID and all(p.data_ts <= noon for p in e.provenance)


def test_later_candles_never_change_an_earlier_answer():
    m = market()
    cut = {k: c[:-10] for k, c in m.closes.items()}
    past = datetime(2026, 12, 9, 15, 30, tzinfo=IST)

    class Shorter(Market):
        """The same history, ending ten sessions earlier."""

        def candles(self, key, timeframe, as_of, limit):
            full = Market.candles(m, key, timeframe, as_of, limit)
            return tuple(b for b in full if b.start <= past)

    assert run(m, as_of=past) == run(Shorter(cut, STOCKS), as_of=past)


def test_one_view_serves_every_stock_even_through_wrappers():
    class Memo:
        def __init__(self, source):
            self.source = source

        def __getattr__(self, name):
            return getattr(self.source, name)

    m, engine = market(), SectorEngine(CFG)
    engine.evaluate(m.listed[0], CLOSE, Memo(m), Memo(m))
    reads = m.reads
    for stock in m.listed[:4]:
        engine.evaluate(stock, CLOSE, Memo(m), Memo(m))
    assert m.reads == reads
    other = market(sector=-0.003)
    assert engine.evaluate(other.listed[0], CLOSE, other, other)[0].bias is not Bias.BULLISH


def test_a_benchmark_that_arrives_late_is_seen():
    m = market()
    nifty = m.closes.pop(NIFTY)
    assert run(m).status is DataStatus.UNKNOWN
    m.closes[NIFTY] = nifty
    assert run(m).status is DataStatus.VALID


def test_rotation_table():
    m = market(PPP=0.001, QQQ=0.001, RRR=0.001)
    table = rotation(m, m, CLOSE, CFG)
    assert [r["sector"] for r in table] == ["it", "power", "metals"]
    assert table[0]["developing"] and not table[-1]["developing"]
    assert table[0]["leaders"][0] == "AAA"
    json.dumps(table)


def test_shipped_config():
    cfg = config.load("sector", SectorConfig)
    regime = config.load("regime", RegimeConfig)
    assert len(cfg.sectors) == 21 and len(cfg.sector_by_symbol) == 225
    assert set(regime.cyclical + regime.defensive) <= set(cfg.sectors)
    needed = {cfg.benchmark, regime.bank_index, regime.vix, regime.midcap_index}
    needed |= {s.index for s in cfg.sectors.values() if s.index}
    assert needed <= set(load_data().context_indices)  # Or the engines would never get prices.


def test_config_rejects_a_stock_in_two_sectors():
    text = "sectors: {a: {stocks: [X]}, b: {stocks: [X]}}"
    with pytest.raises(ValidationError, match="more than one sector"):
        SectorConfig.model_validate(yaml.safe_load(text))
