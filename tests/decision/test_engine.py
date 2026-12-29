from datetime import timedelta
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from falcon.contracts import (
    Bias,
    Component,
    ContractPick,
    DataStatus,
    Decision,
    Evidence,
    Probability,
    Provenance,
    TrapFinding,
    TrapKind,
    TrapReport,
    TrapState,
)
from falcon.decision import DecisionConfig, DecisionEngine
from falcon.decision.config import load
from falcon.testing import FakeMarket

MARKET = FakeMarket(days=30)
STOCK = MARKET.stock
AT = MARKET.end.replace(hour=11, minute=0)
UP, DOWN = Bias.BULLISH, Bias.BEARISH
CHANCE = Probability(
    target1=0.6, target2=0.4, stop_loss=0.3, expected_pnl_per_lot=100, expected_holding_days=2,
    calibrated=True, sample_size=500,
)  # fmt: skip


def evidence(bias=UP, strength=0.8, missing=(), at=AT, against=()):
    """One item for each component; `against` point the other way."""
    other = DOWN if bias is UP else UP
    return [
        Evidence.unknown(c, "t", "TESTCO", at, "no data")
        if c in missing
        else Evidence(
            component=c, engine="t", symbol="TESTCO", as_of=at, status=DataStatus.VALID,
            bias=other if c in against else bias, strength=strength, reasons=("because",),
            invalidation=("it turns",),
            provenance=(Provenance(source="t", data_ts=at, received_ts=at, quality=0.9),),
        )
        for c in Component
    ]  # fmt: skip


class Picker:
    """The option nearest the stock price."""

    def __init__(self, none=False):
        self.none = none

    def pick(self, stock, option_type, as_of, data, universe):
        chain = data.chain(stock.symbol, MARKET.expiry, as_of)
        leg = min(
            (x for x in chain.legs if x.contract.kind == option_type.value),
            key=lambda x: abs(x.contract.strike - chain.spot),
        )
        return ContractPick(
            symbol=stock.symbol, option_type=option_type, as_of=as_of,
            leg=None if self.none else leg, suitability=None if self.none else 0.8,
            reasons=("too illiquid" if self.none else "liquid",),
        )  # fmt: skip


class Traps:
    def __init__(self, **states):
        self.states = states

    def check(self, stock, option_type, as_of, data, **known):
        self.known = known
        return TrapReport(
            symbol=stock.symbol, option_type=option_type, as_of=as_of,
            findings=tuple(
                TrapFinding(
                    kind=k, detail=f"about {k}",
                    state=self.states.get(k, (TrapState.CLEAR,))[0],
                    blocks=self.states.get(k, (None, False))[1],
                )
                for k in TrapKind
            ),
        )  # fmt: skip


def broken(*_, **__):
    raise RuntimeError("broken")


def decide(
    items=None, *, at=AT, traps=None, picker=None, risk=lambda *_: (), chance=lambda *_: CHANCE,
    config=None, **known,
):  # fmt: skip
    """Everything is in order for a BUY, except what the test changes."""
    engine = DecisionEngine(
        picker or Picker(), traps or Traps(),
        DecisionConfig(**{"min_buy_score": 60} | (config or {})),
        risk=risk, probability=chance,
    )  # fmt: skip
    items = evidence(at=at) if items is None else items
    return engine.decide(STOCK, at, items, MARKET, MARKET, signal_id="s1", **known)


# New setups


@pytest.mark.parametrize(
    ("bias", "decision", "kind"),
    [(UP, Decision.BUY_CE, "CE"), (DOWN, Decision.BUY_PE, "PE")],
)
def test_a_buy_is_complete(bias, decision, kind):
    signal = decide(evidence(bias)).signal
    assert signal.decision is decision and signal.plan.contract.kind == kind
    assert signal.probability == CHANCE and signal.data_quality == 0.9
    assert signal.score == 80 and signal.coverage == 100
    assert any("trend_structure: because" in r for r in signal.reasons)
    assert "trend_structure: it turns" in signal.invalidation and len(signal.invalidation) > 2
    assert not any("Not a BUY" in r for r in signal.reasons)


def test_the_shipped_settings_never_say_buy():
    config = load()
    assert config.min_buy_score is None
    engine = DecisionEngine(
        Picker(), Traps(), config, risk=lambda *_: (), probability=lambda *_: CHANCE
    )
    signal = engine.decide(
        STOCK, AT, evidence(strength=1.0), MARKET, MARKET, signal_id="x", signals=()
    ).signal
    assert signal.decision is Decision.WATCH and signal.score == 100
    assert signal.plan is not None
    waiting = [r for r in signal.reasons if r.startswith("Not a BUY")]
    assert waiting == ["Not a BUY: no minimum score has been proven by backtests yet."]


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"config": {"min_buy_score": 90}}, "score 80.0 is below 90"),
        ({"config": {"buy_min_lead": 85}}, "85 needed"),
        ({"items": evidence(strength=1, missing=(Component.TREND_STRUCTURE, Component.CHAIN_GREEKS,
                                                 Component.SMC))}, "only 60 of 100"),
        ({"at": AT.replace(hour=9, minute=20)}, "from 09:30 to 15:00"),
        ({"at": MARKET.end}, "from 09:30 to 15:00"),
        ({"risk": None}, "risk was not checked"),
        ({"risk": lambda *_: ("too many positions",)}, "risk: too many positions"),
        ({"risk": broken}, "risk check failed"),
        ({"chance": None}, "probability of success is UNKNOWN"),
        ({"chance": lambda *_: None}, "probability of success is UNKNOWN"),
        ({"chance": broken}, "probability of success is UNKNOWN"),
        ({"chance": lambda *_: CHANCE.model_copy(update={"calibrated": False})}, "not validated"),
        ({"chance": lambda *_: CHANCE.model_copy(update={"expected_pnl_per_lot": -50.0})},
         "lose 50 rupees"),
        ({"traps": Traps(duplicate_signal=(TrapState.TRAP, True))}, "about duplicate_signal"),
    ],
)  # fmt: skip
def test_one_missing_condition_makes_it_a_watch(change, why):
    signal = decide(**change).signal
    assert signal.decision is Decision.WATCH and signal.plan is not None
    waiting = [r for r in signal.reasons if r.startswith("Not a BUY")]
    assert len(waiting) == 1 and why in waiting[0]


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"items": []}, "Only 0 of 100"),
        ({"items": evidence(strength=0.2)}, "below 25"),
        ({"items": evidence(against=(Component.TREND_STRUCTURE, Component.CHAIN_GREEKS,
                                     Component.SMC, Component.AI_MODEL))}, "No clear direction"),
        ({"problems": ["The stock price is STALE."]}, "STALE"),
        ({"picker": Picker(none=True)}, "too illiquid"),
        ({"picker": SimpleNamespace(pick=broken)}, "Strike selection failed"),
        ({"traps": SimpleNamespace(check=broken)}, "trap checks failed"),
        ({"traps": Traps(stale_data=(TrapState.TRAP, True))}, "Blocked by stale_data"),
        ({"traps": Traps(wide_spread=(TrapState.UNKNOWN, True))}, "wide_spread (UNKNOWN)"),
        ({"traps": Traps(duplicate_signal=(TrapState.UNKNOWN, True))},
         "duplicate_signal (UNKNOWN)"),
        ({"traps": Traps(duplicate_signal=(TrapState.TRAP, True),
                         event_risk=(TrapState.TRAP, True))}, "event_risk"),
        ({"config": {"plan": {"min_risk_reward": 50}}}, "No trade plan"),
    ],
)  # fmt: skip
def test_no_trade(change, why):
    signal = decide(**change).signal
    assert signal.decision is Decision.NO_TRADE and signal.plan is None
    assert any(why in r for r in signal.reasons), signal.reasons


def test_failures_are_reported():
    assert set(decide(picker=SimpleNamespace(pick=broken)).failures) == {"strikes"}
    assert set(decide(traps=SimpleNamespace(check=broken)).failures) == {"traps"}
    assert set(decide(risk=broken, chance=broken).failures) == {"risk", "probability"}


def test_trap_warnings_and_unknown_checks_are_shown():
    traps = Traps(
        vwap_trap=(TrapState.TRAP, False), event_risk=(TrapState.UNKNOWN, False)
    )  # fmt: skip
    signal = decide(evidence(missing=(Component.AI_MODEL,)), traps=traps, signals=()).signal
    assert signal.decision is Decision.BUY_CE
    assert "TRAP vwap_trap: about vwap_trap" in signal.risk_warnings
    assert "UNKNOWN event_risk: about event_risk" in signal.risk_warnings
    assert "ai_model: no data" in signal.risk_warnings
    assert traps.known["signals"] == () and traps.known["signal_id"] == "s1"


def test_an_opposite_buy_that_is_still_valid_prevents_a_buy():
    earlier = AT - timedelta(minutes=5)
    put = decide(evidence(DOWN, at=earlier), at=earlier).signal
    assert put.decision is Decision.BUY_PE
    signal = decide(signals=[put]).signal
    assert signal.decision is Decision.WATCH
    assert any("BUY PE signal for this stock is still valid" in r for r in signal.reasons)


def test_wrong_settings_are_refused():
    for bad in (
        {"min_buy_score": 10},
        {"buy_min_coverage": 40},
        {"buy_min_lead": 5},
        {"entry_from": "15:30"},
        {"plan": {"target_ranges": (1, 1, 2)}},
    ):
        with pytest.raises(ValidationError):
            DecisionConfig(**bad)


# Open positions


def review(items=None, *, bias=UP, later=30, quote=None, **known):
    entry = decide(evidence(bias)).signal
    now = AT + timedelta(minutes=later)
    items = evidence(bias, at=now) if items is None else items
    source = MARKET
    if quote is not None:
        def ask(key, as_of):
            real = MARKET.quote(key, AT)
            stamp = Provenance(source="t", data_ts=as_of, received_ts=as_of,
                               status=quote.get("status", DataStatus.VALID))  # fmt: skip
            bid = quote["bid"](entry.plan)
            return real.model_copy(update={"bid": bid, "ask": bid + 0.1, "provenance": stamp})

        source = SimpleNamespace(quote=ask)
    engine = DecisionEngine(Picker(), Traps(), DecisionConfig())
    return engine.review(entry, STOCK, now, items, source, signal_id="s2", **known).signal, entry


NOW = AT + timedelta(minutes=30)
NEAR = {"bid": lambda plan: plan.entry}


@pytest.mark.parametrize("bias", [UP, DOWN])
def test_hold_while_nothing_changed(bias):
    signal, entry = review(bias=bias, quote=NEAR)
    assert signal.decision is Decision.HOLD and signal.plan == entry.plan
    assert signal.score == 80 and signal.id == "s2"


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"quote": {"bid": lambda p: p.stop_loss}}, "the stop is"),
        ({"quote": {"bid": lambda p: p.target3}}, "target 3 is"),
        ({"items": evidence(DOWN, at=NOW), "quote": NEAR}, "evidence turned"),
        ({"exits": ["Trailing stop hit."], "quote": NEAR}, "Trailing stop hit."),
        ({"later": 60 * 24 * 40, "items": [], "quote": NEAR}, "expires on"),
    ],
)
def test_exit(change, why):
    signal, entry = review(**change)
    assert signal.decision is Decision.EXIT
    assert why in signal.reasons[0]
    assert signal.plan.contract == entry.plan.contract  # EXIT closes this one; it opens nothing.


def test_missing_data_is_a_hold_with_a_warning():
    stale = {"bid": lambda p: p.stop_loss / 2, "status": DataStatus.STALE}
    signal, _ = review(items=[], quote=stale)
    assert signal.decision is Decision.HOLD
    text = " ".join(signal.risk_warnings)
    assert "stop and targets not checked" in text and "Only 0 of 100" in text


def test_only_a_bought_option_can_be_reviewed():
    watch = decide(risk=None).signal
    engine = DecisionEngine(Picker(), Traps(), DecisionConfig())
    with pytest.raises(ValueError, match="BUY signal"):
        engine.review(watch, STOCK, AT, [], MARKET, signal_id="s2")
    bought = decide().signal
    with pytest.raises(ValueError, match="opened after"):
        engine.review(bought, STOCK, AT - timedelta(minutes=1), [], MARKET, signal_id="s2")
