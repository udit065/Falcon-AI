"""The data that pieces hand to each other. All models are immutable."""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Any, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from falcon.contracts.enums import (
    Bias,
    Component,
    DataStatus,
    Decision,
    OptionType,
    RiskRule,
    RiskState,
    Timeframe,
    TrapKind,
    TrapState,
)
from falcon.core.safety import assert_tradeable_underlying

Price = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Finite = Annotated[float, Field(allow_inf_nan=False)]


class Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Provenance(Model):
    source: str
    data_ts: AwareDatetime
    received_ts: AwareDatetime
    status: DataStatus = DataStatus.VALID
    quality: Unit | None = None


class Stock(Model):
    symbol: str
    instrument_key: str
    sector: str | None = None

    @model_validator(mode="after")
    def _stock_only(self) -> Self:
        assert_tradeable_underlying(self.symbol)
        if not self.instrument_key.startswith("NSE_EQ|"):
            raise ValueError("A tradeable underlying must be an NSE_EQ instrument.")
        return self


class Contract(Model):
    """A stock future (data only) or a stock option."""

    instrument_key: str
    symbol: str
    kind: Literal["FUT", "CE", "PE"]
    expiry: date
    strike: Price | None = None
    lot_size: Annotated[int, Field(gt=0)]
    tick_size: Price
    trading_symbol: str

    @model_validator(mode="after")
    def _check(self) -> Self:
        assert_tradeable_underlying(self.symbol)
        if (self.kind == "FUT") != (self.strike is None):
            raise ValueError("Options need a strike; futures must not have one.")
        return self


class Candle(Model):
    start: AwareDatetime
    timeframe: Timeframe
    open: Price
    high: Price
    low: Price
    close: Price
    volume: Annotated[float, Field(ge=0)]
    oi: Annotated[float, Field(ge=0)] | None = None

    @model_validator(mode="after")
    def _range(self) -> Self:
        if self.high < max(self.open, self.close) or self.low > min(self.open, self.close):
            raise ValueError("High and low must contain open and close.")
        return self


class Quote(Model):
    instrument_key: str
    ltp: Price
    bid: Price | None = None
    ask: Price | None = None
    bid_qty: int | None = None
    ask_qty: int | None = None
    volume: float | None = None
    oi: float | None = None
    vwap: Price | None = None
    provenance: Provenance

    @property
    def spread_pct(self) -> float | None:
        if self.bid is None or self.ask is None or self.ask < self.bid:
            return None
        return (self.ask - self.bid) / ((self.ask + self.bid) / 2) * 100


class Greeks(Model):
    """Per share. Theta is per calendar day; vega and rho are per one percentage point."""

    iv: Annotated[float, Field(gt=0, description="0.25 means 25%")]
    delta: Annotated[float, Field(ge=-1, le=1)]
    gamma: Finite
    theta: Finite
    vega: Finite
    rho: Finite | None = None
    origin: Literal["exchange_feed", "model"]


class OptionLeg(Model):
    contract: Contract
    quote: Quote
    prev_oi: float | None = None
    greeks: Greeks | None = None


class OptionChain(Model):
    symbol: str
    expiry: date
    spot: Price
    legs: tuple[OptionLeg, ...]
    provenance: Provenance

    def leg(self, strike: float, option_type: OptionType) -> OptionLeg | None:
        for leg in self.legs:
            if leg.contract.kind == option_type.value and leg.contract.strike == strike:
                return leg
        return None


class Evidence(Model):
    """One engine's view on one scoring component, for one stock, at one moment.

    `strength` says how strongly the evidence supports `bias`; it is not a
    probability. When data is missing, return `Evidence.unknown(...)`: never a
    guess and never a neutral 0.5.
    """

    component: Component
    engine: str
    symbol: str
    as_of: AwareDatetime
    status: DataStatus
    bias: Bias
    strength: Unit | None
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    invalidation: tuple[str, ...] = ()
    metrics: dict[str, Any] = Field(default_factory=dict)
    provenance: tuple[Provenance, ...] = ()

    @model_validator(mode="after")
    def _honest(self) -> Self:
        if self.status is DataStatus.VALID:
            if self.strength is None or self.bias is Bias.UNKNOWN:
                raise ValueError("Valid evidence needs a bias and a strength.")
            if not self.reasons or not self.provenance:
                raise ValueError("Valid evidence needs a reason and its data source.")
        elif self.strength is not None or self.bias is not Bias.UNKNOWN:
            raise ValueError("Without valid data, bias is UNKNOWN and strength is None.")
        if any(p.data_ts > self.as_of for p in self.provenance):
            raise ValueError("Evidence uses data from after its as_of time (look-ahead).")
        return self

    @classmethod
    def unknown(
        cls,
        component: Component,
        engine: str,
        symbol: str,
        as_of: AwareDatetime,
        warning: str,
        status: DataStatus = DataStatus.UNKNOWN,
    ) -> Self:
        return cls(
            component=component, engine=engine, symbol=symbol, as_of=as_of, status=status,
            bias=Bias.UNKNOWN, strength=None, warnings=(warning,),
        )  # fmt: skip


class ContractPick(Model):
    """Module 9 output: the most suitable option, or the reason there is none."""

    symbol: str
    option_type: OptionType
    as_of: AwareDatetime
    leg: OptionLeg | None
    suitability: Unit | None
    reasons: tuple[str, ...]
    rejected: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _matches(self) -> Self:
        if self.leg is not None:
            c = self.leg.contract
            if c.kind != self.option_type.value or c.symbol != self.symbol:
                raise ValueError("The picked contract is for another stock or option type.")
        return self


class Probability(Model):
    """Module 18. `calibrated` is True only with out-of-sample evidence behind the number."""

    target1: Unit
    target2: Unit
    stop_loss: Unit
    expected_pnl_per_lot: Finite
    expected_holding_days: Annotated[float, Field(ge=0)]
    calibrated: bool
    sample_size: Annotated[int, Field(ge=0)]
    expected_move_pct: Finite | None = Field(
        default=None, description="Of the premium, before slippage and charges"
    )
    expectancy_r: Finite | None = Field(
        default=None, description="Expected result after costs, in units of the planned risk"
    )
    model_id: str | None = Field(default=None, description="The registered model behind it")

    @model_validator(mode="after")
    def _possible(self) -> Self:
        if self.target2 > self.target1 + 1e-9:
            raise ValueError("Target 2 cannot be more likely than target 1.")
        return self


class TradePlan(Model):
    """Prices are option premiums, not stock prices."""

    contract: Contract
    entry: Price
    entry_low: Price
    entry_high: Price
    stop_loss: Price
    target1: Price
    target2: Price
    target3: Price
    risk_reward: Annotated[float, Field(gt=0)]
    expected_holding: str

    @model_validator(mode="after")
    def _long_option(self) -> Self:
        if self.contract.kind == "FUT":
            raise ValueError("Falcon AI trades options only.")
        ladder = (self.stop_loss, self.entry_low, self.entry, self.entry_high)
        if not (ladder[0] < ladder[1] <= ladder[2] <= ladder[3] < self.target1):
            raise ValueError("A long option needs stop < entry range < target 1.")
        if not self.target1 < self.target2 < self.target3:
            raise ValueError("Targets must rise.")
        return self


class Signal(Model):
    """The one output that the dashboard, Telegram and paper trading all read."""

    id: str
    symbol: str
    decision: Decision
    as_of: AwareDatetime
    expires_at: AwareDatetime
    score: Annotated[float, Field(ge=0, le=100)]
    coverage: Annotated[float, Field(ge=0, le=100, description="Weight that had valid data")]
    data_quality: Unit | None
    plan: TradePlan | None = None
    probability: Probability | None = None
    evidence: tuple[Evidence, ...]
    reasons: tuple[str, ...] = Field(min_length=1)
    risk_warnings: tuple[str, ...] = ()
    invalidation: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> Self:
        assert_tradeable_underlying(self.symbol)
        if self.expires_at <= self.as_of:
            raise ValueError("A signal must expire after it is made.")
        if any(e.symbol != self.symbol or e.as_of > self.as_of for e in self.evidence):
            raise ValueError("Evidence is for another stock, or from after the signal.")
        entry = {Decision.BUY_CE: "CE", Decision.BUY_PE: "PE"}.get(self.decision)
        if entry:
            if self.plan is None or not self.invalidation:
                raise ValueError("A buy signal needs a trade plan and invalidation conditions.")
            if self.plan.contract.kind != entry or self.plan.contract.symbol != self.symbol:
                raise ValueError("The plan's contract does not match the decision.")
        return self


class ExternalItem(Model):
    """One fact from outside the price feed: news, results, a corporate action, a foreign close.

    `data_ts` is when it was published. Where the source does not say, it is when Falcon AI
    first saw it, which is later and so never looks ahead.
    """

    kind: Annotated[str, Field(pattern=r"^[a-z_]{1,24}$")]
    key: Annotated[str, Field(min_length=1, description="Names the fact within its kind")]
    symbol: str | None = Field(default=None, description="None means the whole market")
    disclosed: bool = Field(description="True only for a disclosed fact, never for an inference")
    url: str | None = None
    payload: dict[str, Any]
    provenance: Provenance


class ScheduledEvent(Model):
    """A dated event that can move a stock, such as results or a board meeting."""

    name: str
    on: date
    symbol: str | None = Field(default=None, description="None means the whole market")
    provenance: Provenance


class TrapFinding(Model):
    """The answer of one Module 19 check."""

    kind: TrapKind
    state: TrapState
    blocks: bool = False
    detail: str = Field(min_length=1)
    metrics: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.blocks and self.state is TrapState.CLEAR:
            raise ValueError("A clear check cannot block a trade.")
        return self


class TrapReport(Model):
    """Module 19 output for buying one option type on one stock.

    A blocked setup must not become a buy signal. A check without data is UNKNOWN,
    never CLEAR, and every check is always listed.
    """

    symbol: str
    option_type: OptionType
    as_of: AwareDatetime
    findings: tuple[TrapFinding, ...]

    @model_validator(mode="after")
    def _every_check_once(self) -> Self:
        if sorted(f.kind for f in self.findings) != sorted(TrapKind):
            raise ValueError("A trap report needs each check exactly once.")
        return self

    def of(self, state: TrapState) -> tuple[TrapFinding, ...]:
        return tuple(f for f in self.findings if f.state is state)

    @property
    def blockers(self) -> tuple[TrapFinding, ...]:
        return tuple(f for f in self.findings if f.blocks)

    @property
    def blocked(self) -> bool:
        return bool(self.blockers)


class Fill(Model):
    """One simulated execution. Buying opens a position and selling only ever closes one.

    Only a closing price can be 0: an option that expires worthless.
    """

    id: str
    side: Literal["OPEN", "CLOSE"]
    quantity: Annotated[int, Field(gt=0, description="Shares, not lots")]
    price: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    costs: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.0
    at: AwareDatetime

    @model_validator(mode="after")
    def _bought_for_something(self) -> Self:
        if self.side == "OPEN" and self.price == 0:
            raise ValueError("Nothing can be bought for a price of 0.")
        return self


class Position(Model):
    """One long option from entry to exit, open or closed.

    The quantity comes from the fills, so it cannot disagree with them, and it can
    never fall below zero.
    """

    id: str
    signal_id: str
    stock: Stock
    contract: Contract
    stop_loss: Price
    fills: tuple[Fill, ...] = Field(min_length=1, description="Oldest first")

    @model_validator(mode="after")
    def _long_only(self) -> Self:
        if self.contract.kind == "FUT":
            raise ValueError("Falcon AI trades options only.")
        if self.contract.symbol != self.stock.symbol:
            raise ValueError("The contract is for another stock.")
        if self.fills[0].side != "OPEN" or any(f.side == "OPEN" for f in self.fills[1:]):
            raise ValueError("A position has one opening fill, and it comes first.")
        if any(b.at < a.at for a, b in zip(self.fills, self.fills[1:], strict=False)):
            raise ValueError("Fills must be in time order.")
        if len({f.id for f in self.fills}) != len(self.fills):
            raise ValueError("The same fill is listed twice.")
        if sum(f.quantity for f in self.fills[1:]) > self.fills[0].quantity:
            raise ValueError("More was closed than was opened: that would be a short position.")
        return self

    @property
    def entry(self) -> Fill:
        return self.fills[0]

    def quantity_at(self, as_of: datetime) -> int:
        """Shares held at `as_of`: 0 before the entry and after the last exit."""
        return sum(
            f.quantity if f.side == "OPEN" else -f.quantity for f in self.fills if f.at <= as_of
        )


class EquityMark(Model):
    """What the account was worth at one moment."""

    at: AwareDatetime
    equity: Finite


class Account(Model):
    """The paper account as the risk rules need it.

    `marks` holds recorded values. It must include at least the highest since
    `drawdown_reset_at` and the lowest of the current day; more is fine.
    """

    positions: tuple[Position, ...] = Field(default=(), description="All of them, also closed")
    marks: tuple[EquityMark, ...] = ()
    halted: bool = Field(description="The emergency stop is on")
    halt_reason: str | None = None
    drawdown_reset_at: AwareDatetime | None = Field(
        default=None, description="When the owner last accepted a drawdown and went on"
    )

    @model_validator(mode="after")
    def _no_duplicates(self) -> Self:
        if len({p.id for p in self.positions}) != len(self.positions):
            raise ValueError("The same position is listed twice.")
        if len({p.signal_id for p in self.positions}) != len(self.positions):
            raise ValueError("Two positions come from the same signal.")
        return self


class RiskCheck(Model):
    """The answer of one portfolio rule. `max_lots` is what this rule alone would allow."""

    rule: RiskRule
    state: RiskState
    blocks: bool = False
    detail: str = Field(min_length=1)
    max_lots: Annotated[int, Field(ge=0)] | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.blocks and self.state is RiskState.PASS:
            raise ValueError("A passed check cannot block a trade.")
        if self.state is RiskState.BREACH and not self.blocks:
            raise ValueError("A broken limit always blocks.")
        return self


class RiskAssessment(Model):
    """Module 21 output for one planned trade: whether it may be opened, and how large.

    It is about new trades only. Risk never stops an exit.
    """

    symbol: str
    as_of: AwareDatetime
    lots: Annotated[int, Field(ge=0)]
    quantity: Annotated[int, Field(ge=0, description="Shares: lots times lot size")]
    premium: Annotated[float, Field(ge=0, description="Rupees, at the worst allowed entry")]
    risk: Annotated[float, Field(ge=0, description="Rupees lost if the stop is hit")]
    checks: tuple[RiskCheck, ...]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if sorted(c.rule for c in self.checks) != sorted(RiskRule):
            raise ValueError("A risk assessment needs each rule exactly once.")
        if self.blockers and self.lots:
            raise ValueError("A blocked trade has no size.")
        if not self.blockers and not self.lots:
            raise ValueError("A trade without a size needs the rule that blocks it.")
        if any(c.max_lots is not None and self.lots > c.max_lots for c in self.checks):
            raise ValueError("The size is above what one of the rules allows.")
        return self

    @property
    def blockers(self) -> tuple[RiskCheck, ...]:
        return tuple(c for c in self.checks if c.blocks)

    @property
    def allowed(self) -> bool:
        return not self.blockers


class ScenarioResult(Model):
    """What a sudden change would do to all open positions together."""

    name: str
    pnl: Finite
    assumed_total_loss: tuple[str, ...] = Field(
        default=(), description="Positions that could not be priced, counted as fully lost"
    )


class PortfolioRisk(Model):
    """The whole paper account at one moment. None means UNKNOWN: a price was missing or old."""

    as_of: AwareDatetime
    capital: Price
    cash: Finite
    equity: Finite | None
    day_pnl: Finite | None
    day_low_pnl: Finite | None = Field(description="The worst value of today, never above 0")
    drawdown_pct: Annotated[float, Field(ge=0)] | None
    open_positions: Annotated[int, Field(ge=0)]
    premium_deployed: Annotated[float, Field(ge=0)]
    premium_at_risk: Annotated[float, Field(ge=0, description="Lost if every stop is hit")]
    by_stock: dict[str, float] = Field(default_factory=dict)
    by_sector: dict[str, float] = Field(default_factory=dict)
    correlated: tuple[tuple[str, str], ...] = ()
    scenarios: tuple[ScenarioResult, ...] = ()
    halted: bool | None
    warnings: tuple[str, ...] = ()
