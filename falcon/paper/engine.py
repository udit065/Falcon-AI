"""Module 24, paper trading: made-up fills for real signals. Nothing here can reach a broker.

An entry is a limit order that lives as long as its signal. It fills at the ask plus slippage,
never above the plan's entry range. The size is asked from the risk manager at that moment,
against the account as it is stored, so each new position counts for the next one.

Exits come from `falcon.management` and never ask risk for permission.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from falcon.contracts import (
    Account,
    Contract,
    DataStatus,
    Decision,
    Evidence,
    MarketData,
    OptionType,
    RiskManager,
    Signal,
    Universe,
)
from falcon.core.clock import IST
from falcon.data.sessions import market_open
from falcon.management import (
    Advice,
    Held,
    ManagementConfig,
    Reason,
    Sale,
    advance,
    sell_all,
    usable,
)
from falcon.management.engine import deadline
from falcon.paper.config import PaperConfig
from falcon.paper.costs import breakeven, buy_price, order_cost, sell_price
from falcon.paper.store import Closing, PaperStore

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Entry:
    signal: Signal
    outcome: str  # WAITING, OPENED, MISSED or REFUSED
    reason: str


@dataclass(frozen=True)
class Managed:
    """One open position after a check."""

    id: str
    held: Held
    sales: tuple[Sale, ...] = ()
    warnings: tuple[str, ...] = field(default=())


class PaperEngine:
    def __init__(
        self,
        store: PaperStore,
        data: MarketData,
        universe: Universe,
        risk: RiskManager,
        account: Callable[[datetime], Account | None],
        config: PaperConfig,
        management: ManagementConfig,
    ) -> None:
        self.store = store
        self._data = data
        self._universe = universe
        self._risk = risk
        self._account = account
        self._config = config
        self._management = management

    # Entries

    def enter_all(self, now: datetime) -> list[Entry]:
        """Try every waiting BUY signal, the best first. One that fails does not stop the rest."""
        found = []
        for signal in self.store.waiting(now):
            try:
                found.append(self.enter(signal, now))
            except Exception as error:
                log.exception("The entry for %s failed", signal.symbol)
                found.append(Entry(signal, "WAITING", f"It failed ({type(error).__name__})."))
        return found

    def enter(self, signal: Signal, now: datetime) -> Entry:
        if signal.decision not in (Decision.BUY_CE, Decision.BUY_PE) or signal.plan is None:
            raise ValueError("Only BUY CE and BUY PE signals open a position.")
        before = self.store.outcome(signal.id)
        if before and before[0] != "WAITING":
            return Entry(signal, *before)
        outcome, reason = self._try(signal, now)
        if outcome == "WAITING" and now >= signal.expires_at:
            last = before[1] if before else "It was not looked at while it was valid."
            outcome, reason = "MISSED", f"The signal expired. {last}"
        if outcome != "OPENED":
            self.store.note(signal, now, outcome, reason)
        return Entry(signal, outcome, reason)

    def _try(self, signal: Signal, now: datetime) -> tuple[str, str]:
        cfg, plan = self._config, signal.plan
        assert plan is not None
        contract, today = plan.contract, now.astimezone(IST).date()
        if not signal.as_of <= now < signal.expires_at:
            return "WAITING", "The signal is not valid now."
        if not market_open(now):
            return "WAITING", "The market is closed."
        if deadline(contract, now, self._management)[0] <= now:
            return "REFUSED", "The option expires too soon."
        again = self._again(signal, now)
        if again:
            return "REFUSED", again
        stock = next((s for s in self._universe.stocks(today) if s.symbol == signal.symbol), None)
        if stock is None:
            return "WAITING", f"{signal.symbol} is not in today's F&O stock list."
        if self._listed(contract, now) != contract:
            return "REFUSED", f"{contract.trading_symbol} is not listed with these terms today."

        quote = self._data.quote(contract.instrument_key, now)
        if not usable(quote, now, cfg.max_quote_age_minutes):
            return "WAITING", "The option has no fresh bid and ask."
        if quote.provenance.data_ts < signal.as_of:
            return "WAITING", "The option's price is from before the signal."
        if quote.bid <= plan.stop_loss:
            return "REFUSED", (
                f"The option already sells at {quote.bid:.2f}, at or below the stop "
                f"{plan.stop_loss:.2f}."
            )
        if quote.ask > plan.entry_high:
            return "WAITING", (
                f"The option costs {quote.ask:.2f}; the entry range ends at {plan.entry_high:.2f}."
            )

        checked = self._risk.assess(stock, plan, now, self._data, self._account(now))
        if not checked.allowed:
            return "WAITING", "Risk: " + " ".join(c.detail for c in checked.blockers)
        traded = (quote.volume or 0) / contract.lot_size * cfg.max_volume_share_pct / 100
        lots = min(checked.lots, max(1, int(traded)))
        quantity = lots * contract.lot_size
        paid = buy_price(cfg, quote.ask, plan.entry_high, contract.tick_size)
        held = Held.bought(
            stock, plan, quote, now, paid,
            breakeven(cfg, today, paid, quantity, contract.tick_size), quantity,
            self._iv(contract, now),
        )  # fmt: skip
        costs = order_cost(cfg, today, paid * quantity, sell=False)
        reason = f"Bought {quantity} at {paid:.2f} ({lots} of {checked.lots} lots allowed)."
        payload = {
            "assessment": checked.model_dump(mode="json"),
            "quote": quote.model_dump(mode="json"),
        }
        if not self.store.open(signal, held, costs, reason, payload):
            return self.store.outcome(signal.id) or ("WAITING", "It could not be stored.")
        return "OPENED", reason

    def _again(self, signal: Signal, now: datetime) -> str | None:
        """Module 22's re-entry rule: a new trade in a stock needs a new, later signal."""
        cfg = self._config
        entries, left, is_open = self.store.recent(signal.symbol, now)
        if is_open:
            return f"{signal.symbol} already has an open position."
        if entries >= cfg.max_entries_per_stock_a_day:
            return f"{signal.symbol} was already bought {entries} times today."
        if left and signal.as_of < left + timedelta(minutes=cfg.reentry_wait_minutes):
            return (
                f"The last trade in {signal.symbol} closed at {left.astimezone(IST):%H:%M}; a new "
                f"signal counts only {cfg.reentry_wait_minutes:g} minutes later."
            )
        return None

    def _listed(self, contract: Contract, now: datetime) -> Contract | None:
        day = now.astimezone(IST).date()
        return next(
            (
                c for c in self._universe.contracts(contract.symbol, day)
                if (c.instrument_key, c.expiry) == (contract.instrument_key, contract.expiry)
            ),
            None,
        )  # fmt: skip

    def _iv(self, contract: Contract, now: datetime) -> float | None:
        chain = self._data.chain(contract.symbol, contract.expiry, now)
        if chain is None or chain.provenance.status is not DataStatus.VALID:
            return None
        leg = chain.leg(contract.strike, OptionType(contract.kind))
        return leg.greeks.iv if leg and leg.greeks else None

    # Exits

    def manage(
        self, now: datetime, evidence: Mapping[str, Sequence[Evidence]] | None = None
    ) -> list[Managed]:
        """Check every open position. `evidence` is by stock. One failure does not stop the rest."""
        positions, broken = self.store.held()
        found = []
        for id, held in positions.items():
            try:
                listed = self._listed(held.plan.contract, now)
                own = (evidence or {}).get(held.stock.symbol, ())
                advice = advance(held, now, self._data, self._management, own, listed)
                found.append(self._store(id, held, advice))
            except Exception as error:
                log.exception("The check of %s failed", held.stock.symbol)
                why = f"{held.stock.symbol} could not be checked ({type(error).__name__})."
                found.append(Managed(id, held, warnings=(why,)))
        if broken:
            log.error("%d open positions cannot be read and are not managed.", len(broken))
        return found

    def close(self, id: str, held: Held, now: datetime, reason: Reason, detail: str) -> Managed:
        """Sell what is left at the bid, for a reason found outside `falcon.management`."""
        quote = self._data.quote(held.plan.contract.instrument_key, now)
        if not usable(quote, now, self._management.max_quote_age_minutes):
            return Managed(id, held, warnings=("There is no fresh bid to sell at.",))
        return self._store(id, held, sell_all(held, quote.bid, now, reason, detail))

    def _store(self, id: str, before: Held, advice: Advice) -> Managed:
        closings = [self._closing(before, sale) for sale in advice.sales]
        if not self.store.update(id, before, advice.held, closings):
            why = f"{before.stock.symbol} was changed by another process; this check is dropped."
            return Managed(id, before, warnings=(why,))
        return Managed(id, advice.held, advice.sales, advice.warnings)

    def _closing(self, held: Held, sale: Sale) -> Closing:
        cfg, tick = self._config, held.plan.contract.tick_size
        price = sell_price(cfg, sale.price, tick) if sale.slips else sale.price
        day = sale.at.astimezone(IST).date()
        costs = order_cost(cfg, day, price * sale.quantity, sell=True)
        return Closing(sale.quantity, price, costs, sale.reason.value, sale.at)
