"""A paper account on a real database, with one stock and one option priced by hand."""

import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "management"))
from option_helpers import ENTRY, STOCK, Script, option, plan  # noqa: E402

from falcon.contracts import Decision, Signal  # noqa: E402
from falcon.core.db import Contract, UniverseMember, session_factory  # noqa: E402
from falcon.management import ManagementConfig  # noqa: E402
from falcon.paper import PaperEngine, PaperStore, load  # noqa: E402
from falcon.pipeline.store import ScanStore  # noqa: E402
from falcon.risk import PortfolioRiskManager, RiskStore  # noqa: E402

CONFIG = load()


class List:
    """The universe: which stocks and options are listed."""

    def __init__(self, *contracts):
        self.listed = contracts

    def stocks(self, on):
        return (STOCK,)

    def contracts(self, symbol, on):
        return self.listed


def signal(id="s1", at=ENTRY, minutes=15, contract=None, **changes):
    contract = contract or option()
    values = dict(
        id=id, symbol="TESTCO", as_of=at, expires_at=at + timedelta(minutes=minutes), score=60,
        decision=Decision.BUY_CE if contract.kind == "CE" else Decision.BUY_PE,
        coverage=80, data_quality=1, plan=plan(contract), evidence=(), reasons=("made up",),
        invalidation=("the stop",),
    )  # fmt: skip
    return Signal(**(values | changes))


class Account:
    def __init__(self, engine, contract=None):
        self.engine, self.contract = engine, contract or option()
        self.data, self.universe = Script(49.5, contract=self.contract), List(self.contract)
        self.scans, self.risk = ScanStore(engine), RiskStore(engine)
        self.restart()
        source = dict(source="test", data_ts=ENTRY, received_ts=ENTRY, status="VALID")
        day = ENTRY.date()
        with session_factory(engine).begin() as session:
            session.add(Contract(**self.contract.model_dump(), first_seen=day, last_seen=day,
                                 **source))  # fmt: skip
            session.add(UniverseMember(trade_date=day, symbol="TESTCO", eligible=True,
                                       instrument_key=STOCK.instrument_key, **source))  # fmt: skip

    def restart(self):
        """A new process: nothing is kept but the database."""
        self.store = PaperStore(self.engine)
        self.paper = PaperEngine(
            self.store, self.data, self.universe, PortfolioRiskManager(), self.risk.account,
            CONFIG, ManagementConfig(),
        )  # fmt: skip

    def buy(self, now=ENTRY, **changes):
        made = signal(contract=self.contract, **changes)
        self.scans.save(made)
        return self.paper.enter(made, now)
