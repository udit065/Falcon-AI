# Falcon AI

Finds and explains BUY CE and BUY PE opportunities in NSE stock options.

**Paper trading only.** There is no code that places orders, and none may be added. Indices are used as context, never traded. Options are never sold to open a position.

Status: the shared foundation is ready. The engines are being built; see [the build plan](docs/BUILD_PLAN.md).

## Set up

Needs Python 3.12 or newer.

```
python -m venv .venv
.venv\Scripts\activate        # Windows. On Linux or macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

No token is needed for the tests. For real market data, copy `.env.example` to `.env` and add an Upstox Analytics Token, which is read-only.

## Scan the market

```
python -m falcon.pipeline scan --demo   # made-up stocks, needs nothing
python -m falcon.universe refresh       # today's F&O stock list, no token needed
python -m falcon.data history           # price history, needs the token
python -m falcon.data live              # live prices and option chains; leave it running
python -m falcon.pipeline scan          # in a second window: the ranked table
python -m falcon.pipeline account       # the paper account and its risk
python -m falcon.pipeline halt "why"    # emergency stop: no new trades until `resume "why"`
```

Each stock gets a decision with its reasons, risks and what would invalidate it. A WATCH shows the option, entry range, stop and three targets, but it is not a buy signal, and the score is not a chance of profit.

BUY CE and BUY PE stay switched off until three things exist: a minimum score that backtests support (`min_buy_score` in `config/decision.yaml`), the portfolio risk check, and a probability validated on past trades.

The paper capital and every risk limit are in `config/risk.yaml`.

## Layout

| Folder | What it holds |
|---|---|
| `falcon/contracts` | The interfaces between parts |
| `falcon/core` | Safety rules, clock, configuration, database |
| `falcon/testing` | A made-up market for tests |
| `falcon/<other>` | One package per engine |
| `config` | One settings file per engine |
