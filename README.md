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

## Layout

| Folder | What it holds |
|---|---|
| `falcon/contracts` | The interfaces between parts |
| `falcon/core` | Safety rules, clock, configuration, database |
| `falcon/testing` | A made-up market for tests |
| `falcon/<other>` | One package per engine |
| `config` | One settings file per engine |
