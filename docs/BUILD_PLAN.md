# Falcon AI build plan

A clean build. The requirement document sets what is built and every trading and safety rule. This plan sets how the work is split.

## Architecture

```mermaid
flowchart LR
  U[Upstox, read only] --> D[data]
  D --> UN[universe]
  D --> E[evidence engines<br>technical, mtf, smc, futures, chain, greeks, ...]
  UN --> E
  E --> T[traps] --> DE[decision]
  S[strikes] --> DE
  P[probability] --> DE
  R[risk] --> DE
  DE --> SIG[(signal)]
  SIG --> PA[paper + management]
  SIG --> UI[dashboard, telegram]
  PA --> L[learning]
  E -.same code.-> B[backtest]
```

- **Interfaces** are in `falcon/contracts`. A piece imports from `falcon.contracts`, `falcon.core` and `falcon.testing`, never from another piece's package. The exceptions are `pipeline` and `backtest`, which join pieces together, and `ai` and `probability`, which learn from backtests and share the scoring of `decision`, `learning`, which reads the paper trading journal, and `dashboard`, which shows the learning report and the credits of the news sources and joins the pieces for its demonstration, and `start`, which runs the other programs for `Open Falcon.bat`.
- **Evidence engines** each expose `ENGINE` in their package's `__init__.py`. `falcon.core.registry` finds them, so no shared file is edited.
- **`as_of` everywhere.** `MarketData` returns only what was known at that time, and only closed candles. Live runs and backtests use the same engines.
- **Missing data is UNKNOWN.** `Evidence` refuses a strength without valid data. Unknown components add 0 to the score, and `coverage` shows how much of the 100 points had data. Never rescale the score to hide a gap.
- **External items.** News, results, events and foreign closes are rows in `external_event`, written by `falcon.data.external.ExternalStore`. Engines read them with `external_data(data).external(kind, symbol, as_of)`. `external_checked` says when somebody last looked, so that "nothing found" and "nobody looked" stay different. Kinds: `results`, `corporate_action`, `announcement` (P); `news`, `world_news`, `macro`, `global_session_close` (Q); `fii_flow`, `dii_flow`, `shareholding`, `deal`, `insider_trade`, `pledge`, `inferred_activity` (O).
- **One signal.** Dashboard, Telegram and paper trading all read the same stored `Signal`.

### Technology choices

| Document suggests | Decision |
|---|---|
| PostgreSQL, TimescaleDB | SQLAlchemy: SQLite on a laptop, PostgreSQL on a server through `DATABASE_URL`. Timescale only if measured volume needs it. |
| Redis, Celery | Not at first. One scheduler process is enough for about 200 stocks. |
| FastAPI, Streamlit | Streamlit first, reading the database. FastAPI when a second client needs it. |
| XGBoost, LightGBM, PyTorch | scikit-learn, XGBoost and LightGBM in Release 2. PyTorch only if simpler models are beaten out of sample, as the document requires. |

## Rules for every piece

1. Edit only your own folders: `falcon/<package>/`, `tests/<package>/`, `config/<package>.yaml`. `falcon/contracts`, `falcon/core`, `falcon/testing`, `pyproject.toml` and CI are shared: change them in a separate small pull request, and say who is affected.
2. Work on a branch named `piece/<letter>-<name>`, one pull request per piece. Merge only when CI passes.
3. Tests run offline, using `falcon.testing.FakeMarket` or small recorded samples with no account data. Real-data checks are separate scripts.
4. Never loosen `falcon/core/safety.py`. No order code, no option selling, no index signals. Indices may be read as context through `candles()`.
5. A trading number that the document does not give goes in config with the comment `# provisional`, and is listed in the pull request. It is not presented as proven.
6. A piece is done when its acceptance tests pass, its tests cover missing, stale and duplicate data, and evidence of the run is in the pull request (document rule 20).
7. This repository is public. No tokens, account details or downloaded market data are committed.

## Release 1: core intelligence

A to F do not depend on each other and can all start now, because `FakeMarket` stands in for live data. G joins them.

| Piece | Modules | Folders | Delivers | Acceptance |
|---|---|---|---|---|
| **A. Market data** | 2, Part 6 | `data` | A `MarketData` implementation over the database; read-only Upstox client; history backfill; live feed; data quality checks | Same answers as `FakeMarket` for the same bars; rate limits kept; reconnects and fills the gap; duplicates dropped; stale marked STALE; every request passes `assert_read_only_request` |
| **B. Universe** | 1 | `universe` | A `Universe` implementation from the daily instrument file; daily snapshots | Index contracts excluded; lot size kept per contract; past dates return the past universe; a removed stock is kept as ineligible |
| **C. Technical and timeframes** | 3, 4 | `technical`, `mtf` | Engines for `PRICE_MOMENTUM` and `VOLUME_VWAP` (technical), `TREND_STRUCTURE` (mtf) | Indicators match reference values; adding later candles never changes an earlier result; conflicts between timeframes are reported |
| **D. Smart money concepts** | 5 | `smc` | Engine for `SMC`: all 14 concepts, each with a written rule, detection time and invalidation | No repainting: running bar by bar gives the same events as running on the full history; hand-made examples for each concept |
| **E. Futures and chain** | 6, 7 | `futures`, `chain` | Engine for `FUTURES_OI`; chain analytics and `LIQUIDITY` in `chain` | The four buildup types come from price, volume and OI together; PCR and OI change checked by hand; IV percentile is UNKNOWN until enough history is stored |
| **F. Greeks and strikes** | 8, 9 | `greeks`, `strikes` | Pricing, IV solver and the `CHAIN_GREEKS` engine; `ContractSelector` | Parity and finite-difference checks; model compared with market premiums; never picks on cheapness alone; no pick when nothing is liquid |
| **G. Scanner** (after A to F) | Release 1 | `pipeline` | `python -m falcon.pipeline scan`: every stock, all evidence stored, ranked table, WATCH or NO TRADE only | Runs end to end on `FakeMarket` and on one real day; a failing engine or stock does not stop the scan; running twice adds no duplicates |

F uses `Greeks` from the chain when the exchange feed supplies them, and its own model otherwise, so E and F do not need each other's code.

**If only two or three agents run at once:** A, C and F first, then D, E and B, then G.

## Release 2: AI intelligence

| Piece | Modules | Folders | Needs |
|---|---|---|---|
| **H. Regime and sectors** | 15, 16 | `regime`, `sector` | A. Moved up from Release 4 because the decision engine needs it. |
| **I. Backtest** | 23 | `backtest` | A to G. Moved up from Release 3 because AI and probability cannot be validated without it. |
| **J. Traps** | 19 | `traps` | Contracts only |
| **K. AI and probability** | 17, 18 | `ai`, `probability` | I |
| **L. Decision** | 20 | `decision` | Contracts, J, F. Uses `INITIAL_WEIGHTS`. |

H, I and J can run in parallel. L can start on `FakeMarket` beside them. K comes last.

## Release 3: trade management

| Piece | Modules | Folders | Needs |
|---|---|---|---|
| **M. Risk** | 21 | `risk` | Contracts |
| **N. Paper trading and exits** | 22, 24 | `paper`, `management` | L, M. Restart recovery, partial booking, expiry handling, one position per signal. `falcon.management.advance` reads no database, and backtests use it too, without the exits that need fresh evidence. |

## Release 4: advanced intelligence

| Piece | Modules | Folders | Needs |
|---|---|---|---|
| **O. Institutional** | 10 | `institutional` | A. Disclosed and inferred activity are stored apart (`disclosed`). |
| **P. Results and events** | 11, 12 | `fundamentals`, `events` | A |
| **Q. Global and geopolitical** | 13, 14 | `global_markets`, `news` | A. Sources and their terms are in [DATA_SOURCES.md](DATA_SOURCES.md). |
| **R. Dashboard and Telegram** | 25 | `dashboard`, `telegram`, `start` | G for a first version, then L and N |
| **S. Learning** | 24 | `learning` | N. It reports and suggests, and changes nothing. It concludes nothing before 100 closed paper trades (`config/learning.yaml`). |

`INSTITUTIONAL` belongs to O. `EVENTS_NEWS` is shared by P and Q, so the decision engine combines several `Evidence` items for one component by taking the weakest agreement, never the sum. `REGIME` works the same way: `regime` and `sector` each give one.

## What only the owner can provide

| Needed | For | When |
|---|---|---|
| **Upstox Analytics Token**: free, valid for one year, read only and unable to place orders. Upstox Developer Apps page, Analytics tab. Kept in `.env`, never in chat or git. | A, B on real data | Before G is accepted. A to F can be built without it. |
| **Upstox Plus** (optional): needed for expired option contracts. Its documentation says up to six months back, but on 30 December 2026 it gave expiries since 31 October 2024, with the Analytics Token. Without it, option backtests use contracts that are still listed, and data collected from now on. | I | Release 2 |
| **Paper capital and risk limits**: the document names these controls but gives no numbers. Capital, risk per trade, maximum daily loss, maximum open positions. | M, N | Release 3 |
| **Minimum score for a BUY**: not in the document either. Until backtests support a value, the engine gives WATCH at most. | L | After I |
| **Telegram bot token and chat id** | R | Release 4 |

## Checked facts

Checked on 29 December 2026 in Upstox's API documentation, unless noted.

- History (`/v3/historical-candle/...`): minute data from January 2022, daily from January 2000. Requests for 1 to 15 minute candles cover at most one month. Candle times are the **start** of the bar. Fields: time, open, high, low, close, volume, OI.
- Standard API limits: 50 requests a second, 500 a minute, 2,000 in 30 minutes. The last one is the real limit when scanning 218 option chains one request at a time (`/v2/option/chain`), so plan refreshes around it.
- Live feed V3: two connections a user; "full" mode up to 2,000 instruments alone or 1,500 when mixed; protobuf messages. It covers prices, depth, OI and Greeks.
- Bulk quotes take 500 instruments a request; option Greeks take 50. The sample response gives IV as a fraction (0.336).
- Instrument file: `https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz`, refreshed about 6 AM. Checked against the file of 29 December 2026: 218 F&O stocks and 36,916 stock contracts over three monthly expiries. `tick_size` is in paise (5.0 means Rs 0.05), `expiry` is in epoch milliseconds, and 35 stocks have different lot sizes for different expiries. Exchange tokens can be reused after expiry, so `contract` is keyed by instrument and expiry.
- Upstox also has FII, DII, news, corporate action, shareholding and holiday APIs under the same read-only token. Use them first in Release 4. For news, use `category=instrument_keys` only, since the other categories read the account.
- Company fundamentals (`/v2/fundamentals/{isin}/...`), checked 30 December 2026: quarterly revenue, "operating profit" (in the documented example this is profit before tax) and net profit for the last four quarters; full statements yearly only; no EBITDA, debt, estimates, order book, segments or guidance, and no publication date. Corporate actions are recent ones only, refreshed at 5 AM. There is no API for announcements or results dates ([forum answers](https://community.upstox.com/t/15724)). The private-use permission covers this data too ([answer of 1 December 2026](https://community.upstox.com/t/18970)).
- BSE's [disclaimer](https://www.bseindia.com/static/about/disclaimer) forbids reproducing its website's information, so BSE is not used as a source either.
- Results are due within 45 days of a quarter's end and 60 days of the financial year's end (SEBI LODR regulation 33).
- Stock options expire monthly, normally the last Tuesday, moved earlier for holidays. Lot sizes changed for some stocks from late 2026 ([Bajaj Broking](https://www.bajajbroking.in/share-market-news/sebi-f-and-o-rules-2026-expiry-days-lot-sizes-and-limits)). Always read both from the instrument file; never calculate them.
- From 1 April 2026, STT is 0.15% of premium when an option is sold, and 0.15% when one is exercised ([ICICI Direct](https://www.icicidirect.com/ilearn/futures-and-options/articles/stt-changes-in-budget-2026-what-f-o-traders-should-know)).
- Other charges on stock options: NSE 0.03553% of premium on each side from 1 March 2026 ([NSE circular](https://nsearchives.nseindia.com/content/circulars/FA73061.pdf)), stamp duty 0.003% on the purchase, SEBI Rs 10 a crore, and 18% GST on brokerage, NSE and SEBI charges ([Zerodha](https://www.zerodha.com/charges)). Rates by date are in `config/backtest.yaml`.
- Upstox allows storing its data, backtesting and paper trading for private use only. Showing the data to others is not allowed ([usage policy](https://upstox.com/developer/api-documentation/api-usage-policy)).
- NSE's website terms forbid automated collection, and using its content for virtual trading or simulation (clauses 8 and 9 of its [terms of use](https://www.nseindia.com/static/nse-terms-of-use)). Its daily reports are therefore not used, and there is no stock list for days before 29 December 2026.
- Upstox has no bulk deals, block deals, insider trades or pledges. BSE's [disclaimer](https://www.bseindia.com/static/about/disclaimer) forbids reproducing its data without written consent, and NSE's terms are above. Piece O therefore reads these only from a file that the owner has the right to use.
- Upstox's FII and DII data starts on 1 April 2026. The pages say rupees, but the FII sample is in crore, so piece O tells the unit by the size.
