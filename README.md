# Falcon AI

Finds and explains BUY CE and BUY PE opportunities in NSE stock options.

**Paper trading only.** There is no code that places orders, and none may be added. Indices are used as context, never traded. Options are never sold to open a position.

Status: the shared foundation is ready. The engines are being built; see [the build plan](docs/BUILD_PLAN.md).

## Set up

Needs Python 3.12 or newer.

```
python -m venv .venv
.venv\Scripts\activate        # Windows. On Linux or macOS: source .venv/bin/activate
pip install -e ".[dev,ml]"
pytest
```

No token is needed for the tests. For real market data, copy `.env.example` to `.env` and add an Upstox Analytics Token, which is read-only.

## Start everything

On Windows, double-click `Open Falcon.bat` and leave its window open. The first time, it sets everything up. Elsewhere:

```
pip install -e ".[web,stream]"
python -m falcon.start
```

The best time is before 8:30 in the morning; later also works, but it first has to load missing prices. It opens the dashboard, and with the tokens in `.env` it does the rest by itself:

- before the market opens: the day's stock list, foreign markets and missing price history
- in market hours: live prices, hourly news, Telegram alerts and a scan every 10 minutes (`config/start.yaml`), the first one ten minutes after live prices began
- after 15:50: the day's final prices, a scan on closing prices, company events and results, and after 19:30 the investors' numbers

Close the window to stop everything. Starting again repeats nothing that is done. The computer must stay on: an open lid and a power cable are enough, because Falcon keeps Windows awake while it works. If something stops, its last words are in `var/logs`. Do not run `falcon.data live` or `falcon.telegram run` in another window beside it. Paper trading (below) is not part of it.

## Start it while you sleep

On Windows, double-click `Start Falcon by itself.bat` and choose 1. Windows then wakes the computer at 8:00 from Monday to Friday and starts Falcon. The same file turns it off again. In the evening leave the laptop asleep with the lid open and signed in, not shut down. Plug it in if you can: a battery may be empty before the market closes, and Falcon only warns you once it is low. Some laptops ignore the timer, so try it for one morning.

If Falcon crashes, it starts again after a minute. It keeps the computer awake until the day's prices are in. With Telegram set up it writes once each market morning that it works, and when live prices stop. If the computer never woke, it cannot write: no message by 9:45 means that it did not start.

Without a laptop, [a rented Linux server](docs/SERVER.md) does the same.

## Open only the dashboard

```
python -m falcon.dashboard          # add --demo to see the made-up stocks again
```

It opens in the browser and can be reached only from your own computer. Until a real scan is stored it shows made-up stocks, under a red banner that says so. It is dark at first; the button at the top right of every page switches to the light theme and back, and the choice is kept.

## Telegram alerts

Alerts come from the same stored signals as the dashboard. They are off until you do this once:

1. In Telegram, write to **@BotFather**, send `/newbot`, and put the token it gives you in `.env` as `TELEGRAM_BOT_TOKEN`.
2. Send your new bot any message, then double-click `Open Falcon.bat`. It asks whether the chat it found is yours and fills in `TELEGRAM_CHAT_ID`. (`python -m falcon.telegram chat-id` only shows it.)
3. Run `python -m falcon.telegram test`. A message arrives.

`python -m falcon.telegram run` then sends new alerts while it is open. `preview` shows what an alert looks like and sends nothing. Each BUY and EXIT is a message of its own. The new setups on watch from one scan come together in one message, once a day for each option; `include_watch` in `config/telegram.yaml` turns them off.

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

`history` and the other downloads can run beside `live`. Programs started in the same folder share one count of Upstox's request limit, so a download may pause for some minutes and says so.

## Results and company events

Once a day, before the market opens:

```
python -m falcon.fundamentals refresh   # company results, needs the token
python -m falcon.events refresh         # dividends, splits, bonus and rights issues, mergers
python -m falcon.events calendar        # what is coming, and for which stocks
```

Upstox has no dates for results or board meetings, and the terms of the NSE and BSE websites do not allow programs to collect them. Until you add a date, the calendar says that results are due but the day is unknown:

```
python -m falcon.events add results TCS --date 2027-01-11 --url https://...
python -m falcon.fundamentals note TCS 2026-12 estimate_net_profit 12500 --source "broker report"
```

Good results alone never count: the stock must have moved the same way since. Start the daily refresh before a results season. Upstox shows only four quarters, and growth needs the same quarter of the year before.

## What a scan shows

Each stock gets a decision with its reasons, risks and what would invalidate it. A WATCH shows the option, entry range, stop and three targets, but it is not a buy signal, and the score is not a chance of profit.

BUY CE and BUY PE stay switched off until three things exist: a minimum score that backtests support (`min_buy_score` in `config/decision.yaml`), the portfolio risk check, and a probability validated on past trades.

The paper capital and every risk limit are in `config/risk.yaml`.

## Foreign markets and news

```
python -m falcon.global_markets refresh   # each morning after 5:00, before the market opens
python -m falcon.global_markets show TCS  # what is known, and what it may mean for a stock
python -m falcon.news run                 # looks every hour; leave it running
python -m falcon.news show                # world stories that count now, and the stocks they touch
python -m falcon.news show TCS            # everything that counts for one stock
```

Foreign closes and company news need the Upstox token; the rest comes from public sites. Which sites, and why others are left out, is in [the list of sources](docs/DATA_SOURCES.md). News is sorted by fixed word lists in `config/news.yaml`, so it can misread a headline. Without a look in the last two hours its answer is STALE, and stocks are blocked for it. So the closing scan first looks the news up again and waits up to 30 minutes for it. If that fails, it runs all the same, and the dashboard and Telegram say that its news was too old. The news goes ahead of all downloads in the shared request limit.

## Trade on paper

```
python -m falcon.pipeline trade --demo  # made-up BUY signals, needs nothing; takes about a minute
python -m falcon.pipeline trade         # beside `falcon.data live`; leave it running
python -m falcon.pipeline trades        # open and closed paper trades, after charges
```

`trade` buys on paper when a BUY signal is valid and the risk check allows it, then watches the stop, targets, holding time, expiry, IV, time decay and evidence. It sells in parts at the targets and only ever raises the stop. Because BUY signals are still switched off, it does nothing on real data yet.

Stopping it loses nothing. The next start goes through the prices of the time it was off, so a stop that was hit in between still counts. Exit rules are in `config/management.yaml`, fills and charges in `config/paper.yaml`; their numbers are starting points, not tested ones.

## Test on the past

```
python -m falcon.backtest run --demo                    # made-up stocks, needs nothing
python -m falcon.backtest options --from 2026-11-15 TCS # price history of options listed today
python -m falcon.backtest run --from 2026-12-29         # every stored stock, since that day
```

It runs the same engines and trade plans on past days, buys at the ask, sells at the bid, and takes off all charges. Trades are closed by the paper trading rules, except the exits for evidence that turned against the trade. Then it checks on days that nothing was chosen with whether a strategy, and each module, really earns more. The report is in `var/backtests`. It says SUPPORTED only when nothing speaks against a strategy.

Days before the first stored stock list are left out. `--assume-universe` includes them for a first look, but such a result is biased and never counts as support. Keep reports private: Upstox allows its data for your own use only.

## Load the past

Double-click `Load past prices.bat`, or run:

```
python -m falcon.backtest past                          # everything since October 2024
python -m falcon.backtest past --from 2026-07-01        # only since then
python -m falcon.backtest backup                        # copy it to a private GitHub repository
python -m falcon.backtest restore                       # and back into an empty database
```

It needs an Upstox account on the Plus plan; the read-only Analytics Token in `.env` is enough. It first loads ten months of options for the five stocks under `early_look` in `config/backtest.yaml`, which takes about an hour, for a first look: `python -m falcon.backtest run RELIANCE HDFCBANK ICICIBANK BHARTIARTL SBIN --from 2025-09-01 --to 2026-05-29`. Five stocks picked by hand can't show that a strategy works, and the report says so. It loads the F&O stock list of every past day, including stocks that NSE has removed since, then the stocks' prices, then futures and options: first since 2024 for the 50 stocks of the first test, then for all others, newest six expiries first. Everything takes days, so stop it whenever you like: it goes on where it stopped. If an error stops it, Telegram tells you why. Falcon also warns there a day before the Upstox token ends. Upstox says that it counts these requests apart from those for live prices. Falcon trusts that from 4 PM to 8:15 AM and on weekends, and by day once it has seen it hold; if Upstox refuses, the download goes back to what live prices and scans leave over. It stops at 25% battery or below 3 GB of free disk space.

What to know about this data:

- `python -m falcon.backtest run --from 2024-10-04 --test-stocks` tests the 50 stocks that were traded most before the first day of the data. They were chosen by what was known then, so the choice does not flatter the result, but it says nothing about other stocks. Names typed by hand are for a first look: such a run never supports a strategy.
- Without `--test-stocks`, a day can be tested once all options of all stocks for that day are loaded. Until then a backtest leaves it out. The AI models need no options, so they can be trained once step 2 of 3 is done.
- It has 5-minute prices, volume and open interest, but no bid or ask. Spreads are assumed.
- An open interest of 0 is stored as unknown. In old contracts many are 0 where that cannot be true.
- A stock that was delisted, merged or got a new ISIN may be missing from the old lists.
- After a split or bonus, older contracts are rescaled to today's shares. Those that traded while it happened are left out.

**Backup.** Set `FALCON_BACKUP_REPO=name/falcon-data` in `.env`, and `past` also copies finished expiries to that repository, with your own Git sign-in. `DATES.md` there shows which dates are covered and what is missing, `dates.csv` the same for every stock. Nothing is sent if the repository is public, or if GitHub doesn't say. Upstox allows its data for private use only, so give nobody else access to it. Only past option prices are copied, never `.env` or the rest of the database.

## Train the AI models

```
python -m falcon.ai train --demo                        # made-up stocks, needs nothing
python -m falcon.probability train --demo               # made-up trades, needs nothing
python -m falcon.ai train --from 2026-12-29             # predictions: direction, trend, breakout and others
python -m falcon.probability train --from 2026-12-29    # the chances of reaching the targets or the stop
python -m falcon.ai list                                # every model and its verdict
python -m falcon.ai approve MODEL                       # let a validated model be used
```

A model is VALIDATED only when it did well on later days it had not seen, and its probabilities matched what happened. Even then it does nothing until you approve it, and an unvalidated model cannot be approved. Until there is an approved model, predictions and probabilities stay UNKNOWN. Each model has a report beside it in `var/models`.

It takes about six months of stored days before a model can pass, because it needs days to learn from, later days to be tested on, and a last part that is used only once. `--assume-universe` allows a first look at earlier days, but such a model never passes.

AI confidence and probability are different numbers. The confidence says how strongly the prediction models lean one way. The probability says how often trades like this one reached their targets.

## Learn from the paper trades

```
python -m falcon.learning report --demo   # made-up trades, needs nothing
python -m falcon.learning report          # your closed paper trades
```

The report covers winning and losing trades, false signals, each stock, market regime and kind of evidence, the exits, and whether results are getting worse. Below 100 closed trades from 8 separate weeks it shows the numbers and says that nothing can be concluded. After that it calls a difference clear only when luck is an unlikely explanation.

It only suggests what to test. It never changes a rule, a limit, a weight or a model.

## Layout

| Folder | What it holds |
|---|---|
| `falcon/contracts` | The interfaces between parts |
| `falcon/core` | Safety rules, clock, configuration, database |
| `falcon/testing` | A made-up market for tests |
| `falcon/<other>` | One package per engine |
| `config` | One settings file per engine |
