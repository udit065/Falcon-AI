# User manual

For the people who use Falcon on Windows. You don't need to know programming.

Falcon scans the stocks in NSE's F&O list every ten minutes while the market is open. It says which options could be worth buying, and why. **It trades on paper only** and cannot place real orders. **BUY suggestions are switched off for now**, so the most you will see is WATCH.

## Set it up once

1. Install Python 3.12 or newer from [python.org](https://www.python.org/downloads/). In its installer, tick **Add python.exe to PATH**.
2. Open Falcon's folder. Click the address bar at the top, type `cmd` and press Enter. In the black window, type these two lines:

   ```
   copy .env.example .env
   notepad .env
   ```

3. Get a free **Analytics Token** from Upstox's [Developer Apps page](https://account.upstox.com/developer/apps#analytics), Analytics tab. It can only read prices. Paste it right after `UPSTOX_ANALYTICS_TOKEN=` and save.
4. Double-click **Open Falcon.bat**. The first time, it downloads what it needs for a few minutes.

Keep `.env` secret, like a password. Without a token, Falcon shows made-up stocks under a red banner.

## Start and stop

**Start:** double-click **Open Falcon.bat** and leave its window open. The dashboard opens in your browser. Before 8:30 in the morning is best. Later also works, but missing prices have to load first.

**Stop:** close that window. Starting again is always safe.

Keep the computer on and its lid open. The first scan is at 9:25, or about ten minutes after live prices begin if you start later. The last one comes after 15:50, on closing prices.

**To let it start by itself,** double-click **Start Falcon by itself.bat** and type 1. Windows then wakes the computer at 8:00 from Monday to Friday. Typing 2 turns that off. In the evening leave the laptop asleep, not shut down, signed in, with the lid open and plugged in if you can. Some laptops ignore the timer, so try it for one morning.

## What the words mean

| Word | Meaning |
|---|---|
| **WATCH** | An interesting setup that still misses something. **Not a signal to buy.** The card says what is missing |
| **NO TRADE** | No good reason was found, or there is a danger. Most stocks are NO TRADE, and that is normal |
| **UNKNOWN** | No usable data. Falcon does not guess. It means neither good nor bad |
| **CE / PE** | An option that gains when the stock goes up / down |
| **Score** | How strong the evidence is, out of 100. **Not a chance of profit** |
| **Entry, Stop, Targets** | Prices of the option, not of the stock: where to buy, where to give up, where to take profit |
| **Expired** | Older than 15 minutes. Don't use its prices |

BUY stays off until tests on past prices support a minimum score, and until the chance of success was tested on past trades too. Until then Falcon makes no paper trades either.

## The dashboard

A new scan appears by itself. If you closed the page, double-click **Open Falcon.bat** again.

| Pages | What they show |
|---|---|
| **Market overview, Best ideas** | Start here: the market's direction and the best setups |
| **Stock scanner, Stock details** | All stocks in one table, and everything about one stock |
| **SMC radar, Option chain, Futures, Sector rotation** | The analysis behind the score |
| **Big investors, Results calendar, Company announcements, World news and markets** | News and company facts |
| **AI and chances** | What the AI models say. UNKNOWN until a model passed its tests and was approved |
| **Paper trades, Portfolio risk, What the trades teach** | Empty until paper trading starts |
| **System health** | **Look here first when something seems wrong** |

A yellow banner means that the scan is old, which is normal when the market is closed, or that the news was too old and good setups may be missing.

## Alerts on your phone

1. In Telegram, write to **@BotFather**, send `/newbot`, and copy the token it gives you.
2. Open `.env` as above, paste the token right after `TELEGRAM_BOT_TOKEN=` and save.
3. Send your new bot any message.
4. Close Falcon and double-click **Open Falcon.bat**. It asks whether the chat it found is yours. Type `y`.

New setups on watch from one scan come in one message, each option once a day. Falcon also writes once each market morning that it works, and when something is wrong. **No message by 9:45** on a market day means that it did not start.

## Load past prices

Falcon needs them to test its rules. It takes an Upstox account on the **Plus** plan.

After **Open Falcon.bat** has run once, double-click **Load past prices.bat** and leave its window open. It takes days in all. Close it whenever you like: it goes on from there next time. It is fastest from 4 PM to 8:15 AM and on weekends. If scans get slow, run it only then.

It stops at 25% battery, below 3 GB of free disk space, or when the Upstox token has ended. Fix that and double-click it again. Upstox allows its prices for private use only, so don't pass them on.

## When something stops

Read the last lines in Falcon's window. Falcon tries most things again by itself.

| What you see | What to do |
|---|---|
| "Falcon AI needs Python 3.12 or newer" | Install Python as above, with the PATH box ticked |
| "UPSTOX_ANALYTICS_TOKEN is empty", or the token has ended | Put a new Analytics Token in `.env`, then close and open Falcon |
| "Telegram alerts are off" | The same line says why |
| "already running in another window" | Use that window, or close it first |
| "Live prices stopped" | Check the internet. Falcon goes on by itself |
| "Waiting for live prices" | Normal on a market holiday, which Falcon does not know. Otherwise check the internet and the token |
| "stopped and will start again by itself" | Wait a few minutes. If it keeps coming back, close and open Falcon |
| The dashboard does not open | Type the address from Falcon's window into the browser |
| It did not start in the morning | Start it by hand. Was the laptop asleep, signed in, with the lid open? |

If nothing helps, close all Falcon windows, restart the computer and start Falcon again. Your data stays. To get help, send the last lines of the window and the folder `var\logs`, but **never `.env` or a token**.

Tests on past prices, AI models and paper trading use typed commands. They are in the [README](../README.md).
