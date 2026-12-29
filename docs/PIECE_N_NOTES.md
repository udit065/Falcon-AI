# Piece N, paper trading and exits: where it stands

Stopped on 29 December 2026. **No code is written yet.** The requirement document, the merged code and the branches of M (risk) and I (backtest) have been read, and the design below is ready to build. Delete this file in the pull request that delivers the piece.

## First step: a small shared pull request

- `Fill.price` must allow 0 for a CLOSE, because an option can expire worthless. An OPEN stays above 0.
- A table `paper_entry` (signal id as key, time, outcome WAITING / OPENED / MISSED / REFUSED, reason, payload), so it is visible why a BUY was not opened.

## `falcon/management` (pure: no database, usable by backtests)

- One function steps through the option's closed 5-minute bars since the last check, then the current bid. This also replays the time while the program was off.
- In a bar, the stop is checked before the targets, against the stop in force when the bar began. Keep the history of stops for this.
- Targets: a third of the lots at each, rounded, so a single lot closes at target 2. At target 1 the stop goes to breakeven after charges, then trails. After target 2 it is at least target 1. The stop never goes down.
- Time exit after 3 days and expiry exit at 4 days, the same values as `config/backtest.yaml`.
- IV drop, theta share, momentum exhaustion and invalidation: provisional numbers. Read the last two from `Evidence`, not from another package.
- Without a usable price there is no exit, only a warning.

## `falcon/paper`

- Entry is a limit order: `min(ask + slippage, entry_high)`, before the signal expires, during option trading hours from `falcon/data/sessions.py` (to 15:45). Refused when the bid is at or under the stop.
- Size: `RiskManager.assess` is asked again at that moment, one signal at a time, then capped by a share of the option's volume.
- Exits read positions directly, not through `RiskStore.account`, which returns None if any position is damaged. Keep contract, stock and plan in `PositionRow.state`.
- Restart and duplicates: everything is read from the database each time, fill ids are derived from the position, and a sale updates the row only if its open quantity is unchanged.
- An option still held after expiry settles at intrinsic value, from the stock's average over the last 30 minutes. Without that price it stays open with a warning.
- A changed strike (corporate action) needs its own handling; the old stop would be wrong.

## `falcon/pipeline`

- `trade` (a loop, `--once`, `--demo` on made-up signals) and a list of open and closed trades with results after charges.
- `DecisionEngine.review` gives the stored HOLD or EXIT signal; its key must not start with `scan|`, which `ScanStore.latest` reads.
- Call `RiskStore.record` after each check: the daily loss and drawdown limits depend on it.

## Found while reading

- The live feed does not subscribe to option contracts, so a held option's price comes only from its chain, about every 10 minutes and for the nearest expiry only. Stops need held options added to the feed (`falcon/data`).
- Backtests close a trade at one target, while this piece books in parts. Until backtests can use `falcon/management`, their results do not describe these exits.
- Charges are in `config/backtest.yaml` on the backtest branch. Paper trading needs the same ones.
