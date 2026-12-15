# Statistical Swing-Trading Assistant (US, manual execution)

Bot researches + prepares tickets. YOU place orders in Moomoo (paper account first). Runs free on GitHub Actions.

## Loops
| Loop | When | Command | Output |
|---|---|---|---|
| Research | Sat (cron) | `python -m src.research` | Backtests each setup, OOS split, baseline check -> `data/scoreboard.json` + Discord |
| Signal | Mon-Fri after US close | `python -m src.digest` | Tickets (entry/stop/target/size + historical odds) + open-position flags |
| Review | with research | `python -m src.review` | Live trades vs backtest, flags drift |

A setup only produces tickets if enabled AND it passed the latest research
(enough trades, positive in-sample and out-of-sample expectancy, t-stat, and beats the "enter every day" baseline).

## Setup
1. Private GitHub repo, push this folder.
2. Discord webhook -> repo secret `DISCORD_WEBHOOK_URL`.
3. Edit `config/watchlist.yml` (symbols, account equity, risk %).
4. Actions tab -> run "Weekly Research" once (creates the scoreboard), then "Daily Digest".

## Daily routine
1. Read the digest. 2. Place limit + stop in Moomoo. 3. Add a row to `data/positions.csv`
(symbol,setup,entry_date,entry,stop,target,shares). 4. On close, move it to `data/trades.csv`
(close_date,symbol,setup,entry,stop,exit,shares).

## Local
    pip install -r requirements.txt
    python -m src.research     # prints scoreboard (no webhook = console)
    python -m src.digest
    PYTHONPATH=. python -m tests.smoke   # offline synthetic-data test

## Honest limits
- Entry assumed at next open, stop checked before target in the same bar, costs = `cost_pct` per round trip.
- Testing several setups inflates false positives (multiple testing). Treat PASS as "worth paper trading", not "proven".
- yfinance is free but unofficial; cross-check prices in Moomoo. Earnings flag is best-effort.
- Information only, not financial advice.
