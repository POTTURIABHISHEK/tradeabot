# NSE Intraday Trading Agent (paper phase)

Section 1 of the blueprint: the intraday chart engine, its backtest, and paper
trading. **No broker orders are ever sent.** Plans are paper records.

## Quick start (Windows)

1. Double-click **Start NSE Agent.bat**. The dashboard opens at http://127.0.0.1:8877.
2. Click **Fetch free data** (Yahoo Finance, no account needed; 1-3 minutes).
3. Click **Run backtest** or **Compare layers on/off**.
4. Click **Run scan** for paper trading, or tick **Auto** to refresh and scan
   every 15 minutes during market hours (leave the window open).

Optional: **Install Kotak Data.bat** installs the Kotak Neo SDK (version 3.0.9).
Then paste your consumer key in the dashboard to fetch broker candles instead of Yahoo.

Command line (run from the `Abhi-Trading` folder):

```powershell
python -m nse_agent.yahoo_data            # download / update candles
python -m nse_agent.backtest              # backtest, results in .\output
python -m nse_agent.backtest --compare    # every layer on and off
python -m nse_agent.backtest --option-b   # bigger-timeframe gate comparison
python -m nse_agent.engine_1h            # same engine on 1-hour candles (1 year)
python -m nse_agent.agent_cli             # one paper scan of the latest candle
python -m pytest -q                       # safety tests
```

## How a trade happens

| Step | Rule |
|---|---|
| Daily chart | Direction: strong trend (close > EMA20, Supertrend, Hull rising, ADX >= 18) on the last completed day. |
| 2-hour chart | Setup: strong trend the same way. Completed candles only, aligned to 09:15 / 11:15 / 13:15. |
| 15-minute trigger | V14 BUY/SELL signal, or a break of the last swing / opening range on rising volume (Breakdown-Short for shorts). |
| Day type (NIFTY) | Rising day: buys only. Falling day: shorts only. Sideways: no trades. Gap or event day: wait until 09:45. Expiry: half size. India VIX high or spiking: no entries. |
| Sector index | Against the trade: no trade. Flat: half size. With the trade: full size. |
| Score (V14) | Full-size trades only (score 78+ and sector agreeing); everything else is logged, not traded. |
| Entry | Limit order at the signal close, valid for 2 candles, no chasing. 09:30-14:30 only. |
| Exit | Stop 3 ATR (or just beyond the swing, 1-4 ATR). Book half at 1.5R, stop to entry, trail the rest to 3R. No time stop. Square-off at 15:15. |

## Money rules (config.py)

Capital Rs 60,000 (raised from Rs 10,000 so a trade can actually risk the full
Rs 100; intraday stops are ~0.75% of price). Everything else is unchanged:
Rs 100 risk per trade, max Rs 20,000 per stock, 3 trades a day, one stock per
sector, stop after 2 losses or Rs 200 loss, no new trades after Rs 300 profit,
close everything if that profit halves, Rs 500 weekly and Rs 1,000 monthly limits.

Charges use Kotak Neo intraday rates (Rs 10 or 0.05% per order, STT 0.025% sell,
exchange, SEBI, stamp duty, GST) plus 0.03% slippage per side. Check them against
your contract note and edit `costs.py` if different.

## Files

- `strategy.py` - Section 1 chart engine (signals and stock-level gates)
- `portfolio.py` - fills, exits, money rules (shared by backtest and paper)
- `backtest.py` - backtest, on/off comparison, shadow tracking of rejected signals
- `agent.py` - paper scan of the latest candle; paper book rebuilt from the first scan
- `market_context.py` - NIFTY day type, market mode, 2H/30m and sector trends
- `indicators/` - V14 ported from Pine, plus TradingView-identical helpers
- `yahoo_data.py`, `kotak_data.py` - data downloads (merged into `market_data`)
- `news.py` - Section 2 hook: optional `market_data/news.json`; no file = chart engine only
- `universe.json` - the stock list (NIFTY 50) with sectors; set asm_gsm / t2t / circuit_locked to block a stock

## Known limits

- Free 15-minute history is only ~60 days. Too short to prove an edge; run the
  data fetch daily so history grows, or use Kotak / a paid source for years.
- V14 on 15-minute charts almost never fires (its volume and ADX rules are strict);
  nearly all trades come from the breakout / breakdown trigger.
- Yahoo data can be a few minutes late. Live trading needs the Kotak feed,
  a static IP (SEBI rule) and the broker's algo requirements.
