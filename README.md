# tradeabot

Autonomous NSE (National Stock Exchange) paper trading, multi-strategy backtesting, and portfolio monitoring system (`nse_agent`).

> **Paper-Trading & Research Platform:** No live broker orders are dispatched by default. All fills, stops, targets, brokerage fees, STT, GST, and slippage are simulated cleanly.

## Key Capabilities

- **Intraday Momentum & Multi-Timeframe Engine (`nse_agent/strategy.py`, `indicators/v14.py`)**: Combines Daily, 2-Hour, 30-Minute, and 15-Minute trend alignment with a Python port of the V14 Lorentzian + Hull + Nadaraya-Watson indicator suite and strict risk rules (`config.py`, `portfolio.py`).
- **Live & Historical Market Feeds (`kotak_data.py`, `yahoo_data.py`, `bhav_download.py`, `fo_download.py`)**: Supports Kotak Neo API, Yahoo Finance, and official NSE Bhavcopy/F&O data ingestion.
- **Additional Strategy Sleeves**:
  - **Swing Trading** (`swing_paper.py`, `swing_v2.py`)
  - **Weekly Options / Short Strangles & Iron Condors** (`strangle_paper.py`, `options_sell_bt.py`)
  - **Momentum Rotation** (`rotation.py`, `rotation_live.py`)
  - **Systematic Investor with Panic-Sell Guard** (`investor.py`, `invest_agent.py`)
- **Monitoring, Reporting & Web Dashboard (`webapp.py`, `watchdog.py`, `daily_report.py`)**: Local web console on port `8877`, 24/7 health watchdog with email/push alerts, and automated end-of-day P&L reporting.

## Quick Start (Docker / AWS)

1. Copy the environment template and fill in your values:
   ```bash
   cp .env.example .env
   ```
2. Build and start with Docker Compose (app + Nginx reverse proxy):
   ```bash
   docker compose up -d --build
   ```
3. Check logs and health:
   ```bash
   docker compose logs -f
   docker ps
   ```

## Local Development (Python)

```bash
pip install -r requirements.txt
python -m nse_agent.webapp
```

Run tests:
```bash
python -m pytest -q
```
