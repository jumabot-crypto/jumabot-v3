# 🤖 Jumabot V3 — Institutional-Grade Crypto Trading Bot

<div align="center">

**Automated trend-following crypto trading bot with regime detection, ATR-based risk management, and Monte Carlo validation.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Docker](https://img.shields.io/badge/docker-ready-2496ED.svg)](https://www.docker.com/)

</div>

---

## 📋 Overview

Jumabot V3 is a fully automated cryptocurrency trading bot designed for **BTCUSD, ETHUSD, and XRPUSD** on the Bitfinex exchange. It uses a multi-layered trend-following strategy with adaptive position sizing, market regime detection, and institutional-grade risk management.

### Key Features

| Feature | Description |
|---|---|
| 🎯 **6-Indicator Confluence** | RSI pullback, Bollinger Bands, MACD crossover, EMA trend, Squeeze Momentum, OBV volume |
| 📊 **Market Regime Detection** | 5-state classifier (Bull/Bear Trending, Sideways, High/Low Volatility) |
| 💰 **ATR-Based Position Sizing** | Volatility-adjusted sizing — never risk more than 2% per trade |
| 🛡️ **Correlation Controls** | Blocks simultaneous positions in highly correlated pairs (BTC-ETH r=0.85) |
| 📉 **Drawdown Protection** | Progressive exposure reduction at 5% DD, full halt at 10% DD |
| 🔄 **Partial Profit-Taking** | Scales out 50% at 1.5× ATR, trails remainder with tightened stop |
| ⏱️ **Time-Based Exit** | Force-closes stale positions after 20 bars (80h on 4h timeframe) |
| 🎲 **Monte Carlo Validation** | 1000-simulation risk-of-ruin analysis for strategy validation |

---

## 🏗️ Architecture

```
jumabot-main/
├── bot.py                  # Main daemon loop (live/paper/backtest modes)
├── strategy_v3.py          # V3 Optimized trend-following strategy
├── regime_detector.py      # Market regime classification engine
├── risk_manager.py         # ATR-based sizing, correlation & DD management
├── indicators.py           # Technical indicators (RSI, BB, MACD, ATR, OBV, etc.)
├── exchange.py             # Bitfinex REST API v2 wrapper
├── state.py                # JSON-based state persistence
├── backtest.py             # Backtester with Sharpe/Sortino/Calmar/R-multiples
├── monte_carlo.py          # Monte Carlo simulation engine
├── multibacktest.py        # Multi-pair portfolio backtest runner
├── alerts.py               # Telegram notification system
├── config.py               # Centralized configuration (env-variable driven)
├── cache_utils.py          # Candle data caching utility
├── strategy.py             # [Legacy] V1 Confluence Scalper
├── strategy_v2.py          # [Legacy] V2 Trend + Mean Reversion
├── Dockerfile              # Docker containerization
├── docker-compose.yml      # Docker Compose deployment
└── requirements.txt        # Python dependencies
```

---

## ⚡ Strategy Logic

### Entry Conditions

Requires **3 out of 6** indicators to agree, plus mandatory filters:

**Confluence Indicators (need 3+):**
1. **RSI Pullback** — RSI in 25-45 zone (long) or 55-75 zone (short)
2. **Bollinger Band Position** — Price in lower 40% of BB (long) or upper 40% (short)
3. **MACD Crossover** — Actual histogram sign change (not just "increasing")
4. **EMA Trend Alignment** — EMA9 > EMA21 (long) or EMA9 < EMA21 (short)
5. **Squeeze Momentum** — Squeeze releasing in trade direction
6. **OBV Slope** — On-Balance Volume confirming volume participation

**Mandatory Filters (all must pass):**
- ✅ Volume > 1.2× its 20-period SMA
- ✅ ADX > 25 (market is trending)
- ✅ Regime allows entry (not sideways/extreme vol)
- ✅ Correlation check passes (no double exposure)
- ✅ ATR > 0.1% of price (market is alive)

### Exit Conditions

| Exit Type | Trigger | Action |
|---|---|---|
| **Take Profit** | Price reaches entry + 2.5× ATR | Close full position |
| **Stop Loss** | Price reaches entry - 1.5× ATR | Close full position |
| **Partial Exit** | Price reaches entry + 1.5× ATR | Close 50%, move SL to breakeven |
| **Trailing Stop** | After 1× ATR profit | Trail at 2× ATR (tightens to 1.5× after partial) |
| **Time Exit** | 20 bars (80 hours) elapsed | Close full position |
| **Momentum Exhaustion** | RSI > 80 (long) or RSI < 20 (short) | Close full position |

---

## 🛡️ Risk Management

### Position Sizing Formula

```
risk_usd = capital × max_risk_pct × regime_mult × dd_mult
stop_distance = ATR × sl_atr_mult
position_size = risk_usd / stop_distance
```

- **Max risk per trade:** 2% of capital
- **Regime multiplier:** 0.0–1.0 (based on market conditions)
- **Drawdown multiplier:** 1.0 → 0.25 → 0.0 (progressive reduction)
- **Position cap:** Never exceed 40% of capital per position

### Drawdown Protection

| Drawdown | Action |
|---|---|
| 0–5% | Full sizing (1.0×) |
| 5–10% | Linear reduction to 0.25× |
| >10% | **HALT all trading** |

### Correlation Controls

| Pair Combination | Correlation | Action |
|---|---|---|
| BTC + ETH | 0.85 | ❌ Blocked |
| BTC + XRP | 0.70 | ❌ Blocked |
| ETH + XRP | 0.72 | ❌ Blocked |

---

## 📊 Market Regime Detection

The bot classifies the market into 5 regimes and adjusts behavior accordingly:

| Regime | Conditions | Allow Entry | Size Mult |
|---|---|---|---|
| 🟢 **Bull Trending** | ADX > 25, EMA slope up, Price > EMA100 | ✅ Yes | 0.8–1.0× |
| 🔴 **Bear Trending** | ADX > 25, EMA slope down, Price < EMA100 | ✅ Yes | 0.8–1.0× |
| 🟡 **Sideways** | ADX < 25 or mixed signals | ❌ No | 0.5× |
| 🟠 **High Volatility** | Vol > 95th percentile | ❌ No | 0.3× |
| ⚪ **Low Volatility** | Vol < 10th percentile | ❌ No | 0.0× |

Weekend positions are automatically reduced by 20%.

---

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- Bitfinex API keys (with trading permissions)
- (Optional) Telegram bot token for notifications

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/jumabot-v3.git
cd jumabot-v3
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your API keys:
nano .env
```

Required environment variables:
```env
BITFINEX_API_KEY=your_api_key
BITFINEX_API_SECRET=your_api_secret
MODE=paper                    # paper | live
INITIAL_CAPITAL=1000
PRIMARY_TIMEFRAME=4h

# Optional: Telegram alerts
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
```

### 3. Deploy with Docker

```bash
# Build and start
docker compose up -d --build

# View logs
docker compose logs -f bot

# Stop
docker compose down
```

### 4. Run a Backtest

```bash
# Single pair
docker compose run --rm bot python backtest.py tBTCUSD 180

# All pairs
docker compose run --rm bot python multibacktest.py 180

# Monte Carlo analysis
docker compose run --rm bot python monte_carlo.py --pair tBTCUSD --simulations 1000
```

---

## 📈 Backtesting Output

The backtester provides institutional-grade analytics:

```
============================================================
  BACKTEST RESULTS: tBTCUSD
  Strategy: V3 Optimized | TF: 4h | Days: 180
============================================================

         --- Core Metrics ---
  Total Trades:    XX
  Win Rate:        XX.X%
  Profit Factor:   X.XX
  Expectancy:      $+X.XX/trade
  Avg R-Multiple:  +X.XXR

         --- Risk Metrics ---
  Max Drawdown:    XX.X%
  Sharpe Ratio:    X.XX
  Sortino Ratio:   X.XX
  Calmar Ratio:    X.XX

         --- Monthly Returns ---
  2025-09: $+XXX.XX  ████
  2025-10: $-XX.XX   █

         --- Regime Performance ---
  bull_trending      : XXT | WR=XX% | PnL=$+XXX.XX
  bear_trending      : XXT | WR=XX% | PnL=$+XX.XX
============================================================
```

---

## ⚙️ Configuration Reference

All parameters can be overridden via environment variables. Key parameters:

| Parameter | Default | Description |
|---|---|---|
| `MIN_CONFIDENCE` | 3 | Minimum indicators needed (out of 6) |
| `ATR_TP_MULT` | 2.5 | Take profit = 2.5× ATR |
| `ATR_SL_MULT` | 1.5 | Stop loss = 1.5× ATR |
| `PARTIAL_EXIT_PCT` | 0.50 | Close 50% at partial TP |
| `MAX_BARS_IN_TRADE` | 20 | Force exit after 20 bars |
| `MAX_RISK_PER_TRADE_PCT` | 0.02 | Max 2% capital risk/trade |
| `DD_HALT_THRESHOLD` | 0.10 | Halt trading at 10% drawdown |
| `CORRELATION_EXPOSURE_LIMIT` | 0.60 | Block correlated pairs |
| `PRIMARY_TIMEFRAME` | 4h | Trading timeframe |
| `MAX_OPEN_POSITIONS` | 3 | Maximum simultaneous positions |

---

## 🔒 Security Notes

- **Never commit `.env` or API keys** — `.gitignore` excludes them
- API keys should have **trading-only** permissions (no withdrawal)
- Use IP whitelisting on Bitfinex if possible
- State file (`state.json`) contains trade history — treat as sensitive

---

## 📜 Version History

| Version | Strategy | Key Changes |
|---|---|---|
| V1 | Confluence Scalper | 2/5 indicators, fixed TP/SL, no filters |
| V2 | Trend + Mean Reversion | ATR-based exits, EMA200 filter (unused) |
| **V3** | **Optimized Trend-Following** | **Regime detection, ATR sizing, partial exits, Monte Carlo** |

---

## ⚠️ Disclaimer

This software is for **educational and research purposes only**. Cryptocurrency trading involves substantial risk of loss. Past performance (including backtest results) does not guarantee future results. Never trade with money you cannot afford to lose. The authors are not responsible for any financial losses incurred through the use of this software.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
