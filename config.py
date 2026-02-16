"""
Configuration module - loads settings from environment variables with sensible defaults.
All strategy parameters are configurable here.
"""
import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    """Central configuration for the trading bot."""

    # --- Exchange (Bitfinex) ---
    BITFINEX_API_KEY: str = ""
    BITFINEX_API_SECRET: str = ""

    # Bitfinex format: tBTCUSD, tETHUSD
    PAIRS: List[str] = field(default_factory=lambda: [
        "tBTCUSD", "tETHUSD", "tXRPUSD"
    ])
    TIMEFRAMES: List[str] = field(default_factory=lambda: ["1h", "4h"])
    PRIMARY_TIMEFRAME: str = "4h"

    # --- Mode: backtest | paper | live ---
    MODE: str = "live"
    
    # --- Market Type: spot | futures ---
    MARKET_TYPE: str = "futures"  # Switch to Futures
    LEVERAGE: int = 5             # 5x Leverage
    IS_TESTNET: bool = True       # Enable Testnet

    # --- Capital & position sizing ---
    INITIAL_CAPITAL: float = 1000.0  # USD (testnet balance)
    POSITION_SIZE_PCT: float = 0.30  # Use 30% of available capital per trade
    MAX_OPEN_POSITIONS: int = 3
    ALLOW_SHORTS: bool = True     # Shorting Enabled

    # --- Strategy parameters (Confluence Scalping v1) ---
    # Optimized (Home Run Profile - Aggressive Swing)
    RSI_PERIOD: int = 14
    RSI_OVERSOLD: float = 35.0  # Wider RSI range
    RSI_OVERBOUGHT: float = 65.0 # 100 - 35

    # Bollinger Bands
    BB_PERIOD: int = 20
    BB_STD: float = 2.0

    # MACD
    MACD_FAST: int = 12
    MACD_SLOW: int = 26
    MACD_SIGNAL: int = 9

    # EMA
    EMA_SHORT: int = 9
    EMA_LONG: int = 21

    # Squeeze Momentum
    SQUEEZE_BB_PERIOD: int = 20
    SQUEEZE_BB_MULT: float = 2.0
    SQUEEZE_KC_PERIOD: int = 20
    SQUEEZE_KC_MULT: float = 1.5

    # ADX (trend strength filter)
    ADX_PERIOD: int = 14
    ADX_THRESHOLD: float = 20.0      # Keep at 20

    # --- Risk management ---
    TAKE_PROFIT_PCT: float = 0.150  # 15% (Home Run Target)
    STOP_LOSS_PCT: float = 0.040    # 4.0% (Very Loose Stop)
    MIN_CAPITAL_PCT: float = 0.10   
    MAX_DAILY_DRAWDOWN_PCT: float = 0.05
    LOSS_COOLDOWN_TRADES: int = 3         
    LOSS_COOLDOWN_SECONDS: int = 14400    
    BB_TOUCH_PCT: float = 0.003
    USE_TRAILING_STOP: bool = True
    TRAILING_STOP_ATR_MULT: float = 5.0    # 5.0 ATR (Maximum breathing room)

    # --- Strategy V3: Optimized parameters ---
    MIN_CONFIDENCE: int = 3                 # Require 3/6 indicators (was 2/5)
    VOLUME_MULT_THRESHOLD: float = 1.2      # Volume must be 1.2× SMA
    VOL_PERCENTILE_LOW: float = 10.0        # Skip entries below this vol percentile
    VOL_PERCENTILE_HIGH: float = 95.0       # Skip entries above this vol percentile
    ATR_TP_MULT: float = 2.5               # TP = 2.5× ATR
    ATR_SL_MULT: float = 1.5               # SL = 1.5× ATR (gives 1.67 R:R)
    PARTIAL_EXIT_ATR_MULT: float = 1.5      # Partial exit at 1.5× ATR profit
    PARTIAL_EXIT_PCT: float = 0.50          # Close 50% at partial TP
    MAX_BARS_IN_TRADE: int = 20             # Force exit after 20 bars (80h on 4h TF)
    TIME_EXIT_ENABLED: bool = True

    # --- Risk Manager ---
    MAX_RISK_PER_TRADE_PCT: float = 0.02    # Max 2% capital risk per trade
    DD_REDUCTION_THRESHOLD: float = 0.05    # Start reducing at 5% drawdown
    DD_HALT_THRESHOLD: float = 0.10         # Halt trading at 10% drawdown
    CORRELATION_EXPOSURE_LIMIT: float = 0.60 # Block same-direction correlated pairs
    CANDLE_FETCH_INTERVAL: int = 900      # seconds (15 min — suitable for 4h candles)
    POSITION_CHECK_INTERVAL: int = 60     # seconds
    HEARTBEAT_INTERVAL: int = 900         # seconds (15 min)

    # --- Backtest ---
    BACKTEST_DAYS: int = 180
    BACKTEST_PAIR: str = "tBTCUSD"
    BACKTEST_TIMEFRAME: str = "4h"

    # --- Telegram alerts (placeholder) ---
    TELEGRAM_BOT_TOKEN: str = ""
    TELEGRAM_CHAT_ID: str = ""

    # --- Fees ---
    TRADING_FEE_PCT: float = 0.002  # 0.2% taker fee on Bitfinex

    # --- State ---
    STATE_FILE: str = "state.json"
    LOG_LEVEL: str = "INFO"

    @classmethod
    def from_env(cls) -> "Config":
        """Load configuration from environment variables, falling back to defaults."""
        c = cls()
        for fld in c.__dataclass_fields__:
            env_val = os.getenv(fld)
            if env_val is not None:
                current = getattr(c, fld)
                if isinstance(current, bool):
                    setattr(c, fld, env_val.lower() in ("true", "1", "yes"))
                elif isinstance(current, float):
                    setattr(c, fld, float(env_val))
                elif isinstance(current, int):
                    setattr(c, fld, int(env_val))
                elif isinstance(current, list):
                    setattr(c, fld, [x.strip() for x in env_val.split(",")])
                else:
                    setattr(c, fld, env_val)
        return c


# Singleton
config = Config.from_env()
