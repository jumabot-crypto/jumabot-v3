"""
Market Regime Detection Module.

Classifies market conditions into regimes to gate strategy behavior:
- BULL_TRENDING: Strong uptrend with good volatility
- BEAR_TRENDING: Strong downtrend with good volatility
- SIDEWAYS: No clear direction, choppy price action
- HIGH_VOLATILITY: Extreme volatility — reduce exposure
- LOW_VOLATILITY: Dead market — skip entries

Uses EMA200 slope, ADX, and realized volatility percentile ranking.
Crypto-specific: weekend detection, volatility clustering.
"""
import logging
import numpy as np
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from indicators import ema, adx, realized_volatility, atr

logger = logging.getLogger(__name__)


class Regime(Enum):
    BULL_TRENDING = "bull_trending"
    BEAR_TRENDING = "bear_trending"
    SIDEWAYS = "sideways"
    HIGH_VOLATILITY = "high_volatility"
    LOW_VOLATILITY = "low_volatility"


@dataclass
class RegimeState:
    """Current regime with recommended adjustments."""
    regime: Regime
    adx_value: float
    volatility_percentile: float
    ema_slope: float
    is_weekend: bool

    # Recommended multipliers for the strategy
    position_size_mult: float   # 0.0 - 1.0 (reduce sizing)
    tp_mult: float              # Scale TP multiplier
    sl_mult: float              # Scale SL multiplier
    allow_entry: bool           # Whether to allow new entries at all

    def __str__(self):
        return (f"Regime({self.regime.value} | ADX={self.adx_value:.1f} | "
                f"VolPctl={self.volatility_percentile:.0f}% | "
                f"EMASlope={self.ema_slope:.5f} | "
                f"SizeMult={self.position_size_mult:.2f} | "
                f"AllowEntry={self.allow_entry})")


class RegimeDetector:
    """
    Classifies market regime using multiple indicators.

    Parameters:
        ema_trend_period: EMA period for trend detection (default 100)
        ema_slope_lookback: Bars to measure EMA slope over (default 10)
        adx_period: ADX period (default 14)
        adx_trending_threshold: ADX above this = trending (default 25)
        adx_strong_threshold: ADX above this = strong trend (default 35)
        vol_period: Realized vol lookback (default 20)
        vol_low_pctl: Below this percentile = LOW_VOLATILITY (default 10)
        vol_high_pctl: Above this percentile = HIGH_VOLATILITY (default 95)
        vol_history_bars: Bars of history to compute vol percentile (default 120)
    """

    def __init__(self,
                 ema_trend_period: int = 100,
                 ema_slope_lookback: int = 10,
                 adx_period: int = 14,
                 adx_trending_threshold: float = 25.0,
                 adx_strong_threshold: float = 35.0,
                 vol_period: int = 20,
                 vol_low_pctl: float = 10.0,
                 vol_high_pctl: float = 95.0,
                 vol_history_bars: int = 120):

        self.ema_trend_period = ema_trend_period
        self.ema_slope_lookback = ema_slope_lookback
        self.adx_period = adx_period
        self.adx_trending_threshold = adx_trending_threshold
        self.adx_strong_threshold = adx_strong_threshold
        self.vol_period = vol_period
        self.vol_low_pctl = vol_low_pctl
        self.vol_high_pctl = vol_high_pctl
        self.vol_history_bars = vol_history_bars

    def detect(self, close: np.ndarray, high: np.ndarray, low: np.ndarray,
               timestamp: int = None) -> Optional[RegimeState]:
        """
        Detect the current market regime.

        Args:
            close, high, low: OHLC numpy arrays
            timestamp: Unix timestamp of current bar (for weekend detection)

        Returns:
            RegimeState with regime classification and adjustment multipliers
        """
        n = len(close)
        min_bars = max(self.ema_trend_period, self.vol_period, self.adx_period) + self.ema_slope_lookback + 10
        if n < min_bars:
            return None

        # Compute indicators
        ema_vals = ema(close, self.ema_trend_period)
        adx_vals, plus_di, minus_di = adx(high, low, close, self.adx_period)
        vol_vals = realized_volatility(close, self.vol_period)

        cur_ema = ema_vals[-1]
        prev_ema = ema_vals[-self.ema_slope_lookback]
        cur_adx = adx_vals[-1]
        cur_price = close[-1]

        if any(np.isnan(v) for v in [cur_ema, prev_ema, cur_adx]):
            return None

        # EMA slope: positive = uptrend, negative = downtrend
        ema_slope = (cur_ema - prev_ema) / prev_ema if prev_ema != 0 else 0

        # Volatility percentile ranking
        valid_vol = vol_vals[~np.isnan(vol_vals)]
        if len(valid_vol) < 20:
            vol_percentile = 50.0
        else:
            # Use last vol_history_bars for percentile context
            history = valid_vol[-min(self.vol_history_bars, len(valid_vol)):]
            cur_vol = valid_vol[-1]
            vol_percentile = float(np.sum(history < cur_vol) / len(history) * 100)

        # Weekend detection
        is_weekend = False
        if timestamp:
            dt = datetime.fromtimestamp(timestamp, tz=timezone.utc)
            is_weekend = dt.weekday() >= 5  # Saturday=5, Sunday=6

        # ── Regime Classification ──

        # 1. Check extreme volatility first (overrides everything)
        if vol_percentile >= self.vol_high_pctl:
            regime = Regime.HIGH_VOLATILITY
            position_size_mult = 0.3   # Drastically reduce
            tp_mult = 1.5              # Wider targets
            sl_mult = 1.5              # Wider stops
            allow_entry = False        # Don't open new in extreme vol

        # 2. Check dead market
        elif vol_percentile <= self.vol_low_pctl:
            regime = Regime.LOW_VOLATILITY
            position_size_mult = 0.0
            tp_mult = 1.0
            sl_mult = 1.0
            allow_entry = False        # No point trading in dead market

        # 3. Strong trend up
        elif cur_adx >= self.adx_trending_threshold and ema_slope > 0.001 and cur_price > cur_ema:
            regime = Regime.BULL_TRENDING
            # Strong trends get full sizing, even slightly boosted
            strength = min(cur_adx / self.adx_strong_threshold, 1.0)
            position_size_mult = 0.8 + 0.2 * strength  # 0.8 - 1.0
            tp_mult = 1.0 + 0.3 * strength  # Let winners run in strong trends
            sl_mult = 1.0
            allow_entry = True

        # 4. Strong trend down
        elif cur_adx >= self.adx_trending_threshold and ema_slope < -0.001 and cur_price < cur_ema:
            regime = Regime.BEAR_TRENDING
            strength = min(cur_adx / self.adx_strong_threshold, 1.0)
            position_size_mult = 0.8 + 0.2 * strength
            tp_mult = 1.0 + 0.3 * strength
            sl_mult = 1.0
            allow_entry = True

        # 5. Everything else = sideways / choppy
        else:
            regime = Regime.SIDEWAYS
            position_size_mult = 0.5   # Reduce
            tp_mult = 0.8              # Tighter targets (mean reversion)
            sl_mult = 1.2              # Wider stops for chop
            allow_entry = False        # Skip in sideways — trend-following doesn't work

        # Weekend adjustment: reduce sizing by 20%
        if is_weekend:
            position_size_mult *= 0.8

        state = RegimeState(
            regime=regime,
            adx_value=cur_adx if not np.isnan(cur_adx) else 0.0,
            volatility_percentile=vol_percentile,
            ema_slope=ema_slope,
            is_weekend=is_weekend,
            position_size_mult=position_size_mult,
            tp_mult=tp_mult,
            sl_mult=sl_mult,
            allow_entry=allow_entry,
        )

        logger.debug(f"Regime detected: {state}")
        return state
