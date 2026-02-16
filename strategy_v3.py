"""
Strategy v3: Trend-Following with Volatility & Volume Gating

A robust, institutional-grade crypto trading strategy optimized for:
- BTCUSDT, ETHUSDT, XRPUSDT
- 4h primary timeframe
- Maximum risk-adjusted returns with drawdown protection

Key improvements over v1/v2:
- MIN_CONFIDENCE raised to 3 (no more noise entries)
- Volume confirmation filter (only trade with volume)
- Regime gating (only trade in trending markets)
- ATR-based dynamic TP/SL (adapts to volatility)
- Partial profit-taking at 1.5× ATR
- Momentum exhaustion exit (RSI divergence)
- Time-based exit filter (max 20 bars)
- OBV slope confirmation (volume must agree with direction)
"""
import logging
import numpy as np
from dataclasses import dataclass
from typing import Optional

from config import config
from indicators import (
    rsi, bollinger_bands, macd, ema, squeeze_momentum, adx, atr,
    volume_sma, obv_slope
)
from regime_detector import RegimeDetector, RegimeState, Regime
from risk_manager import RiskManager

logger = logging.getLogger(__name__)


@dataclass
class Signal:
    """Represents a trade signal with ATR-based levels."""
    direction: str       # "long" or "short"
    pair: str
    price: float
    timestamp: int
    confidence: int      # number of confirming indicators (3-6)
    reasons: list        # human-readable list of reasons
    atr_value: float     # ATR at entry (for TP/SL/sizing)
    tp_price: float      # Take profit price
    sl_price: float      # Stop loss price
    partial_tp: float    # Partial exit price (50% at 1.5× ATR)
    regime: str          # Regime at entry

    def __str__(self):
        return (f"Signal({self.direction.upper()} {self.pair} @ {self.price:.2f}, "
                f"TP={self.tp_price:.2f}, SL={self.sl_price:.2f}, "
                f"conf={self.confidence}/6, regime={self.regime})")


class OptimizedStrategy:
    """
    Trend-Following strategy with multi-layered filtering.

    Entry requires MIN_CONFIDENCE (3) of these 6 indicators to agree:
    1. RSI pullback in trend direction
    2. Price relative to Bollinger Bands
    3. MACD histogram crossover (actual crossover, not just "increasing")
    4. EMA short > EMA long (trend alignment)
    5. Squeeze momentum releasing in trend direction
    6. OBV slope confirming volume participation

    Plus mandatory filters (must ALL pass):
    - Volume > 1.2× Volume SMA (liquidity present)
    - ADX > threshold (trending market)
    - Regime allows entry
    - Correlation check passes (per RiskManager)
    """

    def __init__(self):
        self.cfg = config
        self.regime_detector = RegimeDetector()
        self.risk_manager = RiskManager()
        self._last_regime = None

        # Configurable parameters with safe defaults
        self.min_confidence = getattr(config, 'MIN_CONFIDENCE', 3)
        self.volume_mult = getattr(config, 'VOLUME_MULT_THRESHOLD', 1.2)
        self.atr_tp_mult = getattr(config, 'ATR_TP_MULT', 2.5)
        self.atr_sl_mult = getattr(config, 'ATR_SL_MULT', 1.5)
        self.partial_atr_mult = getattr(config, 'PARTIAL_EXIT_ATR_MULT', 1.5)
        self.max_bars = getattr(config, 'MAX_BARS_IN_TRADE', 20)

    def evaluate(self, close: np.ndarray, high: np.ndarray, low: np.ndarray,
                 pair: str, timestamp: int,
                 volume: np.ndarray = None,
                 open_positions: list = None) -> Optional[Signal]:
        """
        Evaluate the latest candle against all indicators and filters.
        Returns a Signal if all conditions are met, else None.
        """
        n = len(close)
        # Need enough data for all indicators
        min_bars = max(
            self.cfg.MACD_SLOW + self.cfg.MACD_SIGNAL,
            self.cfg.BB_PERIOD,
            self.cfg.RSI_PERIOD,
            100,  # For regime detector EMA100
            20,   # For volume SMA
        ) + 15

        if n < min_bars:
            logger.debug("Not enough data for indicator computation")
            return None

        # ── REGIME CHECK (mandatory gate) ──
        regime_state = self.regime_detector.detect(close, high, low, timestamp)
        if regime_state:
            self._last_regime = regime_state
            if not regime_state.allow_entry:
                logger.debug(f"Regime gate blocked: {regime_state}")
                return None
        else:
            return None

        # ── CORRELATION CHECK (mandatory gate) ──
        if open_positions and not self.risk_manager.check_correlation_exposure(
                pair, open_positions):
            return None

        # ── COMPUTE INDICATORS ──
        rsi_vals = rsi(close, self.cfg.RSI_PERIOD)
        bb_upper, bb_mid, bb_lower = bollinger_bands(close, self.cfg.BB_PERIOD, self.cfg.BB_STD)
        macd_line, signal_line, histogram = macd(
            close, self.cfg.MACD_FAST, self.cfg.MACD_SLOW, self.cfg.MACD_SIGNAL
        )
        ema_short = ema(close, self.cfg.EMA_SHORT)
        ema_long = ema(close, self.cfg.EMA_LONG)
        sq_on, sq_mom = squeeze_momentum(
            close, high, low,
            self.cfg.SQUEEZE_BB_PERIOD, self.cfg.SQUEEZE_BB_MULT,
            self.cfg.SQUEEZE_KC_PERIOD, self.cfg.SQUEEZE_KC_MULT
        )
        adx_vals, plus_di, minus_di = adx(high, low, close, self.cfg.ADX_PERIOD)
        atr_vals = atr(high, low, close, 14)

        # Current values
        current_price = close[-1]
        current_rsi = rsi_vals[-1]
        current_bb_lower = bb_lower[-1]
        current_bb_upper = bb_upper[-1]
        current_bb_mid = bb_mid[-1]
        current_hist = histogram[-1]
        prev_hist = histogram[-2] if n > 1 else np.nan
        current_ema_short = ema_short[-1]
        current_ema_long = ema_long[-1]
        current_sq_on = sq_on[-1] if not np.isnan(sq_on[-1]) else False
        prev_sq_on = sq_on[-2] if n > 1 and not np.isnan(sq_on[-2]) else False
        current_sq_mom = sq_mom[-1]
        current_adx = adx_vals[-1]
        current_atr = atr_vals[-1]

        # Skip if key values are NaN
        if any(np.isnan(v) for v in [current_rsi, current_bb_lower, current_hist, current_atr]):
            return None

        # ── MANDATORY FILTERS (all must pass) ──

        # 1. ADX trend filter
        if not np.isnan(current_adx) and current_adx < self.cfg.ADX_THRESHOLD:
            logger.debug(f"ADX={current_adx:.1f} < {self.cfg.ADX_THRESHOLD} — skipping")
            return None

        # 2. Volume filter (if volume data available)
        if volume is not None and len(volume) >= 20:
            vol_avg = volume_sma(volume, 20)
            current_vol = volume[-1]
            current_vol_sma = vol_avg[-1]
            if not np.isnan(current_vol_sma) and current_vol_sma > 0:
                vol_ratio = current_vol / current_vol_sma
                if vol_ratio < self.volume_mult:
                    logger.debug(f"Volume filter: ratio={vol_ratio:.2f} < {self.volume_mult}")
                    return None

        # 3. ATR sanity check — skip if ATR is unreasonably low
        if current_atr < current_price * 0.001:
            logger.debug("ATR too low — dead market")
            return None

        # ── OBV slope (for scoring) ──
        obv_sl = None
        if volume is not None and len(volume) >= 10:
            obv_slope_vals = obv_slope(close, volume, 10)
            if not np.isnan(obv_slope_vals[-1]):
                obv_sl = obv_slope_vals[-1]

        # ── LONG signals ──
        long_reasons = []
        long_score = 0

        # 1. RSI pullback: RSI between 30-45 (not extreme oversold, but pulled back)
        if 25 <= current_rsi <= 45:
            long_score += 1
            long_reasons.append(f"RSI pullback zone ({current_rsi:.1f})")

        # 2. Price near lower BB or mid BB (pulled back in trend)
        bb_range = current_bb_upper - current_bb_lower if current_bb_upper != current_bb_lower else 1
        bb_position = (current_price - current_bb_lower) / bb_range
        if bb_position < 0.4:
            long_score += 1
            long_reasons.append(f"Price in lower 40% of BB ({bb_position:.2f})")

        # 3. MACD histogram ACTUAL CROSSOVER (was negative, now positive)
        if not np.isnan(prev_hist) and prev_hist < 0 and current_hist > 0:
            long_score += 1
            long_reasons.append("MACD bullish crossover")

        # 4. EMA trend alignment
        if (not np.isnan(current_ema_short) and not np.isnan(current_ema_long)
                and current_ema_short > current_ema_long):
            long_score += 1
            long_reasons.append(f"EMA{self.cfg.EMA_SHORT} > EMA{self.cfg.EMA_LONG}")

        # 5. Squeeze releasing bullish
        if prev_sq_on and not current_sq_on and not np.isnan(current_sq_mom) and current_sq_mom > 0:
            long_score += 1
            long_reasons.append("Squeeze releasing bullish")

        # 6. OBV confirming volume participation
        if obv_sl is not None and obv_sl > 0:
            long_score += 1
            long_reasons.append(f"OBV slope positive ({obv_sl:.3f})")

        # ── SHORT signals ──
        short_score = 0
        short_reasons = []

        if self.cfg.ALLOW_SHORTS:
            # 1. RSI pullback high
            if 55 <= current_rsi <= 75:
                short_score += 1
                short_reasons.append(f"RSI overbought zone ({current_rsi:.1f})")

            # 2. Price near upper BB
            if bb_position > 0.6:
                short_score += 1
                short_reasons.append(f"Price in upper 40% of BB ({bb_position:.2f})")

            # 3. MACD bearish crossover
            if not np.isnan(prev_hist) and prev_hist > 0 and current_hist < 0:
                short_score += 1
                short_reasons.append("MACD bearish crossover")

            # 4. EMA trend alignment (bearish)
            if (not np.isnan(current_ema_short) and not np.isnan(current_ema_long)
                    and current_ema_short < current_ema_long):
                short_score += 1
                short_reasons.append(f"EMA{self.cfg.EMA_SHORT} < EMA{self.cfg.EMA_LONG}")

            # 5. Squeeze releasing bearish
            if prev_sq_on and not current_sq_on and not np.isnan(current_sq_mom) and current_sq_mom < 0:
                short_score += 1
                short_reasons.append("Squeeze releasing bearish")

            # 6. OBV confirming bearish volume
            if obv_sl is not None and obv_sl < 0:
                short_score += 1
                short_reasons.append(f"OBV slope negative ({obv_sl:.3f})")

        # ── DECISION ──

        # Apply regime-adjusted TP/SL multipliers
        tp_mult = self.atr_tp_mult * regime_state.tp_mult
        sl_mult = self.atr_sl_mult * regime_state.sl_mult
        partial_mult = self.partial_atr_mult

        if long_score >= self.min_confidence:
            tp_price = current_price + current_atr * tp_mult
            sl_price = current_price - current_atr * sl_mult
            partial_tp = current_price + current_atr * partial_mult

            signal = Signal(
                direction="long", pair=pair, price=current_price,
                timestamp=timestamp, confidence=long_score,
                reasons=long_reasons, atr_value=current_atr,
                tp_price=tp_price, sl_price=sl_price,
                partial_tp=partial_tp,
                regime=regime_state.regime.value,
            )
            logger.info(f"LONG signal: {signal}")
            return signal

        if short_score >= self.min_confidence:
            tp_price = current_price - current_atr * tp_mult
            sl_price = current_price + current_atr * sl_mult
            partial_tp = current_price - current_atr * partial_mult

            signal = Signal(
                direction="short", pair=pair, price=current_price,
                timestamp=timestamp, confidence=short_score,
                reasons=short_reasons, atr_value=current_atr,
                tp_price=tp_price, sl_price=sl_price,
                partial_tp=partial_tp,
                regime=regime_state.regime.value,
            )
            logger.info(f"SHORT signal: {signal}")
            return signal

        return None

    def check_exit(self, position: dict, current_price: float,
                   high: np.ndarray = None, low: np.ndarray = None,
                   close: np.ndarray = None, bar_index: int = 0) -> Optional[str]:
        """
        Check if an open position should be closed.

        Returns: 'tp', 'sl', 'partial', 'trail', 'time_exit', 'momentum_exhaustion', or None.
        """
        entry_price = position["entry_price"]
        direction = position["direction"]
        atr_at_entry = position.get("atr_at_entry", 0)

        if atr_at_entry <= 0:
            # Fallback to percentage-based if no ATR stored
            return self._check_exit_pct(position, current_price)

        tp_price = position.get("tp_price", 0)
        sl_price = position.get("sl_price", 0)
        partial_tp = position.get("partial_tp_price", 0)
        has_partial_exited = position.get("partial_exited", False)

        # ── Hard TP ──
        if direction == "long" and current_price >= tp_price and tp_price > 0:
            return "tp"
        if direction == "short" and current_price <= tp_price and tp_price > 0:
            return "tp"

        # ── Hard SL ──
        if direction == "long" and current_price <= sl_price and sl_price > 0:
            return "sl"
        if direction == "short" and current_price >= sl_price and sl_price > 0:
            return "sl"

        # ── Partial exit at 1.5× ATR ──
        if not has_partial_exited and partial_tp > 0:
            if direction == "long" and current_price >= partial_tp:
                return "partial"
            if direction == "short" and current_price <= partial_tp:
                return "partial"

        # ── Time-based exit ──
        bars_in_trade = position.get("bars_in_trade", 0)
        if getattr(config, 'TIME_EXIT_ENABLED', True) and bars_in_trade >= self.max_bars:
            return "time_exit"

        # ── ATR trailing stop ──
        if (high is not None and low is not None and close is not None
                and len(close) >= 15):
            atr_vals = atr(high, low, close, 14)
            current_atr = atr_vals[-1]

            if not np.isnan(current_atr):
                # After partial exit, tighten the trail
                trail_atr_mult = 2.0 if has_partial_exited else 2.5
                trail_dist = current_atr * trail_atr_mult

                if direction == "long":
                    # Only trail after we're in profit by 1× ATR
                    profit = current_price - entry_price
                    if profit > atr_at_entry:
                        new_trail = current_price - trail_dist
                        old_trail = position.get("trail_stop", 0.0)
                        if new_trail > old_trail:
                            position["trail_stop"] = new_trail
                        trail_level = position.get("trail_stop", 0.0)
                        if trail_level > 0 and current_price <= trail_level:
                            return "trail"
                else:  # short
                    profit = entry_price - current_price
                    if profit > atr_at_entry:
                        new_trail = current_price + trail_dist
                        old_trail = position.get("trail_stop", float("inf"))
                        if new_trail < old_trail:
                            position["trail_stop"] = new_trail
                        trail_level = position.get("trail_stop", float("inf"))
                        if trail_level < float("inf") and current_price >= trail_level:
                            return "trail"

        # ── Momentum exhaustion (RSI divergence) ──
        if close is not None and len(close) >= 20:
            rsi_vals = rsi(close, 14)
            cur_rsi = rsi_vals[-1]
            if not np.isnan(cur_rsi):
                if direction == "long" and cur_rsi > 80:
                    return "momentum_exhaustion"
                if direction == "short" and cur_rsi < 20:
                    return "momentum_exhaustion"

        return None

    def _check_exit_pct(self, position: dict, current_price: float) -> Optional[str]:
        """Fallback percentage-based exit for positions without ATR data."""
        entry_price = position["entry_price"]
        direction = position["direction"]

        if direction == "long":
            pnl_pct = (current_price - entry_price) / entry_price
        else:
            pnl_pct = (entry_price - current_price) / entry_price

        if pnl_pct >= self.cfg.TAKE_PROFIT_PCT:
            return "tp"
        if pnl_pct <= -self.cfg.STOP_LOSS_PCT:
            return "sl"

        return None

    @property
    def last_regime(self) -> Optional[RegimeState]:
        """Get the last detected regime state."""
        return self._last_regime
