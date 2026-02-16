"""
Strategy v1: Confluence Scalping

Enters trades when multiple technical indicators align:
- LONG: RSI oversold + price near lower BB + MACD bullish crossover + optional squeeze release
- SHORT: RSI overbought + price near upper BB + MACD bearish crossover + optional squeeze release

All parameters are configurable via config.py.
"""
import logging
import numpy as np
from dataclasses import dataclass
from typing import Optional

from config import config
from indicators import rsi, bollinger_bands, macd, ema, squeeze_momentum, adx

logger = logging.getLogger(__name__)


@dataclass
class Signal:
    """Represents a trade signal."""
    direction: str  # "long" or "short"
    pair: str
    price: float
    timestamp: int
    confidence: int  # number of confirming indicators (2-5)
    reasons: list    # human-readable list of reasons

    def __str__(self):
        return (f"Signal({self.direction.upper()} {self.pair} @ {self.price:.2f}, "
                f"confidence={self.confidence}/5, reasons={self.reasons})")


class ConfluenceScalper:
    """
    Confluence-based scalping strategy.
    Requires at least 3 indicators to agree before entering.
    """

    MIN_CONFIDENCE = 2  # minimum indicators that must agree (optimized)

    def __init__(self):
        self.cfg = config

    def evaluate(self, close: np.ndarray, high: np.ndarray, low: np.ndarray,
                 pair: str, timestamp: int) -> Optional[Signal]:
        """
        Evaluate the latest candle against all indicators.
        Returns a Signal if confluence threshold is met, else None.
        """
        if len(close) < max(self.cfg.MACD_SLOW + self.cfg.MACD_SIGNAL, self.cfg.BB_PERIOD, self.cfg.RSI_PERIOD) + 5:
            logger.debug("Not enough data for indicator computation")
            return None

        # Compute indicators
        rsi_vals = rsi(close, self.cfg.RSI_PERIOD)
        bb_upper, bb_mid, bb_lower = bollinger_bands(close, self.cfg.BB_PERIOD, self.cfg.BB_STD)
        macd_line, signal_line, histogram = macd(close, self.cfg.MACD_FAST, self.cfg.MACD_SLOW, self.cfg.MACD_SIGNAL)
        ema_short = ema(close, self.cfg.EMA_SHORT)
        ema_long = ema(close, self.cfg.EMA_LONG)
        sq_on, sq_mom = squeeze_momentum(close, high, low,
                                          self.cfg.SQUEEZE_BB_PERIOD, self.cfg.SQUEEZE_BB_MULT,
                                          self.cfg.SQUEEZE_KC_PERIOD, self.cfg.SQUEEZE_KC_MULT)
        adx_vals, plus_di, minus_di = adx(high, low, close, self.cfg.ADX_PERIOD)

        # Current values (latest candle)
        current_price = close[-1]
        current_rsi = rsi_vals[-1]
        current_bb_lower = bb_lower[-1]
        current_bb_upper = bb_upper[-1]
        current_hist = histogram[-1]
        prev_hist = histogram[-2] if len(histogram) > 1 else np.nan
        current_ema_short = ema_short[-1]
        current_ema_long = ema_long[-1]
        current_sq_on = sq_on[-1] if not np.isnan(sq_on[-1]) else False
        prev_sq_on = sq_on[-2] if len(sq_on) > 1 and not np.isnan(sq_on[-2]) else False
        current_sq_mom = sq_mom[-1]
        current_adx = adx_vals[-1]

        # Skip if key values are NaN
        if any(np.isnan(v) for v in [current_rsi, current_bb_lower, current_hist]):
            return None

        # ADX trend filter: skip if market is not trending
        if not np.isnan(current_adx) and current_adx < self.cfg.ADX_THRESHOLD:
            logger.debug(f"ADX={current_adx:.1f} < {self.cfg.ADX_THRESHOLD} — skipping (choppy market)")
            return None

        # ── LONG signals ────────────────────────────────────────
        long_reasons = []
        long_score = 0

        # 1. RSI oversold
        if current_rsi < self.cfg.RSI_OVERSOLD:
            long_score += 1
            long_reasons.append(f"RSI={current_rsi:.1f} < {self.cfg.RSI_OVERSOLD}")

        # 2. Price near/below lower Bollinger Band
        bb_distance = (current_price - current_bb_lower) / current_price
        if bb_distance < self.cfg.BB_TOUCH_PCT:
            long_score += 1
            long_reasons.append(f"Price near lower BB (dist={bb_distance:.4f})")

        # 3. MACD histogram turning positive (bullish crossover)
        if not np.isnan(prev_hist) and prev_hist < 0 and current_hist > 0:
            long_score += 1
            long_reasons.append("MACD histogram crossed above zero")
        elif not np.isnan(prev_hist) and current_hist > prev_hist and current_hist > 0:
            long_score += 1
            long_reasons.append("MACD histogram increasing & positive")

        # 4. EMA crossover (short above long)
        if not np.isnan(current_ema_short) and not np.isnan(current_ema_long):
            if current_ema_short > current_ema_long:
                long_score += 1
                long_reasons.append(f"EMA{self.cfg.EMA_SHORT} > EMA{self.cfg.EMA_LONG}")

        # 5. Squeeze momentum releasing bullish
        if prev_sq_on and not current_sq_on and not np.isnan(current_sq_mom) and current_sq_mom > 0:
            long_score += 1
            long_reasons.append("Squeeze releasing bullish")

        # ── SHORT signals ───────────────────────────────────────
        short_score = 0
        short_reasons = []

        if self.cfg.ALLOW_SHORTS:
            # 1. RSI overbought
            if current_rsi > self.cfg.RSI_OVERBOUGHT:
                short_score += 1
                short_reasons.append(f"RSI={current_rsi:.1f} > {self.cfg.RSI_OVERBOUGHT}")

            # 2. Price near/above upper Bollinger Band
            bb_distance_up = (current_bb_upper - current_price) / current_price
            if bb_distance_up < self.cfg.BB_TOUCH_PCT:
                short_score += 1
                short_reasons.append(f"Price near upper BB (dist={bb_distance_up:.4f})")

            # 3. MACD histogram turning negative
            if not np.isnan(prev_hist) and prev_hist > 0 and current_hist < 0:
                short_score += 1
                short_reasons.append("MACD histogram crossed below zero")
            elif not np.isnan(prev_hist) and current_hist < prev_hist and current_hist < 0:
                short_score += 1
                short_reasons.append("MACD histogram decreasing & negative")

            # 4. EMA crossover (short below long)
            if not np.isnan(current_ema_short) and not np.isnan(current_ema_long):
                if current_ema_short < current_ema_long:
                    short_score += 1
                    short_reasons.append(f"EMA{self.cfg.EMA_SHORT} < EMA{self.cfg.EMA_LONG}")

            # 5. Squeeze momentum releasing bearish
            if prev_sq_on and not current_sq_on and not np.isnan(current_sq_mom) and current_sq_mom < 0:
                short_score += 1
                short_reasons.append("Squeeze releasing bearish")

        # ── Decision ────────────────────────────────────────────
        if long_score >= self.MIN_CONFIDENCE:
            signal = Signal("long", pair, current_price, timestamp, long_score, long_reasons)
            logger.info(f"LONG signal: {signal}")
            return signal

        if short_score >= self.MIN_CONFIDENCE:
            signal = Signal("short", pair, current_price, timestamp, short_score, short_reasons)
            logger.info(f"SHORT signal: {signal}")
            return signal

        return None

    def check_exit(self, position: dict, current_price: float,
                   high: np.ndarray = None, low: np.ndarray = None,
                   close: np.ndarray = None) -> Optional[str]:
        """
        Check if an open position should be closed.
        Returns 'tp', 'sl', 'trail', or None.

        When USE_TRAILING_STOP is enabled and high/low/close arrays are provided,
        an ATR-based trailing stop is computed. The trailing stop level ratchets
        in the direction of profit and never moves against the position.
        """
        from indicators import atr as calc_atr

        entry_price = position["entry_price"]
        direction = position["direction"]

        if direction == "long":
            pnl_pct = (current_price - entry_price) / entry_price
        else:  # short
            pnl_pct = (entry_price - current_price) / entry_price

        # Hard take-profit
        if pnl_pct >= self.cfg.TAKE_PROFIT_PCT:
            return "tp"

        # Hard stop-loss
        if pnl_pct <= -self.cfg.STOP_LOSS_PCT:
            return "sl"

        # ATR trailing stop
        if (self.cfg.USE_TRAILING_STOP and
                high is not None and low is not None and close is not None
                and len(close) >= 15):
            atr_vals = calc_atr(high, low, close, 14)
            current_atr = atr_vals[-1]

            if not np.isnan(current_atr):
                trail_dist = current_atr * self.cfg.TRAILING_STOP_ATR_MULT

                if direction == "long":
                    # Trail ratchets UP: new_trail = price - ATR*mult
                    new_trail = current_price - trail_dist
                    old_trail = position.get("trail_stop", 0.0)
                    if new_trail > old_trail:
                        position["trail_stop"] = new_trail
                    trail_level = position.get("trail_stop", 0.0)
                    if trail_level > 0 and current_price <= trail_level:
                        return "trail"
                else:  # short
                    # Trail ratchets DOWN: new_trail = price + ATR*mult
                    new_trail = current_price + trail_dist
                    old_trail = position.get("trail_stop", float("inf"))
                    if new_trail < old_trail:
                        position["trail_stop"] = new_trail
                    trail_level = position.get("trail_stop", float("inf"))
                    if trail_level < float("inf") and current_price >= trail_level:
                        return "trail"

        return None
