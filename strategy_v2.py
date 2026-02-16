"""
Strategy v2: Trend Following + Mean Reversion with ATR-based Dynamic Exits

Philosophy:
- Use higher timeframe (15m/1h) to determine trend direction
- Enter on pullbacks (mean reversion) in the direction of the trend
- Use ATR for dynamic TP/SL that adapts to current volatility
- Fewer, higher-quality trades

Key differences from v1:
- No fixed % TP/SL — ATR-based
- Trend filter: only trade in direction of trend (EMA200 or EMA50 slope)
- Pullback entry: wait for RSI dip in uptrend / RSI spike in downtrend
- Wider stops, bigger targets (ride the trend)
"""
import logging
import numpy as np
from dataclasses import dataclass
from typing import Optional

from indicators import atr, ema, rsi, bollinger_bands

logger = logging.getLogger(__name__)


@dataclass
class Signal:
    direction: str
    pair: str
    price: float
    timestamp: int
    atr_value: float
    tp_price: float
    sl_price: float
    confidence: int
    reasons: list

    def __str__(self):
        return (f"Signal({self.direction.upper()} {self.pair} @ {self.price:.2f}, "
                f"TP={self.tp_price:.2f}, SL={self.sl_price:.2f}, "
                f"ATR={self.atr_value:.2f}, conf={self.confidence})")


class TrendPullbackStrategy:
    """
    Trend Following + Mean Reversion hybrid.
    
    Entry rules:
    - Determine trend via EMA50 slope (rising = uptrend, falling = downtrend)
    - Confirm trend with price above/below EMA50
    - Wait for pullback: RSI dips below 40 in uptrend / above 60 in downtrend
    - Additional: price near Bollinger Band mid or lower (uptrend) / upper (downtrend)
    - Enter when pullback appears exhausted (RSI starts recovering)
    
    Exit rules:
    - TP: entry + ATR * tp_multiplier (dynamic)
    - SL: entry - ATR * sl_multiplier (dynamic)
    - Trailing stop: once in profit by 1x ATR, trail SL at entry price (breakeven)
    - Once in profit by 2x ATR, trail at 1x ATR behind price
    """

    def __init__(self, 
                 ema_trend_period=50,
                 ema_slope_lookback=10,
                 rsi_period=14,
                 rsi_pullback_long=40,
                 rsi_pullback_short=60,
                 rsi_recovery_long=45,
                 rsi_recovery_short=55,
                 atr_period=14,
                 atr_tp_mult=2.5,
                 atr_sl_mult=1.5,
                 bb_period=20,
                 bb_std=2.0,
                 min_confidence=2,
                 cooldown_bars=3,
                 trailing_breakeven_atr=1.0,
                 trailing_lock_atr=2.0):
        
        self.ema_trend_period = ema_trend_period
        self.ema_slope_lookback = ema_slope_lookback
        self.rsi_period = rsi_period
        self.rsi_pullback_long = rsi_pullback_long
        self.rsi_pullback_short = rsi_pullback_short
        self.rsi_recovery_long = rsi_recovery_long
        self.rsi_recovery_short = rsi_recovery_short
        self.atr_period = atr_period
        self.atr_tp_mult = atr_tp_mult
        self.atr_sl_mult = atr_sl_mult
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.min_confidence = min_confidence
        self.cooldown_bars = cooldown_bars
        self.trailing_breakeven_atr = trailing_breakeven_atr
        self.trailing_lock_atr = trailing_lock_atr
        
        # State
        self._bars_since_last_trade = 999
        self._prev_rsi = None

    def min_bars_needed(self):
        return max(self.ema_trend_period, self.atr_period, self.bb_period, self.rsi_period) + self.ema_slope_lookback + 5

    def evaluate(self, close: np.ndarray, high: np.ndarray, low: np.ndarray,
                 pair: str, timestamp: int) -> Optional[Signal]:
        
        n = len(close)
        if n < self.min_bars_needed():
            return None

        # Compute indicators
        ema_trend = ema(close, self.ema_trend_period)
        rsi_vals = rsi(close, self.rsi_period)
        atr_vals = atr(high, low, close, self.atr_period)
        bb_upper, bb_mid, bb_lower = bollinger_bands(close, self.bb_period, self.bb_std)

        price = close[-1]
        cur_ema = ema_trend[-1]
        prev_ema = ema_trend[-self.ema_slope_lookback] if n > self.ema_slope_lookback else np.nan
        cur_rsi = rsi_vals[-1]
        prev_rsi = rsi_vals[-2] if n > 1 else np.nan
        cur_atr = atr_vals[-1]
        cur_bb_lower = bb_lower[-1]
        cur_bb_upper = bb_upper[-1]
        cur_bb_mid = bb_mid[-1]

        if any(np.isnan(v) for v in [cur_ema, prev_ema, cur_rsi, cur_atr, cur_bb_lower]):
            return None

        # Cooldown
        self._bars_since_last_trade += 1
        if self._bars_since_last_trade < self.cooldown_bars:
            return None

        # Determine trend
        ema_slope = (cur_ema - prev_ema) / prev_ema if prev_ema != 0 else 0
        uptrend = price > cur_ema and ema_slope > 0
        downtrend = price < cur_ema and ema_slope < 0

        # ── LONG: uptrend + pullback recovery ──
        if uptrend:
            long_score = 0
            long_reasons = []

            # RSI pulled back and recovering
            if not np.isnan(prev_rsi) and prev_rsi < self.rsi_pullback_long and cur_rsi > prev_rsi:
                long_score += 1
                long_reasons.append(f"RSI pullback recovery ({prev_rsi:.1f}->{cur_rsi:.1f})")
            elif cur_rsi < self.rsi_pullback_long:
                # Still in pullback zone — partial signal
                long_score += 0.5
                long_reasons.append(f"RSI in pullback zone ({cur_rsi:.1f})")

            # Price near lower BB or mid BB (pulled back within trend)
            bb_range = cur_bb_upper - cur_bb_lower if cur_bb_upper != cur_bb_lower else 1
            bb_position = (price - cur_bb_lower) / bb_range
            if bb_position < 0.4:
                long_score += 1
                long_reasons.append(f"Price in lower 40% of BB ({bb_position:.2f})")

            # Strong trend (EMA slope)
            if ema_slope > 0.002:
                long_score += 1
                long_reasons.append(f"Strong uptrend (EMA slope={ema_slope:.4f})")

            # Price bouncing from EMA (within 0.5% of EMA)
            ema_dist = abs(price - cur_ema) / cur_ema
            if ema_dist < 0.005:
                long_score += 1
                long_reasons.append(f"Price near EMA50 ({ema_dist:.4f})")

            if long_score >= self.min_confidence:
                tp = price + cur_atr * self.atr_tp_mult
                sl = price - cur_atr * self.atr_sl_mult
                self._bars_since_last_trade = 0
                return Signal("long", pair, price, timestamp, cur_atr, tp, sl,
                              int(long_score), long_reasons)

        # ── SHORT: downtrend + pullback recovery ──
        if downtrend:
            short_score = 0
            short_reasons = []

            if not np.isnan(prev_rsi) and prev_rsi > self.rsi_pullback_short and cur_rsi < prev_rsi:
                short_score += 1
                short_reasons.append(f"RSI pullback recovery ({prev_rsi:.1f}->{cur_rsi:.1f})")
            elif cur_rsi > self.rsi_pullback_short:
                short_score += 0.5
                short_reasons.append(f"RSI in pullback zone ({cur_rsi:.1f})")

            bb_range = cur_bb_upper - cur_bb_lower if cur_bb_upper != cur_bb_lower else 1
            bb_position = (price - cur_bb_lower) / bb_range
            if bb_position > 0.6:
                short_score += 1
                short_reasons.append(f"Price in upper 40% of BB ({bb_position:.2f})")

            if ema_slope < -0.002:
                short_score += 1
                short_reasons.append(f"Strong downtrend (EMA slope={ema_slope:.4f})")

            ema_dist = abs(price - cur_ema) / cur_ema
            if ema_dist < 0.005:
                short_score += 1
                short_reasons.append(f"Price near EMA50 ({ema_dist:.4f})")

            if short_score >= self.min_confidence:
                tp = price - cur_atr * self.atr_tp_mult
                sl = price + cur_atr * self.atr_sl_mult
                self._bars_since_last_trade = 0
                return Signal("short", pair, price, timestamp, cur_atr, tp, sl,
                              int(short_score), short_reasons)

        return None

    def check_exit(self, position: dict, current_price: float, current_high: float, current_low: float) -> Optional[str]:
        """
        Check exit with trailing stop logic.
        Position must have: entry_price, direction, atr_at_entry, tp_price, sl_price, trailing_sl
        """
        entry = position["entry_price"]
        direction = position["direction"]
        atr_val = position.get("atr_at_entry", 0)
        tp = position.get("tp_price", 0)
        sl = position.get("sl_price", 0)
        trailing_sl = position.get("trailing_sl", sl)

        if direction == "long":
            # Check TP
            if current_high >= tp:
                return "tp"
            # Check SL / trailing SL
            effective_sl = max(sl, trailing_sl)
            if current_low <= effective_sl:
                return "sl" if trailing_sl <= sl else "trailing_sl"
            
            # Update trailing stop
            profit_in_atr = (current_price - entry) / atr_val if atr_val > 0 else 0
            if profit_in_atr >= self.trailing_lock_atr:
                new_trail = current_price - atr_val * 1.0
                position["trailing_sl"] = max(trailing_sl, new_trail)
            elif profit_in_atr >= self.trailing_breakeven_atr:
                position["trailing_sl"] = max(trailing_sl, entry)
        
        else:  # short
            if current_low <= tp:
                return "tp"
            effective_sl = min(sl, trailing_sl) if trailing_sl != sl else sl
            if current_high >= effective_sl:
                return "sl" if trailing_sl >= sl else "trailing_sl"
            
            profit_in_atr = (entry - current_price) / atr_val if atr_val > 0 else 0
            if profit_in_atr >= self.trailing_lock_atr:
                new_trail = current_price + atr_val * 1.0
                if trailing_sl == sl:
                    position["trailing_sl"] = new_trail
                else:
                    position["trailing_sl"] = min(trailing_sl, new_trail)
            elif profit_in_atr >= self.trailing_breakeven_atr:
                if trailing_sl == sl:
                    position["trailing_sl"] = entry
                else:
                    position["trailing_sl"] = min(trailing_sl, entry)

        return None
