"""
Technical indicators for the scalping strategy.
All functions operate on numpy arrays.

Performance notes:
- sma() uses np.convolve (vectorized, no Python loops)
- bollinger_bands() uses cumulative-sum rolling std (vectorized)
- atr() uses proper True Range (including gaps from previous close)
"""
import numpy as np
from typing import Tuple


def ema(data: np.ndarray, period: int) -> np.ndarray:
    """Exponential Moving Average."""
    result = np.full_like(data, np.nan, dtype=np.float64)
    if len(data) < period:
        return result
    # Seed with SMA
    result[period - 1] = np.mean(data[:period])
    multiplier = 2.0 / (period + 1)
    for i in range(period, len(data)):
        result[i] = (data[i] - result[i - 1]) * multiplier + result[i - 1]
    return result


def sma(data: np.ndarray, period: int) -> np.ndarray:
    """Simple Moving Average (vectorized with np.convolve)."""
    result = np.full_like(data, np.nan, dtype=np.float64)
    if len(data) < period:
        return result
    kernel = np.ones(period, dtype=np.float64) / period
    conv = np.convolve(data, kernel, mode='valid')
    result[period - 1:] = conv
    return result


def rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """Relative Strength Index using Wilder's smoothing."""
    result = np.full_like(close, np.nan, dtype=np.float64)
    if len(close) < period + 1:
        return result

    deltas = np.diff(close)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])

    if avg_loss == 0:
        result[period] = 100.0
    else:
        rs = avg_gain / avg_loss
        result[period] = 100.0 - (100.0 / (1.0 + rs))

    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0:
            result[i + 1] = 100.0
        else:
            rs = avg_gain / avg_loss
            result[i + 1] = 100.0 - (100.0 / (1.0 + rs))

    return result


def bollinger_bands(close: np.ndarray, period: int = 20, std_mult: float = 2.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bollinger Bands: returns (upper, middle, lower). Vectorized rolling std."""
    middle = sma(close, period)

    # Vectorized rolling standard deviation using cumulative sums
    n = len(close)
    std = np.full(n, np.nan, dtype=np.float64)
    if n >= period:
        c = close.astype(np.float64)
        cum = np.cumsum(c)
        cum2 = np.cumsum(c * c)
        # sum of window [i-period+1 .. i]
        window_sum = cum[period - 1:]
        window_sum[1:] = cum[period:] - cum[:-period]  # fix: subtract prefix
        # Correct: window_sum[k] = sum(close[k .. k+period-1]) but indexing shifted
        # Let's do it cleanly:
        window_sum_clean = np.empty(n - period + 1, dtype=np.float64)
        window_sq_sum = np.empty(n - period + 1, dtype=np.float64)
        window_sum_clean[0] = cum[period - 1]
        window_sq_sum[0] = cum2[period - 1]
        for j in range(1, n - period + 1):
            window_sum_clean[j] = cum[j + period - 1] - cum[j - 1]
            window_sq_sum[j] = cum2[j + period - 1] - cum2[j - 1]
        mean_vals = window_sum_clean / period
        variance = window_sq_sum / period - mean_vals * mean_vals
        # Clamp tiny negative values from floating point
        variance = np.maximum(variance, 0.0)
        std[period - 1:] = np.sqrt(variance)

    upper = middle + std_mult * std
    lower = middle - std_mult * std
    return upper, middle, lower


def macd(close: np.ndarray, fast: int = 12, slow: int = 26, signal_period: int = 9) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MACD: returns (macd_line, signal_line, histogram)."""
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line[~np.isnan(macd_line)], signal_period)
    # Pad signal_line to match original length
    full_signal = np.full_like(close, np.nan, dtype=np.float64)
    start = len(close) - len(signal_line)
    full_signal[start:] = signal_line
    histogram = macd_line - full_signal
    return macd_line, full_signal, histogram


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """
    Average True Range using proper True Range formula:
    TR = max(H-L, |H-Cprev|, |L-Cprev|)
    Smoothed with Wilder's method.
    """
    n = len(close)
    tr = np.zeros(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1])
        )
    atr_vals = np.full(n, np.nan, dtype=np.float64)
    if n >= period:
        atr_vals[period - 1] = np.mean(tr[:period])
        for i in range(period, n):
            atr_vals[i] = (atr_vals[i - 1] * (period - 1) + tr[i]) / period
    return atr_vals


def squeeze_momentum(close: np.ndarray, high: np.ndarray, low: np.ndarray,
                     bb_period: int = 20, bb_mult: float = 2.0,
                     kc_period: int = 20, kc_mult: float = 1.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Squeeze Momentum Indicator (John Carter style).
    Returns:
        squeeze_on: bool array - True when BB is inside KC (squeeze is on)
        momentum: float array - momentum oscillator value
    
    Uses proper True Range for Keltner Channel ATR calculation.
    """
    # Bollinger Bands
    bb_upper, bb_mid, bb_lower = bollinger_bands(close, bb_period, bb_mult)

    # Keltner Channels using proper ATR
    typical = (high + low + close) / 3.0
    kc_mid = sma(typical, kc_period)
    kc_atr = atr(high, low, close, kc_period)
    kc_upper = kc_mid + kc_mult * kc_atr
    kc_lower = kc_mid - kc_mult * kc_atr

    # Squeeze: BB inside KC
    squeeze_on = (bb_lower > kc_lower) & (bb_upper < kc_upper)

    # Momentum: linear regression of (close - midline) over kc_period
    midline = (kc_upper + kc_lower) / 2.0
    delta = close - midline
    momentum = sma(delta, kc_period)  # simplified momentum

    return squeeze_on, momentum


def adx(high: np.ndarray, low: np.ndarray, close: np.ndarray,
        period: int = 14) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Average Directional Index (Wilder's method).
    Measures trend STRENGTH (not direction).
    ADX > 25 = trending market, ADX < 20 = ranging/choppy.

    Returns: (adx_vals, plus_di, minus_di)
    """
    n = len(close)
    adx_vals = np.full(n, np.nan, dtype=np.float64)
    plus_di = np.full(n, np.nan, dtype=np.float64)
    minus_di = np.full(n, np.nan, dtype=np.float64)

    if n < period + 1:
        return adx_vals, plus_di, minus_di

    # True Range
    tr = np.zeros(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1])
        )

    # Directional Movement
    plus_dm = np.zeros(n, dtype=np.float64)
    minus_dm = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        up_move = high[i] - high[i - 1]
        down_move = low[i - 1] - low[i]
        if up_move > down_move and up_move > 0:
            plus_dm[i] = up_move
        if down_move > up_move and down_move > 0:
            minus_dm[i] = down_move

    # Wilder's smoothing for TR, +DM, -DM
    smoothed_tr = np.zeros(n, dtype=np.float64)
    smoothed_plus = np.zeros(n, dtype=np.float64)
    smoothed_minus = np.zeros(n, dtype=np.float64)

    # Seed with sum of first 'period' values
    smoothed_tr[period] = np.sum(tr[1:period + 1])
    smoothed_plus[period] = np.sum(plus_dm[1:period + 1])
    smoothed_minus[period] = np.sum(minus_dm[1:period + 1])

    for i in range(period + 1, n):
        smoothed_tr[i] = smoothed_tr[i - 1] - (smoothed_tr[i - 1] / period) + tr[i]
        smoothed_plus[i] = smoothed_plus[i - 1] - (smoothed_plus[i - 1] / period) + plus_dm[i]
        smoothed_minus[i] = smoothed_minus[i - 1] - (smoothed_minus[i - 1] / period) + minus_dm[i]

    # +DI, -DI
    for i in range(period, n):
        if smoothed_tr[i] > 0:
            plus_di[i] = 100.0 * smoothed_plus[i] / smoothed_tr[i]
            minus_di[i] = 100.0 * smoothed_minus[i] / smoothed_tr[i]

    # DX and ADX
    dx = np.full(n, np.nan, dtype=np.float64)
    for i in range(period, n):
        if not np.isnan(plus_di[i]) and not np.isnan(minus_di[i]):
            di_sum = plus_di[i] + minus_di[i]
            if di_sum > 0:
                dx[i] = 100.0 * abs(plus_di[i] - minus_di[i]) / di_sum

    # First ADX = average of first 'period' DX values
    first_adx_idx = 2 * period
    if first_adx_idx < n:
        dx_vals = [dx[j] for j in range(period, first_adx_idx + 1) if not np.isnan(dx[j])]
        if len(dx_vals) >= period:
            adx_vals[first_adx_idx] = np.mean(dx_vals[:period])
            # Smooth subsequent ADX values
            for i in range(first_adx_idx + 1, n):
                if not np.isnan(dx[i]) and not np.isnan(adx_vals[i - 1]):
                    adx_vals[i] = (adx_vals[i - 1] * (period - 1) + dx[i]) / period

    return adx_vals, plus_di, minus_di


def volume_sma(volume: np.ndarray, period: int = 20) -> np.ndarray:
    """Simple Moving Average of volume for volume confirmation."""
    return sma(volume, period)


def realized_volatility(close: np.ndarray, period: int = 20) -> np.ndarray:
    """
    Annualized rolling realized volatility (standard deviation of log returns).
    Used for regime detection and volatility filtering.
    """
    result = np.full(len(close), np.nan, dtype=np.float64)
    if len(close) < period + 1:
        return result
    log_returns = np.log(close[1:] / close[:-1])
    for i in range(period, len(log_returns) + 1):
        window = log_returns[i - period:i]
        result[i] = np.std(window, ddof=1) * np.sqrt(365 * 6)  # annualized for 4h candles
    return result


def vwap(high: np.ndarray, low: np.ndarray, close: np.ndarray,
         volume: np.ndarray) -> np.ndarray:
    """
    Rolling VWAP (Volume-Weighted Average Price).
    Resets conceptually per session but here we use a rolling cumulative approach
    that decays over the last 20 bars for practical crypto 24/7 use.
    """
    typical_price = (high + low + close) / 3.0
    n = len(close)
    result = np.full(n, np.nan, dtype=np.float64)
    period = 20
    if n < period:
        return result
    for i in range(period - 1, n):
        window_tp = typical_price[i - period + 1:i + 1]
        window_vol = volume[i - period + 1:i + 1]
        vol_sum = np.sum(window_vol)
        if vol_sum > 0:
            result[i] = np.sum(window_tp * window_vol) / vol_sum
        else:
            result[i] = typical_price[i]
    return result


def obv(close: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """
    On-Balance Volume: cumulative volume tracking aligned with price direction.
    Rising OBV confirms bullish trend, falling OBV confirms bearish trend.
    """
    n = len(close)
    result = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        if close[i] > close[i - 1]:
            result[i] = result[i - 1] + volume[i]
        elif close[i] < close[i - 1]:
            result[i] = result[i - 1] - volume[i]
        else:
            result[i] = result[i - 1]
    return result


def obv_slope(close: np.ndarray, volume: np.ndarray, period: int = 10) -> np.ndarray:
    """
    Slope of OBV over a lookback period.
    Positive slope = volume confirming uptrend. Negative = confirming downtrend.
    """
    obv_vals = obv(close, volume)
    n = len(obv_vals)
    result = np.full(n, np.nan, dtype=np.float64)
    for i in range(period, n):
        result[i] = (obv_vals[i] - obv_vals[i - period]) / max(abs(obv_vals[i - period]), 1.0)
    return result
