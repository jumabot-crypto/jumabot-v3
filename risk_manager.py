"""
Risk Management Module.

Centralized risk engine implementing:
- Volatility-adjusted position sizing (ATR-based)
- Correlation-adjusted portfolio exposure
- Drawdown-based exposure reduction
- Risk-per-trade limiting
- Partial profit-taking logic

Philosophy: Never risk more than 1-2% of capital per trade.
Position size scales inversely with volatility (ATR).
"""
import logging
import numpy as np
from dataclasses import dataclass
from typing import Optional, Dict, List

from config import config

logger = logging.getLogger(__name__)

# Approximate pairwise correlations for BTC, ETH, XRP
# These are conservative estimates; in extreme markets correlation approaches 1.0
PAIR_CORRELATIONS = {
    ("tBTCUSD", "tETHUSD"): 0.85,
    ("tBTCUSD", "tXRPUSD"): 0.70,
    ("tETHUSD", "tXRPUSD"): 0.72,
}


def _get_correlation(pair_a: str, pair_b: str) -> float:
    """Get approximate correlation between two pairs."""
    key = tuple(sorted([pair_a, pair_b]))
    return PAIR_CORRELATIONS.get(key, 0.5)


@dataclass
class PositionSizeResult:
    """Result of position size calculation."""
    size_usd: float         # Dollar amount to risk
    size_units: float       # Units of the asset
    risk_per_trade_usd: float  # Actual $ at risk
    risk_pct: float         # % of capital at risk
    atr_value: float        # ATR used for calculation
    reason: str             # Why this size was chosen
    regime_mult: float      # Regime multiplier applied
    dd_mult: float          # Drawdown multiplier applied


class RiskManager:
    """
    Centralized risk management engine.

    Decides:
    - How much to risk per trade (volatility-adjusted)
    - Whether portfolio exposure is too high (correlation-adjusted)
    - Whether to reduce exposure due to drawdown
    - Partial exit levels
    """

    def __init__(self,
                 max_risk_per_trade_pct: float = None,
                 dd_reduction_threshold: float = None,
                 dd_halt_threshold: float = None,
                 correlation_exposure_limit: float = None):
        self.max_risk_pct = max_risk_per_trade_pct or config.MAX_RISK_PER_TRADE_PCT
        self.dd_reduction_threshold = dd_reduction_threshold or config.DD_REDUCTION_THRESHOLD
        self.dd_halt_threshold = dd_halt_threshold or config.DD_HALT_THRESHOLD
        self.corr_limit = correlation_exposure_limit or config.CORRELATION_EXPOSURE_LIMIT

    def calculate_position_size(self,
                                capital: float,
                                current_price: float,
                                atr_value: float,
                                sl_atr_mult: float,
                                regime_mult: float = 1.0,
                                current_drawdown: float = 0.0) -> PositionSizeResult:
        """
        Calculate position size based on ATR and risk parameters.

        Formula:
            risk_usd = capital * max_risk_pct * regime_mult * dd_mult
            stop_distance = atr_value * sl_atr_mult
            position_size = risk_usd / stop_distance

        This ensures we never lose more than max_risk_pct of capital on a single trade,
        regardless of volatility. High ATR → smaller position. Low ATR → larger position.
        """
        if atr_value <= 0 or current_price <= 0:
            return PositionSizeResult(0, 0, 0, 0, atr_value, "invalid_atr", regime_mult, 1.0)

        # Drawdown-based multiplier
        dd_mult = self._drawdown_multiplier(current_drawdown)

        # Base risk amount
        risk_usd = capital * self.max_risk_pct * regime_mult * dd_mult

        # Stop loss distance in price units
        stop_distance = atr_value * sl_atr_mult

        # Position size in units
        if stop_distance > 0:
            size_units = risk_usd / stop_distance
        else:
            size_units = 0

        size_usd = size_units * current_price

        # Cap position at a reasonable % of capital (never more than 40% per position)
        max_position_usd = capital * 0.40
        if size_usd > max_position_usd:
            size_usd = max_position_usd
            size_units = size_usd / current_price
            risk_usd = size_units * stop_distance

        risk_pct = risk_usd / capital if capital > 0 else 0

        reason = (f"ATR={atr_value:.2f} SL_dist={stop_distance:.2f} "
                  f"regime={regime_mult:.2f} dd={dd_mult:.2f}")

        return PositionSizeResult(
            size_usd=size_usd,
            size_units=size_units,
            risk_per_trade_usd=risk_usd,
            risk_pct=risk_pct,
            atr_value=atr_value,
            reason=reason,
            regime_mult=regime_mult,
            dd_mult=dd_mult,
        )

    def _drawdown_multiplier(self, current_drawdown: float) -> float:
        """
        Progressively reduce exposure as drawdown increases.

        DD < 5%: full sizing (1.0)
        DD 5-10%: linear reduction from 1.0 to 0.25
        DD > 10%: halt trading (0.0)
        """
        if current_drawdown <= 0:
            return 1.0
        if current_drawdown >= self.dd_halt_threshold:
            return 0.0
        if current_drawdown >= self.dd_reduction_threshold:
            # Linear interpolation between thresholds
            progress = (current_drawdown - self.dd_reduction_threshold) / \
                        (self.dd_halt_threshold - self.dd_reduction_threshold)
            return max(0.25, 1.0 - 0.75 * progress)
        return 1.0

    def check_correlation_exposure(self,
                                   new_pair: str,
                                   open_positions: List[Dict]) -> bool:
        """
        Check if opening a new position would exceed correlation-adjusted exposure limits.

        If we already have a position in a highly correlated pair,
        reduce or deny the new entry.

        Returns True if the new position is allowed, False if blocked.
        """
        if not open_positions:
            return True

        for pos in open_positions:
            existing_pair = pos.get("pair", "")
            corr = _get_correlation(new_pair, existing_pair)
            if corr >= self.corr_limit:
                logger.info(
                    f"CORRELATION BLOCK: {new_pair} blocked — "
                    f"correlated with open {existing_pair} (r={corr:.2f} >= {self.corr_limit:.2f})"
                )
                return False

        return True

    def get_partial_exit_levels(self,
                                entry_price: float,
                                direction: str,
                                atr_value: float,
                                partial_atr_mult: float = None,
                                partial_pct: float = None) -> Dict:
        """
        Calculate partial exit levels.

        Default: Close 50% of position at 1.5× ATR profit.
        The remainder trails to maximize profit capture.
        """
        p_mult = partial_atr_mult or config.PARTIAL_EXIT_ATR_MULT
        p_pct = partial_pct or config.PARTIAL_EXIT_PCT

        if direction == "long":
            partial_tp = entry_price + atr_value * p_mult
        else:
            partial_tp = entry_price - atr_value * p_mult

        return {
            "partial_tp_price": partial_tp,
            "partial_exit_pct": p_pct,  # % of position to close
            "remaining_pct": 1.0 - p_pct,
        }

    def should_halt_trading(self, capital: float, peak_capital: float) -> bool:
        """Check if drawdown is severe enough to halt all trading."""
        if peak_capital <= 0:
            return False
        dd = (peak_capital - capital) / peak_capital
        if dd >= self.dd_halt_threshold:
            logger.warning(
                f"DRAWDOWN HALT: DD={dd:.2%} >= {self.dd_halt_threshold:.2%} — "
                f"halting all trading until recovery"
            )
            return True
        return False

    def risk_of_ruin(self, win_rate: float, avg_win: float, avg_loss: float,
                     risk_per_trade: float = 0.02, ruin_threshold: float = 0.50) -> float:
        """
        Estimate probability of reaching ruin_threshold drawdown.

        Uses simplified Kelly-based formula.
        Returns probability between 0-1.
        """
        if avg_loss <= 0 or win_rate <= 0 or win_rate >= 1:
            return 1.0

        # Payoff ratio
        R = avg_win / avg_loss
        # Edge
        edge = win_rate * R - (1 - win_rate)

        if edge <= 0:
            return 1.0  # Negative expectancy = eventual ruin

        # Simplified risk of ruin
        q = 1 - win_rate
        p = win_rate

        if R == 0:
            return 1.0

        # Risk of ruin ≈ ((q/p)^(capital_units)) where capital_units = 1/risk_per_trade
        capital_units = 1.0 / risk_per_trade
        ruin_prob = (q / (p * R)) ** capital_units

        return min(ruin_prob, 1.0)
