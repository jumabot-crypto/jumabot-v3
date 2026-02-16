"""
Main bot daemon loop.
Modes: backtest, paper, live (controlled by MODE env var).
Paper mode simulates orders against real-time price data.

V3: Uses OptimizedStrategy with regime detection, risk management,
    volume filtering, and partial exits.
"""
import signal
import sys
import time
import logging
import numpy as np
from datetime import datetime, timezone

from config import config
from exchange import BitfinexExchange
from strategy_v3 import OptimizedStrategy
from risk_manager import RiskManager
from state import State
from alerts import TelegramAlerter

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


class TradingBot:
    """Main trading bot daemon (V3)."""

    def __init__(self):
        self.exchange = BitfinexExchange()
        self.strategy = OptimizedStrategy()
        self.risk_manager = RiskManager()
        self.state = State()
        self.alerts = TelegramAlerter()
        self.running = False
        self._last_heartbeat = 0

        # Loss streak cooldown tracking
        self._consecutive_losses = 0
        self._cooldown_until = 0  # Unix timestamp when cooldown expires

        # Daily drawdown tracking
        self._daily_pnl = 0.0
        self._current_day = datetime.now(timezone.utc).date()

        # Graceful shutdown
        signal.signal(signal.SIGTERM, self._shutdown)
        signal.signal(signal.SIGINT, self._shutdown)

    def _shutdown(self, signum, frame):
        logger.info(f"Shutdown signal received ({signum}), stopping gracefully...")
        self.running = False

    def _reset_daily_if_needed(self):
        """Reset daily P&L tracking at midnight UTC."""
        today = datetime.now(timezone.utc).date()
        if today != self._current_day:
            logger.info(f"New day ({today}). Resetting daily P&L (was ${self._daily_pnl:+.2f})")
            self._daily_pnl = 0.0
            self._current_day = today

    def run(self):
        """Main loop."""
        mode = config.MODE
        logger.info(f"=== Trading Bot V3 Starting (mode={mode}) ===")
        logger.info(f"Pairs: {config.PAIRS} | Timeframe: {config.PRIMARY_TIMEFRAME}")
        logger.info(f"Capital: ${self.state.data['capital']:.2f}")
        logger.info(f"Strategy: V3 Optimized (MIN_CONF={config.MIN_CONFIDENCE}, "
                     f"ATR_TP={config.ATR_TP_MULT}x, ATR_SL={config.ATR_SL_MULT}x)")
        logger.info(f"Risk: {config.MAX_RISK_PER_TRADE_PCT*100:.1f}% per trade | "
                     f"DD Halt: {config.DD_HALT_THRESHOLD*100:.0f}%")
        logger.info(f"Safety: Daily DD limit={config.MAX_DAILY_DRAWDOWN_PCT*100:.0f}%, "
                     f"Cooldown={config.LOSS_COOLDOWN_TRADES} losses -> {config.LOSS_COOLDOWN_SECONDS}s pause")

        if mode == "backtest":
            from backtest import BacktestEngine
            engine = BacktestEngine()
            engine.run()
            return

        self.running = True
        self.alerts.send(f"Bot V3 started in *{mode}* mode")

        while self.running:
            try:
                self._tick()
            except Exception as e:
                logger.error(f"Error in main loop: {e}", exc_info=True)
                time.sleep(5)

            time.sleep(config.CANDLE_FETCH_INTERVAL)

        # Final save and notify
        self.state.save()
        logger.info("Bot stopped.")
        self.alerts.send("Bot stopped")

    def _tick(self):
        """Single iteration: fetch data, evaluate, manage positions."""
        now = time.time()
        self._reset_daily_if_needed()

        # Heartbeat
        if now - self._last_heartbeat > config.HEARTBEAT_INTERVAL:
            self._last_heartbeat = now
            self.state.update_heartbeat()
            logger.info(f"Heartbeat | {self.state.summary()}")
            logger.info(f"Daily P&L: ${self._daily_pnl:+.2f} | "
                         f"Loss streak: {self._consecutive_losses} | "
                         f"Cooldown: {'ACTIVE' if now < self._cooldown_until else 'OFF'}")
            # Log regime info
            regime = self.strategy.last_regime
            if regime:
                logger.info(f"Regime: {regime}")

        for pair in config.PAIRS:
            self._process_pair(pair)

    def _process_pair(self, pair: str):
        """Process a single trading pair."""
        # Fetch recent candles
        data = self.exchange.fetch_candles_numpy(pair, config.PRIMARY_TIMEFRAME, limit=150)
        if not data:
            return

        close = data["close"]
        high = data["high"]
        low = data["low"]
        volume = data.get("volume", None)
        current_price = close[-1]
        ts = int(data["timestamp"][-1])

        # Check exits for open positions
        pos = self.state.get_open_position(pair)
        if pos:
            # Increment bars in trade
            pos["bars_in_trade"] = pos.get("bars_in_trade", 0) + 1

            exit_reason = self.strategy.check_exit(
                pos, current_price,
                high=high, low=low, close=close,
                bar_index=pos.get("bars_in_trade", 0)
            )
            if exit_reason:
                if exit_reason == "partial":
                    self._handle_partial_exit(pair, pos, current_price, ts)
                else:
                    if config.MODE == "live":
                        side = "sell" if pos["direction"] == "long" else "buy"
                        remaining_size = pos.get("remaining_size", pos["size"])
                        self.exchange.place_order(pair, side, remaining_size)
                    trade = self.state.close_position(pair, current_price, exit_reason, ts)
                    if trade:
                        self.alerts.notify_trade_close(trade)
                        self._update_loss_tracking(trade)
            return  # Don't evaluate new signals while in a position

        # ── Safety checks before opening new trades ──

        # 1. Capital floor check
        capital = self.state.data["capital"]
        min_capital = config.INITIAL_CAPITAL * config.MIN_CAPITAL_PCT
        if capital < min_capital:
            logger.warning(f"Capital ${capital:.2f} below floor ${min_capital:.2f} -- skipping")
            return

        # 2. Drawdown halt check (risk manager)
        peak = self.state.data["stats"]["peak_capital"]
        if self.risk_manager.should_halt_trading(capital, peak):
            return

        # 3. Daily drawdown circuit breaker
        if self._daily_pnl < 0:
            daily_dd = abs(self._daily_pnl) / config.INITIAL_CAPITAL
            if daily_dd >= config.MAX_DAILY_DRAWDOWN_PCT:
                logger.warning(
                    f"DAILY DRAWDOWN LIMIT: Lost ${abs(self._daily_pnl):.2f} today "
                    f"({daily_dd:.1%} >= {config.MAX_DAILY_DRAWDOWN_PCT:.0%}) -- halting"
                )
                return

        # 4. Loss cooldown check
        now = time.time()
        if now < self._cooldown_until:
            return

        # 5. Max positions check
        if len(self.state.data["positions"]) >= config.MAX_OPEN_POSITIONS:
            return

        # ── Evaluate signal with volume data and open positions ──
        signal = self.strategy.evaluate(
            close, high, low, pair, ts,
            volume=volume,
            open_positions=self.state.data["positions"]
        )

        if signal:
            self.alerts.notify_signal(signal)

            # Calculate position size using risk manager
            from indicators import atr as calc_atr
            atr_vals = calc_atr(high, low, close, 14)
            current_atr = atr_vals[-1] if not np.isnan(atr_vals[-1]) else 0

            # Get current drawdown
            current_dd = 0.0
            if peak > 0:
                current_dd = max(0, (peak - capital) / peak)

            # Regime multiplier
            regime_mult = 1.0
            regime = self.strategy.last_regime
            if regime:
                regime_mult = regime.position_size_mult

            size_result = self.risk_manager.calculate_position_size(
                capital=capital,
                current_price=current_price,
                atr_value=current_atr,
                sl_atr_mult=config.ATR_SL_MULT,
                regime_mult=regime_mult,
                current_drawdown=current_dd,
            )

            if size_result.size_units <= 0:
                logger.warning(f"Risk manager: position size too small — skipping")
                return

            size = size_result.size_units
            size_usd = size_result.size_usd

            logger.info(f"Position sizing: ${size_usd:.2f} ({size_result.reason})")

            if config.MODE == "live":
                side = "buy" if signal.direction == "long" else "sell"
                result = self.exchange.place_order(pair, side, size)
                if result is None:
                    logger.error(f"Failed to place {side} order for {pair}")
                    return

            # Record position with ATR-based levels
            self.state.open_position(
                pair, signal.direction, current_price, size, ts,
                signal.reasons,
                atr_at_entry=signal.atr_value,
                tp_price=signal.tp_price,
                sl_price=signal.sl_price,
                partial_tp_price=signal.partial_tp,
                regime=signal.regime,
            )
            pos = self.state.get_open_position(pair)
            if pos:
                self.alerts.notify_trade_open(pos)

    def _handle_partial_exit(self, pair: str, pos: dict, current_price: float, ts: int):
        """Handle a partial exit — close 50% of position."""
        partial_pct = config.PARTIAL_EXIT_PCT
        original_size = pos["size"]
        partial_size = original_size * partial_pct
        remaining_size = original_size * (1.0 - partial_pct)

        if config.MODE == "live":
            side = "sell" if pos["direction"] == "long" else "buy"
            self.exchange.place_order(pair, side, partial_size)

        # Update position in-place
        pos["partial_exited"] = True
        pos["remaining_size"] = remaining_size
        pos["size"] = remaining_size
        pos["size_usd"] = remaining_size * current_price

        # Track partial P&L
        entry_price = pos["entry_price"]
        if pos["direction"] == "long":
            pnl_pct = (current_price - entry_price) / entry_price
        else:
            pnl_pct = (entry_price - current_price) / entry_price

        partial_pnl_usd = (original_size * partial_pct * entry_price) * (pnl_pct - config.TRADING_FEE_PCT * 2)
        self.state.data["capital"] += partial_pnl_usd
        self._daily_pnl += partial_pnl_usd

        # Move stop to breakeven after partial exit
        pos["sl_price"] = entry_price

        logger.info(
            f"PARTIAL EXIT: Closed {partial_pct*100:.0f}% of {pair} "
            f"@ {current_price:.2f} (P&L: ${partial_pnl_usd:+.2f}). "
            f"SL moved to breakeven ({entry_price:.2f})"
        )
        self.state.save()

    def _update_loss_tracking(self, trade: dict):
        """Update loss streak and daily P&L after a trade closes."""
        pnl = trade.get("pnl_usd", 0)
        self._daily_pnl += pnl
        if pnl < 0:
            self._consecutive_losses += 1
            if self._consecutive_losses >= config.LOSS_COOLDOWN_TRADES:
                self._cooldown_until = time.time() + config.LOSS_COOLDOWN_SECONDS
                logger.warning(
                    f"COOLDOWN ACTIVATED: {self._consecutive_losses} consecutive losses. "
                    f"Pausing for {config.LOSS_COOLDOWN_SECONDS}s"
                )
        else:
            self._consecutive_losses = 0


def main():
    bot = TradingBot()
    bot.run()


if __name__ == "__main__":
    main()
