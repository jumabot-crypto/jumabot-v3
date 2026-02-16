"""
Telegram notification alerts (placeholder).
Will send trade signals, entries, exits, and daily summaries.
"""
import logging
import requests
from config import config

logger = logging.getLogger(__name__)


class TelegramAlerter:
    """Send notifications via Telegram Bot API."""

    def __init__(self):
        self.token = config.TELEGRAM_BOT_TOKEN
        self.chat_id = config.TELEGRAM_CHAT_ID
        self.enabled = bool(self.token and self.chat_id)
        if not self.enabled:
            logger.info("Telegram alerts disabled (no token/chat_id configured)")

    def send(self, message: str):
        """Send a message to the configured Telegram chat."""
        if not self.enabled:
            logger.debug(f"[ALERT] {message}")
            return

        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        try:
            resp = requests.post(url, json={
                "chat_id": self.chat_id,
                "text": message,
                "parse_mode": "Markdown",
            }, timeout=10)
            if resp.status_code != 200:
                logger.error(f"Telegram send failed: {resp.text}")
        except Exception as e:
            logger.error(f"Telegram send error: {e}")

    def notify_signal(self, signal):
        """Notify about a new trade signal."""
        self.send(
            f"🔔 *{signal.direction.upper()} Signal*\n"
            f"Pair: `{signal.pair}`\n"
            f"Price: `{signal.price:.2f}`\n"
            f"Confidence: {signal.confidence}/6\n"
            f"Reasons: {', '.join(signal.reasons)}"
        )

    def notify_trade_open(self, position: dict):
        """Notify about a position being opened."""
        emoji = "🟢" if position["direction"] == "long" else "🔴"
        self.send(
            f"{emoji} *Position Opened*\n"
            f"Direction: `{position['direction'].upper()}`\n"
            f"Pair: `{position['pair']}`\n"
            f"Entry: `{position['entry_price']:.2f}`\n"
            f"Size: `${position['size_usd']:.2f}`"
        )

    def notify_trade_close(self, trade: dict):
        """Notify about a position being closed."""
        emoji = "✅" if trade["pnl_usd"] >= 0 else "❌"
        self.send(
            f"{emoji} *Position Closed* ({trade['exit_reason'].upper()})\n"
            f"Pair: `{trade['pair']}`\n"
            f"Entry: `{trade['entry_price']:.2f}` → Exit: `{trade['exit_price']:.2f}`\n"
            f"P&L: `${trade['pnl_usd']:+.2f}` (`{trade['pnl_pct']:+.2%}`)"
        )

    def notify_summary(self, summary: str):
        """Send daily summary."""
        self.send(f"📊 *Daily Summary*\n```\n{summary}\n```")
