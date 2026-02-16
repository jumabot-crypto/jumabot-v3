"""
State persistence - saves bot state to JSON file, survives restarts.
Tracks: open positions, trade history, P&L, last signals.
"""
import json
import logging
import os
from typing import Optional, Dict, List, Any
from datetime import datetime

from config import config

logger = logging.getLogger(__name__)


class State:
    """Persistent bot state backed by a JSON file."""

    def __init__(self, filepath: str = None):
        self.filepath = filepath or config.STATE_FILE
        self.data = {
            "positions": [],       # open positions
            "trade_history": [],   # closed trades
            "capital": config.INITIAL_CAPITAL,
            "total_pnl": 0.0,
            "last_signal": None,
            "stats": {
                "total_trades": 0,
                "wins": 0,
                "losses": 0,
                "total_profit": 0.0,
                "total_loss": 0.0,
                "max_drawdown": 0.0,
                "peak_capital": config.INITIAL_CAPITAL,
            },
            "started_at": datetime.utcnow().isoformat(),
            "last_heartbeat": None,
        }
        self._load()

    def _load(self):
        """Load state from disk if it exists."""
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r") as f:
                    saved = json.load(f)
                self.data.update(saved)
                logger.info(f"State loaded from {self.filepath}")
            except Exception as e:
                logger.error(f"Failed to load state: {e}")

    def save(self):
        """Persist state to disk safely (atomic write)."""
        tmp_path = self.filepath + ".tmp"
        try:
            with open(tmp_path, "w") as f:
                json.dump(self.data, f, indent=2, default=str)
                f.flush()
                
            # Atomic rename
            os.replace(tmp_path, self.filepath)
        except Exception as e:
            logger.error(f"Failed to save state: {e}")
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except:
                    pass

    # ── Position management ─────────────────────────────────────

    def has_open_position(self, pair: str = None) -> bool:
        if pair:
            return any(p["pair"] == pair for p in self.data["positions"])
        return len(self.data["positions"]) > 0

    def get_open_position(self, pair: str = None) -> Optional[Dict]:
        for p in self.data["positions"]:
            if pair is None or p["pair"] == pair:
                return p
        return None

    def open_position(self, pair: str, direction: str, entry_price: float,
                      size: float, timestamp: int, reasons: List[str] = None,
                      atr_at_entry: float = 0.0, tp_price: float = 0.0,
                      sl_price: float = 0.0, partial_tp_price: float = 0.0,
                      regime: str = ""):
        """Record a new open position with V3 ATR-based levels."""
        position = {
            "pair": pair,
            "direction": direction,
            "entry_price": entry_price,
            "size": size,
            "remaining_size": size,
            "size_usd": entry_price * size,
            "timestamp": timestamp,
            "opened_at": datetime.utcnow().isoformat(),
            "reasons": reasons or [],
            "atr_at_entry": atr_at_entry,
            "tp_price": tp_price,
            "sl_price": sl_price,
            "partial_tp_price": partial_tp_price,
            "partial_exited": False,
            "bars_in_trade": 0,
            "regime": regime,
        }
        self.data["positions"].append(position)
        logger.info(f"Position opened: {direction} {size} {pair} @ {entry_price} "
                     f"(TP={tp_price:.2f} SL={sl_price:.2f} ATR={atr_at_entry:.2f})")
        self.save()

    def close_position(self, pair: str, exit_price: float, exit_reason: str, timestamp: int) -> Optional[Dict]:
        """Close a position and record the trade."""
        pos = self.get_open_position(pair)
        if pos is None:
            return None

        self.data["positions"].remove(pos)

        # Calculate P&L
        if pos["direction"] == "long":
            pnl_pct = (exit_price - pos["entry_price"]) / pos["entry_price"]
        else:
            pnl_pct = (pos["entry_price"] - exit_price) / pos["entry_price"]

        # Subtract fees (entry + exit)
        fee_pct = config.TRADING_FEE_PCT * 2
        pnl_pct -= fee_pct
        pnl_usd = pos["size_usd"] * pnl_pct

        trade = {
            **pos,
            "exit_price": exit_price,
            "exit_reason": exit_reason,
            "exit_timestamp": timestamp,
            "closed_at": datetime.utcnow().isoformat(),
            "pnl_pct": pnl_pct,
            "pnl_usd": pnl_usd,
            "fees_pct": fee_pct,
        }
        self.data["trade_history"].append(trade)

        # Update stats
        self.data["capital"] += pnl_usd
        self.data["total_pnl"] += pnl_usd
        stats = self.data["stats"]
        stats["total_trades"] += 1

        if pnl_usd >= 0:
            stats["wins"] += 1
            stats["total_profit"] += pnl_usd
        else:
            stats["losses"] += 1
            stats["total_loss"] += abs(pnl_usd)

        # Track drawdown
        if self.data["capital"] > stats["peak_capital"]:
            stats["peak_capital"] = self.data["capital"]
        drawdown = (stats["peak_capital"] - self.data["capital"]) / stats["peak_capital"]
        if drawdown > stats["max_drawdown"]:
            stats["max_drawdown"] = drawdown

        logger.info(f"Position closed: {pos['direction']} {pair} @ {exit_price} "
                     f"({exit_reason}) P&L: ${pnl_usd:+.2f} ({pnl_pct:+.2%})")
        self.save()
        return trade

    def update_heartbeat(self):
        self.data["last_heartbeat"] = datetime.utcnow().isoformat()
        self.save()

    # ── Reporting ───────────────────────────────────────────────

    def summary(self) -> str:
        """Return a human-readable summary."""
        s = self.data["stats"]
        win_rate = s["wins"] / s["total_trades"] * 100 if s["total_trades"] > 0 else 0
        profit_factor = s["total_profit"] / s["total_loss"] if s["total_loss"] > 0 else float("inf")
        return (
            f"═══ Bot Stats ═══\n"
            f"Capital:       ${self.data['capital']:.2f}\n"
            f"Total P&L:     ${self.data['total_pnl']:+.2f}\n"
            f"Trades:        {s['total_trades']} (W:{s['wins']} L:{s['losses']})\n"
            f"Win Rate:      {win_rate:.1f}%\n"
            f"Profit Factor: {profit_factor:.2f}\n"
            f"Max Drawdown:  {s['max_drawdown']:.2%}\n"
            f"Open Positions:{len(self.data['positions'])}\n"
        )
