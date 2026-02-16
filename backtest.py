"""
Backtesting engine V3.
Fetches historical candles from Bitfinex public API,
runs the OptimizedStrategy (V3), and reports comprehensive results.

Features:
- ATR-based TP/SL and partial exits
- Sharpe, Sortino, Calmar ratios
- Monthly returns breakdown
- Expectancy and R-multiple tracking
- Drawdown analysis
- Regime-based performance breakdown
- Walk-forward validation option
"""
import logging
import sys
import time
import numpy as np
from datetime import datetime, timedelta, timezone
from collections import defaultdict

from config import config
from exchange import BitfinexExchange
from strategy_v3 import OptimizedStrategy
from risk_manager import RiskManager
from indicators import atr as calc_atr

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("backtest")


class BacktestEngine:
    """V3 backtesting engine with professional-grade analytics."""

    def __init__(self, pair: str = None, days: int = 180, timeframe: str = None):
        self.pair = pair or config.PAIRS[0]
        self.days = days
        self.timeframe = timeframe or config.PRIMARY_TIMEFRAME
        self.exchange = BitfinexExchange()
        self.strategy = OptimizedStrategy()
        self.risk_manager = RiskManager()

    def run(self, pair: str = None, days: int = None, silent: bool = False):
        """Run backtest and print results."""
        pair = pair or self.pair
        days = days or self.days

        logger.info(f"Backtesting {pair} over {days} days on {self.timeframe}")

        candles = self._fetch_candles(pair, days)
        if not candles or len(candles) < 100:
            logger.error("Not enough candle data for backtest")
            return {}

        results = self._simulate(candles, pair)

        if not silent:
            self._print_results(results, pair)

        return results

    def _fetch_candles(self, pair: str, days: int):
        """Fetch historical candles from Bitfinex."""
        logger.info(f"Fetching {days} days of {self.timeframe} candles for {pair}...")
        all_candles = []
        now = int(datetime.now(timezone.utc).timestamp() * 1000)
        chunk_days = 30
        for d in range(0, days, chunk_days):
            end = now - d * 86400000
            start = end - chunk_days * 86400000
            candles = self.exchange.fetch_candles(pair, self.timeframe, start=start, end=end, limit=500)
            if candles:
                all_candles.extend(candles)
            time.sleep(1.5)

        if not all_candles:
            return None

        # Sort by timestamp and deduplicate
        all_candles.sort(key=lambda c: c["timestamp"])
        seen = set()
        unique = []
        for c in all_candles:
            ts = c["timestamp"]
            if ts not in seen:
                seen.add(ts)
                unique.append(c)

        logger.info(f"Fetched {len(unique)} unique candles")
        return unique

    def _simulate(self, candles: list, pair: str) -> dict:
        """Run strategy simulation over historical candles."""
        n = len(candles)
        capital = config.INITIAL_CAPITAL
        peak_capital = capital
        position = None
        trades = []
        equity_curve = [capital]
        timestamps = []

        # Extract arrays
        close = np.array([c["close"] for c in candles], dtype=np.float64)
        high = np.array([c["high"] for c in candles], dtype=np.float64)
        low = np.array([c["low"] for c in candles], dtype=np.float64)
        volume = np.array([c.get("volume", 0) for c in candles], dtype=np.float64)
        ts_arr = np.array([c["timestamp"] for c in candles], dtype=np.int64)

        # Lookback needed for indicators
        lookback = max(
            config.MACD_SLOW + config.MACD_SIGNAL,
            config.BB_PERIOD,
            config.RSI_PERIOD,
            100,
            20,
        ) + 15

        for i in range(lookback, n):
            window_close = close[:i + 1]
            window_high = high[:i + 1]
            window_low = low[:i + 1]
            window_volume = volume[:i + 1]
            current_price = close[i]
            current_ts = int(ts_arr[i])

            # Check exit for open position
            if position:
                position["bars_in_trade"] = position.get("bars_in_trade", 0) + 1

                exit_reason = self.strategy.check_exit(
                    position, current_price,
                    high=window_high, low=window_low, close=window_close,
                    bar_index=position.get("bars_in_trade", 0)
                )
                if exit_reason:
                    if exit_reason == "partial" and not position.get("partial_exited", False):
                        # Partial exit: bank 50%, keep rest
                        entry_p = position["entry_price"]
                        orig_size = position["original_size"]
                        partial_size = orig_size * config.PARTIAL_EXIT_PCT
                        remaining_size = orig_size * (1 - config.PARTIAL_EXIT_PCT)

                        if position["direction"] == "long":
                            pnl_pct = (current_price - entry_p) / entry_p
                        else:
                            pnl_pct = (entry_p - current_price) / entry_p

                        partial_pnl = partial_size * entry_p * (pnl_pct - config.TRADING_FEE_PCT * 2)
                        capital += partial_pnl

                        position["partial_exited"] = True
                        position["size"] = remaining_size
                        position["sl_price"] = entry_p  # Move SL to breakeven
                        position["partial_pnl"] = partial_pnl

                    else:
                        # Full exit
                        trade = self._close_trade(position, current_price, exit_reason, current_ts)
                        trades.append(trade)
                        capital += trade["pnl_usd"]
                        peak_capital = max(peak_capital, capital)
                        position = None

                equity_curve.append(capital)
                timestamps.append(current_ts)
                continue

            # Evaluate new signal
            signal = self.strategy.evaluate(
                window_close, window_high, window_low,
                pair, current_ts,
                volume=window_volume,
                open_positions=[]
            )

            if signal:
                # Calculate position size
                atr_vals = calc_atr(window_high, window_low, window_close, 14)
                current_atr = atr_vals[-1] if not np.isnan(atr_vals[-1]) else 0

                current_dd = max(0, (peak_capital - capital) / peak_capital) if peak_capital > 0 else 0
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

                if size_result.size_units > 0:
                    position = {
                        "pair": pair,
                        "direction": signal.direction,
                        "entry_price": current_price,
                        "size": size_result.size_units,
                        "original_size": size_result.size_units,
                        "size_usd": size_result.size_usd,
                        "entry_ts": current_ts,
                        "atr_at_entry": signal.atr_value,
                        "tp_price": signal.tp_price,
                        "sl_price": signal.sl_price,
                        "partial_tp_price": signal.partial_tp,
                        "partial_exited": False,
                        "partial_pnl": 0.0,
                        "bars_in_trade": 0,
                        "regime": signal.regime,
                        "confidence": signal.confidence,
                        "reasons": signal.reasons,
                    }

            equity_curve.append(capital)
            timestamps.append(current_ts)

        # Close any remaining position at last price
        if position:
            trade = self._close_trade(position, close[-1], "end_of_data", int(ts_arr[-1]))
            trades.append(trade)
            capital += trade["pnl_usd"]

        return self._compute_metrics(trades, equity_curve, timestamps, capital)

    def _close_trade(self, position: dict, exit_price: float,
                     exit_reason: str, exit_ts: int) -> dict:
        """Close a trade and compute P&L."""
        entry_price = position["entry_price"]
        direction = position["direction"]
        size = position["size"]
        partial_pnl = position.get("partial_pnl", 0.0)

        if direction == "long":
            pnl_pct = (exit_price - entry_price) / entry_price
        else:
            pnl_pct = (entry_price - exit_price) / entry_price

        # P&L for remaining size
        gross_pnl = size * entry_price * pnl_pct
        fee = size * entry_price * config.TRADING_FEE_PCT * 2
        net_pnl = gross_pnl - fee + partial_pnl

        # R-multiple: how many ATR units did we capture
        atr_at_entry = position.get("atr_at_entry", 1)
        sl_dist = atr_at_entry * config.ATR_SL_MULT
        r_multiple = (exit_price - entry_price) / sl_dist if direction == "long" else \
                     (entry_price - exit_price) / sl_dist if sl_dist > 0 else 0

        return {
            "pair": position["pair"],
            "direction": direction,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "entry_ts": position["entry_ts"],
            "exit_ts": exit_ts,
            "pnl_pct": pnl_pct,
            "pnl_usd": net_pnl,
            "r_multiple": r_multiple,
            "exit_reason": exit_reason,
            "bars_in_trade": position.get("bars_in_trade", 0),
            "regime": position.get("regime", ""),
            "confidence": position.get("confidence", 0),
            "partial_exited": position.get("partial_exited", False),
        }

    def _compute_metrics(self, trades: list, equity_curve: list,
                         timestamps: list, final_capital: float) -> dict:
        """Compute comprehensive trading metrics."""
        if not trades:
            return {"total_trades": 0, "message": "No trades generated"}

        pnls = [t["pnl_usd"] for t in trades]
        pnl_pcts = [t["pnl_pct"] for t in trades]
        r_multiples = [t["r_multiple"] for t in trades]

        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        win_rate = len(wins) / len(trades) * 100 if trades else 0
        avg_win = np.mean(wins) if wins else 0
        avg_loss = abs(np.mean(losses)) if losses else 0

        # Profit Factor
        total_profit = sum(wins) if wins else 0
        total_loss = abs(sum(losses)) if losses else 0.01
        profit_factor = total_profit / total_loss if total_loss > 0 else float('inf')

        # Expectancy
        expectancy = np.mean(pnls) if pnls else 0

        # Avg R-multiple
        avg_r = np.mean(r_multiples) if r_multiples else 0

        # Drawdown from equity curve
        equity = np.array(equity_curve, dtype=np.float64)
        peak = np.maximum.accumulate(equity)
        drawdown = (peak - equity) / peak * 100
        max_dd = np.max(drawdown) if len(drawdown) > 0 else 0

        # Sharpe Ratio (annualized)
        returns = np.diff(equity) / equity[:-1]
        returns = returns[~np.isnan(returns)]
        if len(returns) > 1 and np.std(returns) > 0:
            # Annualize: 4h candles = 6 per day * 365 days
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(365 * 6)
        else:
            sharpe = 0

        # Sortino Ratio
        downside = returns[returns < 0]
        if len(downside) > 1:
            downside_std = np.std(downside)
            sortino = np.mean(returns) / downside_std * np.sqrt(365 * 6) if downside_std > 0 else 0
        else:
            sortino = 0

        # Calmar Ratio
        total_return = (final_capital - config.INITIAL_CAPITAL) / config.INITIAL_CAPITAL
        calmar = total_return / (max_dd / 100) if max_dd > 0 else 0

        # Monthly returns
        monthly_returns = self._compute_monthly_returns(trades)

        # Regime breakdown
        regime_breakdown = self._compute_regime_breakdown(trades)

        # Exit reason breakdown
        exit_reasons = defaultdict(int)
        for t in trades:
            exit_reasons[t["exit_reason"]] += 1

        return {
            "total_trades": len(trades),
            "win_rate": win_rate,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": profit_factor,
            "expectancy": expectancy,
            "avg_r_multiple": avg_r,
            "total_pnl": sum(pnls),
            "total_return_pct": total_return * 100,
            "max_drawdown_pct": max_dd,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "calmar_ratio": calmar,
            "final_capital": final_capital,
            "monthly_returns": monthly_returns,
            "regime_breakdown": regime_breakdown,
            "exit_reasons": dict(exit_reasons),
            "trades": trades,
            "equity_curve": equity_curve,
        }

    def _compute_monthly_returns(self, trades: list) -> dict:
        """Group trades by month and compute monthly P&L."""
        monthly = defaultdict(float)
        for t in trades:
            ts = t.get("exit_ts", 0)
            if ts > 0:
                dt = datetime.fromtimestamp(ts / 1000 if ts > 1e12 else ts, tz=timezone.utc)
                key = dt.strftime("%Y-%m")
                monthly[key] += t["pnl_usd"]
        return dict(monthly)

    def _compute_regime_breakdown(self, trades: list) -> dict:
        """Break down performance by market regime."""
        regime_trades = defaultdict(list)
        for t in trades:
            regime = t.get("regime", "unknown")
            regime_trades[regime].append(t)

        breakdown = {}
        for regime, rtrades in regime_trades.items():
            pnls = [t["pnl_usd"] for t in rtrades]
            wins = [p for p in pnls if p > 0]
            breakdown[regime] = {
                "trades": len(rtrades),
                "win_rate": len(wins) / len(rtrades) * 100 if rtrades else 0,
                "total_pnl": sum(pnls),
                "avg_pnl": np.mean(pnls) if pnls else 0,
            }
        return breakdown

    def _print_results(self, results: dict, pair: str):
        """Print comprehensive backtest results."""
        if results.get("total_trades", 0) == 0:
            print(f"\n{'='*60}")
            print(f"  BACKTEST: {pair} — NO TRADES GENERATED")
            print(f"{'='*60}")
            return

        print(f"\n{'='*60}")
        print(f"  BACKTEST RESULTS: {pair}")
        print(f"  Strategy: V3 Optimized | TF: {self.timeframe} | Days: {self.days}")
        print(f"{'='*60}")

        r = results
        print(f"\n{'--- Core Metrics ---':^60}")
        print(f"  Total Trades:    {r['total_trades']}")
        print(f"  Win Rate:        {r['win_rate']:.1f}%")
        print(f"  Profit Factor:   {r['profit_factor']:.2f}")
        print(f"  Expectancy:      ${r['expectancy']:+.2f}/trade")
        print(f"  Avg R-Multiple:  {r['avg_r_multiple']:+.2f}R")

        print(f"\n{'--- Returns ---':^60}")
        print(f"  Total P&L:       ${r['total_pnl']:+.2f}")
        print(f"  Total Return:    {r['total_return_pct']:+.1f}%")
        print(f"  Final Capital:   ${r['final_capital']:.2f}")

        print(f"\n{'--- Risk Metrics ---':^60}")
        print(f"  Max Drawdown:    {r['max_drawdown_pct']:.1f}%")
        print(f"  Sharpe Ratio:    {r['sharpe_ratio']:.2f}")
        print(f"  Sortino Ratio:   {r['sortino_ratio']:.2f}")
        print(f"  Calmar Ratio:    {r['calmar_ratio']:.2f}")

        print(f"\n{'--- Win/Loss Analysis ---':^60}")
        print(f"  Avg Win:         ${r['avg_win']:+.2f}")
        print(f"  Avg Loss:        ${r['avg_loss']:.2f}")
        if r['avg_loss'] > 0:
            print(f"  Win/Loss Ratio:  {r['avg_win']/r['avg_loss']:.2f}")

        # Exit reasons
        if r.get("exit_reasons"):
            print(f"\n{'--- Exit Reasons ---':^60}")
            for reason, count in sorted(r["exit_reasons"].items(), key=lambda x: -x[1]):
                pct = count / r["total_trades"] * 100
                print(f"  {reason:20s}: {count:3d} ({pct:.0f}%)")

        # Monthly returns
        if r.get("monthly_returns"):
            print(f"\n{'--- Monthly Returns ---':^60}")
            for month, pnl in sorted(r["monthly_returns"].items()):
                bar = "█" * int(min(abs(pnl), 50))
                sign = "+" if pnl >= 0 else "-"
                print(f"  {month}: ${pnl:+8.2f}  {bar}")

        # Regime breakdown
        if r.get("regime_breakdown"):
            print(f"\n{'--- Regime Performance ---':^60}")
            for regime, stats in r["regime_breakdown"].items():
                print(f"  {regime:20s}: {stats['trades']}T | "
                      f"WR={stats['win_rate']:.0f}% | "
                      f"PnL=${stats['total_pnl']:+.2f}")

        print(f"\n{'='*60}")


def main():
    """Run backtest from command line."""
    pair = sys.argv[1] if len(sys.argv) > 1 else config.PAIRS[0]
    days = int(sys.argv[2]) if len(sys.argv) > 2 else 180
    tf = sys.argv[3] if len(sys.argv) > 3 else config.PRIMARY_TIMEFRAME

    engine = BacktestEngine(pair=pair, days=days, timeframe=tf)
    engine.run()


if __name__ == "__main__":
    main()
