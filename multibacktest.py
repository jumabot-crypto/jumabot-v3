
import sys
import logging
# Configure logging to suppress info logs from backtest engine
logging.basicConfig(level=logging.WARNING)
logging.getLogger("backtest").setLevel(logging.WARNING)

from config import config
from backtest import BacktestEngine

class SilentBacktest(BacktestEngine):
    """Subclass to suppress print output from _print_results"""
    def _print_results(self, results, pair):
        pass

def run_multipair(days=180, timeframe="4h"):
    # Ensure we use 4h timeframe as requested
    timeframe = "4h"
    
    pairs = config.PAIRS
    print(f"\n{'='*70}")
    print(f"  MULTI-PAIR BACKTEST V3 — {days} days | {timeframe}")
    print(f"{'='*70}")
    
    all_trades = []
    combined_pnl = 0
    results_by_pair = {}
    
    for pair in pairs:
        print(f"\n--- {pair} ---")
        engine = BacktestEngine(pair=pair, days=days, timeframe=timeframe)
        results = engine.run(pair=pair, days=days, silent=False)
        
        results_by_pair[pair] = results
        pair_pnl = results.get("total_pnl", 0)
        pair_trades = results.get("total_trades", 0)
        combined_pnl += pair_pnl
        all_trades.extend(results.get("trades", []))
    
    # Combined summary
    total_trades = len(all_trades)
    wins = sum(1 for t in all_trades if t.get("pnl_usd", 0) > 0)
    win_rate = wins / total_trades * 100 if total_trades > 0 else 0
    
    total_profit = sum(t["pnl_usd"] for t in all_trades if t["pnl_usd"] > 0)
    total_loss = abs(sum(t["pnl_usd"] for t in all_trades if t["pnl_usd"] <= 0))
    pf = total_profit / total_loss if total_loss > 0 else float('inf')
    
    print(f"\n{'='*70}")
    print(f"  COMBINED PORTFOLIO RESULTS")
    print(f"{'='*70}")
    print(f"  Total Trades:   {total_trades}")
    print(f"  Win Rate:       {win_rate:.1f}%")
    print(f"  Profit Factor:  {pf:.2f}")
    print(f"  Combined P&L:   ${combined_pnl:+.2f}")
    print(f"  Combined ROI:   {combined_pnl/config.INITIAL_CAPITAL*100:+.1f}%")
    print(f"{'='*70}")

if __name__ == "__main__":
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 180
    run_multipair(days=days)
