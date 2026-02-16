"""
Monte Carlo Simulation Engine.

Shuffles historical trade sequence to generate probability distributions of:
- Final equity
- Maximum drawdown
- Probability of ruin
- Return distribution

Usage:
    python monte_carlo.py [--simulations N] [--pair PAIR] [--days DAYS]
"""
import sys
import logging
import numpy as np
from collections import defaultdict

from config import config
from backtest import BacktestEngine

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("monte_carlo")


class MonteCarloSimulator:
    """Monte Carlo simulation over historical trades."""

    def __init__(self, trades: list, initial_capital: float = None):
        self.trades = trades
        self.initial_capital = initial_capital or config.INITIAL_CAPITAL
        self.pnls = [t["pnl_usd"] for t in trades]

    def simulate(self, n_simulations: int = 1000) -> dict:
        """
        Run Monte Carlo simulation.

        Shuffles trade P&L sequence and computes equity curves
        for each simulation to get probability distributions.
        """
        if not self.pnls:
            return {"error": "No trades to simulate"}

        n_trades = len(self.pnls)
        pnl_array = np.array(self.pnls, dtype=np.float64)

        final_equities = np.zeros(n_simulations)
        max_drawdowns = np.zeros(n_simulations)
        ruin_count = 0
        ruin_threshold = self.initial_capital * 0.5  # 50% drawdown = ruin

        for sim in range(n_simulations):
            # Shuffle trade order
            shuffled = np.random.permutation(pnl_array)

            # Build equity curve
            equity = np.zeros(n_trades + 1)
            equity[0] = self.initial_capital
            for i in range(n_trades):
                equity[i + 1] = equity[i] + shuffled[i]

            final_equities[sim] = equity[-1]

            # Max drawdown
            peak = np.maximum.accumulate(equity)
            dd = (peak - equity) / peak * 100
            max_drawdowns[sim] = np.max(dd)

            # Check for ruin
            if np.min(equity) <= ruin_threshold:
                ruin_count += 1

        # Percentile analysis
        results = {
            "n_simulations": n_simulations,
            "n_trades": n_trades,
            "initial_capital": self.initial_capital,

            # Final equity distribution
            "final_equity_mean": float(np.mean(final_equities)),
            "final_equity_median": float(np.median(final_equities)),
            "final_equity_5th": float(np.percentile(final_equities, 5)),
            "final_equity_25th": float(np.percentile(final_equities, 25)),
            "final_equity_75th": float(np.percentile(final_equities, 75)),
            "final_equity_95th": float(np.percentile(final_equities, 95)),

            # Max drawdown distribution
            "max_dd_mean": float(np.mean(max_drawdowns)),
            "max_dd_median": float(np.median(max_drawdowns)),
            "max_dd_5th": float(np.percentile(max_drawdowns, 5)),
            "max_dd_95th": float(np.percentile(max_drawdowns, 95)),

            # Risk of ruin
            "probability_of_ruin": ruin_count / n_simulations * 100,
            "ruin_threshold_pct": 50.0,
        }

        return results

    @staticmethod
    def print_results(results: dict):
        """Print Monte Carlo results."""
        if "error" in results:
            print(f"Error: {results['error']}")
            return

        print(f"\n{'='*60}")
        print(f"  MONTE CARLO SIMULATION RESULTS")
        print(f"  Simulations: {results['n_simulations']} | Trades: {results['n_trades']}")
        print(f"{'='*60}")

        print(f"\n{'--- Final Equity Distribution ---':^60}")
        print(f"  5th Percentile:     ${results['final_equity_5th']:,.2f}")
        print(f"  25th Percentile:    ${results['final_equity_25th']:,.2f}")
        print(f"  Median:             ${results['final_equity_median']:,.2f}")
        print(f"  Mean:               ${results['final_equity_mean']:,.2f}")
        print(f"  75th Percentile:    ${results['final_equity_75th']:,.2f}")
        print(f"  95th Percentile:    ${results['final_equity_95th']:,.2f}")

        print(f"\n{'--- Max Drawdown Distribution ---':^60}")
        print(f"  5th Percentile:     {results['max_dd_5th']:.1f}%")
        print(f"  Median:             {results['max_dd_median']:.1f}%")
        print(f"  Mean:               {results['max_dd_mean']:.1f}%")
        print(f"  95th Percentile:    {results['max_dd_95th']:.1f}%")

        print(f"\n{'--- Risk of Ruin ---':^60}")
        ror = results['probability_of_ruin']
        print(f"  Probability:        {ror:.1f}%")
        if ror < 5:
            print(f"  Assessment:         ✅ ACCEPTABLE (< 5%)")
        elif ror < 15:
            print(f"  Assessment:         ⚠️  ELEVATED ({ror:.1f}%)")
        else:
            print(f"  Assessment:         ❌ HIGH RISK ({ror:.1f}%)")

        print(f"\n{'='*60}")


def main():
    """Run Monte Carlo from command line."""
    n_sims = 1000
    pair = config.PAIRS[0]
    days = 180

    # Parse args
    for i, arg in enumerate(sys.argv[1:], 1):
        if arg == "--simulations" and i < len(sys.argv) - 1:
            n_sims = int(sys.argv[i + 1])
        elif arg == "--pair" and i < len(sys.argv) - 1:
            pair = sys.argv[i + 1]
        elif arg == "--days" and i < len(sys.argv) - 1:
            days = int(sys.argv[i + 1])

    # First run backtest to get trades
    print(f"Running backtest for {pair} ({days} days) to collect trades...")
    engine = BacktestEngine(pair=pair, days=days)
    results = engine.run(silent=True)

    trades = results.get("trades", [])
    if not trades:
        print("No trades from backtest — cannot run Monte Carlo")
        return

    print(f"Got {len(trades)} trades. Running Monte Carlo ({n_sims} simulations)...")
    mc = MonteCarloSimulator(trades)
    mc_results = mc.simulate(n_sims)
    MonteCarloSimulator.print_results(mc_results)


if __name__ == "__main__":
    main()
