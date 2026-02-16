import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import config
from exchange import BitfinexExchange

def main():
    print(f"--- Bitfinex Wallet Debug ---")
    print("\n--- Checking Open Positions ---")
    exchange = BitfinexExchange()
    try:
        positions = exchange._auth_post("/auth/r/positions", {})
        if positions:
            print(f"Found {len(positions)} open positions:")
            for p in positions:
                # Bitfinex Position: [SYMBOL, STATUS, AMOUNT, BASE_PRICE, MARGIN_FUNDING, MARGIN_FUNDING_TYPE, PL, PL_PERC, PRICE_LIQ, LEVERAGE, ...]
                symbol = p[0]
                amount = p[2]
                base_price = p[3]
                pl = p[6]
                print(f"  - {symbol}: Amount={amount}, Entry={base_price}, P&L={pl}")
        else:
            print("No open positions found.")
    except Exception as e:
        print(f"Error checking positions: {e}")

if __name__ == "__main__":
    main()
