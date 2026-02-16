
from config import config
from exchange import BitfinexExchange
import sys

def check():
    print("--- Bitfinex Live Status Check ---")
    print(f"Mode: {config.MODE}")
    print(f"Pairs: {config.PAIRS}")
    print(f"Allow Shorts: {config.ALLOW_SHORTS} (Margin Trading: {'YES' if config.ALLOW_SHORTS else 'NO'})")
    
    ex = BitfinexExchange()
    try:
        # Check USD balance in Margin wallet (if allow_shorts=True)
        balance = ex.get_balance("USD")
        print(f"Available Balance (USD): ${balance:.2f}")
        
        if balance < 10:
            print("WARNING: Low balance!")
            
        # Check ticker for first pair to confirm connectivity
        pair = config.PAIRS[0]
        ticker = ex.fetch_ticker(pair)
        if ticker:
            print(f"Ticker {pair}: Last={ticker['last']}, Yielding valid data.")
        else:
            print(f"ERROR: Failed to fetch ticker for {pair}")
            
    except Exception as e:
        print(f"ERROR connecting to Bitfinex: {e}")

if __name__ == "__main__":
    check()
