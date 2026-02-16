"""
Shared utility for fetching and caching candle data from Bitfinex.
Used by backtest and optimization scripts.
"""
import os
import json
import time

from exchange import BitfinexExchange

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def fetch_and_cache(pair: str, timeframe: str, days: int, verbose: bool = True):
    """
    Fetch candles from Bitfinex, caching to disk on first fetch.
    Returns list of candle dicts or empty list.
    """
    cache_file = os.path.join(CACHE_DIR, f"{pair}_{timeframe}_{days}d.json")
    
    if os.path.exists(cache_file):
        age_hours = (time.time() - os.path.getmtime(cache_file)) / 3600
        if age_hours < 24:
            if verbose:
                print(f"  [cache] Loading {pair} from cache ({age_hours:.1f}h old)")
            with open(cache_file, "r") as f:
                return json.load(f)
    
    if verbose:
        print(f"  [fetch] Downloading {pair} {timeframe} x {days}d from Bitfinex...")
    
    exchange = BitfinexExchange()
    all_candles = []
    now = int(time.time() * 1000)
    chunk_days = 30
    for d in range(0, days, chunk_days):
        end = now - d * 86400000
        start = end - chunk_days * 86400000
        candles = exchange.fetch_candles(pair, timeframe, start=start, end=end, limit=500)
        if candles:
            all_candles.extend(candles)
        time.sleep(1.5)
    
    # Sort and deduplicate
    all_candles.sort(key=lambda c: c["timestamp"])
    seen = set()
    unique = []
    for c in all_candles:
        ts = c["timestamp"]
        if ts not in seen:
            seen.add(ts)
            unique.append(c)
    
    # Cache to disk
    with open(cache_file, "w") as f:
        json.dump(unique, f)
    
    if verbose:
        print(f"  [cache] Saved {len(unique)} candles to cache")
    
    return unique
