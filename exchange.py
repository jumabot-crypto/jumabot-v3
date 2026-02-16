"""
Bitfinex exchange API wrapper using REST v2.
Handles candle fetching, authenticated order placement, and wallet queries.
"""
import hashlib
import hmac
import json
import logging
import time
from typing import List, Dict, Any, Optional

import requests
import numpy as np

from config import config

logger = logging.getLogger(__name__)

PUBLIC_URL = "https://api-pub.bitfinex.com/v2"
AUTH_URL = "https://api.bitfinex.com/v2"


class BitfinexExchange:
    """Bitfinex API v2 wrapper for spot/margin trading."""

    def __init__(self):
        self.api_key = config.BITFINEX_API_KEY
        self.api_secret = config.BITFINEX_API_SECRET
        self.session = requests.Session()

    # ─── Authentication ───

    def _auth_headers(self, path: str, body: dict) -> dict:
        """Generate Bitfinex v2 authenticated request headers."""
        nonce = str(int(time.time() * 1000000))
        body_json = json.dumps(body) if body else "{}"
        signature_payload = f"/api/v2{path}{nonce}{body_json}"

        sig = hmac.new(
            self.api_secret.encode("utf-8"),
            signature_payload.encode("utf-8"),
            hashlib.sha384,
        ).hexdigest()

        return {
            "bfx-nonce": nonce,
            "bfx-apikey": self.api_key,
            "bfx-signature": sig,
            "Content-Type": "application/json",
        }

    def _auth_post(self, path: str, body: dict) -> Optional[Any]:
        """Helper for authenticated POST requests."""
        url = f"{AUTH_URL}{path}"
        headers = self._auth_headers(path, body)
        try:
            resp = self.session.post(url, headers=headers, json=body, timeout=10)
            if resp.status_code != 200:
                logger.error(f"Bitfinex API Error {resp.status_code}: {resp.text}")
                return None
            return resp.json()
        except Exception as e:
            logger.error(f"Request failed: {e}")
            return None

    # ─── Public Data ───

    def fetch_candles(self, pair: str, interval: str = "4h",
                      limit: int = 100, end: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Fetch candles from Bitfinex public API.
        Bitfinex format: [MTS, OPEN, CLOSE, HIGH, LOW, VOLUME]
        Timeframe map: 1m, 5m, 15m, 30m, 1h, 3h, 6h, 12h, 1D, 1W, 14D, 1M
        """
        # Map generic intervals to Bitfinex format if needed
        tf_map = {"4h": "4h", "1h": "1h", "15m": "15m", "1d": "1D"}
        bfx_tf = tf_map.get(interval, interval)
        
        # Bitfinex limit max 10000
        limit = min(limit, 1000)
        
        url = f"{PUBLIC_URL}/candles/trade:{bfx_tf}:{pair}/hist"
        params = {"limit": limit, "sort": -1} # Newest first? No, we usually want oldest first for deque?
        # GateIO returned newest LAST (ascending time).
        # Bitfinex default (sort=0 or absent) is oldest first?
        # sort=-1 is NEWEST first. 
        # Bot expects Ascending order (Oldest -> Newest).
        # So sort=1 (Ascending).
        params["sort"] = 1
        
        if end:
            params["end"] = end * 1000 # Bitfinex uses ms

        try:
            resp = self.session.get(url, params=params, timeout=10)
            resp.raise_for_status()
            raw = resp.json()
            
            candles = []
            for c in raw:
                # [MTS, OPEN, CLOSE, HIGH, LOW, VOLUME]
                candles.append({
                    "timestamp": int(c[0]) // 1000, # Convert ms to s
                    "open": float(c[1]),
                    "close": float(c[2]),
                    "high": float(c[3]),
                    "low": float(c[4]),
                    "volume": float(c[5]),
                })
            return candles
        except Exception as e:
            logger.error(f"Failed to fetch candles for {pair}: {e}")
            return []

    def fetch_candles_numpy(self, pair: str, interval: str = "4h",
                            limit: int = 100, end: Optional[int] = None) -> Dict[str, np.ndarray]:
        """Fetch candles and return as numpy arrays."""
        candles = self.fetch_candles(pair, interval, limit, end)
        if not candles:
            return {}
        return {
            "timestamp": np.array([c["timestamp"] for c in candles]),
            "open": np.array([c["open"] for c in candles]),
            "high": np.array([c["high"] for c in candles]),
            "low": np.array([c["low"] for c in candles]),
            "close": np.array([c["close"] for c in candles]),
            "volume": np.array([c["volume"] for c in candles]),
        }

    def fetch_historical_candles(self, pair: str, timeframe: str = "4h",
                                  days: int = 180) -> List[Dict[str, Any]]:
        """Fetch multiple pages of historical candles."""
        # Map generic intervals to Bitfinex format if needed
        tf_map = {"4h": "4h", "1h": "1h", "15m": "15m", "1d": "1D"}
        bfx_tf = tf_map.get(timeframe, timeframe)
        
        candles_per_day = {"1h": 24, "4h": 6, "1D": 1}.get(timeframe, 6)
        total_needed = days * candles_per_day
        all_candles: List[Dict[str, Any]] = []

        end_ms = int(time.time() * 1000)
        start_ms = end_ms - (days * 86400 * 1000)

        # Bitfinex limit is 10000 candles per call max? actually 1000 for public/v2/candles?
        # Docs say limit max 10000 for some endpoints, but candles usually 10000?
        # Standard Public: limit max 10000.
        
        while len(all_candles) < total_needed:
            try:
                # We want OLD to NEW? or NEW to OLD?
                # If we fetch huge range, we might need multiple calls.
                # Let's try fetching 10000 from start_ms.
                
                # Bitfinex: start, end, sort=1 (ascending)
                
                current_start = start_ms + (len(all_candles) * (3600*4*1000 if timeframe=="4h" else 3600*1000)) 
                # Calculating next start is tricky if we miss candles.
                # Better: Use last timestamp fetched.
                
                if all_candles:
                    # Last candle timestamp + 1 interval
                    last_ts = all_candles[-1]["timestamp"] * 1000
                    current_start = last_ts + 1000 # Just after last
                
                url = (
                    f"{PUBLIC_URL}/candles/trade:{bfx_tf}:{pair}"
                    f"/hist?limit=10000&start={current_start}&end={end_ms}&sort=1"
                )
                
                resp = self.session.get(url, timeout=15)
                if resp.status_code != 200:
                    logger.warning(f"Error fetching history: {resp.status_code}")
                    break

                raw = resp.json()
                if not raw:
                    break

                new_candles = []
                for c in raw:
                    new_candles.append({
                        "timestamp": int(c[0]) // 1000,
                        "open": float(c[1]),
                        "close": float(c[2]),
                        "high": float(c[3]),
                        "low": float(c[4]),
                        "volume": float(c[5]),
                    })
                
                if not new_candles:
                    break
                    
                all_candles.extend(new_candles)
                logger.info(f"Fetched {len(new_candles)} candles for {pair} (Total: {len(all_candles)})")

                if len(new_candles) < 100: # If we got fewer than limit, likely done
                    break
                
                if len(all_candles) >= total_needed:
                    break
                
                time.sleep(1) # Rate limit

            except Exception as e:
                logger.error(f"Error fetching historical candles: {e}")
                break
        
        return all_candles
    
    def fetch_ticker(self, pair: str) -> Optional[Dict[str, Any]]:
        """Fetch current ticker."""
        # Bitfinex Ticker: [BID, BID_SIZE, ASK, ASK_SIZE, DAILY_CHANGE, DAILY_CHANGE_REL, LAST_PRICE, VOLUME, HIGH, LOW]
        url = f"{PUBLIC_URL}/ticker/{pair}"
        try:
            resp = self.session.get(url, timeout=10)
            resp.raise_for_status()
            t = resp.json()
            # t is a list
            return {
                "last": float(t[6]),
                "bid": float(t[0]),
                "ask": float(t[2]),
                "volume": float(t[7]),
            }
        except Exception as e:
            logger.error(f"Failed to fetch ticker for {pair}: {e}")
        return None

    # ─── Authenticated: Trading ───

    def place_order(self, pair: str, side: str, amount: float, price: Optional[float] = None) -> Optional[Dict]:
        """
        Place a spot/margin order.
        Bitfinex V2: Positive amount = Buy, Negative amount = Sell.
        """
        # Handle side -> signed amount
        signed_amount = amount if side == "buy" else -amount
        
        # MARKET or LIMIT
        # Bitfinex Order Type: 'EXCHANGE MARKET' (Spot) or 'MARKET' (Margin)
        # Assuming we want Margin if 'ALLOW_SHORTS' is enabled?
        # User asked to work "like the others". Bot 2 is "Trend Follower".
        # If user wants SHORTING, we need Margin.
        # Order Type: 'MARKET' (Margin) or 'EXCHANGE MARKET' (Spot).
        
        order_type = "MARKET" if price is None else "LIMIT"
        # If we are strictly Spot (no margin), use 'EXCHANGE ...'
        # config.MARKET_TYPE is "spot" in default, but user wants shorts?
        # If ALLOW_SHORTS is true, we should use Margin ('MARKET').
        # If false, use Spot ('EXCHANGE MARKET').
        
        if config.MARKET_TYPE == "spot" and not config.ALLOW_SHORTS:
             order_type = f"EXCHANGE {order_type}"
        
        body = {
            "type": order_type,
            "symbol": pair,
            "amount": str(signed_amount),
        }
        if price is not None:
            body["price"] = str(price)

        logger.info(f"Placing {order_type} {side} order: {signed_amount} {pair}")
        
        result = self._auth_post("/auth/w/order/submit", body)

        if result is None:
            return None

        # Bitfinex returns: [MTS, TYPE, MESSAGE_ID, null, [ORDER_ARRAY], CODE, STATUS, TEXT]
        # Status "SUCCESS"
        try:
            if isinstance(result, list) and len(result) >= 7:
                status = result[6]
                text = result[7] if len(result) > 7 else ""
                if status == "SUCCESS":
                    # Success notification
                    # The actual order details are in index 4
                    order_data = result[4]
                    # order_data is list of lists
                    order_id = order_data[0][0] if order_data else "unknown"
                    logger.info(f"Order placed: {side} {amount} {pair} -> id={order_id}")
                    return {"id": str(order_id), "status": "filled"} # Assuming instant for market
                else:
                    logger.error(f"Order rejected: {status} - {text}")
                    return None
            elif isinstance(result, list) and len(result) >= 3 and result[2] is None:
                 # Sometimes error like [MTS, "error", null, code, msg] ?
                 pass
            
            # Check for error format
            if isinstance(result, list) and len(result) > 3 and result[1] == "error":
                 logger.error(f"Order error: {result[3]}")
                 return None

            logger.error(f"Unexpected order response: {result}")
            return None

        except Exception as e:
            logger.error(f"Error parsing order response: {e} | raw: {result}")
            return None

    def get_balance(self, currency: str = "USD") -> float:
        """Get available exchange wallet balance."""
        # Bitfinex Wallets: exchange (spot), margin (margin), funding
        # If doing Spot, check 'exchange'. If Margin, check 'margin'.
        
        wallet_type = "exchange"
        if config.ALLOW_SHORTS:
            wallet_type = "margin"
            
        result = self._auth_post("/auth/r/wallets", {})
        if result is None:
            return 0.0

        try:
            total_avail = 0.0
            for wallet in result:
                # wallet: [WALLET_TYPE, CURRENCY, BALANCE, UNSETTLED_INTEREST, AVAILABLE_BALANCE]
                w_type = wallet[0]
                w_curr = wallet[1]
                # Normalize Testnet currency (e.g., TESTUSD -> USD)
                if w_curr.startswith("TEST"):
                    w_curr = w_curr[4:]
                
                w_avail = wallet[4] if wallet[4] is not None else wallet[2]
                
                if w_type == wallet_type and w_curr == currency:
                    total_avail += float(w_avail)
            
            return total_avail
        except Exception as e:
            logger.error(f"Error parsing wallet: {e}")
            return 0.0

    def set_leverage(self, pair: str, leverage: int):
        """Bitfinex handles leverage via Margin account equity/order size. No API call needed usually."""
        pass
