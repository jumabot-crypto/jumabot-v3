
import time
import itertools
import logging
import numpy as np
from config import config
from exchange import BitfinexExchange
from indicators import rsi, bollinger_bands, macd, ema, squeeze_momentum, adx, atr

logging.basicConfig(level=logging.ERROR)

PAIRS = ["tBTCUSD", "tETHUSD", "tXRPUSD"]
TIMEFRAME = "4h"
DAYS = 180
INITIAL_CAPITAL = 1000.0
FEE = 0.002

# "Home Run" Grid
GRID = {
    "trend_ema": [0, 50, 100],  # 0=Off. Filter: Long if Close > EMA
    "adx_thresh": [20, 25],
    "rsi_os": [30, 35, 40],      
    "tp_pct": [0.12, 0.15, 0.20, 0.25],   # Monster targets
    "sl_pct": [0.02, 0.03, 0.04],         # Loose stops
    "trail_mult": [4.0, 5.0, 6.0],        # Very loose trails
    "min_conf": [2],
}

def fetch_and_precompute():
    print("Fetching and pre-computing data...")
    ex = BitfinexExchange()
    data = {}
    
    # Constants
    ADX_P = 14
    RSI_P = 14
    BB_P = 20; BB_S = 2.0
    MACD_F = 12; MACD_S = 26; MACD_SIG = 9
    EMA_S_P = 9; EMA_L_P = 21
    SQ_BB_P = 20; SQ_BB_M = 2.0; SQ_KC_P = 20; SQ_KC_M = 1.5
    ATR_P = 14
    
    for pair in PAIRS:
        candles = ex.fetch_historical_candles(pair, TIMEFRAME, DAYS)
        close = np.array([c["close"] for c in candles])
        high = np.array([c["high"] for c in candles])
        low = np.array([c["low"] for c in candles])
        
        rsi_vals = rsi(close, RSI_P)
        bb_u, _, bb_l = bollinger_bands(close, BB_P, BB_S)
        _, _, hist = macd(close, MACD_F, MACD_S, MACD_SIG)
        ema_s = ema(close, EMA_S_P)
        ema_l = ema(close, EMA_L_P)
        sq_on, sq_mom = squeeze_momentum(close, high, low, SQ_BB_P, SQ_BB_M, SQ_KC_P, SQ_KC_M)
        adx_vals, _, _ = adx(high, low, close, ADX_P)
        atr_vals = atr(high, low, close, ATR_P)
        
        # Trend EMAs
        ema_50 = ema(close, 50)
        ema_100 = ema(close, 100)
        
        data[pair] = {
            "close": close, "high": high, "low": low,
            "rsi": rsi_vals, "bb_u": bb_u, "bb_l": bb_l,
            "hist": hist, "ema_s": ema_s, "ema_l": ema_l,
            "sq_on": sq_on, "sq_mom": sq_mom,
            "adx": adx_vals, "atr": atr_vals,
            "ema_50": ema_50, "ema_100": ema_100
        }
        print(f"  {pair}: {len(candles)} candles processed")
        
    return data

def run_fast_backtest(data, params):
    total_pnl = 0
    total_trades = 0
    
    TREND_P = params["trend_ema"]
    ADX_TH = params["adx_thresh"]
    RSI_OS = params["rsi_os"]
    RSI_OB = 100 - RSI_OS
    TP = params["tp_pct"]
    SL = params["sl_pct"]
    TRAIL_M = params["trail_mult"]
    CONF = params["min_conf"]
    
    BB_TOUCH = 0.003
    ALLOW_SHORTS = True
    
    for pair, d in data.items():
        C = d["close"]; RSI = d["rsi"]; BBU = d["bb_u"]; BBL = d["bb_l"]
        HIST = d["hist"]; EMAS = d["ema_s"]; EMAL = d["ema_l"]
        SQON = d["sq_on"]; SQMOM = d["sq_mom"]
        ADX = d["adx"]; ATR = d["atr"]
        
        TREND_ARR = None
        if TREND_P == 50: TREND_ARR = d["ema_50"]
        elif TREND_P == 100: TREND_ARR = d["ema_100"]
        
        n = len(C)
        capital = INITIAL_CAPITAL
        pos = None 
        
        for i in range(100, n): # Start later for EMA 100
            price = C[i]
            
            if pos:
                entry = pos["entry"]
                direc = pos["dir"]
                size = pos["size"]
                
                if direc == "long": pnl_pct = (price - entry) / entry
                else: pnl_pct = (entry - price) / entry
                
                exit_r = None
                
                if pnl_pct >= TP: exit_r = "tp"
                elif pnl_pct <= -SL: exit_r = "sl"
                elif not np.isnan(ATR[i]):
                    trail_dist = ATR[i] * TRAIL_M
                    if direc == "long":
                        new_trail = price - trail_dist
                        if new_trail > pos["trail"]: pos["trail"] = new_trail
                        if pos["trail"] > 0 and price <= pos["trail"]: exit_r = "trail"
                    else:
                        new_trail = price + trail_dist
                        if new_trail < pos["trail"]: pos["trail"] = new_trail
                        if pos["trail"] < float("inf") and price >= pos["trail"]: exit_r = "trail"
                
                if exit_r:
                    if direc == "long":
                        val_exit = size * price
                        val_entry = size * entry
                        fee = (val_entry + val_exit) * FEE
                        pnl_usd = (val_exit - val_entry) - fee
                    else:
                        val_exit = size * price
                        val_entry = size * entry
                        fee = (val_entry + val_exit) * FEE
                        pnl_usd = (val_entry - val_exit) - fee
                        
                    capital += pnl_usd
                    total_pnl += pnl_usd
                    total_trades += 1
                    pos = None
                
                continue
            
            # Trend Filter
            if TREND_ARR is not None:
                trend_val = TREND_ARR[i]
                if np.isnan(trend_val): continue
            
            if not np.isnan(ADX[i]) and ADX[i] < ADX_TH: continue
            
            curr_rsi = RSI[i]
            curr_bbl = BBL[i]; curr_bbu = BBU[i]
            curr_hist = HIST[i]; prev_hist = HIST[i-1]
            c_emas = EMAS[i]; c_emal = EMAL[i]
            c_sqon = SQON[i]; p_sqon = SQON[i-1] if i>0 else False
            c_sqmom = SQMOM[i]
            
            score = 0
            # LONG
            # Filter: Check if price > Trend EMA
            long_allowed = True
            if TREND_ARR is not None and price < TREND_ARR[i]: long_allowed = False
            
            if long_allowed:
                if curr_rsi < RSI_OS: score += 1
                if (price - curr_bbl)/price < BB_TOUCH: score += 1
                if prev_hist < 0 and curr_hist > 0: score += 1
                elif curr_hist > prev_hist and curr_hist > 0: score += 1
                if c_emas > c_emal: score += 1
                if p_sqon and not c_sqon and c_sqmom > 0: score += 1
                
                if score >= CONF:
                    size_usd = capital * 0.30
                    size = size_usd / price
                    pos = {"entry": price, "dir": "long", "size": size, "trail": 0.0}
                    continue

            # SHORT
            short_allowed = ALLOW_SHORTS
            if TREND_ARR is not None and price > TREND_ARR[i]: short_allowed = False
            
            if short_allowed:
                score = 0
                if curr_rsi > RSI_OB: score += 1
                if (curr_bbu - price)/price < BB_TOUCH: score += 1
                if prev_hist > 0 and curr_hist < 0: score += 1
                elif curr_hist < prev_hist and curr_hist < 0: score += 1
                if c_emas < c_emal: score += 1
                if p_sqon and not c_sqon and c_sqmom < 0: score += 1
                
                if score >= CONF:
                    size_usd = capital * 0.30
                    size = size_usd / price
                    pos = {"entry": price, "dir": "short", "size": size, "trail": float("inf")}
    
    return total_pnl, total_trades

def main():
    data = fetch_and_precompute()
    keys = list(GRID.keys())
    values = list(GRID.values())
    combos = list(itertools.product(*values))
    print(f"\nTesting {len(combos)} combinations (Home Run Mode)...")
    
    results = []
    start = time.time()
    for idx, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        if idx % 50 == 0: print(f"  {idx}/{len(combos)}...")
        pnl, trades = run_fast_backtest(data, params)
        if trades > 0:
            roi = (pnl / (INITIAL_CAPITAL * len(PAIRS))) * 100
            results.append({"params": params, "roi": roi, "pnl": pnl, "trades": trades})
            
    results.sort(key=lambda x: x["roi"], reverse=True)
    
    print(f"\n{'='*60}")
    print("TOP 10 CONFIGURATIONS")
    print(f"{'='*60}")
    for i, r in enumerate(results[:10]):
         p = r["params"]
         print(f"{i+1}. ROI: {r['roi']:+.2f}% | PnL: ${r['pnl']:.2f} | Trd: {r['trades']}")
         print(f"   TrendEMA={p['trend_ema']} ADX>{p['adx_thresh']} RSI<{p['rsi_os']} TP={p['tp_pct']*100:.0f}% SL={p['sl_pct']*100:.1f}% Trail={p['trail_mult']}")
         print("-" * 60)

if __name__ == "__main__":
    main()
