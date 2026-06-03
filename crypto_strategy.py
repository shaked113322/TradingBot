"""
Crypto strategy — uses CryptoHistoricalDataClient and CryptoDataStream.
Same indicators as stocks but runs 24/7 with no market hour restrictions.
"""
import os
import pytz
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dotenv import load_dotenv
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from logger import log

load_dotenv()

ET = pytz.timezone("America/New_York")
TIMEFRAME_5M  = TimeFrame(5,  TimeFrameUnit.Minute)
TIMEFRAME_15M = TimeFrame(15, TimeFrameUnit.Minute)

crypto_client = CryptoHistoricalDataClient(
    os.getenv("ALPACA_API_KEY"),
    os.getenv("ALPACA_SECRET_KEY"),
)

_cache_5m:  dict[str, pd.DataFrame] = {}
_cache_15m: dict[str, pd.DataFrame] = {}

EMA_FAST    = 9
EMA_SLOW    = 21
RSI_PERIOD  = 14
MACD_FAST   = 12
MACD_SLOW   = 26
MACD_SIG    = 9
BB_PERIOD   = 20
BB_STD      = 2
ATR_PERIOD  = 14


import re as _re
_VALID_CRYPTO = _re.compile(r'^[A-Z]+x?/[A-Z]+$')

def _fetch_bars(symbols: list[str], timeframe, cache: dict, label: str):
    """Fetch bars in batches of 25 — skips invalid symbols, retries failed batches solo."""
    BATCH = 25
    ok = 0
    start = datetime.now(pytz.UTC) - timedelta(days=7)
    # Pre-filter symbols that Alpaca won't accept (contain digits, etc.)
    valid = [s for s in symbols if _VALID_CRYPTO.match(s)]
    invalid = [s for s in symbols if not _VALID_CRYPTO.match(s)]
    if invalid:
        log(f"  [CRYPTO] Skipping {len(invalid)} invalid symbols: {invalid[:5]}")
        for s in invalid:
            cache[s] = pd.DataFrame()

    for i in range(0, len(valid), BATCH):
        batch = valid[i:i + BATCH]
        try:
            req = CryptoBarsRequest(symbol_or_symbols=batch, timeframe=timeframe, start=start)
            bars = crypto_client.get_crypto_bars(req)
            df_all = bars.df
            for sym in batch:
                try:
                    df = df_all.xs(sym, level="symbol").copy()
                    df.index = pd.to_datetime(df.index, utc=True).tz_convert(ET)
                    df.columns = [c.lower() for c in df.columns]
                    if not df.empty:
                        cache[sym] = df
                        ok += 1
                    else:
                        cache[sym] = pd.DataFrame()
                except Exception:
                    cache[sym] = pd.DataFrame()
        except Exception as e:
            # Batch failed — try each symbol individually to salvage what we can
            for sym in batch:
                try:
                    req2 = CryptoBarsRequest(symbol_or_symbols=[sym], timeframe=timeframe, start=start)
                    bars2 = crypto_client.get_crypto_bars(req2)
                    df2 = bars2.df
                    df2 = df2.xs(sym, level="symbol").copy()
                    df2.index = pd.to_datetime(df2.index, utc=True).tz_convert(ET)
                    df2.columns = [c.lower() for c in df2.columns]
                    if not df2.empty:
                        cache[sym] = df2
                        ok += 1
                    else:
                        cache[sym] = pd.DataFrame()
                except Exception:
                    cache[sym] = pd.DataFrame()
    log(f"  [CRYPTO] {label}: {ok}/{len(symbols)} pairs with data")


def refresh_crypto_bars(symbols: list[str]):
    log(f"  [CRYPTO] Fetching 5m bars for {len(symbols)} pairs...")
    _fetch_bars(symbols, TIMEFRAME_5M, _cache_5m, "5m")


def refresh_crypto_bars_15m(symbols: list[str]):
    log(f"  [CRYPTO] Fetching 15m bars for {len(symbols)} pairs...")
    _fetch_bars(symbols, TIMEFRAME_15M, _cache_15m, "15m")




def _compute(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema_fast"] = df["close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=EMA_SLOW, adjust=False).mean()

    # VWAP (resets each day)
    df["date"] = df.index.date
    df["cum_vol"]  = df.groupby("date")["volume"].cumsum()
    df["cum_vwap"] = df.groupby("date").apply(
        lambda g: (g["close"] * g["volume"]).cumsum()
    ).reset_index(level=0, drop=True)
    df["vwap"] = df["cum_vwap"] / df["cum_vol"]

    # RSI
    delta = df["close"].diff()
    gain  = delta.clip(lower=0).ewm(span=RSI_PERIOD, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(span=RSI_PERIOD, adjust=False).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    # MACD
    ef = df["close"].ewm(span=MACD_FAST, adjust=False).mean()
    es = df["close"].ewm(span=MACD_SLOW, adjust=False).mean()
    df["macd"]     = ef - es
    df["macd_sig"] = df["macd"].ewm(span=MACD_SIG, adjust=False).mean()
    df["macd_hist"]= df["macd"] - df["macd_sig"]

    # Bollinger Bands
    df["bb_mid"]   = df["close"].rolling(BB_PERIOD).mean()
    bb_std         = df["close"].rolling(BB_PERIOD).std()
    df["bb_upper"] = df["bb_mid"] + BB_STD * bb_std
    df["bb_lower"] = df["bb_mid"] - BB_STD * bb_std
    df["vol_avg"]  = df["volume"].rolling(20).mean()

    # ATR
    df["pc"] = df["close"].shift(1)
    df["tr"] = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["pc"]).abs(),
        (df["low"]  - df["pc"]).abs(),
    ], axis=1).max(axis=1)
    df["atr"] = df["tr"].ewm(span=ATR_PERIOD, adjust=False).mean()
    return df


def _bias(df: pd.DataFrame) -> str:
    if df is None or len(df) < 30:
        return "neutral"
    df = df.copy()
    df["ef"] = df["close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["es"] = df["close"].ewm(span=EMA_SLOW, adjust=False).mean()
    df["m"]  = df["close"].ewm(span=MACD_FAST, adjust=False).mean() - df["close"].ewm(span=MACD_SLOW, adjust=False).mean()
    df["ms"] = df["m"].ewm(span=MACD_SIG, adjust=False).mean()
    lat = df.iloc[-1]
    if float(lat["ef"]) > float(lat["es"]) and float(lat["m"]) > float(lat["ms"]):
        return "bullish"
    if float(lat["ef"]) < float(lat["es"]) and float(lat["m"]) < float(lat["ms"]):
        return "bearish"
    return "neutral"


def get_crypto_signal(symbol: str) -> dict:
    """Generate buy/sell/short/hold signal for a crypto pair."""
    df   = _cache_5m.get(symbol, pd.DataFrame())
    df15 = _cache_15m.get(symbol, pd.DataFrame())
    bias = _bias(df15)

    if df.empty or len(df) < 36:
        return {"signal": "hold", "price": None, "reason": "not enough data", "atr": None}

    df  = _compute(df)
    lat = df.iloc[-1]
    prv = df.iloc[-2]

    price     = float(lat["close"])
    ema_fast  = float(lat["ema_fast"])
    ema_slow  = float(lat["ema_slow"])
    vwap      = float(lat["vwap"])
    rsi       = float(lat["rsi"])
    macd      = float(lat["macd"])
    macd_s    = float(lat["macd_sig"])
    macd_h    = float(lat["macd_hist"])
    bb_upper  = float(lat["bb_upper"])
    bb_lower  = float(lat["bb_lower"])
    volume    = float(lat["volume"])
    vol_avg   = float(lat["vol_avg"]) if not pd.isna(lat["vol_avg"]) else 0
    atr       = float(lat["atr"])
    prev_h    = float(prv["macd_hist"])
    prev_ef   = float(prv["ema_fast"])
    prev_es   = float(prv["ema_slow"])

    crossover_up   = prev_ef <= prev_es and ema_fast > ema_slow
    trending_up    = ema_fast > ema_slow
    trending_down  = ema_fast < ema_slow
    above_vwap     = price > vwap
    below_vwap     = price < vwap
    macd_bull      = macd > macd_s
    macd_bear      = macd < macd_s
    hist_rising    = macd_h > prev_h
    hist_falling   = macd_h < prev_h
    vol_spike      = vol_avg > 0 and volume >= vol_avg * 1.3  # lowered from 1.5
    not_upper_bb   = price < bb_upper * 0.999
    not_lower_bb   = price > bb_lower * 1.001
    rsi_ok         = 28 < rsi < 72   # widened from 30-70

    # Decide signals
    # ── BUY conditions ──────────────────────────────────────────────────
    buy_path = None
    if crossover_up and rsi_ok:
        buy_path = "EMA crossover"
    elif trending_up and macd_bull and rsi_ok and not_upper_bb:
        buy_path = "uptrend+MACD"                 # removed hist_rising requirement
    elif rsi < 32 and not_upper_bb:
        buy_path = f"oversold RSI={rsi:.0f}"       # removed hist_rising requirement
    elif trending_up and macd_bull and vol_spike and rsi_ok:
        buy_path = f"trend+vol {volume/(vol_avg or 1):.1f}x"
    elif bias == "bullish" and trending_up and rsi_ok and not_upper_bb:
        buy_path = "15m bullish bias"              # removed MACD requirement

    if bias == "bearish" and buy_path:
        if rsi >= 32:                              # in bearish market, only buy very oversold
            buy_path = None

    # ── SELL / exit long ────────────────────────────────────────────────
    sell = (
        (trending_down and macd_bear) or           # simplified: removed hist_falling
        rsi > 76 or
        price >= bb_upper
    )

    # ── SHORT conditions ────────────────────────────────────────────────
    short = (
        (trending_down and macd_bear and not_lower_bb) or
        (rsi > 76 and macd_bear and price >= bb_upper * 0.995)
    )
    if bias == "bullish":
        short = False

    long_ok  = bias in ("bullish", "neutral")
    short_ok = bias in ("bearish", "neutral")

    # Log one compact line per coin so dashboard shows what's happening
    status = "BUY" if (buy_path and long_ok) else ("SELL" if sell else ("SHORT" if (short and short_ok) else "hold"))
    log(f"  [CRYPTO] {symbol} ${price:.4f} RSI={rsi:.1f} "
        f"{'↑' if trending_up else '↓'}EMA MACD={'bull' if macd_bull else 'bear'} "
        f"bias={bias} → {status}" + (f" ({buy_path})" if buy_path else ""))

    if buy_path and long_ok:
        return {"signal": "buy",   "price": price, "reason": buy_path, "atr": atr, "side": "long"}

    if sell:
        reasons = []
        if trending_down and macd_bear: reasons.append("trend dn")
        if rsi > 76:                    reasons.append(f"RSI={rsi:.0f}")
        if price >= bb_upper:           reasons.append("upper BB")
        return {"signal": "sell",  "price": price, "reason": "+".join(reasons), "atr": atr, "side": "long"}

    if short and short_ok:
        return {"signal": "short", "price": price,
                "reason": "trend dn+MACD bear", "atr": atr, "side": "short"}

    return {"signal": "hold", "price": price, "reason": "no signal", "atr": atr, "side": None}
