import os
import pandas as pd
import numpy as np
import pytz
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from config import EMA_FAST, EMA_SLOW, RSI_PERIOD, RSI_OVERBOUGHT, RSI_OVERSOLD, ENABLE_SHORTING, SHORT_RSI_MIN
from logger import log

load_dotenv()

data_client = StockHistoricalDataClient(
    os.getenv("ALPACA_API_KEY"),
    os.getenv("ALPACA_SECRET_KEY")
)

MACD_FAST       = 12
MACD_SLOW       = 26
MACD_SIGNAL     = 9
BB_PERIOD       = 20
BB_STD          = 2
VOLUME_SPIKE    = 1.5
ATR_PERIOD      = 14
ATR_STOP_MULT   = 1.5
ATR_TARGET_MULT = 2.5

ET            = pytz.timezone("America/New_York")
TIMEFRAME_5M  = TimeFrame(5,  TimeFrameUnit.Minute)
TIMEFRAME_15M = TimeFrame(15, TimeFrameUnit.Minute)

# Bar cache — refreshed once per scan for all symbols
_cache_5m:  dict[str, pd.DataFrame] = {}
_cache_15m: dict[str, pd.DataFrame] = {}
_cache_15m_time: datetime | None = None   # only refresh every 15 min


def refresh_bars(symbols: list[str], days: int = 7):
    """Fetch 5-min bars for all symbols in ONE API call and cache."""
    global _cache_5m
    log(f"  [DATA] Batch-fetching 5m bars for {len(symbols)} symbols ({days}d)...")
    t0 = datetime.now()
    try:
        start = datetime.now(pytz.UTC) - timedelta(days=days)
        req = StockBarsRequest(symbol_or_symbols=symbols, timeframe=TIMEFRAME_5M, start=start)
        bars = data_client.get_stock_bars(req)
        df_all = bars.df
        fetched = 0
        for sym in symbols:
            try:
                df = df_all.xs(sym, level="symbol").copy()
                df.index = pd.to_datetime(df.index, utc=True).tz_convert(ET)
                df.columns = [c.lower() for c in df.columns]
                _cache_5m[sym] = df
                fetched += 1
            except Exception:
                _cache_5m[sym] = pd.DataFrame()
        elapsed = (datetime.now() - t0).total_seconds()
        log(f"  [DATA] 5m fetch done: {fetched}/{len(symbols)} symbols in {elapsed:.1f}s")
    except Exception as e:
        log(f"  [DATA] Batch 5m fetch error: {e}")


def refresh_bars_15m(symbols: list[str]):
    """Fetch 15-min bars for all symbols in ONE API call — only called every 15 min."""
    global _cache_15m, _cache_15m_time
    log(f"  [DATA] Batch-fetching 15m bars for {len(symbols)} symbols...")
    t0 = datetime.now()
    try:
        start = datetime.now(pytz.UTC) - timedelta(days=7)
        req = StockBarsRequest(symbol_or_symbols=symbols, timeframe=TIMEFRAME_15M, start=start)
        bars = data_client.get_stock_bars(req)
        df_all = bars.df
        for sym in symbols:
            try:
                df = df_all.xs(sym, level="symbol").copy()
                df.index = pd.to_datetime(df.index, utc=True).tz_convert(ET)
                df.columns = [c.lower() for c in df.columns]
                _cache_15m[sym] = df
            except Exception:
                _cache_15m[sym] = pd.DataFrame()
        elapsed = (datetime.now() - t0).total_seconds()
        _cache_15m_time = datetime.now()
        log(f"  [DATA] 15m fetch done in {elapsed:.1f}s")
    except Exception as e:
        log(f"  [DATA] Batch 15m fetch error: {e}")


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema_fast"] = df["close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=EMA_SLOW, adjust=False).mean()

    df["date"] = df.index.date
    df["cum_vol"] = df.groupby("date")["volume"].cumsum()
    df["cum_vwap"] = df.groupby("date").apply(
        lambda g: (g["close"] * g["volume"]).cumsum()
    ).reset_index(level=0, drop=True)
    df["vwap"] = df["cum_vwap"] / df["cum_vol"]

    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(span=RSI_PERIOD, adjust=False).mean()
    avg_loss = loss.ewm(span=RSI_PERIOD, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    ema_m_fast = df["close"].ewm(span=MACD_FAST, adjust=False).mean()
    ema_m_slow = df["close"].ewm(span=MACD_SLOW, adjust=False).mean()
    df["macd"] = ema_m_fast - ema_m_slow
    df["macd_signal"] = df["macd"].ewm(span=MACD_SIGNAL, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    df["bb_mid"]   = df["close"].rolling(BB_PERIOD).mean()
    bb_std         = df["close"].rolling(BB_PERIOD).std()
    df["bb_upper"] = df["bb_mid"] + BB_STD * bb_std
    df["bb_lower"] = df["bb_mid"] - BB_STD * bb_std
    df["vol_avg"]  = df["volume"].rolling(20).mean()

    df["prev_close"] = df["close"].shift(1)
    df["tr"] = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["prev_close"]).abs(),
        (df["low"]  - df["prev_close"]).abs()
    ], axis=1).max(axis=1)
    df["atr"] = df["tr"].ewm(span=ATR_PERIOD, adjust=False).mean()

    return df


def find_sr_levels(df: pd.DataFrame, lookback: int = 60, tolerance: float = 0.008) -> tuple:
    """
    Find support and resistance levels from recent swing highs/lows.
    Returns (support_levels, resistance_levels) sorted nearest to current price first.
    """
    if len(df) < lookback + 4:
        return [], []

    recent = df.tail(lookback)
    highs  = recent["high"].values
    lows   = recent["low"].values
    price  = float(df["close"].iloc[-1])

    swing_highs, swing_lows = [], []
    for i in range(2, len(highs) - 2):
        if highs[i] > highs[i-1] and highs[i] > highs[i-2] and highs[i] > highs[i+1] and highs[i] > highs[i+2]:
            swing_highs.append(highs[i])
        if lows[i] < lows[i-1] and lows[i] < lows[i-2] and lows[i] < lows[i+1] and lows[i] < lows[i+2]:
            swing_lows.append(lows[i])

    def cluster(levels):
        if not levels:
            return []
        levels = sorted(levels)
        clusters = [[levels[0]]]
        for lv in levels[1:]:
            if lv <= clusters[-1][-1] * (1 + tolerance):
                clusters[-1].append(lv)
            else:
                clusters.append([lv])
        return [round(sum(c) / len(c), 4) for c in clusters]

    resistance = sorted([r for r in cluster(swing_highs) if r > price], key=lambda x: x)   # nearest above
    support    = sorted([s for s in cluster(swing_lows)  if s < price], key=lambda x: -x)  # nearest below
    return support, resistance


def near_level(price: float, levels: list, pct: float = 0.005) -> bool:
    """True if price is within pct% of any S/R level."""
    return any(abs(price - lv) / lv <= pct for lv in levels)


def detect_candles(df: pd.DataFrame) -> dict:
    """Detect candlestick patterns using last 3 bars."""
    if len(df) < 3:
        return {}

    c1 = df.iloc[-3]   # 3 bars ago
    c2 = df.iloc[-2]   # previous bar
    c3 = df.iloc[-1]   # latest bar

    def props(c):
        o, cl, h, l = float(c["open"]), float(c["close"]), float(c["high"]), float(c["low"])
        body       = abs(cl - o)
        rng        = h - l or 0.0001
        upper_wick = h - max(o, cl)
        lower_wick = min(o, cl) - l
        is_green   = cl > o
        return o, cl, h, l, body, rng, upper_wick, lower_wick, is_green

    o3, c3v, h3, l3, body3, rng3, uw3, lw3, green3 = props(c3)
    o2, c2v, h2, l2, body2, rng2, uw2, lw2, green2 = props(c2)
    o1, c1v, h1, l1, body1, rng1, uw1, lw1, green1 = props(c1)

    patterns = {}

    # ── Single-candle patterns ────────────────────────────────────
    # Hammer — long lower wick, bullish reversal at bottom
    if lw3 >= 2 * body3 and uw3 <= 0.2 * rng3 and body3 / rng3 < 0.4:
        patterns["hammer"] = True

    # Shooting star — long upper wick, bearish reversal at top
    if uw3 >= 2 * body3 and lw3 <= 0.2 * rng3 and body3 / rng3 < 0.4:
        patterns["shooting_star"] = True

    # Marubozu — full body, almost no wicks = very strong momentum
    if body3 / rng3 > 0.85:
        patterns["marubozu_bull" if green3 else "marubozu_bear"] = True

    # Doji — indecision
    if body3 / rng3 < 0.1:
        patterns["doji"] = True

    # Spinning top — small body, equal wicks
    if body3 / rng3 < 0.3 and uw3 > body3 and lw3 > body3:
        patterns["spinning_top"] = True

    # Inside bar — consolidation, breakout incoming
    if h3 < h2 and l3 > l2:
        patterns["inside_bar"] = True

    # ── Two-candle patterns ───────────────────────────────────────
    # Bullish engulfing
    if green3 and not green2 and c3v > o2 and o3 < c2v and body3 > body2:
        patterns["bullish_engulfing"] = True

    # Bearish engulfing
    if not green3 and green2 and c3v < o2 and o3 > c2v and body3 > body2:
        patterns["bearish_engulfing"] = True

    # Tweezer bottom — same lows = strong support
    if abs(l3 - l2) / (l2 or 0.0001) < 0.002 and green3 and not green2:
        patterns["tweezer_bottom"] = True

    # Tweezer top — same highs = strong resistance
    if abs(h3 - h2) / (h2 or 0.0001) < 0.002 and not green3 and green2:
        patterns["tweezer_top"] = True

    # Piercing pattern — bullish reversal: big red then green closing above midpoint
    if green3 and not green2 and o3 < l2 and c3v > (o2 + c2v) / 2:
        patterns["piercing"] = True

    # Dark cloud cover — bearish reversal: big green then red closing below midpoint
    if not green3 and green2 and o3 > h2 and c3v < (o2 + c2v) / 2:
        patterns["dark_cloud"] = True

    # ── Three-candle patterns ─────────────────────────────────────
    # Morning star — bullish reversal: red → small body → green
    if (not green1 and body1 > rng1 * 0.5       # big red
            and body2 < rng2 * 0.3              # small star
            and green3 and c3v > (o1 + c1v) / 2):  # green closes above midpoint of first
        patterns["morning_star"] = True

    # Evening star — bearish reversal: green → small body → red
    if (green1 and body1 > rng1 * 0.5           # big green
            and body2 < rng2 * 0.3              # small star
            and not green3 and c3v < (o1 + c1v) / 2):
        patterns["evening_star"] = True

    # Three white soldiers — three consecutive strong green candles
    if green1 and green2 and green3 and body1 > rng1*0.5 and body2 > rng2*0.5 and body3 > rng3*0.5:
        patterns["three_soldiers"] = True

    # Three black crows — three consecutive strong red candles
    if not green1 and not green2 and not green3 and body1 > rng1*0.5 and body2 > rng2*0.5 and body3 > rng3*0.5:
        patterns["three_crows"] = True

    return patterns


def _bias_from_df(df: pd.DataFrame) -> str:
    if df is None or len(df) < 30:
        return "neutral"
    df = df.copy()
    df["ema_fast"] = df["close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=EMA_SLOW, adjust=False).mean()
    df["macd"]     = df["close"].ewm(span=12, adjust=False).mean() - df["close"].ewm(span=26, adjust=False).mean()
    df["macd_sig"] = df["macd"].ewm(span=9, adjust=False).mean()
    lat = df.iloc[-1]
    if float(lat["ema_fast"]) > float(lat["ema_slow"]) and float(lat["macd"]) > float(lat["macd_sig"]):
        return "bullish"
    if float(lat["ema_fast"]) < float(lat["ema_slow"]) and float(lat["macd"]) < float(lat["macd_sig"]):
        return "bearish"
    return "neutral"


def get_market_regime() -> str:
    """
    Returns 'bull', 'bear', or 'neutral' based on SPY.
    bull  → favour longs, avoid shorts
    bear  → favour shorts, avoid longs
    neutral → allow both
    """
    spy = _cache_5m.get("SPY")
    if spy is None or len(spy) < 30:
        return "neutral"
    spy = spy.copy()
    spy["ema9"]  = spy["close"].ewm(span=9,  adjust=False).mean()
    spy["ema21"] = spy["close"].ewm(span=21, adjust=False).mean()
    spy["date"]  = spy.index.date
    spy["cum_vol"]  = spy.groupby("date")["volume"].cumsum()
    spy["cum_vwap"] = spy.groupby("date").apply(
        lambda g: (g["close"] * g["volume"]).cumsum()
    ).reset_index(level=0, drop=True)
    spy["vwap"] = spy["cum_vwap"] / spy["cum_vol"]
    lat = spy.iloc[-1]
    price = float(lat["close"])
    ema9  = float(lat["ema9"])
    ema21 = float(lat["ema21"])
    vwap  = float(lat["vwap"])
    if ema9 > ema21 and price > vwap:
        return "bull"
    if ema9 < ema21 and price < vwap:
        return "bear"
    return "neutral"


def get_signal(symbol: str, extended_hours: bool = False) -> dict:
    """Uses cached bars — call refresh_bars() before scanning."""
    df   = _cache_5m.get(symbol, pd.DataFrame())
    df15 = _cache_15m.get(symbol, pd.DataFrame())

    bias = _bias_from_df(df15)
    log(f"    [{symbol}] 15m bias={bias.upper()}")

    min_bars = max(EMA_SLOW, MACD_SLOW, BB_PERIOD) + 10
    if df.empty or len(df) < min_bars:
        log(f"    [{symbol}] Not enough bars ({len(df)})")
        return {"signal": "hold", "price": None, "reason": "not enough data", "atr": None, "side": None}

    df = compute_indicators(df)
    latest = df.iloc[-1]
    prev   = df.iloc[-2]

    price     = float(latest["close"])
    ema_fast  = float(latest["ema_fast"])
    ema_slow  = float(latest["ema_slow"])
    vwap      = float(latest["vwap"])
    rsi       = float(latest["rsi"])
    macd      = float(latest["macd"])
    macd_sig  = float(latest["macd_signal"])
    macd_hist = float(latest["macd_hist"])
    bb_upper  = float(latest["bb_upper"])
    bb_lower  = float(latest["bb_lower"])
    volume    = float(latest["volume"])
    vol_avg   = float(latest["vol_avg"]) if not pd.isna(latest["vol_avg"]) else 0
    atr       = float(latest["atr"])

    prev_macd_hist = float(prev["macd_hist"])
    prev_ema_fast  = float(prev["ema_fast"])
    prev_ema_slow  = float(prev["ema_slow"])
    prev_rsi       = float(df["rsi"].iloc[-4]) if len(df) >= 4 else rsi
    price_3bar_ago = float(df["close"].iloc[-4]) if len(df) >= 4 else price
    bb_mid         = float(latest["bb_mid"]) if "bb_mid" in latest else (bb_upper + bb_lower) / 2

    ema_crossover_up   = prev_ema_fast <= prev_ema_slow and ema_fast > ema_slow
    ema_crossover_down = prev_ema_fast >= prev_ema_slow and ema_fast < ema_slow
    ema_trending_up    = ema_fast > ema_slow
    ema_trending_down  = ema_fast < ema_slow
    above_vwap         = price > vwap
    below_vwap         = price < vwap
    macd_bullish       = macd > macd_sig
    macd_bearish       = macd < macd_sig
    macd_hist_rising   = macd_hist > prev_macd_hist
    volume_spike       = vol_avg > 0 and volume >= vol_avg * VOLUME_SPIKE
    not_at_upper_bb    = price < bb_upper * 0.998
    rsi_ok_buy         = RSI_OVERSOLD < rsi < RSI_OVERBOUGHT

    candles = detect_candles(df)
    bullish_candle = any(k in candles for k in ("hammer", "bullish_engulfing", "morning_star", "three_soldiers", "piercing", "tweezer_bottom"))
    bearish_candle = any(k in candles for k in ("shooting_star", "bearish_engulfing", "evening_star", "three_crows", "dark_cloud", "tweezer_top"))

    # Support & resistance levels
    support_levels, resistance_levels = find_sr_levels(df)
    near_support    = near_level(price, support_levels[:3])     # nearest 3 support levels
    near_resistance = near_level(price, resistance_levels[:3])  # nearest 3 resistance levels
    nearest_support    = support_levels[0]    if support_levels    else None
    nearest_resistance = resistance_levels[0] if resistance_levels else None

    sr_str = f"S={nearest_support:.2f}" if nearest_support else "S=none"
    sr_str += f" R={nearest_resistance:.2f}" if nearest_resistance else " R=none"
    log(
        f"    [{symbol}] EMA9={ema_fast:.2f} EMA21={ema_slow:.2f} VWAP={vwap:.2f} RSI={rsi:.1f} | "
        f"MACD={macd:.3f}/{macd_sig:.3f} {'▲' if macd_hist_rising else '▼'} | "
        f"Vol={'YES' if volume_spike else 'NO'} | ATR={atr:.2f} | "
        f"{sr_str} {'⬆S' if near_support else ''}{'⬇R' if near_resistance else ''} | "
        f"Candles={list(candles.keys()) or 'none'}"
    )

    regime = get_market_regime()
    long_allowed  = bias in ("bullish", "neutral") and regime in ("bull", "neutral")
    short_allowed = bias in ("bearish", "neutral") and regime in ("bear", "neutral")
    log(f"    [{symbol}] regime={regime.upper()} → longs={'✓' if long_allowed else '✗'} shorts={'✓' if short_allowed else '✗'}")

    # ── Buy paths — any ONE is enough ─────────────────────────────────
    # A: EMA crossover confirmation
    path_crossover = ema_crossover_up and above_vwap and macd_bullish and rsi_ok_buy

    # B: Uptrend alignment — FIXED: removed macd_hist_rising (oscillates in valid uptrends)
    path_trend = (ema_trending_up and above_vwap and macd_bullish and rsi_ok_buy and not_at_upper_bb)

    # C: Oversold bounce (mirrors RSI>70 short path)
    path_oversold = (rsi < RSI_OVERSOLD and macd_hist_rising and not_at_upper_bb
                     and (above_vwap or near_support))

    # D: Bullish candle pattern
    path_candle = (bullish_candle and above_vwap and macd_bullish and rsi_ok_buy and not_at_upper_bb)

    buy_signal = path_crossover or path_trend or path_oversold or path_candle

    # Bearish 15m requires stronger confirmation
    if bias == "bearish":
        buy_signal = buy_signal and (path_candle or path_crossover or rsi < 25)

    # ── Sell conditions ────────────────────────────────────────────────
    sell_conds = [
        ema_crossover_down,
        ema_trending_down and macd_bearish and below_vwap,
        rsi > RSI_OVERBOUGHT,
        price >= bb_upper,
    ]

    # ── Emit signals ───────────────────────────────────────────────────
    if buy_signal and long_allowed:
        reasons = []
        if path_crossover: reasons.append("EMA crossover")
        if path_trend:     reasons.append("uptrend")
        if path_oversold:  reasons.append(f"oversold RSI={rsi:.0f}")
        if path_candle:    reasons.append(list(candles.keys())[0] if candles else "candle")
        reasons.append(f"15m={bias}")
        if volume_spike:   reasons.append(f"vol {volume/vol_avg:.1f}x")
        if near_support:   reasons.append(f"S@{nearest_support:.2f}")
        indicators = {
            "ema_fast": ema_fast, "ema_slow": ema_slow, "macd_hist": macd_hist,
            "prev_macd_hist": prev_macd_hist, "rsi": rsi, "rsi_prev": prev_rsi,
            "volume": volume, "vol_avg": vol_avg,
            "bb_upper": bb_upper, "bb_lower": bb_lower, "bb_mid": bb_mid,
            "atr": atr, "near_support": int(near_support),
            "near_resistance": int(near_resistance),
            "bullish_candle": int(bullish_candle), "bearish_candle": int(bearish_candle),
            "bias_15m": bias, "price_3bar_ago": price_3bar_ago,
        }
        return {"signal": "buy", "price": price, "reason": " + ".join(reasons),
                "atr": atr, "side": "long", "indicators": indicators}

    if any(sell_conds):
        reasons = []
        if ema_crossover_down:          reasons.append("EMA cross dn")
        if macd_bearish and below_vwap: reasons.append("MACD bear+VWAP")
        if rsi > RSI_OVERBOUGHT:        reasons.append(f"RSI={rsi:.0f}")
        if price >= bb_upper:           reasons.append("upper BB")
        if bearish_candle:              reasons.append(list(candles.keys())[0] if candles else "")
        if near_resistance:             reasons.append(f"R@{nearest_resistance:.2f}")
        indicators = {
            "ema_fast": ema_fast, "ema_slow": ema_slow, "macd_hist": macd_hist,
            "prev_macd_hist": prev_macd_hist, "rsi": rsi, "rsi_prev": prev_rsi,
            "volume": volume, "vol_avg": vol_avg,
            "bb_upper": bb_upper, "bb_lower": bb_lower, "bb_mid": bb_mid,
            "atr": atr, "near_support": int(near_support),
            "near_resistance": int(near_resistance),
            "bullish_candle": int(bullish_candle), "bearish_candle": int(bearish_candle),
            "bias_15m": bias, "price_3bar_ago": price_3bar_ago,
        }
        return {"signal": "sell", "price": price, "reason": " + ".join(r for r in reasons if r),
                "atr": atr, "side": "long", "indicators": indicators}

    # ── Short signals (all hours) ──────────────────────────────────────
    if ENABLE_SHORTING and short_allowed:
        # Standard: trend-following short — name is trending DOWN (not overbought).
        # Fixed: old logic required rsi>60 + volume_spike, which only fires on
        # strong/overbought names — never on names actually trending down.
        standard_short = (
            ema_trending_down and below_vwap and macd_bearish
            and not macd_hist_rising
            and 35 < rsi < 68                 # downtrend, but not already oversold/overbought
            and price > bb_lower * 1.003      # don't short into the lower band (bounce risk)
        )
        # Extreme: RSI very overbought + MACD already crossed bearish + at upper BB
        # Raised threshold to 78 to reduce false signals
        extreme_short = (
            rsi > 78 and macd_bearish and not macd_hist_rising
            and price >= bb_upper * 0.993
        )
        # Candle: bearish reversal pattern with confirmation
        candle_short = (
            bearish_candle and macd_bearish
            and not macd_hist_rising and volume_spike
        )
        if standard_short or extreme_short or candle_short:
            if extreme_short:
                reason = f"RSI={rsi:.0f} overbought+upper BB"
            elif candle_short:
                reason = f"{list(candles.keys())[0] if candles else 'candle'}+MACD bear"
            else:
                reason = f"EMA dn+MACD bear+RSI={rsi:.0f}+15m {bias}"
            indicators = {
                "ema_fast": ema_fast, "ema_slow": ema_slow, "macd_hist": macd_hist,
                "prev_macd_hist": prev_macd_hist, "rsi": rsi, "volume": volume,
                "vol_avg": vol_avg, "bb_upper": bb_upper, "bb_lower": bb_lower,
                "atr": atr, "near_support": int(near_support),
                "near_resistance": int(near_resistance),
                "bullish_candle": int(bullish_candle), "bearish_candle": int(bearish_candle),
                "bias_15m": bias,
            }
            return {"signal": "short", "price": price, "reason": reason,
                    "atr": atr, "side": "short", "indicators": indicators}

    return {"signal": "hold", "price": price, "reason": "no signal", "atr": atr, "side": None}


def get_all_signals(symbols: list[str], extended_hours: bool) -> dict[str, dict]:
    """Process all symbols in parallel using cached data."""
    results = {}
    with ThreadPoolExecutor(max_workers=20) as executor:
        futures = {executor.submit(get_signal, sym, extended_hours): sym for sym in symbols}
        for future in as_completed(futures):
            sym = futures[future]
            try:
                results[sym] = future.result()
            except Exception as e:
                log(f"  [{sym}] Signal error: {e}")
                results[sym] = {"signal": "hold", "price": None, "reason": "error", "atr": None, "side": None}
    return results
