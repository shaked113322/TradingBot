"""
Feature engineering — computes ~38 technical features from OHLCV bars.
All features are normalised (ratios, %-changes, unit-free) so they
generalise across price levels and symbols.
"""
import numpy as np
import pandas as pd

# ── Canonical list — every model uses exactly these columns ──────────────────
FEATURE_COLS = [
    # Momentum oscillators
    "rsi", "stoch_rsi", "williams_r",
    # MACD
    "macd_line_pct", "macd_hist_pct", "macd_hist_slope",
    # Bollinger Bands
    "bb_width", "bb_pct_b",
    # Price vs moving averages
    "price_vs_ema9", "price_vs_ema21", "price_vs_ema50",
    "ema9_vs_ema21", "ema21_vs_ema50",          # EMA alignment
    # Ichimoku
    "ichimoku_diff",
    # Volatility
    "atr_pct", "atr_vs_avg",                    # VIX-proxy: current vs avg ATR
    # Volume
    "volume_ratio", "obv_slope",
    # VWAP
    "price_vs_vwap",
    # ADX / directional
    "adx", "dmp_dmn_diff",
    # Returns
    "ret_1", "ret_5", "ret_15",
    # Candlestick flags
    "hammer", "shooting_star", "doji",
    "bullish_engulfing", "bearish_engulfing",
    # Bar anatomy
    "body_pct", "upper_shadow_pct", "lower_shadow_pct",
    # Distance to levels
    "dist_52w_high", "dist_52w_low",
    "dist_prev_high", "dist_prev_low",
    # Time features
    "time_of_day",                              # 0=open, 1=close
    "day_of_week",                              # 0=Mon … 4=Fri
]


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Input : df with columns [open, high, low, close, volume], DatetimeTZ index.
    Output: df with FEATURE_COLS appended. Rows with NaN in any feature are
            kept (caller decides whether to drop them).
    """
    df = df.copy()
    c = df["close"]
    o = df["open"]
    h = df["high"]
    lo = df["low"]
    v = df["volume"]

    # ── RSI ──────────────────────────────────────────────────────────────────
    delta = c.diff()
    gain  = delta.clip(lower=0).ewm(span=14, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(span=14, adjust=False).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    # ── Stochastic RSI ───────────────────────────────────────────────────────
    rsi_min = df["rsi"].rolling(14).min()
    rsi_max = df["rsi"].rolling(14).max()
    df["stoch_rsi"] = (df["rsi"] - rsi_min) / (rsi_max - rsi_min).replace(0, np.nan)

    # ── Williams %R ──────────────────────────────────────────────────────────
    hh = h.rolling(14).max()
    ll = lo.rolling(14).min()
    df["williams_r"] = (hh - c) / (hh - ll).replace(0, np.nan) * -100

    # ── MACD ─────────────────────────────────────────────────────────────────
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd_line   = ema12 - ema26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist   = macd_line - macd_signal
    df["macd_line_pct"]  = macd_line  / c.replace(0, np.nan)   # price-normalised
    df["macd_hist_pct"]  = macd_hist  / c.replace(0, np.nan)
    df["macd_hist_slope"]= macd_hist.diff() / c.replace(0, np.nan)

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    bb_mid   = c.rolling(20).mean()
    bb_std   = c.rolling(20).std()
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std
    bb_range = (bb_upper - bb_lower).replace(0, np.nan)
    df["bb_width"] = bb_range / bb_mid.replace(0, np.nan)
    df["bb_pct_b"] = (c - bb_lower) / bb_range

    # ── EMAs / SMAs ──────────────────────────────────────────────────────────
    ema9  = c.ewm(span=9,   adjust=False).mean()
    ema21 = c.ewm(span=21,  adjust=False).mean()
    ema50 = c.ewm(span=50,  adjust=False).mean()
    ema200= c.ewm(span=200, adjust=False).mean()   # EMA not SMA — starts at bar 1
    df["price_vs_ema9"]  = (c - ema9)   / ema9.replace(0, np.nan)
    df["price_vs_ema21"] = (c - ema21)  / ema21.replace(0, np.nan)
    df["price_vs_ema50"] = (c - ema50)  / ema50.replace(0, np.nan)
    df["ema9_vs_ema21"]  = (ema9  - ema21) / ema21.replace(0, np.nan)
    df["ema21_vs_ema50"] = (ema21 - ema50) / ema50.replace(0, np.nan)

    # ── Ichimoku (Tenkan / Kijun only — needs only ~26 bars) ─────────────────
    tenkan = (h.rolling(9).max()  + lo.rolling(9).min())  / 2
    kijun  = (h.rolling(26).max() + lo.rolling(26).min()) / 2
    df["ichimoku_diff"] = (tenkan - kijun) / c.replace(0, np.nan)

    # ── ATR ──────────────────────────────────────────────────────────────────
    pc  = c.shift(1)
    tr  = pd.concat([h - lo, (h - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(span=14, adjust=False).mean()
    df["atr_pct"]   = atr / c.replace(0, np.nan)
    df["atr_vs_avg"]= atr / atr.rolling(50).mean().replace(0, np.nan)  # VIX proxy

    # ── Volume ───────────────────────────────────────────────────────────────
    vol_avg = v.rolling(20).mean().replace(0, np.nan)
    df["volume_ratio"] = v / vol_avg
    obv = (np.sign(c.diff()) * v).fillna(0).cumsum()
    obv_avg = obv.abs().rolling(10).mean().replace(0, np.nan)
    df["obv_slope"] = obv.diff(5) / obv_avg

    # ── VWAP (daily reset) ────────────────────────────────────────────────────
    try:
        if df.index.tz is not None:
            dates = df.index.tz_convert("America/New_York").date
        else:
            dates = df.index.date
        df["_date"] = dates
        tp = (h + lo + c) / 3
        df["_tpv"]  = tp * v
        df["_cvol"] = df.groupby("_date")["volume"].cumsum()
        df["_ctpv"] = df.groupby("_date")["_tpv"].cumsum()
        vwap = df["_ctpv"] / df["_cvol"].replace(0, np.nan)
        df["price_vs_vwap"] = (c - vwap) / vwap.replace(0, np.nan)
        df.drop(columns=["_date", "_tpv", "_cvol", "_ctpv"], inplace=True)
    except Exception:
        df["price_vs_vwap"] = 0.0

    # ── ADX ───────────────────────────────────────────────────────────────────
    pdm = h.diff().clip(lower=0)
    ndm = (-lo.diff()).clip(lower=0)
    pdm = pdm.where(pdm > ndm, 0.0)
    ndm = ndm.where(ndm > pdm, 0.0)
    atr14 = tr.ewm(span=14, adjust=False).mean().replace(0, np.nan)
    pdi   = 100 * pdm.ewm(span=14, adjust=False).mean() / atr14
    ndi   = 100 * ndm.ewm(span=14, adjust=False).mean() / atr14
    dx    = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    df["adx"]         = dx.ewm(span=14, adjust=False).mean()
    df["dmp_dmn_diff"]= (pdi - ndi) / 100.0            # normalised to [-1, 1]

    # ── Returns ───────────────────────────────────────────────────────────────
    df["ret_1"]  = c.pct_change(1)
    df["ret_5"]  = c.pct_change(5)
    df["ret_15"] = c.pct_change(15)

    # ── Candlestick patterns ──────────────────────────────────────────────────
    body   = (c - o).abs()
    rng    = (h - lo).replace(0, np.nan)
    top    = pd.concat([c, o], axis=1).max(axis=1)
    bot    = pd.concat([c, o], axis=1).min(axis=1)
    up_shd = h - top
    dn_shd = bot - lo

    df["body_pct"]         = body / rng
    df["upper_shadow_pct"] = up_shd / rng
    df["lower_shadow_pct"] = dn_shd / rng

    df["hammer"]       = ((dn_shd > 2 * body) & (up_shd < 0.5 * body.replace(0, 1e-9))).astype(int)
    df["shooting_star"]= ((up_shd > 2 * body) & (dn_shd < 0.5 * body.replace(0, 1e-9))).astype(int)
    df["doji"]         = (body < 0.1 * rng).astype(int)

    # Bullish engulfing
    pb = o.shift(1) > c.shift(1)                       # previous bar was bearish
    df["bullish_engulfing"] = (
        pb & (c > o) & (o < c.shift(1)) & (c > o.shift(1))
    ).astype(int)
    # Bearish engulfing
    pb2 = c.shift(1) > o.shift(1)
    df["bearish_engulfing"] = (
        pb2 & (o > c) & (c < o.shift(1)) & (o > c.shift(1))
    ).astype(int)

    # ── Distance to levels ───────────────────────────────────────────────────
    # Use available data capped at 390 bars (~5 trading days) — not 52w
    # because we only fetch 7 days of history. Rolling(len(df)) would give
    # NaN for all but the last row and destroy the dataset.
    w_recent = min(max(len(df) // 4, 50), 390)
    df["dist_52w_high"] = (c - c.rolling(w_recent).max()) / c.replace(0, np.nan)
    df["dist_52w_low"]  = (c - c.rolling(w_recent).min()) / c.replace(0, np.nan)

    # Previous session high/low — use timezone-safe date grouping
    try:
        date_key = df.index.tz_localize(None).date if df.index.tz is None \
                   else df.index.tz_convert("America/New_York").date
        d_grp    = pd.Series(date_key, index=df.index)
        d_high   = df.groupby(d_grp)["high"].transform("max")
        d_low    = df.groupby(d_grp)["low"].transform("min")
        df["dist_prev_high"] = (c - d_high.shift(78)) / c.replace(0, np.nan)
        df["dist_prev_low"]  = (c - d_low.shift(78))  / c.replace(0, np.nan)
    except Exception:
        df["dist_prev_high"] = 0.0
        df["dist_prev_low"]  = 0.0

    # ── Time features ────────────────────────────────────────────────────────
    # 0.0 = 09:30, 1.0 = 16:00  (6.5 h = 390 min = 78 bars)
    try:
        minutes = df.index.hour * 60 + df.index.minute - 9 * 60 - 30
        df["time_of_day"] = (minutes / 390).clip(0, 1)
    except Exception:
        df["time_of_day"] = 0.5
    try:
        df["day_of_week"] = df.index.dayofweek / 4.0   # 0=Mon, 1=Fri
    except Exception:
        df["day_of_week"] = 0.5

    return df


def make_labels(df: pd.DataFrame, lookahead: int = 6) -> pd.Series:
    """
    ATR-normalised forward-return label.
    lookahead = 6 bars = 30 minutes on 5-min data.
    Returns Series of {-1=SELL, 0=HOLD, 1=BUY} aligned with df.index.
    Threshold = 0.4 × ATR_pct so volatile stocks need bigger moves to qualify.
    """
    future_ret = df["close"].pct_change(lookahead).shift(-lookahead)
    atr_pct    = df["atr_pct"] if "atr_pct" in df.columns else pd.Series(0.01, index=df.index)
    threshold  = (0.4 * atr_pct).clip(lower=0.004, upper=0.025)  # 0.4%–2.5%

    labels = pd.Series(0, index=df.index, dtype=int)        # default HOLD
    labels[future_ret >  threshold] = 1                      # BUY
    labels[future_ret < -threshold] = -1                     # SELL
    return labels
