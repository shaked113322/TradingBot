"""
Rule-based regime detector.
Regimes: "opening" | "trending" | "ranging" | "volatile"

Uses SPY bars that are already cached by the strategy module.
VIX is proxied by SPY's own ATR-vs-average (no separate data feed needed).
"""
import pandas as pd
import numpy as np
from logger import log


def detect_regime(spy_df: pd.DataFrame, session_bar: int = 0) -> str:
    """
    spy_df   : 5-min bars for SPY (columns: open/high/low/close/volume)
    session_bar: how many bars have elapsed since 09:30 (0 = first bar)

    Returns one of: "opening", "volatile", "trending", "ranging"
    """
    if spy_df is None or len(spy_df) < 30:
        return "ranging"                    # safe default

    # ── Opening session (first 30 min = 6 bars) ─────────────────────────────
    if session_bar < 6:
        return "opening"

    df = spy_df.copy()
    c  = df["close"]
    h  = df["high"]
    lo = df["low"]

    # ── ATR-based volatility proxy (VIX substitute) ──────────────────────────
    pc  = c.shift(1)
    tr  = pd.concat([h - lo, (h - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(span=14, adjust=False).mean()
    atr_ratio = (atr.iloc[-1] / atr.rolling(50).mean().iloc[-1]
                 if len(atr) >= 50 else 1.0)

    # Threshold: ATR more than 2× its own 50-bar average → volatile
    if atr_ratio > 2.0:
        log(f"  [REGIME] volatile (ATR ratio={atr_ratio:.2f})")
        return "volatile"

    # ── ADX on SPY ───────────────────────────────────────────────────────────
    pdm = h.diff().clip(lower=0)
    ndm = (-lo.diff()).clip(lower=0)
    pdm = pdm.where(pdm > ndm, 0.0)
    ndm = ndm.where(ndm > pdm, 0.0)
    atr14 = tr.ewm(span=14, adjust=False).mean().replace(0, np.nan)
    pdi   = 100 * pdm.ewm(span=14, adjust=False).mean() / atr14
    ndi   = 100 * ndm.ewm(span=14, adjust=False).mean() / atr14
    dx    = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    adx   = dx.ewm(span=14, adjust=False).mean().iloc[-1]

    if adx > 25:
        log(f"  [REGIME] trending (ADX={adx:.1f})")
        return "trending"
    else:
        log(f"  [REGIME] ranging (ADX={adx:.1f})")
        return "ranging"


def bars_since_open(df: pd.DataFrame) -> int:
    """Estimate how many 5-min bars have elapsed since 09:30 today."""
    if df is None or df.empty:
        return 999
    try:
        import pytz
        et = pytz.timezone("America/New_York")
        last = df.index[-1]
        if last.tzinfo is None:
            last = last.tz_localize(et)
        else:
            last = last.tz_convert(et)
        open_time = last.replace(hour=9, minute=30, second=0, microsecond=0)
        delta_min = (last - open_time).total_seconds() / 60
        return max(0, int(delta_min / 5))
    except Exception:
        return 999
