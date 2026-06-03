"""
Tier-1 fast scanner — uses Alpaca snapshots to rank all stocks by activity
and return the top N worth doing a full analysis on.
"""
import os
from dotenv import load_dotenv
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockSnapshotRequest
from logger import log

load_dotenv()

data_client = StockHistoricalDataClient(
    os.getenv("ALPACA_API_KEY"),
    os.getenv("ALPACA_SECRET_KEY")
)


def get_top_stocks(symbols: list[str], top_n: int = 30) -> list[str]:
    """
    Fetch snapshots for all symbols in ONE call and rank them.

    SCANNER_MODE = "trend"    : favor liquid stocks trending UP (above VWAP, modest
                                gain), penalize already-extended pops and down names.
    SCANNER_MODE = "momentum" : original rel_vol * |price move| (chases any mover).

    Returns the top_n symbols to deep-scan.
    """
    from config import SCANNER_MODE, SCANNER_MAX_GAIN
    log(f"  [SCANNER] Getting snapshots for {len(symbols)} stocks (mode={SCANNER_MODE})...")
    try:
        req = StockSnapshotRequest(symbol_or_symbols=symbols)
        snapshots = data_client.get_stock_snapshot(req)
    except Exception as e:
        log(f"  [SCANNER] Snapshot error: {e} — returning full list")
        return symbols[:top_n]

    scores = []
    for sym, snap in snapshots.items():
        try:
            daily    = getattr(snap, "daily_bar", None)
            prev     = getattr(snap, "prev_daily_bar", None)
            minute   = getattr(snap, "minute_bar", None)
            latest_t = getattr(snap, "latest_trade", None)
            latest_q = getattr(snap, "latest_quote", None)

            price = None
            if latest_t and hasattr(latest_t, "price"):
                price = float(latest_t.price)
            elif latest_q and hasattr(latest_q, "ask_price"):
                price = float(latest_q.ask_price)
            elif daily and hasattr(daily, "close"):
                price = float(daily.close)
            elif minute and hasattr(minute, "close"):
                price = float(minute.close)
            if price is None or price <= 0:
                continue

            today_vol = float(daily.volume) if daily and hasattr(daily, "volume") else 0
            prev_vol  = float(prev.volume)  if prev  and hasattr(prev,  "volume") else today_vol
            open_px   = float(daily.open)   if daily and hasattr(daily, "open")   else price
            vwap      = float(getattr(daily, "vwap", 0) or 0) if daily else 0
            if today_vol <= 0 or open_px <= 0:
                continue

            rel_vol = today_vol / prev_vol if prev_vol > 0 else 1.0
            gain    = (price - open_px) / open_px          # signed intraday move

            if SCANNER_MODE == "momentum":
                score = rel_vol * (1 + abs(gain) * 20)
            else:
                # ── trend mode ──────────────────────────────────────────────
                # Reward upward movement (capped so we don't chase), penalize
                # downward names and already-extended pops; bonus if above VWAP.
                if gain >= 0:
                    mom = min(gain, 0.05) * 15 - max(0.0, gain - SCANNER_MAX_GAIN) * 12
                else:
                    mom = gain * 10                         # downward → push down
                vwap_bonus = 0.25 if (vwap and price > vwap) else (-0.15 if vwap else 0.0)
                score = rel_vol * max(0.05, 1 + mom + vwap_bonus)
            scores.append((sym, score, rel_vol, gain * 100,
                           ">vwap" if (vwap and price > vwap) else ("<vwap" if vwap else "-")))
        except Exception:
            continue

    if not scores:
        log("  [SCANNER] No scores computed — returning full list")
        return symbols[:top_n]

    scores.sort(key=lambda x: x[1], reverse=True)
    top = scores[:top_n]

    log(f"  [SCANNER] Top {top_n} ({SCANNER_MODE}) selected:")
    for sym, score, rvol, pchg, vw in top[:10]:
        log(f"    {sym:<6} score={score:.2f} rel_vol={rvol:.1f}x move={pchg:+.2f}% {vw}")
    if len(top) > 10:
        log(f"    ...and {len(top) - 10} more")

    return [s[0] for s in top]
