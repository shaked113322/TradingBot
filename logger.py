import os
import sys
from datetime import datetime
from collections import deque

# Make console output unicode-safe. Windows consoles (e.g. Hebrew cp1255) can't
# encode glyphs like ▲ ▼ → ═, which would crash the bot mid-loop. Reconfigure to
# UTF-8 with replacement so a stray symbol never raises UnicodeEncodeError.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def _safe_print(text: str):
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("ascii", "replace").decode("ascii"))

LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

# Recent activity lines shown in the dashboard
_activity: deque = deque(maxlen=12)
# Last signals per symbol: symbol -> (signal, reason)
_last_signals: dict = {}
# Dashboard redraw throttle
_last_draw = 0.0
DRAW_EVERY = 4.0       # seconds
_dashboard_active = False  # only clear screen once dashboard is ready


def _write_to_file(message: str):
    date_str = datetime.now().strftime("%Y-%m-%d")
    with open(os.path.join(LOG_DIR, f"{date_str}.log"), "a", encoding="utf-8") as f:
        f.write(message + "\n")


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def log(message: str):
    """Verbose debug — shown in dashboard activity feed."""
    _activity.append(f"{_ts()} {message}")
    if not _dashboard_active:
        _safe_print(f"[{_ts()}] {message}")


def log_important(message: str):
    """Trades and errors — always visible + log file."""
    full = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _activity.append(f"{_ts()} *** {message}")
    _write_to_file(f"[{full}] {message}")
    if not _dashboard_active:
        _safe_print(f"[{full}] {message}")


def log_trade(action: str, symbol: str, notional: float, price: float,
              pnl: float = None, reason: str = ""):
    parts = [f"TRADE {action} {symbol} ${notional:.0f} @ ${price:.2f}"]
    if pnl is not None:
        parts.append(f"P&L {pnl:+.2f}")
    if reason:
        parts.append(reason)
    log_important("  ".join(parts))


def record_signal(symbol: str, signal: str, reason: str):
    """Called from main loop to track what each stock's latest signal is."""
    _last_signals[symbol] = (signal, reason)


def update_dashboard(scan_num: int, t: str, session: str, risk,
                     scan_trades: list, signals_found: dict,
                     portfolio_value: float = None):
    import time as _time
    global _last_draw, _dashboard_active
    now_ts = _time.time()
    if now_ts - _last_draw < DRAW_EVERY:
        return
    _last_draw = now_ts
    _dashboard_active = True

    G = "\033[32m"; R = "\033[31m"; C = "\033[36m"; Y = "\033[33m"; W = "\033[0m"

    def col(v):
        return G if v >= 0 else R

    def fmt(v):
        return f"{col(v)}{'+' if v>=0 else ''}{v:.2f}{W}"

    pnl     = risk.daily_pnl
    pnl_pct = pnl / risk.starting_capital * 100
    eq      = f"${portfolio_value:,.2f}" if portfolio_value else "—"
    longs   = {s: p for s, p in risk.open_positions.items() if p["side"] == "long"}
    shorts  = {s: p for s, p in risk.open_positions.items() if p["side"] == "short"}

    from strategy import _cache_5m
    try:
        from crypto_strategy import _cache_5m as _crypto_cache_5m
    except Exception:
        _crypto_cache_5m = {}

    def cur_price(sym, pos):
        # Check crypto cache first for crypto symbols, then stock cache
        for cache in [_crypto_cache_5m, _cache_5m]:
            df = cache.get(sym)
            if df is not None and not df.empty:
                return float(df["close"].iloc[-1])
        return pos["entry_price"]

    def live(pos, sym):
        cp = cur_price(sym, pos)
        shares = pos["notional"] / pos["entry_price"]
        return (cp - pos["entry_price"]) * shares if pos["side"] == "long" \
               else (pos["entry_price"] - cp) * shares

    W54 = "═" * 54
    out = []
    out.append(f"╔{W54}╗")
    out.append(f"║  {C}LIVE DASHBOARD{W}  {_ts()} [{session}]  scan #{scan_num}   ")
    out.append(f"╠{'─'*54}╣")
    out.append(f"║  Daily P&L: {fmt(pnl)}  ({fmt(pnl_pct)}%)   Equity: {eq}")

    # Recent trades
    if scan_trades:
        out.append(f"╠{'─'*54}╣")
        out.append("║  Recent trades:")
        for tr in scan_trades[-5:]:
            p = f"  P&L {fmt(tr['pnl'])}" if tr.get("pnl") is not None else ""
            out.append(f"║    {tr['action']:<10} {tr['symbol']:<6} @ ${tr['price']:.2f}{p}")

    # LONG positions
    if longs:
        total = sum(live(p, s) for s, p in longs.items())
        out.append(f"╠{'─'*54}╣")
        out.append(f"║  {G}LONG{W} ({len(longs)})  total: {fmt(total)}")
        for sym, pos in longs.items():
            cp  = cur_price(sym, pos)
            pl  = live(pos, sym)
            pct = (cp - pos["entry_price"]) / pos["entry_price"] * 100
            out.append(f"║  {sym:<6} ${cp:.2f}  entry=${pos['entry_price']:.2f}  "
                       f"({col(pct)}{'+' if pct>=0 else ''}{pct:.2f}%{W})  {fmt(pl)}")
            out.append(f"║         stop=${pos['stop']:.2f}  T1=${pos['target1']:.2f}  T2=${pos['target2']:.2f}")

    # SHORT positions
    if shorts:
        total = sum(live(p, s) for s, p in shorts.items())
        out.append(f"╠{'─'*54}╣")
        out.append(f"║  {R}SHORT{W} ({len(shorts)})  total: {fmt(total)}")
        for sym, pos in shorts.items():
            cp  = cur_price(sym, pos)
            pl  = live(pos, sym)
            pct = (pos["entry_price"] - cp) / pos["entry_price"] * 100
            out.append(f"║  {sym:<6} ${cp:.2f}  entry=${pos['entry_price']:.2f}  "
                       f"({col(pct)}{'+' if pct>=0 else ''}{pct:.2f}%{W})  {fmt(pl)}")
            out.append(f"║         stop=${pos['stop']:.2f}  T1=${pos['target1']:.2f}  T2=${pos['target2']:.2f}")

    if not longs and not shorts:
        out.append(f"╠{'─'*54}╣")
        out.append("║  No open positions")

    # Signal status — what's each stock showing
    buys   = [(s, r) for s, (sig, r) in _last_signals.items() if sig == "buy"]
    shts   = [(s, r) for s, (sig, r) in _last_signals.items() if sig == "short"]
    if buys or shts:
        out.append(f"╠{'─'*54}╣")
        out.append("║  Active signals:")
        for sym, r in (buys + shts)[:6]:
            tag = f"{G}BUY{W}" if (sym, r) in buys else f"{R}SHORT{W}"
            out.append(f"║    {tag} {sym:<6} {r[:38]}")

    # Activity log
    out.append(f"╠{'─'*54}╣")
    out.append("║  Activity:")
    for line in list(_activity)[-6:]:
        out.append(f"║  {line[:52]}")

    out.append(f"╚{W54}╝")

    text = "\n".join(out) + "\n"
    os.system("cls" if os.name == "nt" else "clear")
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        sys.stdout.write(text.encode("ascii", "replace").decode("ascii"))
    sys.stdout.flush()

    if scan_trades:
        clean = text
        for c in [G, R, C, Y, W]:
            clean = clean.replace(c, "")
        _write_to_file(clean)


def log_scan_summary(scan_num, t, session, risk, scan_trades, signals_found):
    update_dashboard(scan_num, t, session, risk, scan_trades, signals_found)


def daily_summary(risk) -> str:
    lines = [
        "", "=" * 56, "  END OF DAY SUMMARY",
        f"  Daily P&L : ${risk.daily_pnl:+.2f}",
        f"  Return    : {risk.daily_pnl / risk.starting_capital * 100:+.3f}%",
        f"  Positions : {list(risk.open_positions.keys()) or 'none'}",
        "=" * 56, "",
    ]
    summary = "\n".join(lines)
    os.system("cls" if os.name == "nt" else "clear")
    _safe_print(summary)
    _write_to_file(summary)
    return summary
