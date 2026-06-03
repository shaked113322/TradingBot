"""
backtest.py — replay historical 5m bars through the LIVE strategy + risk logic
and measure expectancy, win rate, payoff ratio.

This imports the real strategy.get_signal and risk.RiskManager, so the numbers
reflect the actual bot — not a simplified clone. Use it to find a parameter set
with positive expectancy BEFORE trusting it live.

Usage:
    py backtest.py                      # default: watchlist, ~25 trading days
    py backtest.py --days 40 --symbols AAPL,MSFT,NVDA
    py backtest.py --stop 1.0 --t1 2.0 --t2 4.0 --trail 1.0   # override risk params

It does NOT place any orders. Read-only historical data only.
"""
import argparse
import sys
from datetime import datetime, timedelta
from collections import defaultdict

import pandas as pd
from dotenv import load_dotenv
load_dotenv()

import config
import strategy
import risk

# Silence the per-bar logger noise (thousands of calls) for speed.
strategy.log = lambda *a, **k: None
risk.log = lambda *a, **k: None

# Robust replacement for compute_indicators — the live version uses
# df.groupby("date").apply(...) for VWAP, which raises on single-day trailing
# slices in some pandas versions. Math is identical (session-cumulative VWAP).
import numpy as _np


def _compute_indicators(df):
    s = strategy
    df = df.copy()
    df["ema_fast"] = df["close"].ewm(span=s.EMA_FAST, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=s.EMA_SLOW, adjust=False).mean()
    df["date"] = df.index.date
    df["cum_vol"] = df.groupby("date")["volume"].cumsum()
    df["_pv"] = df["close"] * df["volume"]
    df["cum_pv"] = df.groupby("date")["_pv"].cumsum()
    df["vwap"] = df["cum_pv"] / df["cum_vol"]
    delta = df["close"].diff()
    gain = delta.clip(lower=0); loss = -delta.clip(upper=0)
    ag = gain.ewm(span=s.RSI_PERIOD, adjust=False).mean()
    al = loss.ewm(span=s.RSI_PERIOD, adjust=False).mean()
    rs = ag / al.replace(0, _np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    ef = df["close"].ewm(span=s.MACD_FAST, adjust=False).mean()
    es = df["close"].ewm(span=s.MACD_SLOW, adjust=False).mean()
    df["macd"] = ef - es
    df["macd_signal"] = df["macd"].ewm(span=s.MACD_SIGNAL, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["bb_mid"] = df["close"].rolling(s.BB_PERIOD).mean()
    bbs = df["close"].rolling(s.BB_PERIOD).std()
    df["bb_upper"] = df["bb_mid"] + s.BB_STD * bbs
    df["bb_lower"] = df["bb_mid"] - s.BB_STD * bbs
    df["vol_avg"] = df["volume"].rolling(20).mean()
    df["prev_close"] = df["close"].shift(1)
    df["tr"] = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["prev_close"]).abs(),
        (df["low"] - df["prev_close"]).abs()], axis=1).max(axis=1)
    df["atr"] = df["tr"].ewm(span=s.ATR_PERIOD, adjust=False).mean()
    return df


strategy.compute_indicators = _compute_indicators


def _get_market_regime():
    spy = strategy._cache_5m.get("SPY")
    if spy is None or len(spy) < 30:
        return "neutral"
    spy = spy.copy()
    spy["ema9"] = spy["close"].ewm(span=9, adjust=False).mean()
    spy["ema21"] = spy["close"].ewm(span=21, adjust=False).mean()
    spy["date"] = spy.index.date
    spy["cum_vol"] = spy.groupby("date")["volume"].cumsum()
    spy["_pv"] = spy["close"] * spy["volume"]
    spy["cum_pv"] = spy.groupby("date")["_pv"].cumsum()
    spy["vwap"] = spy["cum_pv"] / spy["cum_vol"]
    lat = spy.iloc[-1]
    price = float(lat["close"]); e9 = float(lat["ema9"]); e21 = float(lat["ema21"]); vw = float(lat["vwap"])
    if e9 > e21 and price > vw:
        return "bull"
    if e9 < e21 and price < vw:
        return "bear"
    return "neutral"


strategy.get_market_regime = _get_market_regime

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
import os

_client = StockHistoricalDataClient(
    os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY"))

TF_5M = TimeFrame(5, TimeFrameUnit.Minute)
WINDOW = 160          # trailing bars handed to get_signal (covers EWM warmup + S/R lookback=60)
RTH_START = (13, 30)  # 09:30 ET in UTC (bars are UTC); good enough for a daily-no-overnight sim
RTH_END   = (20, 0)   # 16:00 ET in UTC


_DISK_CACHE = "_bt_bars.pkl"
_mem_cache = None


def fetch_cached(symbol, start, end, days):
    """Disk-cached fetch so parameter sweeps don't re-hit the API."""
    global _mem_cache
    import pickle, os
    if _mem_cache is None:
        if os.path.exists(_DISK_CACHE):
            try:
                _mem_cache = pickle.load(open(_DISK_CACHE, "rb"))
            except Exception:
                _mem_cache = {}
        else:
            _mem_cache = {}
    key = f"{symbol}|{days}"
    if key in _mem_cache:
        return _mem_cache[key]
    df = fetch(symbol, start, end)
    _mem_cache[key] = df
    pickle.dump(_mem_cache, open(_DISK_CACHE, "wb"))
    return df


def fetch(symbol, start, end):
    try:
        req = StockBarsRequest(symbol_or_symbols=symbol, timeframe=TF_5M,
                               start=start, end=end, feed="iex")
        bars = _client.get_stock_bars(req)
        df = bars.df
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol, level="symbol")
        df = df[["open", "high", "low", "close", "volume"]].copy()
        df.index = pd.to_datetime(df.index)
        return df
    except Exception as e:
        print(f"  fetch fail {symbol}: {e}")
        return pd.DataFrame()


def in_rth(ts):
    h, m = ts.hour, ts.minute
    after_open = (h, m) >= RTH_START
    before_close = (h, m) <= RTH_END
    return after_open and before_close


def run(symbols, days, overrides):
    # apply risk-parameter overrides
    for k, v in overrides.items():
        setattr(risk, k, v)

    end = datetime.utcnow()
    start = end - timedelta(days=days + 5)
    print(f"Fetching {len(symbols)} symbols, {days}d of 5m bars (feed=iex)...")

    data = {}
    for s in symbols + ["SPY"]:
        df = fetch_cached(s, start, end, days)
        if not df.empty and len(df) > WINDOW:
            data[s] = df
    if "SPY" not in data:
        print("No SPY data — regime filter will be neutral.")
    syms = [s for s in symbols if s in data]
    print(f"Got data for {len(syms)} symbols.\n")

    spy = data.get("SPY")
    # master timeline = union of all timestamps (use SPY's, or first symbol's)
    base = spy if spy is not None else data[syms[0]]
    timeline = [t for t in base.index if in_rth(t)]

    rm = risk.RiskManager()
    trades = []          # closed trades: {sym, side, entry, exit, pnl_pct, pnl, reason, bars_held}
    equity = config.CAPITAL
    open_meta = {}       # symbol -> {entry_ts, entry_idx}

    # pre-index each df for fast slicing
    idx_cache = {s: data[s].index for s in data}

    def slice_to(s, ts):
        idx = idx_cache[s]
        pos = idx.searchsorted(ts, side="right")  # bars strictly up to & incl ts
        lo = max(0, pos - WINDOW)
        return data[s].iloc[lo:pos]

    prev_day = None
    for ti, ts in enumerate(timeline):
        day = ts.date()

        # ---- end-of-day flatten (no overnight) ----
        if prev_day is not None and day != prev_day:
            for s in list(rm.open_positions.keys()):
                # close at last known close on prev day
                df = data[s]
                sub = df[df.index.date == prev_day]
                if sub.empty:
                    px = rm.open_positions[s]["entry_price"]
                else:
                    px = float(sub["close"].iloc[-1])
                _close(rm, trades, open_meta, s, px, "EOD", ti)
        prev_day = day

        # ---- set SPY cache for regime ----
        if spy is not None:
            strategy._cache_5m["SPY"] = slice_to("SPY", ts)

        # ---- manage open positions (intrabar high/low) ----
        for s in list(rm.open_positions.keys()):
            df = data.get(s)
            if df is None or ts not in df.index:
                continue
            bar = df.loc[ts]
            hi, lo, cl = float(bar["high"]), float(bar["low"]), float(bar["close"])
            pos = rm.open_positions[s]
            # update trailing using the extreme in our favor, then test stop/target on extremes
            if pos["side"] == "long":
                rm.update_trailing_stop(s, hi)
                pos = rm.open_positions[s]
                if lo <= pos["stop"]:
                    exitp = min(float(bar["open"]), pos["stop"])
                    _close(rm, trades, open_meta, s, exitp, "stop", ti)
                    continue
                if not pos["scaled_out"] and hi >= pos["target1"]:
                    rm.record_scale_out(s, pos["target1"])
                    continue
                if pos["scaled_out"] and hi >= pos["target2"]:
                    _close(rm, trades, open_meta, s, pos["target2"], "target", ti)
                    continue
            else:
                rm.update_trailing_stop(s, lo)
                pos = rm.open_positions[s]
                if hi >= pos["stop"]:
                    exitp = max(float(bar["open"]), pos["stop"])
                    _close(rm, trades, open_meta, s, exitp, "stop", ti)
                    continue
                if not pos["scaled_out"] and lo <= pos["target1"]:
                    rm.record_scale_out(s, pos["target1"])
                    continue
                if pos["scaled_out"] and lo <= pos["target2"]:
                    _close(rm, trades, open_meta, s, pos["target2"], "target", ti)
                    continue

        # ---- look for new entries ----
        for s in syms:
            if s in rm.open_positions:
                continue
            df = data.get(s)
            if df is None or ts not in df.index:
                continue
            sub = slice_to(s, ts)
            if len(sub) < WINDOW // 2:
                continue
            strategy._cache_5m[s] = sub
            strategy._cache_15m[s] = sub.resample("15min").agg(
                {"open": "first", "high": "max", "low": "min",
                 "close": "last", "volume": "sum"}).dropna()
            sig = strategy.get_signal(s)
            action = sig.get("signal")
            if action == "sell":
                action = "short" if config.ENABLE_SHORTING else None
            if action not in ("buy", "short"):
                continue
            side = "long" if action == "buy" else "short"
            ok, _ = rm.can_open_position(equity, side)
            if not ok:
                continue
            # enter at NEXT bar's open (no lookahead). find next ts for this symbol.
            npos = df.index.searchsorted(ts, side="right")
            if npos >= len(df.index):
                continue
            entry_px = float(df.iloc[npos]["open"])
            notional = rm.position_size(equity)
            rm.record_open(s, entry_px, notional, atr=sig.get("atr"), side=side)
            open_meta[s] = {"entry_ts": ts, "reason": sig.get("reason", ""), "entry_idx": ti}

    # close anything still open at the very end
    for s in list(rm.open_positions.keys()):
        df = data[s]
        _close(rm, trades, open_meta, s, float(df["close"].iloc[-1]), "EOD", len(timeline))

    report(trades, days, overrides)
    return trades


def _close(rm, trades, open_meta, symbol, exit_px, reason, ti):
    pos = rm.open_positions.get(symbol)
    if not pos:
        return
    entry = pos["entry_price"]
    side = pos["side"]
    pnl = rm.record_close(symbol, exit_px)
    pnl_pct = (exit_px - entry) / entry if side == "long" else (entry - exit_px) / entry
    meta = open_meta.pop(symbol, {})
    trades.append({
        "sym": symbol, "side": side, "entry": entry, "exit": exit_px,
        "pnl": pnl, "pnl_pct": pnl_pct * 100, "reason": reason,
        "bars_held": ti - meta.get("entry_idx", ti),
        "sig": meta.get("reason", ""),
    })


def report(trades, days, overrides):
    print("=" * 64)
    print(f"  BACKTEST RESULT  ({days}d, params={overrides or 'live defaults'})")
    print("=" * 64)
    if not trades:
        print("  No trades generated.")
        return
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    n = len(trades)
    aw = sum(t["pnl"] for t in wins) / max(1, len(wins))
    al = abs(sum(t["pnl"] for t in losses) / max(1, len(losses)))
    tot = sum(t["pnl"] for t in trades)
    wr = 100 * len(wins) / n
    payoff = aw / al if al else float("inf")
    exp = tot / n
    print(f"  trades         : {n}")
    print(f"  win rate       : {wr:.1f}%   ({len(wins)}W / {len(losses)}L)")
    print(f"  avg win        : +${aw:.2f}")
    print(f"  avg loss       : -${al:.2f}")
    print(f"  payoff ratio   : {payoff:.2f}   (need > {(100-wr)/wr:.2f} to break even)")
    print(f"  expectancy     : ${exp:+.2f} / trade")
    print(f"  TOTAL P&L      : ${tot:+.2f}  ({tot/config.CAPITAL*100:+.2f}% of capital)")
    # by side
    for sd in ("long", "short"):
        g = [t for t in trades if t["side"] == sd]
        if g:
            w = [t for t in g if t["pnl"] > 0]
            print(f"    {sd:5}: n={len(g):3}  wr={100*len(w)/len(g):4.1f}%  "
                  f"pnl=${sum(t['pnl'] for t in g):+9.2f}")
    # by exit reason
    print("  exits:")
    by = defaultdict(lambda: [0, 0.0])
    for t in trades:
        by[t["reason"]][0] += 1
        by[t["reason"]][1] += t["pnl"]
    for r, (c, p) in sorted(by.items(), key=lambda x: x[1][1]):
        print(f"    {r:10} n={c:3}  pnl=${p:+9.2f}")
    avg_hold = sum(t["bars_held"] for t in trades) / n
    print(f"  avg hold       : {avg_hold:.1f} bars ({avg_hold*5:.0f} min)")
    print("=" * 64)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=25)
    ap.add_argument("--symbols", type=str, default="")
    ap.add_argument("--stop", type=float)
    ap.add_argument("--t1", type=float)
    ap.add_argument("--t2", type=float)
    ap.add_argument("--trail", type=float)
    a = ap.parse_args()

    if a.symbols:
        syms = [s.strip().upper() for s in a.symbols.split(",") if s.strip()]
    else:
        syms = list(config.WATCHLIST)

    ov = {}
    if a.stop is not None:  ov["ATR_STOP_MULT"] = a.stop
    if a.t1 is not None:    ov["ATR_TARGET1_MULT"] = a.t1
    if a.t2 is not None:    ov["ATR_TARGET2_MULT"] = a.t2
    if a.trail is not None: risk.TRAIL_ATR_MULT = a.trail  # risk binds it module-global

    run(syms, a.days, ov)
