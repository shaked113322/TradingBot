"""
WebSocket streamer — receives real-time 1-min bars from Alpaca and
aggregates them into 5-min bars. Notifies main loop the moment a new
5-min bar is ready so signals fire within seconds of bar close.

Includes exponential backoff on reconnect and auto-restart if thread dies.
"""
import os
import time
import asyncio
import threading
import queue
import pandas as pd
import pytz
from collections import defaultdict, deque
from datetime import datetime, timezone
from dotenv import load_dotenv
from alpaca.data.live import StockDataStream
from logger import log

load_dotenv()

ET = pytz.timezone("America/New_York")


class BotStreamer:
    def __init__(self):
        self._api_key    = os.getenv("ALPACA_API_KEY")
        self._secret_key = os.getenv("ALPACA_SECRET_KEY")
        self._stream: StockDataStream | None = None
        self._minute_bars: dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))
        self._last_5min_ts: dict[str, datetime] = {}
        self._subscribed: set[str] = set()
        self.event_queue: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._running = False
        self._backoff  = 5    # seconds, doubles on each failed reconnect

    # ── Bar handler ────────────────────────────────────────────────────────
    async def _on_bar(self, bar):
        sym = bar.symbol
        self._minute_bars[sym].append({
            "open": float(bar.open), "high": float(bar.high),
            "low":  float(bar.low),  "close": float(bar.close),
            "volume": float(bar.volume), "timestamp": bar.timestamp,
        })
        ts = bar.timestamp
        minute_floor = ts.minute - (ts.minute % 5)
        five_min_ts  = ts.replace(minute=minute_floor, second=0, microsecond=0)
        prev = self._last_5min_ts.get(sym)
        if prev is not None and prev != five_min_ts:
            self._aggregate_to_cache(sym)
            self.event_queue.put(sym)
        self._last_5min_ts[sym] = five_min_ts

    # ── Aggregate 1-min → 5-min ───────────────────────────────────────────
    def _aggregate_to_cache(self, symbol: str):
        from strategy import _cache_5m
        bars = list(self._minute_bars[symbol])
        if not bars:
            return
        df = pd.DataFrame(bars)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp").sort_index()
        df_5m = df.resample("5min").agg({
            "open": "first", "high": "max",
            "low":  "min",   "close": "last", "volume": "sum",
        }).dropna()
        df_5m.index = df_5m.index.tz_convert(ET)
        df_5m.columns = [c.lower() for c in df_5m.columns]
        existing = _cache_5m.get(symbol)
        if existing is not None and not existing.empty:
            combined = pd.concat([existing, df_5m])
            combined = combined[~combined.index.duplicated(keep="last")]
            _cache_5m[symbol] = combined.sort_index()
        else:
            _cache_5m[symbol] = df_5m

    # ── Subscriptions ──────────────────────────────────────────────────────
    def update_subscriptions(self, symbols: list[str]):
        if self._stream is None:
            return
        new     = set(symbols) - self._subscribed
        removed = self._subscribed - set(symbols)
        if new:
            try:
                self._stream.subscribe_bars(self._on_bar, *new)
                log(f"  [STREAM] +{len(new)} subscriptions ({len(symbols)} total)")
            except Exception as e:
                log(f"  [STREAM] Subscribe error: {e}")
        if removed:
            try:
                self._stream.unsubscribe_bars(*removed)
                log(f"  [STREAM] -{len(removed)} unsubscribed")
            except Exception:
                pass
        self._subscribed = set(symbols)

    # ── Background thread with auto-restart + backoff ─────────────────────
    def _run_loop(self):
        """Runs in a daemon thread. Restarts the stream with backoff on failure."""
        while self._running:
            try:
                # Fresh event loop per attempt (required on Windows/py3.13)
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._stream = StockDataStream(self._api_key, self._secret_key)
                # Re-subscribe if we had subscriptions before
                if self._subscribed:
                    self._stream.subscribe_bars(self._on_bar, *self._subscribed)
                log(f"  [STREAM] Connected — streaming {len(self._subscribed)} symbols")
                self._backoff = 5   # reset backoff on successful connection
                self._stream.run()   # blocks until disconnect
            except Exception as e:
                if self._running:
                    log(f"  [STREAM] Disconnected ({type(e).__name__}) — retrying in {self._backoff}s")
            finally:
                # Always release the old connection before reconnecting, so we
                # never hold two sockets open (free IEX allows only ONE).
                try:
                    if self._stream is not None:
                        self._stream.stop()
                except Exception:
                    pass
                self._stream = None
            if self._running:
                time.sleep(self._backoff)
                self._backoff = min(self._backoff * 2, 120)  # cap at 2 min

    def start(self):
        # Guard: never spawn a second connection thread while one is alive.
        if self.is_alive():
            log("  [STREAM] Already running — not starting a second connection")
            return
        self._running = True
        self._thread  = threading.Thread(
            target=self._run_loop, daemon=True, name="alpaca-stream"
        )
        self._thread.start()
        log("  [STREAM] WebSocket started — waiting for bars...")

    def stop(self):
        """Gracefully stop the streamer."""
        self._running = False
        try:
            if self._stream:
                self._stream.stop()
        except Exception:
            pass

    def next_event(self, timeout: float = 1.0) -> str | None:
        try:
            return self.event_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()
