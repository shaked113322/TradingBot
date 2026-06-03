"""
Shared control + state layer between the bot (main.py) and the web dashboard
(dashboard.py). File-based so the two processes stay decoupled.

Files (all JSON, in the project dir):
  bot_state.json   — written by the bot every loop, read by the dashboard
  controls.json    — written by the dashboard, read by the bot (pause, stop overrides)

Also provides optional push alerts (Telegram / Discord / generic webhook) gated
on env vars, plus a rolling decisions feed used by the dashboard's live panel.
Pure stdlib + requests — no pandas (Smart App Control safe).
"""
import os
import json
import time
import threading
from collections import deque

import requests

HERE        = os.path.dirname(os.path.abspath(__file__))
STATE_FILE  = os.path.join(HERE, "bot_state.json")
CONTROL_FILE= os.path.join(HERE, "controls.json")

_lock = threading.Lock()

# ── Rolling decisions feed (bot-side, in-memory; flushed into bot_state.json) ─
_decisions: deque = deque(maxlen=60)
_last_decision: dict = {}     # symbol -> (action, reason), to suppress repeats
_blocked_counts: dict = {}


# ══════════════════════════════════════════════════════════════════════════════
#  CONTROLS  (dashboard writes, bot reads)
# ══════════════════════════════════════════════════════════════════════════════
def read_controls() -> dict:
    try:
        with open(CONTROL_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"paused": False, "stop_overrides": {}}


def write_controls(d: dict):
    with _lock:
        tmp = CONTROL_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f)
        os.replace(tmp, CONTROL_FILE)


def is_paused() -> bool:
    return bool(read_controls().get("paused", False))


def set_paused(on: bool):
    d = read_controls(); d["paused"] = bool(on); d["ts"] = time.time()
    write_controls(d)


def get_stop_override(symbol: str):
    return read_controls().get("stop_overrides", {}).get(symbol)


def set_stop_override(symbol: str, price: float):
    d = read_controls(); d.setdefault("stop_overrides", {})[symbol] = float(price)
    write_controls(d)


def clear_stop_override(symbol: str):
    d = read_controls()
    d.get("stop_overrides", {}).pop(symbol, None)
    write_controls(d)


# ══════════════════════════════════════════════════════════════════════════════
#  STATE  (bot writes, dashboard reads)
# ══════════════════════════════════════════════════════════════════════════════
def record_decision(symbol: str, action: str, reason: str):
    """
    Log a decision for the live feed — but only when it CHANGES for a symbol.
    The bot re-evaluates every symbol each scan cycle; without this guard the
    feed fills with the same 'SNPS SKIP' line over and over.
    """
    key = (action, reason)
    if _last_decision.get(symbol) == key:
        return                      # unchanged since last cycle — don't repeat
    _last_decision[symbol] = key
    _decisions.append({
        "t": time.strftime("%H:%M:%S"),
        "symbol": symbol, "action": action, "reason": reason,
    })


def bump_blocked(reason: str):
    _blocked_counts[reason] = _blocked_counts.get(reason, 0) + 1


def reset_blocked():
    _blocked_counts.clear()


def write_state(**fields):
    """Write bot_state.json. Caller passes regime/scan/session/etc. as kwargs."""
    data = dict(fields)
    data["ts"] = time.time()
    data["decisions"] = list(_decisions)[-30:][::-1]
    data["blocked"] = dict(_blocked_counts)
    try:
        tmp = STATE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, STATE_FILE)
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════════════════
#  ALERTS  (push to Telegram / Discord / webhook if configured via env)
# ══════════════════════════════════════════════════════════════════════════════
def send_alert(msg: str):
    """Best-effort push notification. No-op if nothing configured."""
    # Telegram
    tok = os.getenv("TELEGRAM_BOT_TOKEN"); chat = os.getenv("TELEGRAM_CHAT_ID")
    if tok and chat:
        try:
            requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          json={"chat_id": chat, "text": msg}, timeout=6)
        except Exception:
            pass
    # Discord webhook
    dwh = os.getenv("DISCORD_WEBHOOK")
    if dwh:
        try:
            requests.post(dwh, json={"content": msg}, timeout=6)
        except Exception:
            pass
    # Generic webhook
    gwh = os.getenv("ALERT_WEBHOOK")
    if gwh:
        try:
            requests.post(gwh, json={"text": msg}, timeout=6)
        except Exception:
            pass
