from datetime import datetime
from config import (
    CAPITAL, POSITION_SIZE_PCT, MAX_POSITIONS,
    MAX_SHORT_POSITIONS, MAX_LONG_POSITIONS,
    STOP_LOSS_PCT, PROFIT_TARGET_PCT,
    EXT_STOP_LOSS_PCT, EXT_PROFIT_TARGET_PCT,
    DAILY_LOSS_LIMIT_PCT, TRAIL_ATR_MULT
)
from logger import log

# Payoff flipped: cut losers fast, let winners run.
# Previously avg loss was 2x avg win (stop 2xATR, scale-out at 3xATR) → negative
# expectancy. Now: tight initial stop, far first scale-out, trailing stop rides.
ATR_STOP_MULT    = 1.2   # tight stop — cut losers fast (was 2.0)
ATR_TARGET1_MULT = 5.0   # only take 50% off after a big move (was 3.0)
ATR_TARGET2_MULT = 10.0  # let the rest run far (was 6.0)
BREAKEVEN_PCT    = 0.01  # move stop to entry once up 1% (locks in no-loss early)


class RiskManager:
    def __init__(self):
        self.starting_capital = CAPITAL
        self.daily_pnl = 0.0
        self.open_positions: dict[str, dict] = {}

    def short_count(self) -> int:
        return sum(1 for p in self.open_positions.values() if p["side"] == "short")

    def long_count(self) -> int:
        return sum(1 for p in self.open_positions.values() if p["side"] == "long")

    def can_open_position(self, portfolio_value: float = None, side: str = "long") -> tuple[bool, str]:
        if len(self.open_positions) >= MAX_POSITIONS:
            return False, f"max positions ({MAX_POSITIONS}) reached"
        if side == "short" and self.short_count() >= MAX_SHORT_POSITIONS:
            return False, f"max shorts ({MAX_SHORT_POSITIONS}) reached"
        if side == "long" and self.long_count() >= MAX_LONG_POSITIONS:
            return False, f"max longs ({MAX_LONG_POSITIONS}) reached"
        capital = portfolio_value or self.starting_capital
        if self.daily_pnl <= -(capital * DAILY_LOSS_LIMIT_PCT):
            return False, "daily loss limit hit"
        return True, "ok"

    def position_size(self, portfolio_value: float) -> float:
        """5% of current portfolio value, rounded to 2 decimals."""
        return round(portfolio_value * POSITION_SIZE_PCT, 2)

    def record_open(self, symbol: str, entry_price: float, notional: float,
                    extended: bool = False, atr: float = None, side: str = "long"):
        if atr and atr > 0:
            if side == "long":
                stop    = round(entry_price - atr * ATR_STOP_MULT, 4)
                target1 = round(entry_price + atr * ATR_TARGET1_MULT, 4)
                target2 = round(entry_price + atr * ATR_TARGET2_MULT, 4)
            else:
                stop    = round(entry_price + atr * ATR_STOP_MULT, 4)
                target1 = round(entry_price - atr * ATR_TARGET1_MULT, 4)
                target2 = round(entry_price - atr * ATR_TARGET2_MULT, 4)
            stop_type = f"ATR({atr:.2f})"
        else:
            sl_pct  = EXT_STOP_LOSS_PCT if extended else STOP_LOSS_PCT
            pt_pct  = EXT_PROFIT_TARGET_PCT if extended else PROFIT_TARGET_PCT
            if side == "long":
                stop    = round(entry_price * (1 - sl_pct), 4)
                target1 = round(entry_price * (1 + pt_pct), 4)
                target2 = round(entry_price * (1 + pt_pct * 2), 4)
            else:
                stop    = round(entry_price * (1 + sl_pct), 4)
                target1 = round(entry_price * (1 - pt_pct), 4)
                target2 = round(entry_price * (1 - pt_pct * 2), 4)
            stop_type = "fixed%"

        self.open_positions[symbol] = {
            "side":          side,
            "entry_price":   entry_price,
            "notional":      notional,
            "stop":          stop,
            "target1":       target1,   # scale out 50% here
            "target2":       target2,   # exit rest here
            "scaled_out":    False,     # True after first scale-out
            "breakeven_set": False,     # True after stop moved to entry
            "highest":       entry_price,
            "lowest":        entry_price,
            "atr":           atr or 0,
            "stop_type":     stop_type,
            "opened_at":     datetime.now(),  # for max hold time checks
        }
        log(f"    [{symbol}] {side.upper()} opened | stop=${stop:.2f} | T1=${target1:.2f} | T2=${target2:.2f} | {stop_type}")

    def update_trailing_stop(self, symbol: str, current_price: float):
        if symbol not in self.open_positions:
            return
        pos   = self.open_positions[symbol]
        entry = pos["entry_price"]
        atr   = pos["atr"]

        # Break-even: once up 1%, move stop to entry
        if not pos["breakeven_set"]:
            if pos["side"] == "long" and current_price >= entry * (1 + BREAKEVEN_PCT):
                if pos["stop"] < entry:
                    log(f"    [{symbol}] Break-even activated — stop moved to entry ${entry:.2f}")
                    pos["stop"] = entry
                    pos["breakeven_set"] = True
            elif pos["side"] == "short" and current_price <= entry * (1 - BREAKEVEN_PCT):
                if pos["stop"] > entry:
                    log(f"    [{symbol}] Break-even activated — stop moved to entry ${entry:.2f}")
                    pos["stop"] = entry
                    pos["breakeven_set"] = True

        # Trailing stop
        if atr <= 0:
            return
        trail_dist = atr * TRAIL_ATR_MULT

        if pos["side"] == "long":
            if current_price > pos["highest"]:
                pos["highest"] = current_price
                new_stop = round(pos["highest"] - trail_dist, 4)
                if new_stop > pos["stop"]:
                    log(f"    [{symbol}] Trailing stop: ${pos['stop']:.2f} → ${new_stop:.2f}")
                    pos["stop"] = new_stop
        else:
            if current_price < pos["lowest"]:
                pos["lowest"] = current_price
                new_stop = round(pos["lowest"] + trail_dist, 4)
                if new_stop < pos["stop"]:
                    log(f"    [{symbol}] Trailing stop: ${pos['stop']:.2f} → ${new_stop:.2f}")
                    pos["stop"] = new_stop

    def record_scale_out(self, symbol: str, exit_price: float) -> float:
        """Sell 50% of position, keep rest running to target2."""
        if symbol not in self.open_positions:
            return 0.0
        pos = self.open_positions[symbol]
        half_notional = pos["notional"] / 2
        shares = half_notional / pos["entry_price"]
        if pos["side"] == "long":
            pnl = (exit_price - pos["entry_price"]) * shares
        else:
            pnl = (pos["entry_price"] - exit_price) * shares
        pos["notional"]   = half_notional
        pos["scaled_out"] = True
        # Move stop to break-even after scaling out
        pos["stop"] = pos["entry_price"]
        pos["breakeven_set"] = True
        self.daily_pnl += pnl
        log(f"    [{symbol}] Scaled out 50% | P&L: ${pnl:+.2f} | Stop moved to entry ${pos['entry_price']:.2f}")
        return pnl

    def record_close(self, symbol: str, exit_price: float) -> float:
        if symbol not in self.open_positions:
            return 0.0
        pos = self.open_positions.pop(symbol)
        shares = pos["notional"] / pos["entry_price"]
        if pos["side"] == "long":
            pnl = (exit_price - pos["entry_price"]) * shares
        else:
            pnl = (pos["entry_price"] - exit_price) * shares
        self.daily_pnl += pnl
        return pnl

    def check_exits(self, symbol: str, current_price: float) -> str:
        """Returns 'stop', 'scale_out', 'target', or 'hold'."""
        if symbol not in self.open_positions:
            return "hold"

        self.update_trailing_stop(symbol, current_price)
        pos = self.open_positions[symbol]

        if pos["side"] == "long":
            if current_price <= pos["stop"]:
                return "stop"
            if not pos["scaled_out"] and current_price >= pos["target1"]:
                return "scale_out"
            if pos["scaled_out"] and current_price >= pos["target2"]:
                return "target"
        else:
            if current_price >= pos["stop"]:
                return "stop"
            if not pos["scaled_out"] and current_price <= pos["target1"]:
                return "scale_out"
            if pos["scaled_out"] and current_price <= pos["target2"]:
                return "target"
        return "hold"

    def reset_daily(self):
        self.daily_pnl = 0.0
