"""Parameter sweep — reuses cached bars from backtest.py to find a positive config."""
import sys, io, contextlib
import config, risk, backtest

SYMBOLS = ["NVDA", "AAPL", "MSFT", "AMD", "TSLA", "AVGO"]
DAYS = 12
backtest.WINDOW = 100  # smaller trailing slice = much faster compute per bar


def one(label, stop, t1, t2, trail, shorting):
    risk.ATR_STOP_MULT = stop
    risk.ATR_TARGET1_MULT = t1
    risk.ATR_TARGET2_MULT = t2
    risk.TRAIL_ATR_MULT = trail
    config.ENABLE_SHORTING = shorting
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        trades = backtest.run(SYMBOLS, DAYS, {})
    if not trades:
        print(f"{label:32} no trades"); return
    wins = [t for t in trades if t["pnl"] > 0]
    n = len(trades); wr = 100 * len(wins) / n
    tot = sum(t["pnl"] for t in trades)
    aw = sum(t["pnl"] for t in wins) / max(1, len(wins))
    losses = [t for t in trades if t["pnl"] <= 0]
    al = abs(sum(t["pnl"] for t in losses) / max(1, len(losses)))
    payoff = aw / al if al else 99
    exp = tot / n
    flag = "  <== POSITIVE" if tot > 0 else ""
    print(f"{label:32} n={n:4} wr={wr:4.1f}% payoff={payoff:4.2f} "
          f"exp=${exp:+6.2f} TOTAL=${tot:+9.2f}{flag}", flush=True)


if __name__ == "__main__":
    print(f"Sweep: {len(SYMBOLS)} symbols, {DAYS}d  (first run fetches+caches)\n")
    print("--- LONG + SHORT ---")
    one("live default (1.2/5/10 tr1.5)", 1.2, 5, 10, 1.5, True)
    one("wider stop      (2.0/5/10)",     2.0, 5, 10, 1.5, True)
    one("close target    (1.5/2/4)",      1.5, 2, 4,  1.0, True)
    one("scalp           (1.0/1.5/3)",    1.0, 1.5, 3, 0.8, True)
    one("runner          (1.5/4/12 tr2)", 1.5, 4, 12, 2.0, True)
    print("\n--- LONG ONLY (shorts disabled) ---")
    one("LO live default (1.2/5/10)",     1.2, 5, 10, 1.5, False)
    one("LO wider stop   (2.0/5/10)",     2.0, 5, 10, 1.5, False)
    one("LO close target (1.5/2/4)",      1.5, 2, 4,  1.0, False)
    one("LO scalp        (1.0/1.5/3)",    1.0, 1.5, 3, 0.8, False)
    one("LO runner       (1.5/4/12 tr2)", 1.5, 4, 12, 2.0, False)
