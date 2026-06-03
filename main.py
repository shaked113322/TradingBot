"""
Event-driven main loop — uses WebSocket streaming instead of polling.
Reacts within seconds of each new 5-min bar instead of waiting up to 5 minutes.
"""
import time
from datetime import datetime, timedelta
import pytz

from config import (
    WATCHLIST, TOP_N_TO_SCAN, CRYPTO_WATCHLIST,
    PREMARKET_START, MARKET_OPEN, NO_NEW_TRADES_BEFORE,
    MARKET_CLOSE, AFTERHOURS_END, ENABLE_SHORTING,
    STOCK_CLOSE_POSITIONS, CRYPTO_MIN_PRICE, ENABLE_CRYPTO,
    MAX_SYMBOL_PCT, ALLOW_MARGIN, CASH_BUFFER_PCT,
)
from strategy import get_signal, refresh_bars, refresh_bars_15m
from crypto_strategy import get_crypto_signal, refresh_crypto_bars, refresh_crypto_bars_15m
from executor import (buy, sell, sell_partial, short, cover,
                      close_all_positions, close_all_stock_positions,
                      get_all_positions, already_owns, get_account_value,
                      get_daily_pnl, place_stop_loss, crypto_buy, crypto_sell,
                      has_pending_order, get_symbol_exposure, get_cash,
                      cancel_open_orders)
from scanner import get_top_stocks
from streamer import BotStreamer
from risk import RiskManager
from ml_filter import log_entry, log_outcome, should_trade, train_all, nightly_retrain
import bot_control as BC
from logger import log, log_important, log_trade, record_signal, update_dashboard, daily_summary

ET = pytz.timezone("America/New_York")

RESCAN_INTERVAL    = 300   # re-run scanner every 5 min
REFRESH_15M_INTERVAL = 900 # refresh 15-min bars every 15 min


def now_et() -> datetime:
    return datetime.now(ET)


def t_str(dt: datetime) -> str:
    return dt.strftime("%H:%M")


def in_session(current: str, start: str, end: str) -> bool:
    return start <= current < end


def is_extended(t: str) -> bool:
    return in_session(t, PREMARKET_START, MARKET_OPEN) or in_session(t, MARKET_CLOSE, AFTERHOURS_END)


def is_trading(t: str) -> bool:
    return in_session(t, PREMARKET_START, AFTERHOURS_END)


def process_symbol(symbol: str, risk: RiskManager, portfolio_value: float,
                   extended: bool, no_new_trades: bool,
                   scan_trades: list, signals_found: dict):
    result     = get_signal(symbol, extended_hours=extended)
    signal     = result["signal"]
    price      = result["price"]
    sig_reason = result["reason"]
    atr        = result.get("atr")
    indicators = result.get("indicators", {})

    if price is None:
        return

    signals_found[symbol] = signal
    record_signal(symbol, signal, sig_reason)
    log(f"{symbol}: ${price:.2f} | {signal.upper()} | {sig_reason}")

    # ── Manage existing position ───────────────────────────────────────
    if symbol in risk.open_positions:
        pos         = risk.open_positions[symbol]
        # Apply a manual stop override set from the dashboard, if any.
        _ov = BC.get_stop_override(symbol)
        if _ov:
            pos["stop"] = float(_ov)
        exit_reason = risk.check_exits(symbol, price)
        signal_exit = ((signal == "sell" and pos["side"] == "long") or
                       (signal == "buy"  and pos["side"] == "short"))

        # Cancel any resting GTC stop first so shares aren't held_for_orders
        if exit_reason in ("scale_out", "stop", "target") or signal_exit:
            cancel_open_orders(symbol)

        if exit_reason == "scale_out":
            ok = sell_partial(symbol, 0.5, price)
            if ok:
                pnl = risk.record_scale_out(symbol, price)
                log_trade("SCALE OUT 50%", symbol, pos["notional"] / 2, price, pnl=pnl, reason="T1 hit")
                scan_trades.append({"action": "SCALE OUT", "symbol": symbol, "price": price, "pnl": pnl})
                # Re-place a protective stop on the remaining shares (now at break-even)
                if pos["side"] == "long":
                    import time as _t; _t.sleep(1)
                    from executor import get_position as _gp
                    ap = _gp(symbol)
                    if ap:
                        place_stop_loss(symbol, risk.open_positions[symbol]["stop"], abs(float(ap.qty)))

        elif exit_reason in ("stop", "target") or signal_exit:
            reason = exit_reason if exit_reason != "hold" else "signal reversal"
            if pos["side"] == "long":
                ok = sell(symbol, pos["notional"], price, extended=extended, reason=reason)
            else:
                ok = cover(symbol, price)
            if ok:
                pnl = risk.record_close(symbol, price)
                log_outcome(symbol, pnl)
                log_trade("CLOSE", symbol, pos["notional"], price, pnl=pnl, reason=reason)
                scan_trades.append({"action": "CLOSE", "symbol": symbol, "price": price, "pnl": pnl})
                BC.clear_stop_override(symbol)
                BC.record_decision(symbol, "CLOSE", f"{reason} P&L ${pnl:+.0f}")
                BC.send_alert(f"CLOSE {symbol} @ ${price:.2f} ({reason}) P&L ${pnl:+.0f}")
        else:
            log(f"  {symbol}: holding {pos['side']} | stop=${pos['stop']:.2f} "
                f"T1=${pos['target1']:.2f} T2=${pos['target2']:.2f}")
        return

    # ── Open new position ──────────────────────────────────────────────
    if no_new_trades:
        return

    # Dashboard pause switch — halt all new entries without killing the bot.
    if BC.is_paused():
        return

    # On an unowned stock, a SELL signal is a SHORT opportunity (we already
    # returned above for owned positions). Convert all sells → short candidates
    # when shorting is on; the ML bearish-lean gate filters for quality.
    if signal == "sell" and ENABLE_SHORTING:
        signal     = "short"
        sig_reason = f"short: {sig_reason}"

    if signal not in ("buy", "short"):
        return

    trade_side = "long" if signal == "buy" else "short"
    can_open, open_reason = risk.can_open_position(portfolio_value, side=trade_side)
    if not can_open:
        log(f"  {symbol}: blocked — {open_reason}")
        return

    if already_owns(symbol):
        log(f"  {symbol}: already own — skipping")
        return

    # Guard: don't stack duplicate orders if one is already pending (limit not filled)
    if has_pending_order(symbol):
        log(f"  {symbol}: order already pending — skipping duplicate")
        return

    ml_ok, ml_mult = should_trade(indicators, price, extended, side=trade_side, symbol=symbol)
    if not ml_ok:
        log(f"  {symbol}: ML blocked")
        BC.bump_blocked("ml_lean")
        BC.record_decision(symbol, "SKIP", "ML lean against trade")
        return

    notional = round(risk.position_size(portfolio_value) * ml_mult, 2)

    # ── Concentration cap: no single symbol over MAX_SYMBOL_PCT of portfolio ──
    cap = portfolio_value * MAX_SYMBOL_PCT
    existing_exp = get_symbol_exposure(symbol)
    if existing_exp + notional > cap:
        notional = round(cap - existing_exp, 2)
        if notional < 100:
            log(f"  {symbol}: at {MAX_SYMBOL_PCT*100:.0f}% concentration cap — skipping")
            BC.bump_blocked("concentration")
            BC.record_decision(symbol, "SKIP", "concentration cap")
            return
        log(f"  {symbol}: trimming order to ${notional:.0f} (concentration cap)")

    # ── No-margin guard: never spend more cash than we have (minus buffer) ──
    if not ALLOW_MARGIN:
        spendable = get_cash() - portfolio_value * CASH_BUFFER_PCT
        if signal == "buy" and notional > spendable:
            log(f"  {symbol}: blocked — would use margin (cash buffer protect, ${spendable:.0f} free)")
            BC.bump_blocked("margin")
            BC.record_decision(symbol, "SKIP", "would use margin")
            return

    ok = buy(symbol, notional, price, extended=extended) if signal == "buy" else short(symbol, notional, price)

    if ok:
        risk.record_open(symbol, price, notional, extended=extended, atr=atr, side=trade_side)
        log_entry(symbol, trade_side, price, indicators, extended)
        log_trade(signal.upper(), symbol, notional, price, reason=sig_reason)
        scan_trades.append({"action": signal.upper(), "symbol": symbol, "price": price, "pnl": None})
        BC.record_decision(symbol, signal.upper(), sig_reason)
        BC.send_alert(f"{signal.upper()} {symbol} ${notional:.0f} @ ${price:.2f} — {sig_reason}")
        # Place real GTC stop-loss on Alpaca — protects position even if bot goes offline
        pos = risk.open_positions.get(symbol)
        if pos and trade_side == "long":
            import time as _t; _t.sleep(1)   # wait for fill to register
            alpaca_pos = already_owns(symbol)
            if alpaca_pos:
                from executor import get_position as _gp
                ap = _gp(symbol)
                qty = abs(float(ap.qty)) if ap else notional / price
                place_stop_loss(symbol, pos["stop"], qty)


def main():
    log_important("=" * 56)
    log_important(f"  Trading bot [WebSocket mode] — {len(WATCHLIST)} stocks")
    log_important(f"  {PREMARKET_START} pre | {MARKET_OPEN} open | no trades before {NO_NEW_TRADES_BEFORE} | close {MARKET_CLOSE}")
    log_important("=" * 56)

    risk        = RiskManager()
    crypto_risk = RiskManager()  # separate risk manager for crypto
    streamer    = BotStreamer()
    last_date   = None
    last_rescan      = datetime.now() - timedelta(seconds=RESCAN_INTERVAL)
    last_15m         = datetime.now() - timedelta(seconds=REFRESH_15M_INTERVAL)
    last_crypto_scan = datetime.now() - timedelta(seconds=RESCAN_INTERVAL)
    last_crypto_15m  = datetime.now() - timedelta(seconds=REFRESH_15M_INTERVAL)
    nightly_done     = False   # retrain once per night
    scan_list: list[str] = []
    scan_count    = 0
    scan_trades:  list = []
    signals_found: dict = {}
    stocks_closed_today = False
    crypto_cooldown: dict = {}   # sym -> datetime when cooldown expires
    CRYPTO_COOLDOWN_MIN = 30     # minutes to wait before re-entering same coin
    CRYPTO_MAX_HOLD_HRS = 1      # close crypto positions after 1 hour regardless

    # Build crypto symbol lookup: ADAUSD -> ADA/USD
    _crypto_lookup = {s.replace("/", ""): s for s in CRYPTO_WATCHLIST}

    # Sync existing Alpaca positions
    existing = get_all_positions()
    if existing:
        log_important(f"Syncing {len(existing)} existing position(s)...")
        for pos in existing:
            raw_sym  = pos.symbol                          # e.g. "ADAUSD" or "AAPL"
            entry    = float(pos.avg_entry_price)
            notional = abs(float(pos.market_value))
            side     = "short" if float(pos.qty) < 0 else "long"
            # Normalise crypto symbol: ADAUSD -> ADA/USD
            sym = _crypto_lookup.get(raw_sym, raw_sym)
            is_crypto_pos = sym in _crypto_lookup.values() or "/" in sym
            if is_crypto_pos:
                crypto_risk.record_open(sym, entry, notional, side=side)
                log_important(f"  {sym} [CRYPTO] | {side} | entry=${entry:.2f} | ${notional:.0f}")
            elif in_session(t_str(now_et()), MARKET_OPEN, MARKET_CLOSE):
                risk.record_open(sym, entry, notional, side=side)
                log_important(f"  {sym} | {side} | entry=${entry:.2f} | ${notional:.0f}")
                # Ensure a real GTC stop exists on Alpaca so the position is
                # protected even if the bot goes offline.
                if side == "long" and not has_pending_order(sym, "sell"):
                    p = risk.open_positions.get(sym)
                    if p:
                        place_stop_loss(sym, p["stop"], abs(float(pos.qty)))
    else:
        log_important("No existing positions — starting fresh")

    # Close any stock positions immediately if market is currently closed
    # Use _crypto_lookup to correctly identify crypto vs stocks
    _t_now = t_str(now_et())
    if not in_session(_t_now, MARKET_OPEN, MARKET_CLOSE):
        _stock_syms_open = [s for s in existing
                            if s.symbol not in _crypto_lookup] if existing else []
        if _stock_syms_open:
            _syms = [s.symbol for s in _stock_syms_open]
            log_important(f"Market closed — closing {len(_syms)} overnight stock position(s): {_syms}")
            close_all_stock_positions(_syms)
            log_important("Overnight stock positions cleared")

    # Only start WebSocket during trading hours — no point connecting at midnight
    _t_start = t_str(now_et())
    if is_trading(_t_start):
        streamer.start()
    else:
        log_important("Market closed at startup — WebSocket will start when market opens")

    portfolio_value  = get_account_value()

    # ── Auto-trim oversized positions back to the concentration cap ──────────
    # Only when the stock market is open (fractional market sells need it).
    if in_session(t_str(now_et()), MARKET_OPEN, MARKET_CLOSE) and portfolio_value > 0:
        cap = portfolio_value * MAX_SYMBOL_PCT
        for pos in get_all_positions():
            raw = pos.symbol
            if raw in _crypto_lookup or "/" in raw:
                continue  # stocks only
            if float(pos.qty) <= 0:
                continue  # longs only
            mv = abs(float(pos.market_value))
            if mv <= cap:
                continue
            try:
                cur = float(pos.current_price)
            except Exception:
                cur = float(pos.avg_entry_price)
            trim_pct = round((mv - cap) / mv, 4)   # fraction of position to sell
            log_important(f"  [TRIM] {raw} is ${mv:,.0f} ({mv/portfolio_value*100:.1f}%) "
                          f"> cap ${cap:,.0f} — selling {trim_pct*100:.0f}% down to cap")
            cancel_open_orders(raw)          # free shares held_for_orders
            import time as _t; _t.sleep(1)
            sell_partial(raw, trim_pct, cur)
            # Re-arm a protective stop on the remaining (capped) position
            import time as _t2; _t2.sleep(1)
            from executor import get_position as _gp
            ap = _gp(raw)
            p  = risk.open_positions.get(raw)
            if ap and p:
                place_stop_loss(raw, p["stop"], abs(float(ap.qty)))

    last_summary     = datetime.now()
    last_bar_event   = datetime.now()
    _bot_start       = datetime.now()
    _streamer_started = is_trading(_t_start)
    SUMMARY_INTERVAL = 300   # clear trades list every 5 min
    POLL_FALLBACK    = 60    # if no bar event in 60s, poll open positions manually

    while True:
        now   = now_et()
        t     = t_str(now)
        today = now.date()

        if last_date != today:
            risk.reset_daily()
            crypto_risk.reset_daily()
            last_date = today
            scan_trades.clear()
            signals_found.clear()
            stocks_closed_today = False
            nightly_done = False   # allow nightly retrain for new day
            BC.reset_blocked()     # reset dashboard "blocked reasons" daily
            log_important(f"--- New trading day: {today} ---")

        # One-time fix: reset corrupted P&L from price=0 stock closes
        if abs(risk.daily_pnl) > 10000:
            risk.daily_pnl = 0.0

        # ── Close ALL stock positions 15 min before market close ─────────
        if (in_session(t, MARKET_OPEN, MARKET_CLOSE) and
                t >= STOCK_CLOSE_POSITIONS and not stocks_closed_today and risk.open_positions):
            stock_syms = list(risk.open_positions.keys())
            log_important(f"Market closing soon — selling all {len(stock_syms)} stock position(s)")
            close_all_stock_positions(stock_syms)
            for sym in stock_syms:
                risk.open_positions.pop(sym, None)
            stocks_closed_today = True
            log_important("All stock positions closed")

        # ── Nightly retrain: runs after market close with 60 days of data ───
        if t >= "20:05" and not nightly_done:
            nightly_done = True
            symbols_to_train = list(dict.fromkeys(
                ["SPY"] + list(risk.open_positions.keys()) + (scan_list or [])
            ))
            log_important(f"Starting nightly retrain on {len(symbols_to_train)} symbols...")
            import threading as _th
            _th.Thread(
                target=nightly_retrain,
                args=(symbols_to_train,),
                daemon=True,
                name="nightly-retrain"
            ).start()

        if t >= "23:55" and crypto_risk.open_positions:
            log_important("End of day — closing all crypto positions")
            for sym in list(crypto_risk.open_positions.keys()):
                pos = crypto_risk.open_positions[sym]
                crypto_sell(sym, pos["entry_price"])
                crypto_risk.record_close(sym, 0)

        extended_now  = is_extended(t)
        no_new_trades = t < NO_NEW_TRADES_BEFORE and not extended_now

        # ── Crypto trading (runs 24/7) ────────────────────────────────────
        stock_market_open = in_session(t, MARKET_OPEN, MARKET_CLOSE)
        if ENABLE_CRYPTO and not stock_market_open:
            # Refresh crypto bars every 5 min
            crypto_refreshed = False
            if (datetime.now() - last_crypto_scan).total_seconds() >= RESCAN_INTERVAL:
                portfolio_value = get_account_value()
                refresh_crypto_bars(CRYPTO_WATCHLIST)
                last_crypto_scan = datetime.now()
                crypto_refreshed = True
            if (datetime.now() - last_crypto_15m).total_seconds() >= REFRESH_15M_INTERVAL:
                refresh_crypto_bars_15m(CRYPTO_WATCHLIST)
                last_crypto_15m = datetime.now()

            # ── Monitor open crypto positions every loop ───────────────────────
            from crypto_strategy import _cache_5m as _crypto_cache
            for sym in list(crypto_risk.open_positions.keys()):
                pos = crypto_risk.open_positions.get(sym)
                if pos is None:
                    continue
                # Max hold time — close if open too long with no progress
                opened_at = pos.get("opened_at")
                if opened_at:
                    hrs_open = (datetime.now() - opened_at).total_seconds() / 3600
                    if hrs_open >= CRYPTO_MAX_HOLD_HRS:
                        df = _crypto_cache.get(sym)
                        cur_price = float(df["close"].iloc[-1]) if (df is not None and not df.empty) else pos["entry_price"]
                        log_important(f"  [CRYPTO] {sym} max hold {CRYPTO_MAX_HOLD_HRS}h reached — closing")
                        ok = crypto_sell(sym, cur_price)
                        if ok:
                            pnl = crypto_risk.record_close(sym, cur_price)
                            log_outcome(sym, pnl)
                            log_trade("CLOSE CRYPTO", sym, pos["notional"], cur_price, pnl=pnl, reason="max hold time")
                            scan_trades.append({"action": "CLOSE", "symbol": sym, "price": cur_price, "pnl": pnl})
                            crypto_cooldown[sym] = datetime.now() + timedelta(minutes=CRYPTO_COOLDOWN_MIN)
                        else:
                            crypto_risk.open_positions.pop(sym, None)
                        continue

                # Skip positions with degenerate stops (entry price too small / ATR=0)
                if pos["entry_price"] <= 0 or pos["stop"] <= 0 or pos["stop"] == pos["entry_price"]:
                    log_important(f"  Bad position {sym} (entry=${pos['entry_price']}) — closing")
                    crypto_sell(sym, pos.get("entry_price", 0))
                    crypto_risk.open_positions.pop(sym, None)
                    continue
                df = _crypto_cache.get(sym)
                if df is None or df.empty:
                    continue
                cur_price = float(df["close"].iloc[-1])
                exit_reason = crypto_risk.check_exits(sym, cur_price)
                if exit_reason == "scale_out":
                    # For crypto, skip partial sell — just hold to target2
                    # (partial sell fails on micro-price coins and tiny quantities)
                    pos["scaled_out"] = True  # mark so we move on to target2
                    log(f"  [CRYPTO] {sym} T1 hit — holding to T2")
                elif exit_reason in ("stop", "target"):
                    ok = crypto_sell(sym, cur_price)
                    if ok:
                        pnl = crypto_risk.record_close(sym, cur_price)
                        log_outcome(sym, pnl)
                        log_trade("CLOSE CRYPTO", sym, pos["notional"], cur_price, pnl=pnl, reason=exit_reason)
                        scan_trades.append({"action": "CLOSE", "symbol": sym, "price": cur_price, "pnl": pnl})
                        crypto_cooldown[sym] = datetime.now() + timedelta(minutes=CRYPTO_COOLDOWN_MIN)
                        log(f"  [CRYPTO] {sym} cooldown {CRYPTO_COOLDOWN_MIN}min")
                    else:
                        # If sell fails, remove from tracking to prevent infinite retries
                        log_important(f"  [CRYPTO] SELL FAILED {sym} — removing from tracking")
                        crypto_risk.open_positions.pop(sym, None)

            # Reconcile crypto: remove positions Alpaca doesn't have (every refresh)
            if crypto_refreshed and crypto_risk.open_positions:
                alpaca_syms = {p.symbol for p in get_all_positions()}
                alpaca_syms |= {s.replace("/", "") for s in alpaca_syms}  # add both formats
                for sym in list(crypto_risk.open_positions.keys()):
                    if sym not in alpaca_syms and sym.replace("/", "") not in alpaca_syms:
                        log_important(f"  Phantom crypto removed: {sym}")
                        crypto_risk.open_positions.pop(sym, None)

            # Process signals only after bar refresh (every 5 min)
            if crypto_refreshed:
                for sym in CRYPTO_WATCHLIST:
                    result     = get_crypto_signal(sym)
                    signal     = result["signal"]
                    price      = result["price"]
                    sig_reason = result["reason"]
                    atr        = result.get("atr")

                    if price is None:
                        continue

                    record_signal(sym, signal, sig_reason)

                    # Skip if already being managed above
                    if sym in crypto_risk.open_positions:
                        continue

                    # Skip if in cooldown
                    if sym in crypto_cooldown and datetime.now() < crypto_cooldown[sym]:
                        mins_left = (crypto_cooldown[sym] - datetime.now()).seconds // 60
                        log(f"  [CRYPTO] {sym} cooling down ({mins_left}min left)")
                        continue

                    # Open new crypto position
                    can_open, _ = crypto_risk.can_open_position(portfolio_value, side="long")
                    if signal == "buy" and can_open and price >= CRYPTO_MIN_PRICE and not already_owns(sym):
                        notional = crypto_risk.position_size(portfolio_value)
                        ok = crypto_buy(sym, notional, price)
                        if ok:
                            crypto_risk.record_open(sym, price, notional, atr=atr, side="long")
                            log_entry(sym, "long", price, {}, False)
                            log_trade("BUY CRYPTO", sym, notional, price, reason=sig_reason)
                            scan_trades.append({"action": "BUY", "symbol": sym, "price": price, "pnl": None})

        # ── Start WebSocket when market opens (if not already running) ───────
        if is_trading(t) and not _streamer_started:
            log_important("Market opened — starting WebSocket streamer")
            streamer.start()
            _streamer_started = True

        # ── Restart WebSocket thread if it died ───────────────────────────
        if _streamer_started and is_trading(t) and not streamer.is_alive():
            log_important("  [STREAM] Thread died — restarting...")
            streamer.start()

        # ── Stock trading (only during trading hours) ─────────────────────
        if is_trading(t):
            # ── Rescan: update top stocks + WebSocket subscriptions ───────
            do_rescan = (datetime.now() - last_rescan).total_seconds() >= RESCAN_INTERVAL or not scan_list
            if do_rescan:
                portfolio_value = get_account_value()
                # Reconcile both ways against Alpaca (source of truth):
                alpaca_positions = get_all_positions()
                alpaca_syms = {p.symbol for p in alpaca_positions}
                # 1. Remove positions the bot tracks but Alpaca no longer has
                for sym in list(risk.open_positions.keys()):
                    if sym not in alpaca_syms:
                        log_important(f"  Phantom position removed: {sym} (not in Alpaca)")
                        risk.open_positions.pop(sym, None)
                # 2. Adopt positions Alpaca has but the bot isn't tracking, so they
                #    show on the dashboard AND get stop/target management.
                for p in alpaca_positions:
                    raw = p.symbol
                    if raw in _crypto_lookup or "/" in raw:
                        continue  # stocks only here
                    if raw in risk.open_positions:
                        continue
                    side  = "short" if float(p.qty) < 0 else "long"
                    entry = float(p.avg_entry_price)
                    nmv   = abs(float(p.market_value))
                    risk.record_open(raw, entry, nmv, side=side)
                    log_important(f"  Adopted untracked position: {raw} {side} entry=${entry:.2f} ${nmv:.0f}")
                    if side == "long" and not has_pending_order(raw, "sell"):
                        pp = risk.open_positions.get(raw)
                        if pp:
                            place_stop_loss(raw, pp["stop"], abs(float(p.qty)))
                open_syms = list(risk.open_positions.keys())
                top       = get_top_stocks(WATCHLIST, top_n=TOP_N_TO_SCAN)
                scan_list = list(dict.fromkeys(["SPY"] + open_syms + top))

                new_syms = [s for s in scan_list if s not in streamer._subscribed]
                if new_syms:
                    log(f"  Seeding {len(new_syms)} new symbols with historical bars...")
                    refresh_bars(new_syms)

                streamer.update_subscriptions(scan_list)
                last_rescan = datetime.now()
                log(f"  Streaming {len(scan_list)} stocks")
                # Train ML direction models once bars are loaded
                if scan_count == 0:
                    log("  [ML-ENGINE] First rescan — training direction models...")
                    train_all()

            # ── Refresh 15-min bars periodically ─────────────────────────
            if (datetime.now() - last_15m).total_seconds() >= REFRESH_15M_INTERVAL:
                refresh_bars_15m(scan_list)
                last_15m = datetime.now()

            # ── Wait for next bar event ───────────────────────────────────
            symbol = streamer.next_event(timeout=1.0)

            if symbol is not None and symbol in scan_list:
                last_bar_event = datetime.now()
                scan_count += 1
                process_symbol(symbol, risk, portfolio_value,
                               extended_now, no_new_trades,
                               scan_trades, signals_found)

            # ── Polling fallback: if no WebSocket bar in 60s ─────────────
            elif (datetime.now() - last_bar_event).total_seconds() >= POLL_FALLBACK:
                last_bar_event = datetime.now()
                if scan_list:
                    refresh_bars(scan_list)
                    for sym in scan_list:
                        scan_count += 1
                        process_symbol(sym, risk, portfolio_value,
                                       extended_now, no_new_trades,
                                       scan_trades, signals_found)
        else:
            time.sleep(1)  # outside trading hours — just run crypto loop

        # ── Redraw dashboard every loop (real-time feel) ──────────────────
        # Merge stock + crypto positions for dashboard display
        combined_risk = risk
        if crypto_risk.open_positions:
            combined_risk = RiskManager()
            combined_risk.daily_pnl = risk.daily_pnl + crypto_risk.daily_pnl
            combined_risk.open_positions = {**risk.open_positions, **crypto_risk.open_positions}
        # Use Alpaca's real daily P&L (accounts for spread/slippage)
        combined_risk.daily_pnl = get_daily_pnl()
        update_dashboard(scan_count, t, "EXT" if extended_now else "REGULAR",
                         combined_risk, scan_trades, signals_found, portfolio_value)

        # Write live state for the web dashboard (dashboard.py reads this)
        try:
            from ml_filter import current_regime as _cr
            _last_bar_s = int((datetime.now() - last_bar_event).total_seconds())
            if not is_trading(t):
                _ws = "closed"
            elif streamer.is_alive() and _last_bar_s < POLL_FALLBACK:
                _ws = "streaming"
            else:
                _ws = "polling"
            BC.write_state(
                scan=scan_count,
                session="EXT" if extended_now else "REGULAR",
                regime=_cr(),
                uptime_s=int((datetime.now() - _bot_start).total_seconds()),
                last_bar_s=_last_bar_s,
                ws=_ws,
                signals={k: v for k, v in list(signals_found.items())[:12]},
            )
        except Exception:
            pass

        # Clear recent trades list every 5 minutes
        if (datetime.now() - last_summary).total_seconds() >= SUMMARY_INTERVAL:
            scan_trades.clear()
            signals_found.clear()
            last_summary = datetime.now()


if __name__ == "__main__":
    main()
