import os
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (MarketOrderRequest, LimitOrderRequest,
                                      StopLossRequest, TakeProfitRequest)
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest
from dotenv import load_dotenv
from logger import log

load_dotenv()

log("Connecting to Alpaca paper trading account...")
client = TradingClient(
    os.getenv("ALPACA_API_KEY"),
    os.getenv("ALPACA_SECRET_KEY"),
    paper=True
)
log("Alpaca connection established")

# Lazy data client for fetching reference prices when closing in extended hours
_data_client = None


def _latest_price(symbol: str):
    """Best-effort latest price (IEX): bid → last trade. None if unavailable."""
    global _data_client
    try:
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockLatestQuoteRequest, StockLatestTradeRequest
        from alpaca.data.enums import DataFeed
        if _data_client is None:
            _data_client = StockHistoricalDataClient(
                os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY"))
        try:
            q = _data_client.get_stock_latest_quote(
                StockLatestQuoteRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX))[symbol]
            if float(q.bid_price or 0) > 0:
                return float(q.bid_price)
        except Exception:
            pass
        t = _data_client.get_stock_latest_trade(
            StockLatestTradeRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX))[symbol]
        return float(t.price) if float(t.price) > 0 else None
    except Exception:
        return None


def is_regular_market_open() -> bool:
    """True only during regular hours (9:30–16:00 ET)."""
    try:
        return bool(client.get_clock().is_open)
    except Exception:
        return True  # assume open if unknown — market order is safe during RTH


def is_crypto(symbol: str) -> bool:
    return "/" in symbol


def buy(symbol: str, notional: float, price: float, extended: bool = False) -> bool:
    order_type = "LIMIT" if extended else "MARKET"
    limit_price = round(price * 1.001, 2) if extended else None
    log(f"  Placing {order_type} BUY order: ${notional} of {symbol} @ {'$' + str(limit_price) if limit_price else 'market'} (extended={extended})")
    try:
        if extended:
            # Fractional/notional not supported with extended hours — use qty=1 minimum
            req = LimitOrderRequest(
                symbol=symbol,
                qty=max(1, int(notional / price)),
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
                limit_price=limit_price,
                extended_hours=True
            )
        else:
            tif = TimeInForce.GTC if is_crypto(symbol) else TimeInForce.DAY
            req = MarketOrderRequest(
                symbol=symbol,
                notional=notional,
                side=OrderSide.BUY,
                time_in_force=tif
            )
        order = client.submit_order(req)
        log(f"  BUY order submitted | id={order.id} | status={order.status}")
        return True
    except Exception as e:
        log(f"  BUY ORDER FAILED for {symbol}: {e}")
        return False


def sell(symbol: str, notional: float, price: float, extended: bool = False, reason: str = "") -> bool:
    order_type = "LIMIT" if extended else "MARKET"
    limit_price = round(price * 0.999, 2) if extended else None
    log(f"  Placing {order_type} SELL order: ${notional} of {symbol} @ {'$' + str(limit_price) if limit_price else 'market'} | reason={reason} (extended={extended})")
    try:
        # For selling, we need to sell all shares of the position
        position = get_position(symbol)
        if position is None:
            log(f"  No open position found for {symbol} — skipping sell")
            return False
        qty = float(position.qty)
        if extended and not is_crypto(symbol):
            req = LimitOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY,
                limit_price=limit_price,
                extended_hours=True
            )
        else:
            tif = TimeInForce.GTC if is_crypto(symbol) else TimeInForce.DAY
            req = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide.SELL,
                time_in_force=tif
            )
        order = client.submit_order(req)
        log(f"  SELL order submitted | id={order.id} | status={order.status}")
        return True
    except Exception as e:
        log(f"  SELL ORDER FAILED for {symbol}: {e}")
        return False


def sell_partial(symbol: str, pct: float, price: float) -> bool:
    """Sell a percentage of an open position (e.g. 0.5 = 50%)."""
    log(f"  Placing MARKET SELL (partial {int(pct*100)}%): {symbol} @ ~${price:.2f}")
    try:
        position = get_position(symbol)
        if position is None:
            log(f"  No position found for {symbol} — skipping partial sell")
            return False
        qty = round(abs(float(position.qty)) * pct, 6)
        req = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY
        )
        order = client.submit_order(req)
        log(f"  Partial SELL submitted | qty={qty} | id={order.id} | status={order.status}")
        return True
    except Exception as e:
        log(f"  PARTIAL SELL FAILED for {symbol}: {e}")
        return False


def short(symbol: str, notional: float, price: float) -> bool:
    log(f"  Placing MARKET SHORT order: ${notional} of {symbol} @ ~${price:.2f}")
    try:
        qty = max(1, int(notional / price))
        req = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY
        )
        order = client.submit_order(req)
        log(f"  SHORT order submitted | id={order.id} | status={order.status}")
        return True
    except Exception as e:
        log(f"  SHORT ORDER FAILED for {symbol}: {e}")
        return False


def cover(symbol: str, price: float) -> bool:
    """Buy to cover a short position."""
    log(f"  Placing MARKET COVER (buy) order: {symbol} @ ~${price:.2f}")
    try:
        position = get_position(symbol)
        if position is None:
            log(f"  No short position found for {symbol} — skipping cover")
            return False
        qty = abs(float(position.qty))
        req = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY
        )
        order = client.submit_order(req)
        log(f"  COVER order submitted | id={order.id} | status={order.status}")
        return True
    except Exception as e:
        log(f"  COVER ORDER FAILED for {symbol}: {e}")
        return False


def close_all_positions():
    log("  Closing ALL open positions...")
    try:
        client.close_all_positions(cancel_orders=True)
        log("  All positions closed successfully")
    except Exception as e:
        log(f"  CLOSE ALL POSITIONS FAILED: {e}")


def _normalize_symbol(symbol: str) -> str:
    """Convert ADA/USD ↔ ADAUSD — Alpaca uses both formats."""
    return symbol.replace("/", "")


def get_position(symbol: str):
    """Try both ADA/USD and ADAUSD formats so crypto is always found."""
    for sym in [symbol, _normalize_symbol(symbol)]:
        try:
            pos = client.get_open_position(sym)
            if pos:
                return pos
        except Exception:
            pass
    return None


def get_account_value() -> float:
    """Returns current portfolio equity from Alpaca."""
    try:
        account = client.get_account()
        equity = float(account.equity)
        log(f"  Account equity: ${equity:,.2f}")
        return equity
    except Exception as e:
        log(f"  Could not fetch account value: {e} — using default $100,000")
        return 100_000.0


def place_stop_loss(symbol: str, stop_price: float, qty: float) -> bool:
    """
    Place a GTC stop-loss order on Alpaca so it protects the position even when
    the bot is offline. Uses the proper alpaca-py StopOrderRequest.

    Alpaca only accepts stop orders on WHOLE shares, so we floor the quantity.
    Any fractional remainder (< 1 share) is left to the in-bot software stop.
    """
    from alpaca.trading.requests import StopOrderRequest
    whole_qty = int(abs(qty))
    if whole_qty < 1:
        log(f"  [STOP] {symbol}: position < 1 share — relying on software stop")
        return False
    try:
        # Cancel any existing stop orders for this symbol first (avoid duplicates)
        for o in _open_orders():
            if o.symbol == symbol and str(o.order_type) in ("OrderType.STOP", "OrderType.STOP_LIMIT", "stop", "stop_limit"):
                try:
                    client.cancel_order_by_id(o.id)
                except Exception:
                    pass

        req = StopOrderRequest(
            symbol=symbol,
            qty=whole_qty,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            stop_price=round(stop_price, 2),
        )
        order = client.submit_order(req)
        log(f"  [STOP] GTC stop-loss placed: {symbol} {whole_qty}sh @ ${stop_price:.2f} | id={order.id}")
        return True
    except Exception as e:
        log(f"  [STOP] Could not place stop for {symbol}: {e}")
        return False


def _open_orders() -> list:
    """All currently-open orders (helper used by several guards)."""
    try:
        return client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=200))
    except Exception as e:
        log(f"  Could not fetch open orders: {e}")
        return []


def has_pending_order(symbol: str, side: str = None) -> bool:
    """
    True if there's already an open order for this symbol (optionally a given side).
    Prevents the bot from stacking duplicate buy orders when a limit doesn't fill.
    side: 'buy' | 'sell' | None (any)
    """
    for o in _open_orders():
        if o.symbol != symbol:
            continue
        if side is None:
            return True
        if side.lower() in str(o.side).lower():
            return True
    return False


def cancel_open_orders(symbol: str) -> int:
    """Cancel every open order for a symbol. Returns count cancelled."""
    n = 0
    for o in _open_orders():
        if o.symbol == symbol:
            try:
                client.cancel_order_by_id(o.id); n += 1
            except Exception:
                pass
    return n


def get_cash() -> float:
    """Current settled cash. Negative means the account is on margin."""
    try:
        return float(client.get_account().cash)
    except Exception:
        return 0.0


def get_symbol_exposure(symbol: str) -> float:
    """Absolute market value currently held in this symbol (0 if none)."""
    pos = get_position(symbol)
    try:
        return abs(float(pos.market_value)) if pos else 0.0
    except Exception:
        return 0.0


def get_daily_pnl() -> float:
    """
    Real daily P&L from Alpaca — accounts for spread, slippage, fees.
    equity - last_equity gives true intraday change.
    """
    try:
        account = client.get_account()
        equity      = float(account.equity)
        last_equity = float(account.last_equity)   # equity at previous day close
        return round(equity - last_equity, 2)
    except Exception:
        return 0.0


def get_all_positions() -> list:
    try:
        return client.get_all_positions()
    except Exception as e:
        log(f"  Could not fetch positions from Alpaca: {e}")
        return []


def already_owns(symbol: str) -> bool:
    """Check Alpaca directly — source of truth, works even after bot restart."""
    return get_position(symbol) is not None


# ── Crypto order functions (use GTC — no daily expiry) ────────────────────────
def crypto_buy(symbol: str, notional: float, price: float) -> bool:
    log(f"  [CRYPTO] BUY {symbol} ${notional:.0f} @ ~${price:.4f}")
    try:
        req = MarketOrderRequest(
            symbol=symbol,
            notional=round(notional, 2),
            side=OrderSide.BUY,
            time_in_force=TimeInForce.GTC,
        )
        order = client.submit_order(req)
        log(f"  [CRYPTO] BUY submitted | {order.id} | {order.status}")
        return True
    except Exception as e:
        log(f"  [CRYPTO] BUY FAILED {symbol}: {e}")
        return False


def crypto_sell(symbol: str, price: float) -> bool:
    log(f"  [CRYPTO] SELL {symbol} @ ~${price:.4f}")
    try:
        pos = get_position(symbol)
        if pos is None:
            log(f"  [CRYPTO] No position for {symbol}")
            return False
        qty = float(pos.qty)
        req = MarketOrderRequest(
            symbol=symbol,
            qty=round(abs(qty), 8),
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
        )
        order = client.submit_order(req)
        log(f"  [CRYPTO] SELL submitted | {order.id} | {order.status}")
        return True
    except Exception as e:
        log(f"  [CRYPTO] SELL FAILED {symbol}: {e}")
        return False


def close_all_stock_positions(stock_symbols: list[str]):
    """
    Close stock positions. During regular hours a plain market close is used.
    When the regular market is CLOSED (pre/post market), market orders won't
    fill — so for WHOLE-share positions we place an aggressive extended-hours
    LIMIT order that can fill immediately. Fractional positions can't use
    limit/extended orders on Alpaca, so they get a market order that fills at
    the next regular open.
    """
    log(f"  Closing {len(stock_symbols)} stock position(s)...")
    # Cancel all open orders first so positions are not held_for_orders
    try:
        client.cancel_orders()
        log("  Cancelled all pending orders")
    except Exception as e:
        log(f"  Could not cancel orders: {e}")
    import time as _t
    _t.sleep(1)  # brief pause so cancellations register

    regular_open = is_regular_market_open()

    for sym in stock_symbols:
        pos = get_position(sym)
        if pos is None:
            continue
        qty       = abs(float(pos.qty))
        is_short  = float(pos.qty) < 0
        whole     = qty == int(qty)
        try:
            # Regular hours, or fractional, or short → simple market close
            if regular_open or not whole or is_short:
                client.close_position(sym)
                tag = "market" if regular_open else "market (queued for open)"
                log(f"  Closed {sym} [{tag}]")
            else:
                # Extended hours + whole shares → aggressive ext-hours limit
                ref = _latest_price(sym) or float(pos.current_price)
                limit = round(ref * 0.99, 2)   # below bid so it crosses and fills
                client.submit_order(LimitOrderRequest(
                    symbol=sym, qty=int(qty), side=OrderSide.SELL,
                    time_in_force=TimeInForce.DAY, limit_price=limit,
                    extended_hours=True))
                log(f"  Closing {sym} [ext-hours limit {int(qty)}@${limit}]")
        except Exception as e:
            log(f"  Could not close {sym}: {e}")
