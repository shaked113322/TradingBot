"""
ML Engine — composes all ML components into a single callable interface.

Public API (same signature as old ml_filter.py so main.py needs no changes):
    log_entry(symbol, side, price, indicators, extended)
    log_outcome(symbol, pnl)
    should_trade(indicators, price, extended, side) -> (bool, float)

Additional:
    train_all(bars_by_symbol)  -- train/retrain everything from cached bars
    current_regime()           -- returns current regime string
"""
import os
import csv
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from logger import log
from config import ML_MIN_TRADES
from ml_features import compute_features, make_labels, FEATURE_COLS
from ml_regime   import detect_regime, bars_since_open

# ── File paths ────────────────────────────────────────────────────────────────
DATA_FILE      = "ml_trades.csv"
ENGINE_DIR     = "ml_models"
os.makedirs(ENGINE_DIR, exist_ok=True)

REGIMES        = ("opening", "trending", "ranging", "volatile", "all")
RETRAIN_EVERY  = 5      # retrain after every N new completed trades
LOOKAHEAD      = 6      # bars ahead for label (30 min on 5m data)
PPO_RECORDS_FILE = os.path.join(ENGINE_DIR, "ppo_records.pkl")

_regime_now    = "ranging"
_ppo_records: list[dict] = []    # buffer for PPO training

def _completed_since_last_retrain() -> int:
    """
    Count trades completed since the last model retrain.
    Uses model file modification time vs CSV entries — survives restarts.
    """
    try:
        model_path = _model_path("all")
        if not os.path.exists(model_path):
            return 0
        model_mtime = os.path.getmtime(model_path)
        if not os.path.exists(DATA_FILE):
            return 0
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            count = 0
            for row in csv.DictReader(f):
                if row.get("outcome", "") not in ("0", "1"):
                    continue
                # Parse timestamp of this completed trade
                try:
                    ts_str = row.get("timestamp", "")
                    ts = datetime.strptime(ts_str, "%Y-%m-%d %H:%M").timestamp()
                    if ts > model_mtime:
                        count += 1
                except Exception:
                    pass
            return count
    except Exception:
        return 0


def _load_ppo_records() -> list[dict]:
    """Load PPO records from disk — survives restarts."""
    try:
        if os.path.exists(PPO_RECORDS_FILE):
            with open(PPO_RECORDS_FILE, "rb") as f:
                records = pickle.load(f)
            log(f"  [ML-ENGINE] Loaded {len(records)} PPO records from disk")
            return records
    except Exception:
        pass
    return []


def _save_ppo_records(records: list[dict]):
    try:
        with open(PPO_RECORDS_FILE, "wb") as f:
            pickle.dump(records, f)
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════════════════
# 1.  DIRECTION MODEL  (XGBoost + Platt calibration, one per regime)
# ══════════════════════════════════════════════════════════════════════════════

def _model_path(regime: str) -> str:
    return os.path.join(ENGINE_DIR, f"xgb_{regime}.pkl")

def _ppo_path() -> str:
    return os.path.join(ENGINE_DIR, "ppo_sizing")

# In-memory model cache — load once from disk, reuse every prediction
# Cleared and reloaded whenever models are retrained
_model_cache: dict[str, tuple] = {}

def _load_models_into_cache():
    """Load all saved models from disk into memory. Called on startup and after retrain."""
    global _model_cache
    _model_cache = {}
    loaded = []
    for regime in REGIMES:
        p = _model_path(regime)
        if os.path.exists(p):
            try:
                _model_cache[regime] = pickle.load(open(p, "rb"))
                loaded.append(regime)
            except Exception as e:
                log(f"  [ML-ENGINE] Could not load {regime} model: {e}")
    if loaded:
        log(f"  [ML-ENGINE] Loaded models from disk: {', '.join(loaded)}")


def _platt_calibrate(base_model, X_val, y_val, n_classes=3):
    """
    Manual Platt scaling — fits one LogisticRegression per class on the
    validation-set predictions of base_model.  Works with any sklearn version
    (CalibratedClassifierCV dropped cv='prefit' in sklearn 1.8).
    Returns a list of fitted calibrators.
    """
    from sklearn.linear_model import LogisticRegression
    raw = base_model.predict_proba(X_val)          # (n_val, n_classes)
    cals = []
    for k in range(n_classes):
        y_bin = (y_val == k).astype(int)
        lr    = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        if y_bin.sum() >= 2 and (1 - y_bin).sum() >= 2:
            lr.fit(raw[:, k:k+1], y_bin)
        cals.append(lr)
    return cals


def _apply_calibration(base_model, cals, X) -> np.ndarray:
    """Apply Platt calibration to raw model probabilities."""
    raw = base_model.predict_proba(X)              # (n, n_classes)
    if not cals:
        return raw
    cal = np.zeros_like(raw)
    for k, lr in enumerate(cals):
        try:
            cal[:, k] = lr.predict_proba(raw[:, k:k+1])[:, 1]
        except Exception:
            cal[:, k] = raw[:, k]
    # Re-normalise rows to sum to 1
    row_sum = cal.sum(axis=1, keepdims=True)
    return cal / np.where(row_sum > 0, row_sum, 1.0)


def _load_actual_trades() -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """
    Load completed trades from ml_trades.csv.
    Returns (X, y, weights, feature_names) where:
      - y uses the same 3-class scheme: SELL=0, HOLD=1, BUY=2
      - weights are high (10×) so the model prioritises real outcomes
    Returns empty arrays if not enough data.
    """
    if not os.path.exists(DATA_FILE):
        return np.array([]), np.array([]), np.array([]), []
    try:
        df = pd.read_csv(DATA_FILE, encoding="utf-8")
        df["outcome"] = pd.to_numeric(df["outcome"], errors="coerce")
        df = df[df["outcome"].isin([0, 1])].copy()
        df["outcome"] = df["outcome"].astype(int)

        available = [f for f in FEATURE_COLS if f in df.columns]
        df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=available + ["outcome"])

        if len(df) < 5:
            return np.array([]), np.array([]), np.array([]), available

        # Map outcome + side to 3-class label
        # Long WIN  → BUY (2),  Long LOSS → SELL (0)
        # Short WIN → SELL (0), Short LOSS → BUY (2)
        def _to_class(row):
            is_short = str(row.get("side", "long")).strip() == "short"
            won      = int(row["outcome"]) == 1
            if not is_short:
                return 2 if won else 0    # long: win→BUY, loss→SELL
            else:
                return 0 if won else 2    # short: win→SELL, loss→BUY

        df["y"] = df.apply(_to_class, axis=1)

        X       = df[available].values.astype(float)
        y       = df["y"].values
        # Actual trade weight = 10× — these are real outcomes, not mechanical labels
        weights = np.full(len(y), 10.0)

        log(f"    [ML] Loaded {len(df)} actual trade outcomes "
            f"({int(df['outcome'].sum())} wins / {int((1-df['outcome']).sum())} losses)")
        return X, y, weights, available
    except Exception as e:
        log(f"    [ML] Could not load actual trades: {e}")
        return np.array([]), np.array([]), np.array([]), []


def _train_direction_models(bars_by_symbol: dict[str, pd.DataFrame]):
    """
    Train one XGBoost + Platt calibrator per regime on historical bars.
    Uses walk-forward TimeSeriesSplit: train on past, calibrate on most-recent
    held-out fold, then refit final model on all data.

    bars_by_symbol: {symbol: raw_ohlcv_df}
    """
    from sklearn.model_selection import TimeSeriesSplit
    import xgboost as xgb

    log("  [ML-ENGINE] Building feature matrix from bars...")
    all_frames = []

    for sym, raw in bars_by_symbol.items():
        if raw is None or len(raw) < 60:          # lowered from 250
            continue
        try:
            feat = compute_features(raw)
            feat["label"]  = make_labels(feat, LOOKAHEAD)
            feat["regime"] = _tag_regime(feat)
            feat["symbol"] = sym
            # Drop NaN rows but keep at least 50 rows
            avail = [f for f in FEATURE_COLS if f in feat.columns]
            clean = feat.dropna(subset=avail + ["label"])
            if len(clean) >= 50:
                all_frames.append(clean)
            else:
                log(f"  [ML-ENGINE] {sym}: only {len(clean)} clean rows after dropna — skip")
        except Exception as e:
            log(f"  [ML-ENGINE] Feature error {sym}: {e}")

    if not all_frames:
        log("  [ML-ENGINE] No usable bars — aborting training")
        return

    full = pd.concat(all_frames, ignore_index=False).sort_index()
    full = full.replace([np.inf, -np.inf], np.nan)
    available = [f for f in FEATURE_COLS if f in full.columns]
    full = full.dropna(subset=available + ["label"])
    log(f"  [ML-ENGINE] {len(full)} labeled bars across {len(bars_by_symbol)} symbols")

    label_map = {-1: 0, 0: 1, 1: 2}          # SELL=0, HOLD=1, BUY=2
    full["y"]  = full["label"].map(label_map)

    # ── Load actual trade outcomes and blend in ───────────────────────────────
    X_actual, y_actual, w_actual, actual_feats = _load_actual_trades()

    for regime in REGIMES:
        if regime == "all":
            subset = full
        else:
            subset = full[full["regime"] == regime]

        if len(subset) < 100:
            log(f"  [ML-ENGINE] {regime}: only {len(subset)} bars — skipping (need 100+)")
            continue

        X = subset[available].values.astype(float)
        y = subset["y"].values

        # Walk-forward split: last fold = calibration set, rest = train
        tss = TimeSeriesSplit(n_splits=5)
        train_idx = val_idx = None
        for ti, vi in tss.split(X):
            train_idx, val_idx = ti, vi    # keep last split

        X_train, y_train = X[train_idx], y[train_idx]
        X_val,   y_val   = X[val_idx],   y[val_idx]

        # Class weights to counter HOLD majority
        counts   = np.bincount(y_train, minlength=3)
        weights  = np.where(counts > 0, len(y_train) / (3 * counts), 1.0)
        sw_train = weights[y_train]

        # Recency weights — linearly scale to 3× for most recent bars
        ages   = np.arange(len(y_train))
        recency= 1.0 + 2.0 * ages / max(ages[-1], 1)
        sw_train = sw_train * recency

        # ── Blend in actual trade outcomes (10× weight each) ─────────────────
        if len(X_actual) > 0 and actual_feats:
            # Align features — pad missing cols with 0
            X_act_aligned = np.zeros((len(X_actual), len(available)))
            for i, f in enumerate(actual_feats):
                if f in available:
                    j = available.index(f)
                    X_act_aligned[:, j] = X_actual[:, i]
            X_train  = np.vstack([X_train, X_act_aligned])
            y_train  = np.concatenate([y_train, y_actual])
            sw_train = np.concatenate([sw_train, w_actual])
            log(f"  [ML-ENGINE] {regime}: blended {len(X_actual)} real trades (10× weight)")

        base = xgb.XGBClassifier(
            n_estimators   = 200,
            max_depth      = 3,           # shallow — avoids overfit on intraday noise
            learning_rate  = 0.05,
            subsample      = 0.8,
            colsample_bytree=0.7,
            min_child_weight=10,
            use_label_encoder=False,
            eval_metric    = "mlogloss",
            objective      = "multi:softprob",
            num_class      = 3,
            random_state   = 42,
            verbosity      = 0,
        )
        base.fit(X_train, y_train, sample_weight=sw_train)

        # Platt calibration on held-out val fold (prevents train-set leakage)
        cals = _platt_calibrate(base, X_val, y_val, n_classes=3)

        # Log feature importances
        imp  = base.feature_importances_
        top5 = sorted(zip(available, imp), key=lambda x: -x[1])[:5]
        log(f"  [ML-ENGINE] {regime} ({len(subset)} bars) trained | "
            f"top features: {', '.join(f'{n}={v:.3f}' for n,v in top5)}")

        # Save tuple: (base_model, calibrators, feature_names)
        with open(_model_path(regime), "wb") as f:
            pickle.dump((base, cals, available), f)

    log("  [ML-ENGINE] Direction models saved.")
    _load_models_into_cache()   # hot-reload into memory immediately


def _tag_regime(feat: pd.DataFrame) -> pd.Series:
    """Assign a regime label to each bar based on its own ATR and ADX."""
    atr_ratio = feat.get("atr_vs_avg", pd.Series(1.0, index=feat.index))
    adx       = feat.get("adx",        pd.Series(20.0, index=feat.index))
    tod       = feat.get("time_of_day",pd.Series(0.5,  index=feat.index))

    regime = pd.Series("ranging", index=feat.index, dtype=object)
    regime[tod < 6/78]         = "opening"            # first 30 min
    regime[atr_ratio > 2.0]    = "volatile"
    regime[(adx > 25) & (regime == "ranging")] = "trending"
    return regime


def _predict_direction(features_row: dict, regime: str) -> tuple[str, float]:
    """
    Run the calibrated classifier for the given regime.
    Returns (signal, confidence) where signal ∈ {"buy","sell","hold"}.
    """
    for r in [regime, "all"]:
        saved = _model_cache.get(r)
        if saved is None:
            continue
        try:
            # Support both old (model, feats) and new (base, cals, feats) format
            if len(saved) == 3:
                base, cals, feat_names = saved
            else:
                base, feat_names = saved
                cals = []
            x      = np.array([[features_row.get(f, 0.0) for f in feat_names]], dtype=float)
            x      = np.nan_to_num(x)
            proba  = _apply_calibration(base, cals, x)[0]
            idx    = int(np.argmax(proba))
            conf   = float(proba[idx])
            signal = ["sell", "hold", "buy"][idx]
            return signal, conf
        except Exception as e:
            log(f"  [ML-ENGINE] predict error ({r}): {e}")

    return "hold", 0.5


def _predict_proba(features_row: dict, regime: str):
    """
    Returns calibrated class probabilities {"sell","hold","buy"} for the regime,
    or None if no model is available. Lets callers use the bullish/bearish *lean*
    instead of just the argmax label (HOLD dominates, so argmax is rarely buy).
    """
    for r in [regime, "all"]:
        saved = _model_cache.get(r)
        if saved is None:
            continue
        try:
            if len(saved) == 3:
                base, cals, feat_names = saved
            else:
                base, feat_names = saved
                cals = []
            x = np.nan_to_num(np.array([[features_row.get(f, 0.0) for f in feat_names]], dtype=float))
            p = _apply_calibration(base, cals, x)[0]
            return {"sell": float(p[0]), "hold": float(p[1]), "buy": float(p[2])}
        except Exception as e:
            log(f"  [ML-ENGINE] proba error ({r}): {e}")
    return None


# ══════════════════════════════════════════════════════════════════════════════
# 2.  PPO SIZING AGENT
# ══════════════════════════════════════════════════════════════════════════════

def _train_ppo(records: list[dict]):
    """Train / retrain the PPO sizing agent from completed trade records."""
    if len(records) < 30:
        log(f"  [ML-ENGINE] PPO: need 30+ records, have {len(records)} — skipping")
        return
    try:
        from stable_baselines3 import PPO
        from ml_ppo_env import SizingEnv

        env   = SizingEnv(records)
        model = PPO("MlpPolicy", env,
                    n_steps=512, batch_size=64, n_epochs=10,
                    learning_rate=3e-4, gamma=0.99,
                    policy_kwargs={"net_arch": [64, 64]},
                    verbose=0)
        model.learn(total_timesteps=max(10_000, len(records) * 100))
        model.save(_ppo_path())
        log(f"  [ML-ENGINE] PPO retrained on {len(records)} trade records.")
    except Exception as e:
        log(f"  [ML-ENGINE] PPO training error: {e}")


def _ppo_fraction(obs: np.ndarray) -> float:
    """Get PPO action → fraction. Falls back to ATR-based sizing."""
    p = _ppo_path() + ".zip"
    if not os.path.exists(p):
        return _atr_fraction(float(obs[2]))         # obs[2] = atr_norm
    try:
        from stable_baselines3 import PPO
        model  = PPO.load(_ppo_path())
        action, _ = model.predict(obs, deterministic=True)
        return int(action) / 10.0
    except Exception:
        return _atr_fraction(float(obs[2]))


def _atr_fraction(atr_norm: float) -> float:
    """ATR-based fallback: risk 1% of capital per ATR unit (capped at 7%)."""
    atr_pct = atr_norm * 0.05                # un-normalise (atr_norm = atr/0.05)
    if atr_pct <= 0:
        return 0.05
    fraction = min(0.01 / max(atr_pct * 1.5, 1e-4), 0.07)
    return round(fraction, 3)


# ══════════════════════════════════════════════════════════════════════════════
# 3.  TRADE LOG  (compatible with old ml_filter.py)
# ══════════════════════════════════════════════════════════════════════════════

FIELDNAMES = FEATURE_COLS + ["timestamp", "symbol", "side", "regime", "outcome"]

def _count_completed() -> int:
    if not os.path.exists(DATA_FILE):
        return 0
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            return sum(1 for r in csv.DictReader(f) if r.get("outcome","") in ("0","1"))
    except Exception:
        return 0


def log_entry(symbol: str, side: str, price: float, indicators: dict, extended: bool):
    """Log trade entry — computes all 38 features from cached bars for accurate learning."""
    row = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
           "symbol": symbol, "side": side, "regime": _regime_now, "outcome": ""}

    # ── Compute full feature set from cached bars (same as training) ──────────
    feat_computed = False
    try:
        from strategy import _cache_5m as _stock_cache
        raw = _stock_cache.get(symbol)
        if raw is not None and len(raw) >= 60:
            feat_df  = compute_features(raw)
            last_row = feat_df.iloc[-1]
            for f in FEATURE_COLS:
                if f in feat_df.columns:
                    val = last_row[f]
                    row[f] = float(val) if pd.notna(val) else 0.0
                else:
                    row[f] = 0.0
            feat_computed = True
    except Exception:
        pass

    if not feat_computed:
        # Fallback to indicators dict if bars unavailable
        for feat in FEATURE_COLS:
            row[feat] = 0.0
        row["rsi"]          = indicators.get("rsi", 50)
        row["volume_ratio"] = indicators.get("volume", 1) / max(indicators.get("vol_avg", 1), 1e-9)
        row["atr_pct"]      = indicators.get("atr", 0) / max(price, 1e-9)

    write_header = not os.path.exists(DATA_FILE)
    with open(DATA_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    log(f"    [ML] entry logged {symbol} ({side}, regime={_regime_now}, features={'full' if feat_computed else 'partial'})")


def log_outcome(symbol: str, pnl: float):
    """Record trade outcome and trigger retraining if threshold reached."""
    if not os.path.exists(DATA_FILE):
        return

    rows, updated, entry_row = [], False, None
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["symbol"] == symbol and row["outcome"] == "" and not updated:
                row["outcome"] = "1" if pnl > 0 else "0"
                entry_row = row
                updated = True
            rows.append(row)

    if not updated:
        return

    with open(DATA_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    result = "WIN" if pnl > 0 else "LOSS"
    log(f"    [ML] outcome {symbol} → {result} (${pnl:+.2f})")

    # Buffer for PPO training
    def _sf(val, default=0.0):
        """Safe float — returns default for empty strings or non-numeric values."""
        try:
            return float(val)
        except (ValueError, TypeError):
            return default

    if entry_row:
        atr_pct = _sf(entry_row.get("atr_pct"), 0.01)
        _ppo_records.append({
            "classifier_prob": _sf(entry_row.get("rsi"), 50) / 100,
            "signal_dir":      1 if entry_row.get("side", "long") == "long" else -1,
            "atr_pct":         atr_pct,
            "vix_proxy":       _sf(entry_row.get("atr_vs_avg"), 1.0),
            "open_pos":        0,
            "cash_ratio":      0.95,
            "drawdown":        0.0,
            "time_of_day":     _sf(entry_row.get("time_of_day"), 0.5),
            "actual_return":   pnl / max(abs(pnl), 1e-6) * abs(atr_pct),
        })
        _save_ppo_records(_ppo_records)

    total   = _count_completed()
    since   = _completed_since_last_retrain()   # computed from disk — survives restart
    log(f"    [ML] total={total} completed, {since}/{RETRAIN_EVERY} since last retrain")
    if total >= ML_MIN_TRADES and since >= RETRAIN_EVERY:
        log("  [ML-ENGINE] Retraining triggered...")
        try:
            from strategy import _cache_5m
            if _cache_5m:
                _train_direction_models(_cache_5m)
        except Exception as e:
            log(f"  [ML-ENGINE] Direction retrain error: {e}")
        _train_ppo(_ppo_records)


# ══════════════════════════════════════════════════════════════════════════════
# 4.  PUBLIC INTERFACE  (called by main.py — same signature as ml_filter.py)
# ══════════════════════════════════════════════════════════════════════════════

def should_trade(indicators: dict, price: float, extended: bool,
                 side: str = "long", symbol: str = "") -> tuple[bool, float]:
    """
    Returns (allow_trade, position_size_multiplier).
    multiplier: 0.0 = blocked, 0.5 = half size, 1.0 = normal, 1.5 = high conviction.
    """
    global _regime_now

    # Update regime from SPY cache
    try:
        from strategy import _cache_5m
        spy_df = _cache_5m.get("SPY")
        _regime_now = detect_regime(spy_df, bars_since_open(spy_df))
    except Exception:
        _cache_5m = {}

    # ── Compute real features from cached bars (same as training) ─────────────
    feat_row = {f: 0.0 for f in FEATURE_COLS}
    try:
        from strategy import _cache_5m as _stock_cache
        raw = _stock_cache.get(symbol) if symbol else None
        if raw is not None and len(raw) >= 60:
            feat_df  = compute_features(raw)
            last_row = feat_df.iloc[-1]
            for f in FEATURE_COLS:
                if f in feat_df.columns:
                    val = last_row[f]
                    feat_row[f] = float(val) if pd.notna(val) else 0.0
        else:
            # Fallback: build from indicators dict (partial features)
            feat_row.update({
                "rsi":            indicators.get("rsi", 50.0),
                "atr_pct":        indicators.get("atr", 0) / max(price, 1e-9),
                "volume_ratio":   indicators.get("volume", 1) / max(indicators.get("vol_avg", 1), 1e-9),
                "price_vs_ema9":  (indicators.get("ema_fast", price) - price) / max(price, 1e-9),
                "macd_hist_pct":  indicators.get("macd_hist", 0) / max(price, 1e-9),
                "bb_pct_b":       _bb_position(indicators, price),
                "bullish_candle": indicators.get("bullish_candle", 0),
                "bearish_candle": indicators.get("bearish_candle", 0),
            })
    except Exception as e:
        log(f"    [ML] feature error for {symbol}: {e}")

    feat_row["time_of_day"] = _time_of_day()
    feat_row["day_of_week"] = datetime.now().weekday() / 4.0

    # ── Selectivity gates: trade less, only high-quality setups ───────────────
    from config import ML_MIN_CONFIDENCE, REQUIRE_ML_AGREE, SKIP_OPENING_REGIME

    # Opening regime is a coin flip (49% win rate) → don't trade it.
    if SKIP_OPENING_REGIME and _regime_now == "opening":
        log(f"    [ML] SKIP — opening regime (low edge) for {symbol}")
        return False, 0.0

    # ── Direction model ────────────────────────────────────────────────────────
    signal, conf = _predict_direction(feat_row, _regime_now)

    expected = "buy" if side == "long" else "sell"
    opposite = "sell" if side == "long" else "buy"

    # Hard block if the model predicts the opposite direction at all.
    if signal == opposite and conf >= 0.55:
        log(f"    [ML] BLOCK — model says {signal} (conf={conf:.2f}) vs wanted {expected}")
        return False, 0.0

    # Require the model to AGREE with the trade — no more "uncertain/hold" entries.
    if REQUIRE_ML_AGREE and signal != expected:
        log(f"    [ML] BLOCK — model not confident ({signal}, conf={conf:.2f}); wanted {expected}")
        return False, 0.0

    # Require a minimum confidence even when it agrees.
    if conf < ML_MIN_CONFIDENCE:
        log(f"    [ML] BLOCK — agree but conf {conf:.2f} < {ML_MIN_CONFIDENCE}")
        return False, 0.0

    # Size by confidence (model agrees and clears the confidence bar)
    if conf >= 0.70:
        multiplier = 1.4    # high conviction
    elif conf >= 0.62:
        multiplier = 1.0    # normal
    else:
        multiplier = 0.7    # agrees but modest conviction

    # ── PPO sizing overlay (scales the multiplier further) ──────────────────
    obs = np.array([
        conf,
        1.0 if side == "long" else 0.0,
        float(np.clip(feat_row["atr_pct"] / 0.05, 0, 1)),
        float(np.clip(feat_row.get("atr_vs_avg", 1.0) / 3.0, 0, 1)),
        0.0, 1.0, 0.0,
        feat_row["time_of_day"],
    ], dtype=np.float32)

    ppo_frac   = _ppo_fraction(obs)          # 0–10% of capital
    ppo_mult   = float(np.clip(ppo_frac / 0.05, 0.4, 1.8))
    # Blend ML multiplier with PPO (equal weight)
    multiplier = round((multiplier + ppo_mult) / 2, 2)
    multiplier = float(np.clip(multiplier, 0.4, 1.8))

    log(f"    [ML] regime={_regime_now} {side} signal={signal} conf={conf:.2f} "
        f"PPO={ppo_frac*100:.1f}% -> mult={multiplier:.2f}x OK")
    return True, multiplier


def current_regime() -> str:
    return _regime_now


# ══════════════════════════════════════════════════════════════════════════════
# 5.  FULL TRAINING ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def nightly_retrain(scan_symbols: list[str]):
    """
    Run after market close every night.
    Fetches 60 days of bars for the FULL watchlist (691 stocks) so the model
    learns from a much broader universe than the 40 stocks scanned intraday.
    Runs in a background thread — does not block trading.
    """
    from config import WATCHLIST
    import pytz, time as _time
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    import os
    from dotenv import load_dotenv
    load_dotenv()

    log("  [ML-ENGINE] === Nightly retrain started ===")

    # Build full universe: watchlist + today's scan symbols (ensure SPY included)
    all_symbols = list(dict.fromkeys(["SPY"] + scan_symbols + WATCHLIST))
    log(f"  [ML-ENGINE] Fetching 60d bars for {len(all_symbols)} symbols (full watchlist)...")

    try:
        ET       = pytz.timezone("America/New_York")
        tf_5m    = TimeFrame(5, TimeFrameUnit.Minute)
        client   = StockHistoricalDataClient(
            os.getenv("ALPACA_API_KEY"),
            os.getenv("ALPACA_SECRET_KEY"),
        )
        start    = datetime.now(pytz.UTC) - timedelta(days=60)
        BATCH    = 30
        training_bars: dict[str, pd.DataFrame] = {}
        ok_count = 0

        for i in range(0, len(all_symbols), BATCH):
            batch = all_symbols[i:i + BATCH]
            try:
                req  = StockBarsRequest(symbol_or_symbols=batch,
                                        timeframe=tf_5m, start=start)
                bars = client.get_stock_bars(req)
                df_all = bars.df
                for sym in batch:
                    try:
                        df = df_all.xs(sym, level="symbol").copy()
                        df.index = pd.to_datetime(df.index, utc=True).tz_convert(ET)
                        df.columns = [c.lower() for c in df.columns]
                        if len(df) >= 60:
                            training_bars[sym] = df
                            ok_count += 1
                    except Exception:
                        pass
            except Exception as e:
                log(f"  [ML-ENGINE] Batch {i//BATCH+1} error: {e}")
            _time.sleep(0.3)   # gentle rate limiting

        log(f"  [ML-ENGINE] Got data for {ok_count}/{len(all_symbols)} symbols")
        if ok_count < 10:
            log("  [ML-ENGINE] Too few symbols — aborting retrain")
            return

        # Train on the large universe (separate from intraday cache)
        _train_direction_models(training_bars)
        _train_ppo(_ppo_records)

        # Auto-backup
        try:
            import ml_backup
            ml_backup.backup()
            log("  [ML-ENGINE] Auto-backup created")
        except Exception:
            pass

        log(f"  [ML-ENGINE] === Nightly retrain complete ({ok_count} symbols, 60d) ===")

    except Exception as e:
        log(f"  [ML-ENGINE] Nightly retrain error: {e}")


def train_all(bars_by_symbol: dict | None = None, force: bool = False):
    """
    Train direction models + PPO.
    On startup: skips training if models exist and are less than 24h old.
    Pass force=True to always retrain (e.g. end-of-day scheduled retrain).
    """
    global _ppo_records

    # Load persisted PPO records on every call
    if not _ppo_records:
        _ppo_records = _load_ppo_records()

    # Check if models are fresh enough to skip retraining
    if not force:
        all_model_path = _model_path("all")
        if os.path.exists(all_model_path):
            age_hours = (datetime.now().timestamp() - os.path.getmtime(all_model_path)) / 3600
            if age_hours < 23:
                log(f"  [ML-ENGINE] Models are {age_hours:.1f}h old — skipping retrain (use force=True to override)")
                log(f"  [ML-ENGINE] Loaded existing models + {len(_ppo_records)} PPO records from disk")
                return

    if bars_by_symbol is None:
        try:
            from strategy import _cache_5m
            bars_by_symbol = _cache_5m
        except Exception:
            log("  [ML-ENGINE] Cannot import _cache_5m")
            return

    log("  [ML-ENGINE] === Full training started ===")
    _train_direction_models(bars_by_symbol)
    if _ppo_records:
        _train_ppo(_ppo_records)
    log("  [ML-ENGINE] === Training complete ===")


# ── Helpers ───────────────────────────────────────────────────────────────────
def _bb_position(ind: dict, price: float) -> float:
    bb_u = ind.get("bb_upper", price * 1.02)
    bb_l = ind.get("bb_lower", price * 0.98)
    rng  = max(bb_u - bb_l, 1e-9)
    return float(np.clip((price - bb_l) / rng, 0, 1))


def _time_of_day() -> float:
    import pytz
    et  = pytz.timezone("America/New_York")
    now = datetime.now(et)
    mins = now.hour * 60 + now.minute - 9 * 60 - 30
    return float(np.clip(mins / 390, 0, 1))


# ── On import: load everything that was saved to disk ─────────────────────────
_load_models_into_cache()
_ppo_records = _load_ppo_records()

completed = _count_completed()
since     = _completed_since_last_retrain()
log(f"  [ML-ENGINE] Startup: {completed} total trades, {since}/{RETRAIN_EVERY} since last retrain")
log(f"  [ML-ENGINE]          {len(_ppo_records)} PPO records, "
    f"{len(_model_cache)} models in memory: {list(_model_cache.keys())}")
