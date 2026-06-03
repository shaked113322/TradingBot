"""
ml_filter.py — thin compatibility shim.

main.py imports log_entry / log_outcome / should_trade from here.
We delegate everything to ml_engine.py which contains the real logic.
This file can be kept as-is; all improvements go in ml_engine.py.
"""
from ml_engine import log_entry, log_outcome, should_trade, train_all, nightly_retrain, current_regime

__all__ = ["log_entry", "log_outcome", "should_trade", "train_all", "nightly_retrain", "current_regime"]
