"""
PPO position-sizing environment (Gymnasium).

Observation (8 values, all in [0, 1] or normalised):
  [classifier_prob, signal_direction_norm, atr_norm,
   vix_proxy_norm, open_positions_ratio, cash_ratio,
   portfolio_drawdown_norm, time_of_day]

Action: Discrete 0–10  →  0% … 10% of capital

Reward (fixed design — addresses the quadratic-penalty collapse problem):
  r = sharpe_contribution
    - 0.002 * |fraction - atr_baseline|   # penalise deviation from ATR sizing
    - 0.01  * drawdown_delta              # penalise new drawdown
  No blanket oversizing penalty — agent learns through P&L signal alone.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class SizingEnv(gym.Env):
    """
    Episode = one trade opportunity.
    State is derived from classifier output + portfolio context.
    Reward is the risk-adjusted return of that trade.
    """
    metadata = {"render_modes": []}

    def __init__(self, trade_records: list[dict]):
        """
        trade_records: list of dicts with keys
            classifier_prob, signal_dir (1=BUY,-1=SELL),
            atr_pct, vix_proxy, open_pos (0-20), cash_ratio (0-1),
            drawdown (0-1), time_of_day (0-1),
            actual_return (float, e.g. 0.012 for +1.2%)
        """
        super().__init__()
        self.records  = trade_records
        self.idx      = 0
        self.peak_nav = 1.0
        self.nav      = 1.0

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(8,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(11)   # 0 … 10 → 0% … 10%

    # ── obs / action helpers ──────────────────────────────────────────────────
    @staticmethod
    def _obs(rec: dict) -> np.ndarray:
        return np.array([
            float(rec.get("classifier_prob",  0.5)),
            float(rec.get("signal_dir",       1)) * 0.5 + 0.5,   # -1→0, 1→1
            float(np.clip(rec.get("atr_pct",  0.01) / 0.05, 0, 1)),
            float(np.clip(rec.get("vix_proxy",1.0) / 3.0,   0, 1)),
            float(rec.get("open_pos",         0)) / 20.0,
            float(rec.get("cash_ratio",       1.0)),
            float(np.clip(rec.get("drawdown", 0.0) / 0.2,   0, 1)),
            float(rec.get("time_of_day",      0.5)),
        ], dtype=np.float32)

    # ── gym API ───────────────────────────────────────────────────────────────
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.idx  = 0
        self.nav  = 1.0
        self.peak_nav = 1.0
        obs = self._obs(self.records[0]) if self.records else np.zeros(8, dtype=np.float32)
        return obs, {}

    def step(self, action: int):
        rec      = self.records[self.idx]
        fraction = action / 10.0                         # 0.0 … 1.0 in steps of 0.1

        # ATR-based "fair" sizing baseline (1.5× ATR per unit risk)
        atr_pct      = float(rec.get("atr_pct", 0.01))
        risk_per_unit= atr_pct * 1.5
        atr_baseline = np.clip(0.01 / max(risk_per_unit, 1e-6), 0.01, 0.10)

        # Actual return achieved by the trade (from historical records)
        actual_ret   = float(rec.get("actual_return", 0.0))
        trade_pnl    = fraction * actual_ret             # P&L as fraction of portfolio

        # Portfolio tracking
        self.nav *= (1.0 + trade_pnl)
        self.peak_nav = max(self.peak_nav, self.nav)
        drawdown = (self.peak_nav - self.nav) / self.peak_nav

        # ── Reward ────────────────────────────────────────────────────────────
        # 1. Sharpe-like contribution (direction-aware)
        rolling_vol  = max(abs(actual_ret), 0.002)       # floor at 0.2%
        sharpe_contrib = trade_pnl / rolling_vol

        # 2. Penalty: how far from ATR-based sizing
        sizing_penalty = 0.3 * abs(fraction - atr_baseline)

        # 3. Drawdown increment penalty
        prev_dd      = float(rec.get("drawdown", 0.0))
        dd_delta     = max(0.0, drawdown - prev_dd)
        dd_penalty   = 2.0 * dd_delta

        reward = float(sharpe_contrib - sizing_penalty - dd_penalty)
        reward = np.clip(reward, -5.0, 5.0)             # prevent extreme gradients

        # ── Next state ────────────────────────────────────────────────────────
        self.idx += 1
        done = self.idx >= len(self.records)
        if done:
            obs = np.zeros(8, dtype=np.float32)
        else:
            next_rec = self.records[self.idx].copy()
            next_rec["drawdown"] = drawdown             # pass forward
            obs = self._obs(next_rec)

        info = {"fraction": fraction, "trade_pnl": trade_pnl, "nav": self.nav}
        return obs, reward, done, False, info
