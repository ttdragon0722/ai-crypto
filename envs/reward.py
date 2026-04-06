"""
reward.py
---------
Sharpe Ratio rolling reward + Maximum Drawdown penalty module.
All calculations are vectorized — no Python for-loops.

Reward formula:
    r_t = α · SharpeIncrement_t - β · MDDPenalty_t - γ · TransactionCost_t
"""
from __future__ import annotations

from collections import deque

import numpy as np


class RewardCalculator:
    """
    Stateful reward calculator.  Call update() at each step.

    Parameters
    ----------
    alpha        : Sharpe increment weight
    beta         : MDD penalty weight
    gamma        : transaction cost weight
    sharpe_window: rolling window length for Sharpe calculation
    mdd_threshold: drawdown fraction that starts being penalized (e.g. 0.10 = 10%)
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.5,
        gamma: float = 0.001,
        sharpe_window: int = 20,
        mdd_threshold: float = 0.10,
    ) -> None:
        self._alpha = alpha
        self._beta = beta
        self._gamma = gamma
        self._window = sharpe_window
        self._mdd_threshold = mdd_threshold

        self._returns: deque[float] = deque(maxlen=sharpe_window)
        self._prev_sharpe: float = 0.0
        self._peak_value: float = 0.0

    def reset(self, initial_value: float) -> None:
        """Reset internal state at the start of a new episode."""
        self._returns.clear()
        self._prev_sharpe = 0.0
        self._peak_value = initial_value

    def update(
        self,
        step_return: float,
        portfolio_value: float,
        transaction_cost: float = 0.0,
    ) -> float:
        """
        Compute scalar reward for one step.

        Parameters
        ----------
        step_return      : percentage return this step (e.g. 0.005 = +0.5%)
        portfolio_value  : current total portfolio value in USDT
        transaction_cost : absolute cost of any trade executed this step

        Returns
        -------
        float reward
        """
        self._returns.append(step_return)

        sharpe_now = self._rolling_sharpe()
        sharpe_increment = sharpe_now - self._prev_sharpe
        self._prev_sharpe = sharpe_now

        # Update peak for MDD calculation
        self._peak_value = max(self._peak_value, portfolio_value)
        current_drawdown = (self._peak_value - portfolio_value) / (self._peak_value + 1e-8)
        mdd_penalty = max(0.0, current_drawdown - self._mdd_threshold)

        reward = (
            self._alpha * sharpe_increment
            - self._beta * mdd_penalty
            - self._gamma * transaction_cost
        )
        # Hard clip to prevent Q-value divergence from extreme market events
        return float(np.clip(reward, -10.0, 10.0))

    def _rolling_sharpe(self, eps: float = 1e-8) -> float:
        """Compute rolling Sharpe ratio from the current return window."""
        if len(self._returns) < 2:
            return 0.0
        arr = np.array(self._returns, dtype=np.float64)
        mean_r = arr.mean()
        std_r = arr.std() + eps
        # Annualize for 5-min bars: ~105,120 bars/year
        annualize = np.sqrt(len(arr))
        return float(mean_r / std_r * annualize)

    @property
    def current_sharpe(self) -> float:
        return self._rolling_sharpe()

    @property
    def current_mdd(self) -> float:
        return float(self._mdd_threshold)  # placeholder; env tracks actual value
