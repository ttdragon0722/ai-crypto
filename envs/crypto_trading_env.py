"""
crypto_trading_env.py
---------------------
OpenAI Gym-compliant trading environment (gymnasium API).
Supports Stage 1 (direction/confidence) and Stage 2 (position sizing) separately.
Each stage has its own action interface; they do NOT share a single step().
"""
from __future__ import annotations

from enum import IntEnum
from typing import Any, Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from data.dataset import MultiSymbolDataset
from envs.reward import RewardCalculator
from envs.spaces import (
    make_observation_space,
    make_action_space_stage1,
    make_action_space_stage2,
)


class Stage(IntEnum):
    DECISION = 1
    POSITION = 2


class CryptoTradingEnv(gym.Env):
    """
    Multi-symbol crypto trading environment.

    Two separate step interfaces:
        step_stage1(action) — Direction + Confidence
        step_stage2(action) — Position size, leverage, TP/SL

    The gymnasium standard step() delegates to the active stage.
    Set active stage via env.set_stage(Stage.DECISION | Stage.POSITION).

    Parameters
    ----------
    dataset      : MultiSymbolDataset
    window_size  : number of candles in observation
    embedding_dim: symbol embedding vector size (must match model)
    account_state_dim : dims for account state (balance, position, pnl, leverage)
    initial_balance   : starting capital in USDT
    trading_fee       : per-trade fee fraction
    direction_threshold : |direction| below this → HOLD
    reward_cfg   : kwargs forwarded to RewardCalculator
    stage        : active stage (default DECISION)
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        dataset: MultiSymbolDataset,
        window_size: int = 60,
        embedding_dim: int = 8,
        account_state_dim: int = 4,
        initial_balance: float = 10_000.0,
        trading_fee: float = 0.00055,
        direction_threshold: float = 0.10,
        reward_cfg: Optional[dict] = None,
        stage: Stage = Stage.DECISION,
    ) -> None:
        super().__init__()

        self._dataset = dataset
        self._window_size = window_size
        self._embedding_dim = embedding_dim
        self._account_state_dim = account_state_dim
        self._initial_balance = initial_balance
        self._fee = trading_fee
        self._dir_thresh = direction_threshold
        self._active_stage = stage

        reward_kwargs = reward_cfg or {}
        self._reward_calc = RewardCalculator(**reward_kwargs)

        # Infer n_features from a representative symbol
        sample_sym = dataset.symbols[0]
        n_features = len(dataset.get_df(sample_sym).columns)
        self._n_features = n_features

        # Observation space is identical for both stages.
        # Uses n_symbols (one-hot size) — embed_dim is handled inside the network.
        self.observation_space: spaces.Box = make_observation_space(
            window_size=window_size,
            n_features=n_features,
            n_symbols=dataset.n_symbols,
            account_state_dim=account_state_dim,
        )

        # Both action spaces defined; active one is selected by set_stage()
        self._action_space_s1 = make_action_space_stage1()
        self._action_space_s2 = make_action_space_stage2()
        self.action_space = (
            self._action_space_s1 if stage == Stage.DECISION else self._action_space_s2
        )

        # Episode state (initialized in reset)
        self._symbol: str = ""
        self._idx: int = 0
        self._balance: float = initial_balance
        self._position: float = 0.0       # positive = long, negative = short, 0 = flat
        self._entry_price: float = 0.0
        self._leverage: float = 1.0
        self._tp: float = 0.0
        self._sl: float = 0.0
        self._rng: np.random.Generator = np.random.default_rng()

        # Latest Stage 1 decision (used by Stage 2)
        self._last_direction: float = 0.0
        self._last_confidence: float = 0.0

    # ------------------------------------------------------------------
    # Stage management
    # ------------------------------------------------------------------

    def set_stage(self, stage: Stage) -> None:
        self._active_stage = stage
        self.action_space = (
            self._action_space_s1 if stage == Stage.DECISION else self._action_space_s2
        )

    # ------------------------------------------------------------------
    # gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._rng = np.random.default_rng(seed)

        # Sample a random symbol and starting index
        self._symbol = self._dataset.sample_symbol(self._rng)
        df = self._dataset.get_df(self._symbol)
        self._idx = int(self._rng.integers(self._window_size, len(df) - 1))

        # Reset account state
        self._balance = self._initial_balance
        self._position = 0.0
        self._entry_price = 0.0
        self._leverage = 1.0
        self._tp = 0.0
        self._sl = 0.0
        self._last_direction = 0.0
        self._last_confidence = 0.0

        self._reward_calc.reset(self._balance)

        obs = self._build_observation()
        return obs, {"symbol": self._symbol, "idx": self._idx}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Delegates to the active stage's step method."""
        if self._active_stage == Stage.DECISION:
            return self.step_stage1(action)
        return self.step_stage2(action)

    def step_stage1(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Stage 1: Decision step.
        action = [direction ∈ [-1,1], confidence ∈ [0,1]]

        Reward is based on directional accuracy vs next-step return.
        """
        direction = float(np.clip(action[0], -1.0, 1.0))
        confidence = float(np.clip(action[1], 0.0, 1.0))

        self._last_direction = direction
        self._last_confidence = confidence

        df = self._dataset.get_df(self._symbol)
        current_close = float(df["close"].iloc[self._idx])

        # Advance one step
        self._idx += 1
        terminated = self._idx >= len(df) - 1
        next_close = float(df["close"].iloc[min(self._idx, len(df) - 1)])

        # Directional reward: correct sign alignment with actual return
        # Clip actual_return to prevent extreme market moves from exploding reward
        actual_return = (next_close - current_close) / (current_close + 1e-8)
        actual_return = float(np.clip(actual_return, -0.1, 0.1))  # max ±10% per bar
        predicted_sign = np.sign(direction) if abs(direction) > self._dir_thresh else 0
        actual_sign = np.sign(actual_return)
        raw_reward = float(predicted_sign == actual_sign) * confidence * abs(actual_return)
        direction_reward = float(np.clip(raw_reward, -1.0, 1.0))  # hard clip per step

        obs = self._build_observation()
        info = {
            "symbol": self._symbol,
            "idx": self._idx,
            "direction": direction,
            "confidence": confidence,
            "actual_return": actual_return,
        }
        return obs, direction_reward, terminated, False, info

    def step_stage2(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Stage 2: Position sizing step.
        action = [position_size ∈ [0,1], leverage ∈ [1,10], tp ∈ [0.005,0.5], sl ∈ [0.005,0.5]]

        Executes a trade based on Stage 1 direction, then advances to next candle.
        Reward is Sharpe-based risk-adjusted return.
        """
        pos_size = float(np.clip(action[0], 0.0, 1.0))
        leverage = float(np.clip(action[1], 1.0, 10.0))
        tp_ratio = float(np.clip(action[2], 0.005, 0.5))
        sl_ratio = float(np.clip(action[3], 0.005, 0.5))

        df = self._dataset.get_df(self._symbol)
        current_close = float(df["close"].iloc[self._idx])

        direction = self._last_direction
        trade_direction = 0
        if abs(direction) > self._dir_thresh:
            trade_direction = 1 if direction > 0 else -1

        transaction_cost = 0.0
        step_return = 0.0

        if trade_direction != 0 and pos_size > 0:
            capital_used = self._balance * pos_size
            transaction_cost = capital_used * self._fee * leverage
            self._balance -= transaction_cost

            self._idx += 1
            terminated = self._idx >= len(df) - 1
            next_close = float(df["close"].iloc[min(self._idx, len(df) - 1)])

            raw_return = (next_close - current_close) / (current_close + 1e-8)
            leveraged_return = raw_return * leverage * trade_direction

            # Clamp by TP/SL
            leveraged_return = float(np.clip(leveraged_return, -sl_ratio, tp_ratio))
            pnl = capital_used * leveraged_return
            self._balance += pnl
            step_return = leveraged_return
        else:
            self._idx += 1
            terminated = self._idx >= len(df) - 1
            step_return = 0.0

        self._balance = max(self._balance, 0.0)
        reward = self._reward_calc.update(step_return, self._balance, transaction_cost)

        obs = self._build_observation()
        info = {
            "symbol": self._symbol,
            "idx": self._idx,
            "balance": self._balance,
            "step_return": step_return,
            "transaction_cost": transaction_cost,
            "leverage": leverage,
        }
        return obs, reward, terminated, False, info

    def render(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Observation construction
    # ------------------------------------------------------------------

    def _build_observation(self) -> np.ndarray:
        """Concatenate [flattened window | symbol_embedding | account_state]."""
        window, symbol_vec, _ = self._dataset.get_window(
            self._symbol, self._idx, self._window_size
        )
        # Learned embedding is handled externally by the model; env provides one-hot
        # The model will replace symbol_vec with learned embedding before network pass

        account_state = self._build_account_state()

        obs = np.concatenate([
            window.flatten(),
            symbol_vec.astype(np.float32),
            account_state,
        ])
        return obs.astype(np.float32)

    def _build_account_state(self) -> np.ndarray:
        """
        Returns [balance_ratio, position_side, unrealized_pnl_ratio, leverage_used]
        as float32 array of shape (account_state_dim,).
        """
        balance_ratio = self._balance / (self._initial_balance + 1e-8)
        position_side = float(np.sign(self._position))
        unrealized_pnl_ratio = 0.0   # simplified; full PnL tracking in Stage 2
        leverage_used = self._leverage / 10.0  # normalize by max leverage

        state = np.array(
            [balance_ratio, position_side, unrealized_pnl_ratio, leverage_used],
            dtype=np.float32,
        )
        # Pad or truncate to account_state_dim
        if len(state) < self._account_state_dim:
            state = np.concatenate([state, np.zeros(self._account_state_dim - len(state), dtype=np.float32)])
        return state[: self._account_state_dim]
