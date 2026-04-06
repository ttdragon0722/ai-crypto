"""
position_agent.py
-----------------
Stage 2: SAC-based Position Agent.
Receives Stage 1 output as part of observation, outputs
(position_size, leverage, tp_ratio, sl_ratio).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch

from models.networks import SymbolEmbedding
from train.sac import SACAgent, ReplayBuffer


class PositionAgent:
    """
    Wraps SACAgent for Stage 2 position sizing.

    Action space: Box([0,1,0.005,0.005], [1,10,0.5,0.5])
        dim 0 — position_size ∈ [0,   1]
        dim 1 — leverage      ∈ [1,  10]
        dim 2 — tp_ratio      ∈ [0.005, 0.5]
        dim 3 — sl_ratio      ∈ [0.005, 0.5]

    The observation fed to this agent is the standard env observation
    PLUS the (direction, confidence) output from Stage 1, concatenated
    at the end before the account state.

    Parameters
    ----------
    obs_dim        : base observation dim (same as Stage 1)
    stage1_dim     : extra dims from Stage 1 output (default 2)
    embed_dim      : symbol embedding dim
    n_symbols      : number of distinct symbols
    hidden_dim     : MLP hidden width
    sac_kwargs     : forwarded to SACAgent
    shared_embedding: share SymbolEmbedding with DecisionAgent
    device         : torch device
    """

    ACTION_DIM = 4
    ACTION_LOW = torch.tensor([0.0, 1.0, 0.005, 0.005])
    ACTION_HIGH = torch.tensor([1.0, 10.0, 0.5, 0.5])

    def __init__(
        self,
        obs_dim: int,
        stage1_dim: int = 2,
        embed_dim: int = 8,
        n_symbols: int = 5,
        hidden_dim: int = 256,
        sac_kwargs: Optional[dict] = None,
        shared_embedding: Optional[SymbolEmbedding] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        kwargs = sac_kwargs or {}
        # Observation for Stage 2 includes Stage 1 action appended
        augmented_obs_dim = obs_dim + stage1_dim

        self._agent = SACAgent(
            obs_dim=augmented_obs_dim,
            embed_dim=embed_dim,
            action_dim=self.ACTION_DIM,
            n_symbols=n_symbols,
            hidden_dim=hidden_dim,
            action_low=self.ACTION_LOW,
            action_high=self.ACTION_HIGH,
            shared_embedding=shared_embedding,
            device=device,
            **kwargs,
        )
        self._device = self._agent._device
        self._stage1_dim = stage1_dim

    # ------------------------------------------------------------------
    # Observation augmentation
    # ------------------------------------------------------------------

    @staticmethod
    def augment_obs(
        base_obs: np.ndarray, stage1_action: np.ndarray
    ) -> np.ndarray:
        """Concatenate Stage 1 output to base observation."""
        return np.concatenate([base_obs, stage1_action.astype(np.float32)])

    # ------------------------------------------------------------------
    # Delegation to SACAgent
    # ------------------------------------------------------------------

    @property
    def embedding(self) -> SymbolEmbedding:
        return self._agent.embedding

    def select_action(self, obs: np.ndarray, symbol_idx: int) -> np.ndarray:
        return self._agent.select_action(obs, symbol_idx)

    def get_deterministic_action(self, obs: np.ndarray, symbol_idx: int) -> np.ndarray:
        return self._agent.get_deterministic_action(obs, symbol_idx)

    def update(self, replay_buffer: ReplayBuffer, batch_size: int = 256) -> dict[str, float]:
        return self._agent.update(replay_buffer, batch_size)

    def save(self, path: str | Path) -> None:
        self._agent.save(str(path))

    def load(self, path: str | Path) -> None:
        self._agent.load(str(path))

    # ------------------------------------------------------------------
    # Signal interpretation
    # ------------------------------------------------------------------

    @staticmethod
    def interpret(action: np.ndarray) -> dict:
        """
        Convert raw action to human-readable position sizing dict.

        Returns
        -------
        dict with keys: position_size, leverage, take_profit, stop_loss
        """
        return {
            "position_size": float(np.clip(action[0], 0.0, 1.0)),
            "leverage": float(np.clip(action[1], 1.0, 10.0)),
            "take_profit": float(np.clip(action[2], 0.005, 0.5)),
            "stop_loss": float(np.clip(action[3], 0.005, 0.5)),
        }
