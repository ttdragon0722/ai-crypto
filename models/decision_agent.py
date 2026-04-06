"""
decision_agent.py
-----------------
Stage 1: SAC-based Decision Agent.
Outputs (direction ∈ [-1,1], confidence ∈ [0,1]) for each step.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch

from models.networks import SymbolEmbedding
from train.sac import SACAgent, ReplayBuffer


class DecisionAgent:
    """
    Wraps SACAgent for Stage 1 decision-making.

    Action space: Box([-1, 0], [1, 1])
        dim 0 — direction  ∈ [-1, 1]
        dim 1 — confidence ∈ [ 0, 1]

    Parameters
    ----------
    obs_dim        : flat observation size (window_size * n_features + account_state_dim)
    embed_dim      : symbol embedding dim (must match env_config)
    n_symbols      : number of distinct symbols
    hidden_dim     : MLP hidden width
    sac_kwargs     : forwarded to SACAgent (lr_*, gamma, tau, alpha_init, auto_alpha)
    shared_embedding: share SymbolEmbedding with PositionAgent (pass same instance)
    device         : torch device
    """

    ACTION_DIM = 2
    ACTION_LOW = torch.tensor([-1.0, 0.0])
    ACTION_HIGH = torch.tensor([1.0, 1.0])

    def __init__(
        self,
        obs_dim: int,
        embed_dim: int,
        n_symbols: int,
        hidden_dim: int = 256,
        sac_kwargs: Optional[dict] = None,
        shared_embedding: Optional[SymbolEmbedding] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        kwargs = sac_kwargs or {}
        self._agent = SACAgent(
            obs_dim=obs_dim,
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

    # ------------------------------------------------------------------
    # Delegation to SACAgent
    # ------------------------------------------------------------------

    @property
    def embedding(self) -> SymbolEmbedding:
        return self._agent.embedding

    def select_action(self, obs: np.ndarray, symbol_idx: int) -> np.ndarray:
        """Stochastic action (training)."""
        return self._agent.select_action(obs, symbol_idx)

    def get_deterministic_action(self, obs: np.ndarray, symbol_idx: int) -> np.ndarray:
        """Deterministic action (evaluation / inference)."""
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
    def interpret(action: np.ndarray, direction_threshold: float = 0.10) -> dict:
        """
        Convert raw action to human-readable decision dict.

        Returns
        -------
        dict with keys: decision (Buy/Sell/Hold), direction, confidence
        """
        direction = float(action[0])
        confidence = float(action[1])

        if abs(direction) < direction_threshold:
            decision = "Hold"
        elif direction > 0:
            decision = "Buy"
        else:
            decision = "Sell"

        return {
            "decision": decision,
            "direction": direction,
            "confidence": confidence,
        }
