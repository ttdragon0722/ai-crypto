"""
spaces.py
---------
Factory functions for Observation and Action space definitions.
All space construction is config-driven — no magic numbers in this file.
"""
from __future__ import annotations

import numpy as np
from gymnasium import spaces


def make_observation_space(
    window_size: int,
    n_features: int,
    n_symbols: int,
    account_state_dim: int,
) -> spaces.Box:
    """
    Build the observation space.

    Observation vector layout:
        [flattened window  — window_size * n_features]
        [symbol one-hot    — n_symbols]
        [account_state     — account_state_dim]

    Note: the symbol one-hot (size=n_symbols) is what the env actually outputs.
    The learned SymbolEmbedding (size=embed_dim) is concatenated inside the
    network forward pass, NOT stored in the observation vector.

    Returns
    -------
    spaces.Box with shape (obs_dim,) and dtype float32
    """
    obs_dim = window_size * n_features + n_symbols + account_state_dim
    return spaces.Box(
        low=-np.inf,
        high=np.inf,
        shape=(obs_dim,),
        dtype=np.float32,
    )


def make_action_space_stage1() -> spaces.Box:
    """
    Stage 1: Decision Agent action space.
        dim 0 — direction  ∈ [-1.0, 1.0]   (negative=short, positive=long)
        dim 1 — confidence ∈ [ 0.0, 1.0]

    Returns spaces.Box of shape (2,)
    """
    low = np.array([-1.0, 0.0], dtype=np.float32)
    high = np.array([1.0, 1.0], dtype=np.float32)
    return spaces.Box(low=low, high=high, dtype=np.float32)


def make_action_space_stage2() -> spaces.Box:
    """
    Stage 2: Position Agent action space.
        dim 0 — position_size ∈ [0.0,  1.0]   (fraction of capital)
        dim 1 — leverage      ∈ [1.0, 10.0]
        dim 2 — tp_ratio      ∈ [0.005, 0.5]  (take-profit %)
        dim 3 — sl_ratio      ∈ [0.005, 0.5]  (stop-loss %)

    Returns spaces.Box of shape (4,)
    """
    low = np.array([0.0, 1.0, 0.005, 0.005], dtype=np.float32)
    high = np.array([1.0, 10.0, 0.5, 0.5], dtype=np.float32)
    return spaces.Box(low=low, high=high, dtype=np.float32)


def obs_dim_from_space(obs_space: spaces.Box) -> int:
    """Return the flat observation dimension."""
    return int(np.prod(obs_space.shape))
