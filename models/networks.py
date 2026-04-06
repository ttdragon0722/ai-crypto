"""
networks.py
-----------
Shared neural network components:
    SymbolEmbedding — learned per-symbol embedding
    GaussianActor   — SAC policy network (reparameterization trick)
    TwinCritic      — SAC dual Q-network
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

LOG_STD_MIN = -20
LOG_STD_MAX = 2
EPSILON = 1e-6


# ---------------------------------------------------------------------------
# Symbol Embedding
# ---------------------------------------------------------------------------

class SymbolEmbedding(nn.Module):
    """
    Learned embedding for each trading symbol.
    Replaces the one-hot vector produced by the environment.

    Parameters
    ----------
    n_symbols  : total number of distinct symbols
    embed_dim  : embedding vector dimension
    """

    def __init__(self, n_symbols: int, embed_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(n_symbols, embed_dim)
        nn.init.xavier_uniform_(self.embedding.weight)

    def forward(self, symbol_idx: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        symbol_idx : LongTensor of shape (batch,)

        Returns
        -------
        torch.Tensor of shape (batch, embed_dim)
        """
        return self.embedding(symbol_idx)


# ---------------------------------------------------------------------------
# Shared MLP backbone
# ---------------------------------------------------------------------------

def _build_mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    n_hidden: int = 2,
) -> nn.Sequential:
    """Build a simple MLP with ReLU activations."""
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# Gaussian Actor (SAC)
# ---------------------------------------------------------------------------

class GaussianActor(nn.Module):
    """
    Stochastic policy network using reparameterization trick.
    Outputs a squashed Gaussian action bounded to [low, high].

    Parameters
    ----------
    obs_dim    : flat observation dimension (excluding symbol embedding;
                 embedding is concatenated internally)
    embed_dim  : symbol embedding dimension
    action_dim : output action dimension
    hidden_dim : MLP hidden layer width
    action_low : torch.Tensor of shape (action_dim,)
    action_high: torch.Tensor of shape (action_dim,)
    """

    def __init__(
        self,
        obs_dim: int,
        embed_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        action_low: Optional[torch.Tensor] = None,
        action_high: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self._action_dim = action_dim
        self._embed_dim = embed_dim

        self.trunk = _build_mlp(obs_dim + embed_dim, hidden_dim, hidden_dim)
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

        # Action scale & bias for squashing [-1,1] → [low, high]
        if action_low is not None and action_high is not None:
            scale = (action_high - action_low) / 2.0
            bias = (action_high + action_low) / 2.0
        else:
            scale = torch.ones(action_dim)
            bias = torch.zeros(action_dim)

        self.register_buffer("action_scale", scale.float())
        self.register_buffer("action_bias", bias.float())

    def forward(
        self, obs: torch.Tensor, symbol_embed: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        action   : sampled + squashed action (batch, action_dim)
        log_prob : log probability for entropy calculation (batch,)
        """
        x = torch.cat([obs, symbol_embed], dim=-1)
        h = self.trunk(x)

        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()

        dist = Normal(mean, std)
        x_t = dist.rsample()                      # reparameterization
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias

        # Correct log_prob for tanh squashing
        log_prob = dist.log_prob(x_t)
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + EPSILON)
        log_prob = log_prob.sum(dim=-1)

        return action, log_prob

    def get_action(
        self, obs: torch.Tensor, symbol_embed: torch.Tensor
    ) -> torch.Tensor:
        """Deterministic action (mean, no sampling) — used at inference time."""
        x = torch.cat([obs, symbol_embed], dim=-1)
        h = self.trunk(x)
        mean = self.mean_head(h)
        y = torch.tanh(mean)
        return y * self.action_scale + self.action_bias


# ---------------------------------------------------------------------------
# Twin Critic (SAC)
# ---------------------------------------------------------------------------

class TwinCritic(nn.Module):
    """
    Clipped double Q-network for SAC.
    Q1 and Q2 are independent MLPs; training uses min(Q1, Q2).

    Parameters
    ----------
    obs_dim    : flat observation dimension (excluding embedding)
    embed_dim  : symbol embedding dimension
    action_dim : action vector dimension
    hidden_dim : MLP hidden width
    """

    def __init__(
        self,
        obs_dim: int,
        embed_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        in_dim = obs_dim + embed_dim + action_dim
        self.q1 = _build_mlp(in_dim, hidden_dim, 1)
        self.q2 = _build_mlp(in_dim, hidden_dim, 1)

    def forward(
        self,
        obs: torch.Tensor,
        symbol_embed: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        q1_value : (batch, 1)
        q2_value : (batch, 1)
        """
        x = torch.cat([obs, symbol_embed, action], dim=-1)
        return self.q1(x), self.q2(x)

    def min_q(
        self,
        obs: torch.Tensor,
        symbol_embed: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """Return element-wise min of Q1, Q2 — used for policy update."""
        q1, q2 = self.forward(obs, symbol_embed, action)
        return torch.min(q1, q2)
