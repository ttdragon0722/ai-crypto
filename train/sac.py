"""
sac.py
------
SAC algorithm core:
    ReplayBuffer       — off-policy experience storage
    SACAgent           — Actor-Critic + adaptive entropy temperature
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from models.networks import GaussianActor, TwinCritic, SymbolEmbedding


# ---------------------------------------------------------------------------
# Replay Buffer
# ---------------------------------------------------------------------------

@dataclass
class Transition:
    obs: np.ndarray
    symbol_idx: int
    action: np.ndarray
    reward: float
    next_obs: np.ndarray
    next_symbol_idx: int
    done: bool


class ReplayBuffer:
    """
    Circular replay buffer storing flat numpy arrays for efficiency.

    Parameters
    ----------
    capacity   : maximum number of transitions to store
    obs_dim    : flat observation dimension
    action_dim : action dimension
    """

    def __init__(self, capacity: int, obs_dim: int, action_dim: int) -> None:
        self._capacity = capacity
        self._obs_dim = obs_dim
        self._action_dim = action_dim
        self._ptr = 0
        self._size = 0

        self._obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self._rewards = np.zeros((capacity, 1), dtype=np.float32)
        self._dones = np.zeros((capacity, 1), dtype=np.float32)
        self._symbol_idx = np.zeros((capacity,), dtype=np.int64)
        self._next_symbol_idx = np.zeros((capacity,), dtype=np.int64)

    def push(self, t: Transition) -> None:
        self._obs[self._ptr] = t.obs
        self._next_obs[self._ptr] = t.next_obs
        self._actions[self._ptr] = t.action
        self._rewards[self._ptr] = t.reward
        self._dones[self._ptr] = float(t.done)
        self._symbol_idx[self._ptr] = t.symbol_idx
        self._next_symbol_idx[self._ptr] = t.next_symbol_idx

        self._ptr = (self._ptr + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def sample(
        self, batch_size: int, device: torch.device
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        """Sample a random mini-batch. Returns tensors on `device`."""
        idx = np.random.randint(0, self._size, size=batch_size)

        def t(arr: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(arr[idx]).to(device)

        return (
            t(self._obs),
            torch.from_numpy(self._symbol_idx[idx]).long().to(device),
            t(self._actions),
            t(self._rewards),
            t(self._next_obs),
            torch.from_numpy(self._next_symbol_idx[idx]).long().to(device),
            t(self._dones),
        )

    def __len__(self) -> int:
        return self._size


# ---------------------------------------------------------------------------
# SAC Agent
# ---------------------------------------------------------------------------

class SACAgent(nn.Module):
    """
    Full SAC agent with adaptive entropy temperature.

    Parameters
    ----------
    obs_dim        : flat observation dimension (excluding embedding)
    embed_dim      : symbol embedding dimension
    action_dim     : action vector dimension
    n_symbols      : number of distinct trading symbols
    hidden_dim     : MLP hidden width
    lr_actor       : actor learning rate
    lr_critic      : critic learning rate
    lr_alpha       : entropy temperature learning rate
    gamma          : discount factor
    tau            : soft-update coefficient
    alpha_init     : initial entropy temperature
    auto_alpha     : enable adaptive entropy tuning
    action_low     : lower bound of action space (torch.Tensor)
    action_high    : upper bound of action space (torch.Tensor)
    shared_embedding: external SymbolEmbedding to share; None = create own
    device         : torch device
    """

    def __init__(
        self,
        obs_dim: int,
        embed_dim: int,
        action_dim: int,
        n_symbols: int,
        hidden_dim: int = 256,
        lr_actor: float = 3e-4,
        lr_critic: float = 3e-4,
        lr_alpha: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha_init: float = 0.2,
        auto_alpha: bool = True,
        action_low: Optional[torch.Tensor] = None,
        action_high: Optional[torch.Tensor] = None,
        shared_embedding: Optional[SymbolEmbedding] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()

        self._device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._gamma = gamma
        self._tau = tau
        self._auto_alpha = auto_alpha
        self._action_dim = action_dim

        # Embedding (shared or own)
        self.embedding: SymbolEmbedding = (
            shared_embedding
            if shared_embedding is not None
            else SymbolEmbedding(n_symbols, embed_dim)
        )

        # Actor
        self.actor = GaussianActor(
            obs_dim=obs_dim,
            embed_dim=embed_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            action_low=action_low,
            action_high=action_high,
        )

        # Twin Critic + target
        self.critic = TwinCritic(obs_dim, embed_dim, action_dim, hidden_dim)
        self.critic_target = TwinCritic(obs_dim, embed_dim, action_dim, hidden_dim)
        self._hard_update(self.critic_target, self.critic)

        # Entropy temperature α
        self._log_alpha = torch.tensor(
            float(np.log(alpha_init)), requires_grad=True, device=self._device
        )
        self._target_entropy = -float(action_dim)  # heuristic: -dim(A)

        # Move networks to device
        self.to(self._device)

        # Optimizers
        self._opt_actor = optim.Adam(
            list(self.actor.parameters()) + list(self.embedding.parameters()),
            lr=lr_actor,
        )
        self._opt_critic = optim.Adam(self.critic.parameters(), lr=lr_critic)
        self._opt_alpha = optim.Adam([self._log_alpha], lr=lr_alpha)

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    @property
    def alpha(self) -> torch.Tensor:
        return self._log_alpha.exp()

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, symbol_idx: int) -> np.ndarray:
        """Sample action from policy (used during environment interaction)."""
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self._device)
        sym_t = torch.LongTensor([symbol_idx]).to(self._device)
        embed = self.embedding(sym_t)
        action, _ = self.actor(obs_t, embed)
        return action.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def get_deterministic_action(self, obs: np.ndarray, symbol_idx: int) -> np.ndarray:
        """Deterministic action (mean) — used for evaluation/inference."""
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self._device)
        sym_t = torch.LongTensor([symbol_idx]).to(self._device)
        embed = self.embedding(sym_t)
        action = self.actor.get_action(obs_t, embed)
        return action.squeeze(0).cpu().numpy()

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def update(
        self, replay_buffer: ReplayBuffer, batch_size: int = 256,
        max_grad_norm: float = 1.0,
    ) -> dict[str, float]:
        """
        One gradient step.

        Parameters
        ----------
        max_grad_norm : gradient clipping threshold (default 1.0)

        Returns
        -------
        dict with keys: critic_loss, actor_loss, alpha_loss, alpha, grad_norm_critic, grad_norm_actor
        """
        obs, sym_idx, actions, rewards, next_obs, next_sym_idx, dones = (
            replay_buffer.sample(batch_size, self._device)
        )

        embed = self.embedding(sym_idx)
        next_embed = self.embedding(next_sym_idx)

        # ---- Critic update ----
        with torch.no_grad():
            next_action, next_log_pi = self.actor(next_obs, next_embed)
            q1_next, q2_next = self.critic_target(next_obs, next_embed, next_action)
            q_next = torch.min(q1_next, q2_next) - self.alpha.detach() * next_log_pi.unsqueeze(-1)
            q_target = rewards + self._gamma * (1.0 - dones) * q_next

        q1, q2 = self.critic(obs, embed, actions)
        critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)

        self._opt_critic.zero_grad()
        critic_loss.backward()
        grad_norm_critic = nn.utils.clip_grad_norm_(self.critic.parameters(), max_grad_norm)
        self._opt_critic.step()

        # ---- Actor update ----
        new_action, log_pi = self.actor(obs, embed.detach())
        q_new = self.critic.min_q(obs, embed.detach(), new_action)
        actor_loss = (self.alpha.detach() * log_pi - q_new.squeeze(-1)).mean()

        self._opt_actor.zero_grad()
        actor_loss.backward()
        actor_params = list(self.actor.parameters()) + list(self.embedding.parameters())
        grad_norm_actor = nn.utils.clip_grad_norm_(actor_params, max_grad_norm)
        self._opt_actor.step()

        # ---- Alpha update ----
        alpha_loss = torch.tensor(0.0)
        if self._auto_alpha:
            alpha_loss = -(
                self._log_alpha * (log_pi + self._target_entropy).detach()
            ).mean()
            self._opt_alpha.zero_grad()
            alpha_loss.backward()
            self._opt_alpha.step()

        # ---- Soft update target critic ----
        self._soft_update(self.critic_target, self.critic)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": self.alpha.item(),
            "grad_norm_critic": grad_norm_critic.item(),
            "grad_norm_actor": grad_norm_actor.item(),
        }

    # ------------------------------------------------------------------
    # Soft / hard parameter update
    # ------------------------------------------------------------------

    def _soft_update(self, target: nn.Module, source: nn.Module) -> None:
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.copy_(self._tau * sp.data + (1.0 - self._tau) * tp.data)

    @staticmethod
    def _hard_update(target: nn.Module, source: nn.Module) -> None:
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.copy_(sp.data)

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "embedding": self.embedding.state_dict(),
            "log_alpha": self._log_alpha.detach().cpu(),
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self._device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic"])
        self.embedding.load_state_dict(ckpt["embedding"])
        self._log_alpha = ckpt["log_alpha"].to(self._device).requires_grad_(True)
