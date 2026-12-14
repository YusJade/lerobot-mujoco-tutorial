"""Chunk-level actor-critic modules and the RLT agent (Eq. (3) and Eq. (5))."""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _as_bounds_tensor(value: Any, dtype: torch.dtype = torch.float32) -> Optional[torch.Tensor]:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().clone().to(dtype=dtype)
    return torch.as_tensor(value, dtype=dtype)


def _build_mlp(input_dim: int, hidden_dims: Sequence[int], output_dim: int) -> nn.Sequential:
    layers = []
    prev = input_dim
    for hidden in hidden_dims:
        layers.append(nn.Linear(prev, int(hidden)))
        layers.append(nn.LayerNorm(int(hidden)))
        layers.append(nn.SiLU())
        prev = int(hidden)
    layers.append(nn.Linear(prev, output_dim))
    return nn.Sequential(*layers)


class ChunkGaussianActor(nn.Module):
    """Gaussian policy over action chunks with reference-conditioned dropout.

    The actor maps ``[state, ref_chunk]`` to a mean action chunk ``mu`` of shape
    (B, C, action_dim). During training with ``apply_ref_dropout=True``, the
    reference chunk is independently zeroed per sample with probability
    ``ref_dropout_prob`` so the policy can learn both with and without the VLA
    reference (this is what allows RL improvements beyond the reference).
    """

    def __init__(
        self,
        state_dim: int,
        chunk_size: int,
        action_dim: int,
        hidden_dims: Tuple[int, ...] = (256, 256),
        fixed_std: float = 0.05,
        ref_dropout_prob: float = 0.5,
        action_low: Any = None,
        action_high: Any = None,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.fixed_std = float(fixed_std)
        self.ref_dropout_prob = float(ref_dropout_prob)

        input_dim = self.state_dim + self.chunk_size * self.action_dim
        output_dim = self.chunk_size * self.action_dim
        self.net = _build_mlp(input_dim, self.hidden_dims, output_dim)

        low = _as_bounds_tensor(action_low)
        high = _as_bounds_tensor(action_high)
        if low is not None:
            self.register_buffer("action_low", low)
        else:
            self.register_buffer("action_low", None)
        if high is not None:
            self.register_buffer("action_high", high)
        else:
            self.register_buffer("action_high", None)

    def _maybe_drop_ref(self, ref_chunk: torch.Tensor, apply_ref_dropout: bool) -> torch.Tensor:
        if not (self.training and apply_ref_dropout and self.ref_dropout_prob > 0.0):
            return ref_chunk
        if self.ref_dropout_prob >= 1.0:
            return torch.zeros_like(ref_chunk)
        batch_size = ref_chunk.shape[0]
        keep = (
            torch.rand(batch_size, 1, 1, device=ref_chunk.device) >= self.ref_dropout_prob
        ).to(dtype=ref_chunk.dtype)
        return ref_chunk * keep

    def _clamp(self, action: torch.Tensor) -> torch.Tensor:
        low = self.action_low
        high = self.action_high
        if low is not None:
            action = torch.maximum(action, low.to(device=action.device, dtype=action.dtype))
        if high is not None:
            action = torch.minimum(action, high.to(device=action.device, dtype=action.dtype))
        return action

    def forward(
        self,
        state: torch.Tensor,
        ref_chunk: torch.Tensor,
        apply_ref_dropout: bool = False,
    ) -> torch.Tensor:
        ref = self._maybe_drop_ref(ref_chunk, apply_ref_dropout)
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if ref.dim() == 2:
            ref = ref.unsqueeze(0)
        flat_state = state.reshape(state.shape[0], -1)
        flat_ref = ref.reshape(ref.shape[0], -1)
        x = torch.cat([flat_state, flat_ref], dim=-1)
        mu = self.net(x)
        return mu.reshape(-1, self.chunk_size, self.action_dim)

    def sample(
        self,
        state: torch.Tensor,
        ref_chunk: torch.Tensor,
        deterministic: bool = False,
        apply_ref_dropout: bool = False,
    ) -> torch.Tensor:
        mu = self.forward(state, ref_chunk, apply_ref_dropout=apply_ref_dropout)
        if deterministic:
            action = mu
        else:
            action = mu + torch.randn_like(mu) * self.fixed_std
        return self._clamp(action)


class TwinQCritic(nn.Module):
    """TD3-style twin Q networks over (state, action_chunk)."""

    def __init__(
        self,
        state_dim: int,
        chunk_size: int,
        action_dim: int,
        hidden_dims: Tuple[int, ...] = (256, 256),
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        input_dim = self.state_dim + self.chunk_size * self.action_dim
        self.q1 = _build_mlp(input_dim, self.hidden_dims, 1)
        self.q2 = _build_mlp(input_dim, self.hidden_dims, 1)

    def forward(
        self, state: torch.Tensor, action_chunk: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if action_chunk.dim() == 2:
            action_chunk = action_chunk.unsqueeze(0)
        x = torch.cat(
            [
                state.reshape(state.shape[0], -1),
                action_chunk.reshape(action_chunk.shape[0], -1),
            ],
            dim=-1,
        )
        q1 = self.q1(x)
        q2 = self.q2(x)
        return q1, q2

    def q_min(self, state: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(state, action_chunk)
        return torch.minimum(q1, q2)


class RLTAgent:
    """Chunk-level RLT agent implementing Eq. (3) and Eq. (5).

    Critic backup (Eq. 3) with chunk length C:
        Q_hat = r + (1 - d) * gamma**C * min_{i=1,2} Q_target(s', a'(s'))
    Actor objective (Eq. 5):
        L_pi = -Q1(s, a) + beta * ||a - a_tilde||_2^2
    where ``a ~ pi(. | s, a_tilde)`` with reference dropout enabled.
    """

    def __init__(
        self,
        state_dim: int,
        chunk_size: int = 5,
        action_dim: int = 7,
        hidden_dims: Tuple[int, ...] = (256, 256),
        fixed_std: float = 0.05,
        ref_dropout_prob: float = 0.5,
        beta: float = 1.0,
        gamma: float = 0.99,
        tau: float = 0.005,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        critic_updates_per_actor: int = 2,
        action_low: Any = None,
        action_high: Any = None,
        device: str = "cpu",
    ) -> None:
        self.state_dim = int(state_dim)
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.fixed_std = float(fixed_std)
        self.ref_dropout_prob = float(ref_dropout_prob)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.actor_lr = float(actor_lr)
        self.critic_lr = float(critic_lr)
        self.critic_updates_per_actor = int(critic_updates_per_actor)
        self.device = torch.device(device)

        self.actor = ChunkGaussianActor(
            state_dim=self.state_dim,
            chunk_size=self.chunk_size,
            action_dim=self.action_dim,
            hidden_dims=self.hidden_dims,
            fixed_std=self.fixed_std,
            ref_dropout_prob=self.ref_dropout_prob,
            action_low=action_low,
            action_high=action_high,
        ).to(self.device)

        self.critic = TwinQCritic(
            state_dim=self.state_dim,
            chunk_size=self.chunk_size,
            action_dim=self.action_dim,
            hidden_dims=self.hidden_dims,
        ).to(self.device)

        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)
        self.target_critic.eval()

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.critic_lr)

        self._critic_updates = 0
        self._actor_updates = 0

    # ------------------------------------------------------------------
    def _to_device(self, value: Any, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value)
        value = value.to(device=self.device)
        if dtype is not None:
            value = value.to(dtype=dtype)
        return value

    @torch.no_grad()
    def select_action(
        self,
        state: torch.Tensor,
        ref_chunk: torch.Tensor,
        deterministic: bool = False,
    ) -> torch.Tensor:
        state = self._to_device(state, torch.float32)
        ref_chunk = self._to_device(ref_chunk, torch.float32)
        return self.actor.sample(
            state,
            ref_chunk,
            deterministic=deterministic,
            apply_ref_dropout=False,
        )

    # ------------------------------------------------------------------
    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        state = self._to_device(batch["state"], torch.float32)
        action_chunk = self._to_device(batch["action_chunk"], torch.float32)
        ref_chunk = self._to_device(batch["ref_chunk"], torch.float32)
        reward = self._to_device(batch["reward"], torch.float32)
        done = self._to_device(batch["done"], torch.float32)
        next_state = self._to_device(batch["next_state"], torch.float32)

        # Normalize reward/done to (B, 1).
        if reward.dim() == 1:
            reward = reward.unsqueeze(-1)
        if done.dim() == 1:
            done = done.unsqueeze(-1)

        next_ref = batch.get("next_ref_chunk", None)
        if next_ref is None:
            next_ref = torch.zeros_like(ref_chunk)
        else:
            next_ref = self._to_device(next_ref, torch.float32)

        # ------------------- Critic update (Eq. 3) -------------------
        self.critic.train()
        self.actor.train()

        with torch.no_grad():
            next_action = self.actor.sample(
                next_state,
                next_ref,
                deterministic=True,
                apply_ref_dropout=False,
            )
            next_q = self.target_critic.q_min(next_state, next_action)  # (B, 1)
            discount = self.gamma ** self.chunk_size
            target_q = reward + (1.0 - done) * discount * next_q

        q1, q2 = self.critic(state, action_chunk)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        self._critic_updates += 1

        actor_loss_value = 0.0
        did_actor_update = False

        # ------------- Actor update every N critic updates (Eq. 5) -------------
        if self._critic_updates % self.critic_updates_per_actor == 0:
            self.actor.train()
            # Critic is only used as a differentiable Q function here; no
            # critic optimizer step is performed.
            sampled_action = self.actor.sample(
                state,
                ref_chunk,
                deterministic=False,
                apply_ref_dropout=True,
            )
            q1_pi, _ = self.critic(state, sampled_action)
            anchor_penalty = (sampled_action - ref_chunk).pow(2).sum(dim=(1, 2)).mean()
            actor_loss = -q1_pi.mean() + self.beta * anchor_penalty

            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_opt.step()
            actor_loss_value = float(actor_loss.detach().item())
            did_actor_update = True
            self._actor_updates += 1

            # Polyak soft update of the target critic.
            with torch.no_grad():
                for target_p, p in zip(
                    self.target_critic.parameters(), self.critic.parameters()
                ):
                    target_p.mul_(1.0 - self.tau).add_(self.tau * p)

        return {
            "critic_loss": float(critic_loss.detach().item()),
            "actor_loss": float(actor_loss_value),
            "q1_mean": float(q1.detach().mean().item()),
            "q2_mean": float(q2.detach().mean().item()),
            "target_q_mean": float(target_q.detach().mean().item()),
            "actor_updated": 1.0 if did_actor_update else 0.0,
            "critic_updates": float(self._critic_updates),
            "actor_updates": float(self._actor_updates),
        }

    # ------------------------------------------------------------------
    def state_dict(self) -> Dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "critic_updates": int(self._critic_updates),
            "actor_updates": int(self._actor_updates),
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        if not isinstance(state_dict, dict):
            raise TypeError("state_dict must be a dict")
        if "actor" in state_dict:
            self.actor.load_state_dict(state_dict["actor"])
        if "critic" in state_dict:
            self.critic.load_state_dict(state_dict["critic"])
        if "target_critic" in state_dict:
            self.target_critic.load_state_dict(state_dict["target_critic"])
        if "actor_opt" in state_dict:
            self.actor_opt.load_state_dict(state_dict["actor_opt"])
        if "critic_opt" in state_dict:
            self.critic_opt.load_state_dict(state_dict["critic_opt"])
        self._critic_updates = int(state_dict.get("critic_updates", self._critic_updates))
        self._actor_updates = int(state_dict.get("actor_updates", self._actor_updates))
        self.target_critic.eval()
        for p in self.target_critic.parameters():
            p.requires_grad_(False)
