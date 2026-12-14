"""Chunk-level replay buffer for RLT.

Stores pre-allocated numpy ring buffers of chunk transitions:
    (state, action_chunk, ref_chunk, reward, done, next_state,
     next_ref_chunk, source_id)

``add_trajectory_with_stride`` implements the chunk construction of Algorithm 1
(line 14): when an intervention flag is True within a chunk, the executed action
chunk replaces the VLA reference chunk so the critic learns from interventions.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch


class ChunkReplayBuffer:
    """Pre-allocated ring buffer of chunk transitions."""

    def __init__(
        self,
        capacity: int,
        state_dim: int,
        chunk_size: int,
        action_dim: int,
    ) -> None:
        self.capacity = int(capacity)
        if self.capacity <= 0:
            raise ValueError("capacity must be positive")
        self.state_dim = int(state_dim)
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)

        # Pre-allocated contiguous numpy ring buffers.
        self._states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self._action_chunks = np.zeros(
            (self.capacity, self.chunk_size, self.action_dim), dtype=np.float32
        )
        self._ref_chunks = np.zeros(
            (self.capacity, self.chunk_size, self.action_dim), dtype=np.float32
        )
        self._rewards = np.zeros((self.capacity,), dtype=np.float32)
        self._dones = np.zeros((self.capacity,), dtype=np.float32)
        self._next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self._next_ref_chunks = np.zeros(
            (self.capacity, self.chunk_size, self.action_dim), dtype=np.float32
        )
        self._source_ids = np.zeros((self.capacity,), dtype=np.int64)

        # String <-> int mapping for transition source ('online', 'offline', ...).
        self._source_to_id: Dict[str, int] = {}
        self._id_to_source: list[str] = []

        self._ptr = 0
        self._size = 0

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self._size

    @property
    def ptr(self) -> int:
        return self._ptr

    def _encode_source(self, source: Any) -> int:
        if isinstance(source, (int, np.integer)):
            source_id = int(source)
            while len(self._id_to_source) <= source_id:
                self._id_to_source.append(str(len(self._id_to_source)))
            return source_id
        key = str(source)
        if key not in self._source_to_id:
            source_id = len(self._id_to_source)
            self._source_to_id[key] = source_id
            self._id_to_source.append(key)
        return self._source_to_id[key]

    def _store(
        self,
        state: np.ndarray,
        action_chunk: np.ndarray,
        ref_chunk: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        next_state: np.ndarray,
        next_ref_chunk: np.ndarray,
        source_id: int,
    ) -> None:
        idx = self._ptr
        self._states[idx] = state
        self._action_chunks[idx] = action_chunk
        self._ref_chunks[idx] = ref_chunk
        self._rewards[idx] = float(reward)
        self._dones[idx] = float(done)
        self._next_states[idx] = next_state
        self._next_ref_chunks[idx] = next_ref_chunk
        self._source_ids[idx] = int(source_id)
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    # ------------------------------------------------------------------
    def add_transition(
        self,
        state: Any,
        action_chunk: Any,
        ref_chunk: Any,
        reward: float,
        done: bool,
        next_state: Any,
        source: str = "online",
        next_ref_chunk: Optional[Any] = None,
    ) -> None:
        state_arr = np.asarray(state, dtype=np.float32).reshape(self.state_dim)
        action_arr = np.asarray(action_chunk, dtype=np.float32).reshape(
            self.chunk_size, self.action_dim
        )
        ref_arr = np.asarray(ref_chunk, dtype=np.float32).reshape(
            self.chunk_size, self.action_dim
        )
        next_state_arr = np.asarray(next_state, dtype=np.float32).reshape(self.state_dim)
        if next_ref_chunk is None:
            next_ref_arr = np.zeros_like(ref_arr)
        else:
            next_ref_arr = np.asarray(next_ref_chunk, dtype=np.float32).reshape(
                self.chunk_size, self.action_dim
            )
        self._store(
            state=state_arr,
            action_chunk=action_arr,
            ref_chunk=ref_arr,
            reward=np.float32(reward),
            done=np.float32(bool(done)),
            next_state=next_state_arr,
            next_ref_chunk=next_ref_arr,
            source_id=self._encode_source(source),
        )

    # ------------------------------------------------------------------
    def add_trajectory_with_stride(
        self,
        states: Any,
        actions: Any,
        ref_actions: Any,
        rewards: Any,
        dones: Any,
        gamma: float = 0.99,
        stride: int = 2,
        source: str = "online",
        interventions: Optional[Sequence[Any]] = None,
    ) -> int:
        """Add chunk transitions from a trajectory (Algorithm 1 chunking).

        Args:
            states: (T+1, state_dim) observations s_0..s_T.
            actions: (T, action_dim) executed per-step actions.
            ref_actions: (T, action_dim) VLA reference per-step actions.
            rewards: (T,) per-step rewards.
            dones: (T,) per-step done flags.
            gamma: per-step discount factor.
            stride: chunk start stride.
            source: source tag ('online', 'offline', ...).
            interventions: optional (T,) boolean flags; if any flag in a chunk
                is True, the executed action chunk replaces ``ref_chunk``.

        Returns:
            Number of chunk transitions added.
        """
        states_arr = np.asarray(states, dtype=np.float32)
        actions_arr = np.asarray(actions, dtype=np.float32)
        ref_arr = np.asarray(ref_actions, dtype=np.float32)
        rewards_arr = np.asarray(rewards, dtype=np.float32).reshape(-1)
        dones_arr = np.asarray(dones, dtype=np.float32).reshape(-1)
        if states_arr.ndim != 2:
            states_arr = states_arr.reshape(len(states_arr), -1)
        if actions_arr.ndim == 1:
            actions_arr = actions_arr.reshape(-1, self.action_dim)
        if ref_arr.ndim == 1:
            ref_arr = ref_arr.reshape(-1, self.action_dim)

        t_steps = int(actions_arr.shape[0])
        if t_steps == 0:
            return 0
        if states_arr.shape[0] < t_steps + 1:
            raise ValueError(
                f"states must have T+1={t_steps + 1} timesteps, got {states_arr.shape[0]}"
            )
        if rewards_arr.shape[0] != t_steps or dones_arr.shape[0] != t_steps:
            raise ValueError("rewards/dones must have length T matching actions")
        if interventions is not None:
            interventions_arr = np.asarray(interventions, dtype=bool).reshape(-1)
            if interventions_arr.shape[0] != t_steps:
                raise ValueError("interventions must have length T matching actions")
        else:
            interventions_arr = None

        stride = max(1, int(stride))
        c = self.chunk_size
        source_id = self._encode_source(source)
        added = 0

        def _make_chunk_ref(start: int) -> np.ndarray:
            """Build a (C, action_dim) reference/executed chunk starting at start."""
            if start >= t_steps:
                return np.zeros((c, self.action_dim), dtype=np.float32)
            end = min(start + c, t_steps)
            chunk = ref_arr[start:end].copy()
            if interventions_arr is not None and np.any(interventions_arr[start:end]):
                chunk = actions_arr[start:end].copy()
            if chunk.shape[0] < c:
                if chunk.shape[0] > 0:
                    pad = np.repeat(chunk[-1:], c - chunk.shape[0], axis=0)
                else:
                    pad = np.zeros((c, self.action_dim), dtype=np.float32)
                chunk = np.concatenate([chunk, pad], axis=0)
            return chunk.astype(np.float32, copy=False)

        for t in range(0, t_steps, stride):
            if t + c > t_steps:
                break
            # Chunk reward: discounted sum stopping at the first done.
            r_chunk = 0.0
            done_chunk = False
            for k in range(c):
                r_chunk += (gamma ** k) * float(rewards_arr[t + k])
                if dones_arr[t + k]:
                    done_chunk = True
                    break

            action_chunk = actions_arr[t : t + c]
            if interventions_arr is not None and np.any(interventions_arr[t : t + c]):
                # Algorithm 1 line 14: intervention overrides the reference.
                ref_chunk = action_chunk.copy()
            else:
                ref_chunk = ref_arr[t : t + c]

            next_state = states_arr[t + c]
            next_ref_chunk = _make_chunk_ref(t + c)

            self._store(
                state=states_arr[t],
                action_chunk=action_chunk,
                ref_chunk=ref_chunk,
                reward=np.float32(r_chunk),
                done=np.float32(done_chunk),
                next_state=next_state,
                next_ref_chunk=next_ref_chunk,
                source_id=source_id,
            )
            added += 1

        return added

    # ------------------------------------------------------------------
    def sample(
        self,
        batch_size: int,
        device: Any = "cpu",
        include_meta: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Sample a random mini-batch of chunk transitions as torch tensors."""
        if self._size == 0:
            raise ValueError("Cannot sample from an empty ChunkReplayBuffer")
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        indices = np.random.randint(0, self._size, size=batch_size)
        dev = torch.device(device) if not isinstance(device, torch.device) else device

        batch: Dict[str, torch.Tensor] = {
            "state": torch.as_tensor(self._states[indices]).to(device=dev, dtype=torch.float32),
            "action_chunk": torch.as_tensor(self._action_chunks[indices]).to(
                device=dev, dtype=torch.float32
            ),
            "ref_chunk": torch.as_tensor(self._ref_chunks[indices]).to(
                device=dev, dtype=torch.float32
            ),
            "reward": torch.as_tensor(self._rewards[indices]).to(
                device=dev, dtype=torch.float32
            ),
            "done": torch.as_tensor(self._dones[indices]).to(
                device=dev, dtype=torch.float32
            ),
            "next_state": torch.as_tensor(self._next_states[indices]).to(
                device=dev, dtype=torch.float32
            ),
        }
        if include_meta:
            batch["next_ref_chunk"] = torch.as_tensor(
                self._next_ref_chunks[indices]
            ).to(device=dev, dtype=torch.float32)
            batch["source_id"] = torch.as_tensor(self._source_ids[indices]).to(
                device=dev, dtype=torch.long
            )
        return batch

    # ------------------------------------------------------------------
    def source_name(self, source_id: int) -> str:
        """Return the string source tag for an integer source id."""
        sid = int(source_id)
        if 0 <= sid < len(self._id_to_source):
            return self._id_to_source[sid]
        return str(sid)
