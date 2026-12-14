#!/usr/bin/env python3
"""Stage 2: online RL with a frozen VLA and a frozen RL token (RLT Algorithm 1).

Pipeline:
  * load frozen VLA (``SmolVLAWrapper`` or ``DummyVLAWrapper`` with --mock-vla);
  * load frozen ``RLTokenEncoderDecoder`` (Stage 1 checkpoint or random smoke init);
  * build ``TestTubeRLEnv`` (critical/full mode, sparse/dense reward),
    ``RLTAgent`` and ``ChunkReplayBuffer``;
  * warmup: execute VLA reference chunks to pre-fill the replay buffer;
  * online: each chunk executes actor actions, per-episode step trajectories are
    stored with stride=2 via ``add_trajectory_with_stride`` and each chunk
    triggers ``utd_ratio`` (default 5) ``agent.update()`` calls.

The RL state is ``x = (z_rl, s_p)`` where ``z_rl`` is the frozen RL token and
``s_p`` is the 13-D proprioceptive state returned by the environment.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

_ROLE_ROOT = Path(__file__).resolve().parents[2]
if str(_ROLE_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROLE_ROOT))

from rlt.data.replay_buffer import ChunkReplayBuffer
from rlt.envs.test_tube_rl_env import TestTubeRLEnv
from rlt.models.actor_critic import RLTAgent
from rlt.models.rl_token import RLTokenEncoderDecoder
from rlt.models.vla_wrapper import DummyVLAWrapper, SmolVLAWrapper


# ---------------------------------------------------------------------------
# Config / model helpers
# ---------------------------------------------------------------------------
def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"YAML config must be a mapping, got {type(cfg)}")
    return cfg


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def resolve_device(requested: Optional[str], mock_vla: bool, cfg: Dict[str, Any]) -> torch.device:
    if requested:
        return torch.device(requested)
    if mock_vla:
        return torch.device("cpu")
    return torch.device(str(cfg.get("vla", {}).get("device", "cpu")))


def build_vla_wrapper(cfg: Dict[str, Any], mock_vla: bool, device: torch.device):
    vla_cfg = cfg.get("vla", {}) or {}
    chunk_size = int(vla_cfg.get("chunk_size", 5))
    action_dim = int(vla_cfg.get("action_dim", 7))
    if mock_vla:
        return DummyVLAWrapper(
            embed_dim=int(vla_cfg.get("mock_embed_dim", vla_cfg.get("embed_dim", 128))),
            num_tokens=int(vla_cfg.get("mock_num_tokens", 16)),
            chunk_size=chunk_size,
            action_dim=action_dim,
            device=str(device),
        )
    return SmolVLAWrapper(
        pretrained_path=str(vla_cfg.get("pretrained_path", "lerobot/smolvla_base")),
        device=str(device),
        chunk_size=chunk_size,
        action_dim=action_dim,
        hook_module_path=vla_cfg.get("hook_module_path"),
    )


def _torch_load(path: str | Path) -> Dict[str, Any]:
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:  # older torch without weights_only
        return torch.load(str(path), map_location="cpu")


def build_rl_token_model(
    cfg: Dict[str, Any],
    embed_dim: int,
    device: torch.device,
    checkpoint_path: Optional[str | Path] = None,
) -> Tuple[RLTokenEncoderDecoder, Optional[Dict[str, Any]]]:
    """Build the RL token encoder-decoder, optionally loading a Stage 1 ckpt."""
    rt_cfg = cfg.get("rl_token", {}) or {}
    ckpt: Optional[Dict[str, Any]] = None
    kwargs = dict(
        embed_dim=int(embed_dim),
        token_dim=int(rt_cfg.get("token_dim", embed_dim)),
        num_encoder_layers=int(rt_cfg.get("num_encoder_layers", 2)),
        num_decoder_layers=int(rt_cfg.get("num_decoder_layers", 2)),
        num_heads=int(rt_cfg.get("num_heads", 8)),
        mlp_ratio=float(rt_cfg.get("mlp_ratio", 4.0)),
        dropout=float(rt_cfg.get("dropout", 0.0)),
    )
    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"RL token checkpoint not found: {path}")
        ckpt = _torch_load(path)
        if not isinstance(ckpt, dict):
            raise ValueError(f"Invalid RL token checkpoint format in {path}")
        # Prefer architecture metadata stored in the checkpoint when present.
        for key in ("token_dim", "num_encoder_layers", "num_decoder_layers", "num_heads", "mlp_ratio", "dropout"):
            if key in ckpt:
                kwargs[key] = ckpt[key]
        if "embed_dim" in ckpt and int(ckpt["embed_dim"]) != int(embed_dim):
            raise ValueError(
                f"RL token checkpoint embed_dim={ckpt['embed_dim']} does not match "
                f"VLA embed_dim={embed_dim}. Check vla.type / mock-vla consistency."
            )
    model = RLTokenEncoderDecoder(**kwargs).to(device)
    if ckpt is not None:
        state = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt.get("rl_token_state_dict")))
        if state is None:
            raise ValueError(f"RL token checkpoint has no state_dict: {checkpoint_path}")
        model.load_state_dict(state)
    model.freeze()
    return model, ckpt


def build_agent(
    cfg: Dict[str, Any],
    state_dim: int,
    env: TestTubeRLEnv,
    device: torch.device,
    checkpoint_path: Optional[str | Path] = None,
) -> RLTAgent:
    oc = cfg.get("online_rl", {}) or {}
    chunk_size = int(cfg.get("vla", {}).get("chunk_size", 5))
    action_dim = int(cfg.get("vla", {}).get("action_dim", 7))
    hidden_dims = tuple(int(h) for h in oc.get("hidden_dims", [256, 256]))
    action_low = oc.get("action_low", None)
    if action_low is None:
        action_low = getattr(env, "action_low", None)
    action_high = oc.get("action_high", None)
    if action_high is None:
        action_high = getattr(env, "action_high", None)

    agent = RLTAgent(
        state_dim=int(state_dim),
        chunk_size=chunk_size,
        action_dim=action_dim,
        hidden_dims=hidden_dims,
        fixed_std=float(oc.get("fixed_std", 0.03)),
        ref_dropout_prob=float(oc.get("ref_dropout_prob", 0.5)),
        beta=float(oc.get("beta", 1.0)),
        gamma=float(oc.get("gamma", 0.99)),
        tau=float(oc.get("tau", 0.005)),
        actor_lr=float(oc.get("actor_lr", 3e-4)),
        critic_lr=float(oc.get("critic_lr", 3e-4)),
        critic_updates_per_actor=int(oc.get("critic_updates_per_actor", 2)),
        action_low=action_low,
        action_high=action_high,
        device=str(device),
    )
    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Agent checkpoint not found: {path}")
        ckpt = _torch_load(path)
        state = ckpt.get("agent_state_dict", ckpt.get("state_dict", ckpt))
        agent.load_state_dict(state)
    return agent


# ---------------------------------------------------------------------------
# Observation / trajectory helpers
# ---------------------------------------------------------------------------
def obs_to_batch(obs: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Add a batch dimension to a single environment observation dict."""
    batch: Dict[str, Any] = {}
    for key in ("observation.image", "observation.wrist_image", "observation.state", "proprio"):
        if key not in obs:
            continue
        value = obs[key]
        if isinstance(value, torch.Tensor):
            tensor = value.detach().clone()
        else:
            tensor = torch.as_tensor(np.asarray(value))
        if tensor.dim() == 0:
            tensor = tensor.unsqueeze(0)
        elif key in ("observation.image", "observation.wrist_image", "observation.state", "proprio"):
            tensor = tensor.unsqueeze(0)
        if tensor.is_floating_point():
            tensor = tensor.to(dtype=torch.float32)
        batch[key] = tensor.to(device=device)
    task = obs.get("task", "Insert the test tube into the rack.")
    if isinstance(task, (list, tuple)):
        batch["task"] = [str(t) for t in task]
    else:
        batch["task"] = [str(task)]
    return batch


def extract_rl_state_and_ref(
    vla,
    rl_token: RLTokenEncoderDecoder,
    obs: Dict[str, Any],
    device: torch.device,
    chunk_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute (x = [z_rl, proprio], VLA reference action chunk) under no_grad."""
    obs_batch = obs_to_batch(obs, device)
    with torch.no_grad():
        z = vla.extract_embeddings(obs_batch)  # (1, M, E)
        z_rl = rl_token.encode(z)  # (1, token_dim)
        if "proprio" in obs_batch:
            proprio = obs_batch["proprio"].to(device=device, dtype=torch.float32)
        else:
            proprio = obs_batch["observation.state"].to(device=device, dtype=torch.float32)
        state = torch.cat([z_rl.to(torch.float32), proprio], dim=-1)
        ref_chunk = vla.sample_reference_chunk(obs_batch, chunk_size=chunk_size)
    ref_chunk = ref_chunk.detach().to(device=device, dtype=torch.float32)
    return state, ref_chunk


def _to_numpy_chunk(tensor: torch.Tensor, chunk_size: int, action_dim: int) -> np.ndarray:
    if isinstance(tensor, torch.Tensor):
        arr = tensor.detach().cpu().numpy()
    else:
        arr = np.asarray(tensor)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[-1] != action_dim:
        arr = arr.reshape(-1, action_dim)
    if arr.shape[0] >= chunk_size:
        arr = arr[:chunk_size]
    elif arr.shape[0] > 0:
        pad = np.repeat(arr[-1:], chunk_size - arr.shape[0], axis=0)
        arr = np.concatenate([arr, pad], axis=0)
    else:
        arr = np.zeros((chunk_size, action_dim), dtype=np.float32)
    return arr.astype(np.float32, copy=False)


def _align_step_actions(chunk: np.ndarray, executed: int) -> np.ndarray:
    if executed <= 0:
        return np.zeros((0, chunk.shape[-1]), dtype=np.float32)
    if chunk.shape[0] >= executed:
        return chunk[:executed].astype(np.float32, copy=False)
    pad = np.repeat(chunk[-1:], executed - chunk.shape[0], axis=0)
    return np.concatenate([chunk, pad], axis=0).astype(np.float32, copy=False)


def _unpack_step_info(
    info: Dict[str, Any],
    next_obs: Dict[str, Any],
    ref_chunk: np.ndarray,
    chunk_size: int,
    action_dim: int,
) -> Dict[str, np.ndarray]:
    """Convert step_chunk info into per-step arrays for the replay buffer."""
    executed = int(info.get("executed_steps", 0))
    step_actions = info.get("step_actions", None)
    if step_actions is None or len(np.asarray(step_actions)) != executed:
        actions = np.zeros((max(executed, 0), action_dim), dtype=np.float32)
    else:
        actions = np.asarray(step_actions, dtype=np.float32).reshape(executed, action_dim)

    rewards = np.asarray(info.get("step_rewards", np.zeros((executed,))), dtype=np.float32).reshape(-1)
    if rewards.shape[0] != executed:
        rewards = np.zeros((executed,), dtype=np.float32)
    dones = np.asarray(info.get("step_dones", np.zeros((executed,))), dtype=bool).reshape(-1)
    if dones.shape[0] != executed:
        dones = np.zeros((executed,), dtype=bool)

    interventions_raw = info.get("step_interventions", info.get("interventions", None))
    if interventions_raw is None:
        interventions = np.zeros((executed,), dtype=bool)
    else:
        interventions = np.asarray(interventions_raw, dtype=bool).reshape(-1)
        if interventions.shape[0] != executed:
            interventions = np.zeros((executed,), dtype=bool)

    step_obs = info.get("step_obs", None)
    if step_obs is not None and len(step_obs) == executed + 1:
        next_obs_list = list(step_obs[1:])
    else:
        next_obs_list = [next_obs] * executed

    ref_actions = _align_step_actions(ref_chunk, executed)
    return {
        "executed_steps": executed,
        "next_obs_list": next_obs_list,
        "actions": actions,
        "ref_actions": ref_actions,
        "rewards": rewards,
        "dones": dones,
        "interventions": interventions,
    }


def encode_rl_state_np(
    vla,
    rl_token: RLTokenEncoderDecoder,
    obs: Dict[str, Any],
    device: torch.device,
) -> np.ndarray:
    """Encode a single observation into the 1-D numpy RL state x = (z_rl, s_p)."""
    obs_batch = obs_to_batch(obs, device)
    with torch.no_grad():
        z = vla.extract_embeddings(obs_batch)
        if z.dim() == 2:
            z = z.unsqueeze(1)
        z_rl = rl_token.encode(z.float())
        proprio = obs_batch["proprio"].to(device=device, dtype=torch.float32)
        state = torch.cat([z_rl.to(dtype=torch.float32), proprio], dim=-1)
    return state.squeeze(0).detach().cpu().numpy().astype(np.float32)


def _append_step_data(
    states: List[np.ndarray],
    actions: List[np.ndarray],
    ref_actions: List[np.ndarray],
    rewards: List[float],
    dones: List[bool],
    interventions: List[bool],
    info: Dict[str, Any],
    next_obs: Dict[str, Any],
    ref_chunk: np.ndarray,
    chunk_size: int,
    action_dim: int,
    vla,
    rl_token: RLTokenEncoderDecoder,
    device: torch.device,
) -> int:
    step = _unpack_step_info(info, next_obs, ref_chunk, chunk_size, action_dim)
    executed = step["executed_steps"]
    if executed <= 0:
        return 0
    for step_o in step["next_obs_list"]:
        states.append(encode_rl_state_np(vla, rl_token, step_o, device))
    for i in range(executed):
        actions.append(step["actions"][i])
        ref_actions.append(step["ref_actions"][i])
        rewards.append(float(step["rewards"][i]))
        dones.append(bool(step["dones"][i]))
        interventions.append(bool(step["interventions"][i]))
    return executed


def _flush_trajectory(
    buffer: ChunkReplayBuffer,
    states: List[np.ndarray],
    actions: List[np.ndarray],
    ref_actions: List[np.ndarray],
    rewards: List[float],
    dones: List[bool],
    interventions: List[bool],
    gamma: float,
    stride: int,
    source: str,
) -> int:
    if len(actions) == 0:
        return 0
    return int(
        buffer.add_trajectory_with_stride(
            states=np.asarray(states, dtype=np.float32),
            actions=np.asarray(actions, dtype=np.float32),
            ref_actions=np.asarray(ref_actions, dtype=np.float32),
            rewards=np.asarray(rewards, dtype=np.float32),
            dones=np.asarray(dones, dtype=np.float32),
            gamma=float(gamma),
            stride=int(stride),
            source=source,
            interventions=np.asarray(interventions, dtype=bool),
        )
    )


def _mean(values: List[float], default: float = float("nan")) -> float:
    if not values:
        return default
    return float(np.mean(values))


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
def save_online_checkpoint(
    output_dir: str | Path,
    cfg: Dict[str, Any],
    agent: RLTAgent,
    rl_token: RLTokenEncoderDecoder,
    episode: int,
    extra: Optional[Dict[str, Any]] = None,
    name: Optional[str] = None,
) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = name if name is not None else f"checkpoint_ep{int(episode):04d}.pt"
    path = out_dir / filename
    payload: Dict[str, Any] = {
        "config": cfg,
        "agent_state_dict": agent.state_dict(),
        "rl_token_state_dict": rl_token.state_dict(),
        "episode": int(episode),
        "state_dim": int(agent.state_dim),
        "token_dim": int(rl_token.token_dim),
        "embed_dim": int(rl_token.embed_dim),
        "chunk_size": int(agent.chunk_size),
        "action_dim": int(agent.action_dim),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, str(path))
    return path


# ---------------------------------------------------------------------------
# Main stage-2 loop
# ---------------------------------------------------------------------------
def run_online_rl(args: argparse.Namespace) -> Path:
    cfg = load_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    set_seed(seed)

    device = resolve_device(args.device, args.mock_vla, cfg)
    oc = cfg.get("online_rl", {}) or {}
    env_cfg = cfg.get("env", {}) or {}
    vla_cfg = cfg.get("vla", {}) or {}

    chunk_size = int(vla_cfg.get("chunk_size", 5))
    action_dim = int(vla_cfg.get("action_dim", 7))
    mode = args.mode if args.mode is not None else str(oc.get("env_mode", "critical"))
    reward_mode = (
        args.reward_mode if args.reward_mode is not None else str(oc.get("reward_mode", "sparse"))
    )
    total_episodes = int(args.episodes if args.episodes is not None else oc.get("total_episodes", 200))
    warmup_chunks = int(args.warmup_chunks if args.warmup_chunks is not None else oc.get("warmup_chunks", 40))
    utd_ratio = int(args.utd_ratio if args.utd_ratio is not None else oc.get("utd_ratio", 5))
    batch_size = int(args.batch_size if args.batch_size is not None else oc.get("batch_size", 256))
    stride = int(oc.get("stride", 2))
    gamma = float(oc.get("gamma", 0.99))
    max_chunks = int(oc.get("max_chunks_per_episode", env_cfg.get("max_chunks", 60)))
    buffer_capacity = int(oc.get("buffer_capacity", 100000))
    log_freq = max(1, int(args.log_freq if args.log_freq is not None else oc.get("log_freq_episodes", 1)))
    save_freq = int(args.save_freq if args.save_freq is not None else oc.get("save_freq_episodes", 20))
    output_dir = Path(args.output_dir if args.output_dir is not None else cfg.get("paths", {}).get("output_dir", "./ckpt/rlt_online"))

    # 1) Frozen VLA (no gradients are ever taken through it).
    vla = build_vla_wrapper(cfg, args.mock_vla, device)
    embed_dim = int(vla.embed_dim)

    # 2) Frozen RL token encoder-decoder (Stage 1 checkpoint or random init).
    rl_token_path = args.rl_token_ckpt
    if rl_token_path is None:
        candidate = Path(cfg.get("paths", {}).get("rl_token_ckpt", "./ckpt/rl_token/rl_token.pt"))
        if candidate.is_file():
            rl_token_path = str(candidate)
        else:
            print(f"[Stage2] No RL token checkpoint at {candidate}; using random initialization (smoke mode).")
    rl_token, _ = build_rl_token_model(cfg, embed_dim, device, rl_token_path)
    rl_token.freeze()
    token_dim = int(rl_token.token_dim)
    print(f"[Stage2] Frozen VLA embed_dim={embed_dim}; frozen RL token dim={token_dim}"
          + (f" (loaded {rl_token_path})" if rl_token_path else " (random init)"))

    # 3) Environment.
    env = TestTubeRLEnv(
        xml_path=str(env_cfg.get("xml_path", "./asset/example_scene_test_tube.xml")),
        chunk_size=chunk_size,
        target_hole_idx=int(env_cfg.get("target_hole_idx", 1)),
        randomize_hole=bool(env_cfg.get("randomize_hole", False)),
        mode=mode,
        reward_mode=reward_mode,
        max_chunks=max_chunks,
        image_size=int(env_cfg.get("image_size", 256)),
        headless=not bool(args.show),
        seed=seed,
    )
    state_dim = token_dim + int(env.proprio_dim)

    # 4) Agent + replay buffer.
    agent = build_agent(cfg, state_dim, env, device, args.agent_ckpt)
    buffer = ChunkReplayBuffer(
        capacity=buffer_capacity,
        state_dim=state_dim,
        chunk_size=chunk_size,
        action_dim=action_dim,
    )
    print(
        f"[Stage2] mode={mode} reward_mode={reward_mode} state_dim={state_dim} "
        f"C={chunk_size} A={action_dim} UTD={utd_ratio} stride={stride} "
        f"warmup_chunks={warmup_chunks} episodes={total_episodes}"
    )

    # ------------------------------------------------------------------
    # Warmup: fill buffer by rolling out the frozen VLA reference policy.
    # ------------------------------------------------------------------
    warmup_chunks_done = 0
    warmup_episodes = 0
    warmup_transitions = 0
    t_start = time.perf_counter()
    while warmup_chunks_done < warmup_chunks:
        obs = env.reset(seed=seed + 1000 + warmup_episodes)
        states = [encode_rl_state_np(vla, rl_token, obs, device)]
        actions: List[np.ndarray] = []
        ref_actions: List[np.ndarray] = []
        rewards: List[float] = []
        dones: List[bool] = []
        interventions: List[bool] = []
        for _ in range(max_chunks):
            obs_batch = obs_to_batch(obs, device)
            with torch.no_grad():
                ref_tensor = vla.sample_reference_chunk(obs_batch, chunk_size=chunk_size)
            ref_chunk = _to_numpy_chunk(ref_tensor, chunk_size, action_dim)
            next_obs, _reward, done, info = env.step_chunk(ref_chunk)
            _append_step_data(
                states, actions, ref_actions, rewards, dones, interventions,
                info, next_obs, ref_chunk, chunk_size, action_dim,
                vla=vla, rl_token=rl_token, device=device,
            )
            obs = next_obs
            warmup_chunks_done += 1
            if done or warmup_chunks_done >= warmup_chunks:
                break
        added = _flush_trajectory(
            buffer, states, actions, ref_actions, rewards, dones, interventions,
            gamma=gamma, stride=stride, source="vla_warmup",
        )
        warmup_transitions += added
        warmup_episodes += 1
    print(
        f"[Stage2] Warmup complete: {warmup_chunks_done} VLA reference chunks across "
        f"{warmup_episodes} episodes -> {len(buffer)} transitions in buffer "
        f"({warmup_transitions} added, elapsed={time.perf_counter() - t_start:.2f}s)"
    )

    # ------------------------------------------------------------------
    # Online RL episodes (Algorithm 1).
    # ------------------------------------------------------------------
    episode_successes: List[bool] = []
    episode_steps: List[int] = []
    episode_l2: List[float] = []
    last_critic_losses: List[float] = []
    last_actor_losses: List[float] = []
    last_update_metrics: Dict[str, float] = {}
    total_updates = 0
    final_checkpoint: Optional[Path] = None

    for ep in range(total_episodes):
        ep_start = time.perf_counter()
        obs = env.reset(seed=seed + ep)
        states = [encode_rl_state_np(vla, rl_token, obs, device)]
        actions: List[np.ndarray] = []
        ref_actions: List[np.ndarray] = []
        rewards: List[float] = []
        dones: List[bool] = []
        interventions: List[bool] = []
        ep_success = False
        ep_executed_steps = 0
        ep_chunks = 0
        ep_l2_values: List[float] = []
        ep_critic_losses: List[float] = []
        ep_actor_losses: List[float] = []
        ep_updates = 0
        ep_last_info: Dict[str, Any] = {}

        for _chunk_idx in range(max_chunks):
            state, ref_tensor = extract_rl_state_and_ref(
                vla, rl_token, obs, device, chunk_size
            )
            action_tensor = agent.select_action(state, ref_tensor, deterministic=False)
            action_chunk = _to_numpy_chunk(action_tensor, chunk_size, action_dim)
            ref_chunk = _to_numpy_chunk(ref_tensor, chunk_size, action_dim)
            ep_l2_values.append(float(np.linalg.norm(action_chunk - ref_chunk)))

            next_obs, _chunk_reward, done, info = env.step_chunk(action_chunk)
            executed = _append_step_data(
                states, actions, ref_actions, rewards, dones, interventions,
                info, next_obs, ref_chunk, chunk_size, action_dim,
                vla=vla, rl_token=rl_token, device=device,
            )
            ep_executed_steps += executed
            ep_last_info = info if isinstance(info, dict) else {}
            if ep_last_info.get("success", False):
                ep_success = True
            obs = next_obs
            ep_chunks += 1

            # UTD updates: utd_ratio gradient updates per executed chunk.
            if len(buffer) > 0:
                for _ in range(utd_ratio):
                    batch = buffer.sample(batch_size, device=device)
                    metrics = agent.update(batch)
                    total_updates += 1
                    ep_updates += 1
                    last_update_metrics = metrics
                    if "critic_loss" in metrics:
                        ep_critic_losses.append(float(metrics["critic_loss"]))
                    if "actor_loss" in metrics and float(metrics.get("actor_updated", 0.0)) > 0:
                        ep_actor_losses.append(float(metrics["actor_loss"]))

            if done:
                break

        added = _flush_trajectory(
            buffer, states, actions, ref_actions, rewards, dones, interventions,
            gamma=gamma, stride=stride, source="online",
        )
        mean_l2 = _mean(ep_l2_values, 0.0)
        cron = _mean(ep_critic_losses)
        aron = _mean(ep_actor_losses)
        episode_successes.append(bool(ep_success))
        episode_steps.append(int(ep_executed_steps))
        episode_l2.append(float(mean_l2))
        last_critic_losses = ep_critic_losses
        last_actor_losses = ep_actor_losses

        if ep == 0 or (ep + 1) % log_freq == 0 or (ep + 1) == total_episodes:
            window = min(len(episode_successes), 20)
            recent_sr = float(np.mean(episode_successes[-window:])) if window > 0 else 0.0
            print(
                f"[Stage2] ep {ep + 1:4d}/{total_episodes} | success={int(ep_success)} "
                f"| success_rate(last{window})={recent_sr:.2f} "
                f"| steps={ep_executed_steps} | chunks={ep_chunks} "
                f"| q_loss={cron:.4f} | actor_loss={aron:.4f} "
                f"| l2_ref={mean_l2:.4f} | updates={ep_updates} "
                f"| buffer={len(buffer)} ({added} added) "
                f"| time={time.perf_counter() - ep_start:.2f}s"
            )

        if save_freq > 0 and (ep + 1) % save_freq == 0 and (ep + 1) != total_episodes:
            periodic_ckpt = save_online_checkpoint(
                output_dir, cfg, agent, rl_token, ep + 1,
                extra={
                    "successes": [bool(s) for s in episode_successes],
                    "episode_steps": list(episode_steps),
                    "last_update_metrics": dict(last_update_metrics),
                    "total_updates": int(total_updates),
                },
            )
            print(f"[Stage2] Saved checkpoint -> {periodic_ckpt}")

    # Always save a stable final checkpoint for evaluation / resume.
    final_checkpoint = save_online_checkpoint(
        output_dir, cfg, agent, rl_token, total_episodes,
        extra={
            "successes": [bool(s) for s in episode_successes],
            "episode_steps": list(episode_steps),
            "last_update_metrics": dict(last_update_metrics),
            "total_updates": int(total_updates),
        },
        name="checkpoint_final.pt",
    )
    print(f"[Stage2] Saved final checkpoint -> {final_checkpoint}")

    if episode_successes:
        print(
            f"[Stage2] Done: episodes={total_episodes} success_rate={np.mean(episode_successes):.3f} "
            f"mean_steps={_mean([float(s) for s in episode_steps], 0.0):.2f} "
            f"mean_l2_ref={_mean(episode_l2, 0.0):.4f} total_updates={total_updates}"
        )
    env.close()
    return final_checkpoint


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RLT Stage 2: online RL training loop")
    parser.add_argument("--config", type=str, default="configs/rlt_smolvla_testtube.yaml")
    parser.add_argument("--mock-vla", action="store_true", help="Use DummyVLAWrapper instead of SmolVLA")
    parser.add_argument("--rl-token-ckpt", type=str, default=None, help="Stage 1 RL token checkpoint")
    parser.add_argument("--agent-ckpt", "--resume", dest="agent_ckpt", type=str, default=None,
                        help="Resume RLTAgent checkpoint")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--mode", type=str, choices=["critical", "full"], default=None)
    parser.add_argument("--reward-mode", type=str, choices=["sparse", "dense"], default=None)
    parser.add_argument("--episodes", type=int, default=None, help="Override total_episodes")
    parser.add_argument("--warmup-chunks", type=int, default=None)
    parser.add_argument("--utd-ratio", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--log-freq", type=int, default=None, help="Episode logging frequency")
    parser.add_argument("--save-freq", type=int, default=None, help="Checkpoint frequency in episodes")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--show", action="store_true", help="Open interactive viewer (headless=False)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_online_rl(parse_args())
