#!/usr/bin/env python3
"""Evaluate base VLA vs RLT on TestTubeRLEnv with a fixed seed sequence.

Compares two policies on the exact same initial conditions:
  * ``base_vla``: executes the frozen VLA reference action chunk;
  * ``rlt``: executes the deterministic RLT actor chunk conditioned on the
    frozen RL token, proprioception and the VLA reference chunk.

Reports success rate, mean/median success steps and throughput metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

_ROLE_ROOT = Path(__file__).resolve().parents[2]
if str(_ROLE_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROLE_ROOT))

from rlt.envs.test_tube_rl_env import TestTubeRLEnv
from rlt.train.train_rlt_online import (
    _to_numpy_chunk,
    build_agent,
    build_rl_token_model,
    build_vla_wrapper,
    extract_rl_state_and_ref,
    load_config,
    obs_to_batch,
    resolve_device,
    set_seed,
)


def _numpy_summary(values: List[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"mean": None, "median": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def run_policy_episodes(
    policy_name: str,
    seeds: List[int],
    env: TestTubeRLEnv,
    vla,
    rl_token,
    agent,
    env_mode: str,
    reward_mode: str,
    chunk_size: int,
    action_dim: int,
    max_chunks: int,
    device: torch.device,
) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    total_wall = 0.0
    for seed in seeds:
        obs = env.reset(seed=int(seed), mode=env_mode)
        start = time.perf_counter()
        episode_steps = 0
        episode_chunks = 0
        success = False
        success_step: Optional[int] = None
        last_info: Dict[str, Any] = {}
        l2_deviation = 0.0
        for _ in range(max_chunks):
            if policy_name == "base_vla":
                obs_batch = obs_to_batch(obs, device)
                with torch.no_grad():
                    ref_tensor = vla.sample_reference_chunk(obs_batch, chunk_size=chunk_size)
                action_chunk = _to_numpy_chunk(ref_tensor, chunk_size, action_dim)
            elif policy_name == "rlt":
                state, ref_tensor = extract_rl_state_and_ref(
                    vla, rl_token, obs, device, chunk_size
                )
                action_tensor = agent.select_action(state, ref_tensor, deterministic=True)
                action_chunk = _to_numpy_chunk(action_tensor, chunk_size, action_dim)
                ref_chunk = _to_numpy_chunk(ref_tensor, chunk_size, action_dim)
                l2_deviation += float(np.linalg.norm(action_chunk - ref_chunk))
            else:
                raise ValueError(f"Unknown policy_name={policy_name!r}")

            next_obs, _reward, done, info = env.step_chunk(action_chunk)
            info = info if isinstance(info, dict) else {}
            last_info = info
            executed = int(info.get("executed_steps", 0))
            episode_steps += executed
            episode_chunks += 1
            if info.get("success", False):
                success = True
                if success_step is None:
                    success_step = episode_steps
            obs = next_obs
            if done:
                break
        elapsed = max(time.perf_counter() - start, 1e-9)
        total_wall += elapsed
        records.append(
            {
                "seed": int(seed),
                "success": bool(success),
                "steps": int(episode_steps),
                "success_step": int(success_step) if success_step is not None else None,
                "chunks": int(episode_chunks),
                "time_s": float(elapsed),
                "l2_deviation_sum": float(l2_deviation),
                "reward_mode": reward_mode,
            }
        )

    n = len(records)
    successes = [r for r in records if r["success"]]
    success_steps = [float(r["success_step"]) for r in successes if r["success_step"] is not None]
    all_steps = [float(r["steps"]) for r in records]
    all_chunks = [float(r["chunks"]) for r in records]
    all_times = [float(r["time_s"]) for r in records]

    summary: Dict[str, Any] = {
        "policy": policy_name,
        "env_mode": env_mode,
        "reward_mode": reward_mode,
        "episodes": int(n),
        "successes": int(len(successes)),
        "success_rate": float(len(successes) / n) if n > 0 else 0.0,
        "mean_success_steps": float(np.mean(success_steps)) if success_steps else None,
        "median_success_steps": float(np.median(success_steps)) if success_steps else None,
        "success_steps_summary": _numpy_summary(success_steps),
        "episode_steps_summary": _numpy_summary(all_steps),
        "mean_episode_steps": float(np.mean(all_steps)) if all_steps else 0.0,
        "mean_episode_chunks": float(np.mean(all_chunks)) if all_chunks else 0.0,
        "mean_episode_time_s": float(np.mean(all_times)) if all_times else 0.0,
        "total_time_s": float(total_wall),
        # Throughput metrics
        "steps_per_sec": float(sum(all_steps) / total_wall) if total_wall > 0 else 0.0,
        "chunks_per_sec": float(sum(all_chunks) / total_wall) if total_wall > 0 else 0.0,
        "episodes_per_min": float(n / total_wall * 60.0) if total_wall > 0 else 0.0,
        "successes_per_10min": float(len(successes) / total_wall * 600.0) if total_wall > 0 else 0.0,
        "mean_l2_deviation_sum": float(
            np.mean([r["l2_deviation_sum"] for r in records])
        ) if records else 0.0,
    }
    return {"summary": summary, "records": records}


def _fmt(value: Optional[float], digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg.get("eval", {}).get("seed", 1234))
    set_seed(seed)

    device = resolve_device(args.device, args.mock_vla, cfg)
    eval_cfg = cfg.get("eval", {}) or {}
    env_cfg = cfg.get("env", {}) or {}
    oc = cfg.get("online_rl", {}) or {}
    vla_cfg = cfg.get("vla", {}) or {}

    chunk_size = int(vla_cfg.get("chunk_size", 5))
    action_dim = int(vla_cfg.get("action_dim", 7))
    episodes = int(args.episodes if args.episodes is not None else eval_cfg.get("episodes", 50))
    env_mode = args.env_mode if args.env_mode is not None else str(eval_cfg.get("mode", "critical"))
    reward_mode = (
        args.reward_mode if args.reward_mode is not None else str(eval_cfg.get("reward_mode", "sparse"))
    )
    max_chunks = int(args.max_chunks if args.max_chunks is not None else env_cfg.get("max_chunks", 60))
    seeds = [seed + i for i in range(max(episodes, 1))]

    # 1) Frozen VLA.
    vla = build_vla_wrapper(cfg, args.mock_vla, device)
    embed_dim = int(vla.embed_dim)

    # 2) Frozen RL token (checkpoint or random smoke init).
    rl_token_path = args.rl_token_ckpt
    if rl_token_path is None:
        candidate = Path(cfg.get("paths", {}).get("rl_token_ckpt", "./ckpt/rl_token/rl_token.pt"))
        if candidate.is_file():
            rl_token_path = str(candidate)
        else:
            print(f"[Eval] No RL token checkpoint at {candidate}; using random initialization.")
    rl_token, _ = build_rl_token_model(cfg, embed_dim, device, rl_token_path)
    rl_token.freeze()
    token_dim = int(rl_token.token_dim)

    # 3) Environment.
    env = TestTubeRLEnv(
        xml_path=str(env_cfg.get("xml_path", "./asset/example_scene_test_tube.xml")),
        chunk_size=chunk_size,
        target_hole_idx=int(env_cfg.get("target_hole_idx", 1)),
        randomize_hole=bool(env_cfg.get("randomize_hole", False)),
        mode=env_mode,
        reward_mode=reward_mode,
        max_chunks=max_chunks,
        image_size=int(env_cfg.get("image_size", 256)),
        headless=not bool(args.show),
        seed=seed,
    )
    state_dim = token_dim + int(env.proprio_dim)

    # 4) Agent (checkpoint or random smoke init).
    agent_ckpt = args.agent_ckpt
    if agent_ckpt is None:
        candidate_agent = cfg.get("paths", {}).get("agent_ckpt", None)
        if candidate_agent is None:
            candidate_agent = str(
                Path(cfg.get("paths", {}).get("output_dir", "./ckpt/rlt_online")) / "checkpoint_final.pt"
            )
        if candidate_agent and Path(candidate_agent).is_file():
            agent_ckpt = str(candidate_agent)
            print(f"[Eval] Auto-loaded agent checkpoint: {agent_ckpt}")
        else:
            print(
                f"[Eval] No agent checkpoint at {candidate_agent}; "
                "using randomly initialized RLTAgent."
            )
    agent = build_agent(cfg, state_dim, env, device, agent_ckpt)

    print(
        f"[Eval] env_mode={env_mode} reward_mode={reward_mode} episodes={episodes} "
        f"seeds={seeds[0]}..{seeds[-1]} chunk_size={chunk_size} action_dim={action_dim} "
        f"state_dim={state_dim} mock={args.mock_vla}"
    )

    results: Dict[str, Any] = {}
    for policy_name in ("base_vla", "rlt"):
        result = run_policy_episodes(
            policy_name=policy_name,
            seeds=seeds,
            env=env,
            vla=vla,
            rl_token=rl_token,
            agent=agent,
            env_mode=env_mode,
            reward_mode=reward_mode,
            chunk_size=chunk_size,
            action_dim=action_dim,
            max_chunks=max_chunks,
            device=device,
        )
        results[policy_name] = result
        s = result["summary"]
        print(
            f"[Eval] {policy_name:8s} | success_rate={s['success_rate']:.3f} "
            f"({s['successes']}/{s['episodes']}) "
            f"| mean_success_steps={_fmt(s['mean_success_steps'])} "
            f"| median_success_steps={_fmt(s['median_success_steps'])} "
            f"| mean_episode_steps={_fmt(s['mean_episode_steps'])} "
            f"| steps/s={s['steps_per_sec']:.2f} "
            f"| successes/10min={s['successes_per_10min']:.3f}"
        )

    report = {
        "config_path": str(args.config),
        "env_mode": env_mode,
        "reward_mode": reward_mode,
        "seeds": seeds,
        "chunk_size": chunk_size,
        "action_dim": action_dim,
        "results": results,
    }

    output_path = args.output
    if output_path is None:
        output_path = cfg.get("paths", {}).get("eval_output", None)
    if output_path:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[Eval] Report saved to {out_path}")

    env.close()
    return report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RLT evaluation: base_vla vs rlt")
    parser.add_argument("--config", type=str, default="configs/rlt_smolvla_testtube.yaml")
    parser.add_argument("--mock-vla", action="store_true", help="Use DummyVLAWrapper instead of SmolVLA")
    parser.add_argument("--rl-token-ckpt", type=str, default=None)
    parser.add_argument("--agent-ckpt", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument(
        "--env-mode",
        "--mode",
        dest="env_mode",
        type=str,
        choices=["critical", "full"],
        default=None,
        help="Environment reset mode (critical or full)",
    )
    parser.add_argument("--reward-mode", type=str, choices=["sparse", "dense"], default=None)
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output", type=str, default=None, help="JSON report output path")
    parser.add_argument("--show", action="store_true", help="Open interactive viewer (headless=False)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_eval(parse_args())
