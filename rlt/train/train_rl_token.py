#!/usr/bin/env python3
"""Stage 1: train the RL token encoder-decoder on frozen VLA embeddings.

Implements Eq. (1) and Eq. (2) of the RLT paper:
    z_rl = g_phi([z_1, ..., z_M, e_rl])_{M+1}
    L_ro = E_D[ sum_i || h_phi(d_phi([z_rl, sg(z_{1:i-1})]))_i - sg(z_i) ||^2 ]

The VLA is frozen: its final-layer token embeddings z are extracted under
``torch.no_grad`` and stop-gradient is applied inside
``RLTokenEncoderDecoder.compute_loss``.

Usage (smoke test, no demo data required)::

    python3 rlt/train/train_rl_token.py --config configs/rlt_smolvla_testtube.yaml \
        --mock-vla --synthetic-demo --steps 50 --device cpu \
        --output /tmp/rl_token.pt

Usage (demo npz files produced by rlt/data/collect_test_tube_demos.py)::

    python3 rlt/train/train_rl_token.py --config configs/rlt_smolvla_testtube.yaml \
        --demos-dir ./demo_data_test_tube --mock-vla --device cpu \
        --output ./ckpt/rl_token/rl_token.pt
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import yaml

# Allow running this file directly: ``python3 rlt/train/train_rl_token.py``.
_ROLE_ROOT = Path(__file__).resolve().parents[2]
if str(_ROLE_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROLE_ROOT))

from rlt.models.rl_token import RLTokenEncoderDecoder
from rlt.models.vla_wrapper import DummyVLAWrapper, SmolVLAWrapper


# ---------------------------------------------------------------------------
# Generic helpers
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
    """Build the frozen VLA wrapper (real SmolVLA or lightweight Dummy)."""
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


def build_rl_token_model(
    cfg: Dict[str, Any],
    embed_dim: int,
    device: torch.device,
) -> RLTokenEncoderDecoder:
    rt_cfg = cfg.get("rl_token", {}) or {}
    model = RLTokenEncoderDecoder(
        embed_dim=int(embed_dim),
        token_dim=int(rt_cfg.get("token_dim", embed_dim)),
        num_encoder_layers=int(rt_cfg.get("num_encoder_layers", 2)),
        num_decoder_layers=int(rt_cfg.get("num_decoder_layers", 2)),
        num_heads=int(rt_cfg.get("num_heads", 8)),
        mlp_ratio=float(rt_cfg.get("mlp_ratio", 4.0)),
        dropout=float(rt_cfg.get("dropout", 0.0)),
    )
    return model.to(device)


def _image_to_chw_float(img: np.ndarray) -> np.ndarray:
    """Convert an image frame to float32 CHW in [0, 1]."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim == 4:
        # allow a leading singleton dimension
        arr = arr.reshape(arr.shape[-3], arr.shape[-2], arr.shape[-1])
    if arr.ndim != 3:
        raise ValueError(f"Unsupported image shape: {np.asarray(img).shape}")
    # HWC vs CHW detection
    if arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        pass  # already CHW
    elif arr.shape[-1] in (1, 3, 4):
        arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    else:
        raise ValueError(f"Cannot infer channel axis for image shape {arr.shape}")
    if arr.shape[0] == 4:
        arr = arr[:3]
    if arr.shape[0] == 1:
        arr = np.repeat(arr, 3, axis=0)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)
        if arr.size and float(np.nanmax(arr)) > 1.5:
            arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def _pad_or_slice_channels(arr: np.ndarray, target_dim: int, fill: float = 0.0) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[-1] == target_dim:
        return arr
    if arr.shape[-1] > target_dim:
        return arr[..., :target_dim]
    pad = np.full(arr.shape[:-1] + (target_dim - arr.shape[-1],), fill, dtype=np.float32)
    return np.concatenate([arr, pad], axis=-1)


def _first_present(data: Dict[str, Any], keys: Iterable[str]) -> Optional[np.ndarray]:
    for key in keys:
        if key in data:
            return np.asarray(data[key])
    return None


def _synthetic_obs_batch(
    batch_size: int,
    image_size: int,
    device: torch.device,
    task: str = "Pick up the test tube and insert it into the center hole of the rack.",
) -> Dict[str, Any]:
    """Construct a batch of random observations matching TestTubeRLEnv."""
    b = int(batch_size)
    obs = {
        "observation.image": torch.rand(b, 3, image_size, image_size, device=device),
        "observation.wrist_image": torch.rand(b, 3, image_size, image_size, device=device),
        "observation.state": torch.randn(b, 6, device=device) * 0.2,
        "proprio": torch.randn(b, 13, device=device) * 0.2,
        "task": [task] * b,
    }
    return obs


def _demo_npz_to_obs_batches(
    npz_path: Path,
    frame_stride: int,
    batch_size: int,
    device: torch.device,
) -> Iterable[Dict[str, Any]]:
    """Yield observation batches from one demonstration ``.npz`` file.

    The loader is deliberately tolerant to common key names so it can consume
    files emitted by ``rlt/data/collect_test_tube_demos.py``:
      images: observation.image / images / image / rgb_agent
      wrist : observation.wrist_image / wrist_images / wrist_image / rgb_ego
      state : observation.state / states / state
      proprio: proprio / observations.state / qpos
    """
    data = np.load(npz_path, allow_pickle=True)
    keys = list(data.keys())

    images = _first_present(
        data,
        ["observation.image", "observation_image", "images", "image", "rgb_agent", "agentview"],
    )
    if images is None:
        raise KeyError(
            f"{npz_path} has no image array (keys={keys}). Expected one of "
            "'observation.image', 'images', 'image', 'rgb_agent'."
        )
    wrist = _first_present(
        data,
        [
            "observation.wrist_image",
            "observation_wrist_image",
            "wrist_images",
            "wrist_image",
            "rgb_ego",
            "egocentric",
        ],
    )
    if wrist is None:
        wrist = images
    states = _first_present(
        data,
        ["observation.state", "observation_state", "states", "state", "qpos", "proprio"],
    )
    if states is None:
        raise KeyError(
            f"{npz_path} has no state array (keys={keys}). Expected one of "
            "'observation.state', 'states', 'state', 'proprio'."
        )
    proprio = _first_present(data, ["proprio", "observations.state", "qpos", "states"])
    if proprio is None:
        proprio = states

    task_raw = data["task"] if "task" in data else "Pick up the test tube and insert it into the center hole of the rack."
    if isinstance(task_raw, np.ndarray):
        task = str(task_raw.item()) if task_raw.ndim == 0 else str(task_raw.reshape(-1)[0])
    else:
        task = str(task_raw)

    # Flatten any episode-leading singleton dimensions to (T, ...).
    if images.ndim >= 5:
        images = images.reshape(-1, *images.shape[-3:])
    if wrist.ndim >= 5:
        wrist = wrist.reshape(-1, *wrist.shape[-3:])
    if states.ndim >= 3:
        states = states.reshape(-1, states.shape[-1])
    if proprio.ndim >= 3:
        proprio = proprio.reshape(-1, proprio.shape[-1])

    t_total = int(images.shape[0])
    t_min = min(t_total, int(states.shape[0]), int(proprio.shape[0]), int(wrist.shape[0]))
    indices = list(range(0, t_min, max(1, int(frame_stride))))
    if not indices:
        return

    for start in range(0, len(indices), max(1, int(batch_size))):
        batch_idx = indices[start : start + max(1, int(batch_size))]
        img_b = np.stack([_image_to_chw_float(images[i]) for i in batch_idx], axis=0)
        wri_b = np.stack([_image_to_chw_float(wrist[i]) for i in batch_idx], axis=0)
        state_b = _pad_or_slice_channels(states[batch_idx], 6)
        prop_b = _pad_or_slice_channels(proprio[batch_idx], 13)
        b = len(batch_idx)
        yield {
            "observation.image": torch.from_numpy(img_b).to(device),
            "observation.wrist_image": torch.from_numpy(wri_b).to(device),
            "observation.state": torch.from_numpy(state_b).to(device),
            "proprio": torch.from_numpy(prop_b).to(device),
            "task": [task] * b,
        }


def collect_demo_embeddings(
    vla,
    cfg: Dict[str, Any],
    demos_dir: str | Path,
    device: torch.device,
    max_frames: Optional[int] = None,
) -> torch.Tensor:
    """Extract frozen VLA token embeddings for all demo frames."""
    demos_path = Path(demos_dir)
    if not demos_path.exists():
        raise FileNotFoundError(
            f"Demo directory not found: {demos_path}. Pass --synthetic-demo to run "
            "a random-tensor smoke test instead."
        )
    npz_files = sorted(demos_path.rglob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(
            f"No .npz demo files found under {demos_path}. Generate them with "
            "rlt/data/collect_test_tube_demos.py or pass --synthetic-demo."
        )

    rt_cfg = cfg.get("rl_token", {}) or {}
    frame_stride = int(rt_cfg.get("frame_stride", 1))
    extract_batch = max(1, int(rt_cfg.get("batch_size", 64)))
    features: List[torch.Tensor] = []
    n_seen = 0
    with torch.no_grad():
        for npz_path in npz_files:
            for obs_batch in _demo_npz_to_obs_batches(
                npz_path, frame_stride, extract_batch, device
            ):
                z = vla.extract_embeddings(obs_batch)  # (B, M, E)
                if z.dim() == 2:
                    z = z.unsqueeze(1)
                z = z.detach().float().cpu()
                if max_frames is not None and n_seen + z.shape[0] > max_frames:
                    keep = max(0, int(max_frames) - n_seen)
                    if keep > 0:
                        features.append(z[:keep])
                        n_seen += keep
                    break
                features.append(z)
                n_seen += z.shape[0]
            if max_frames is not None and n_seen >= max_frames:
                break
    if not features:
        raise RuntimeError(f"No frames were loaded from {demos_path}")
    return torch.cat(features, dim=0)


def collect_synthetic_embeddings(
    vla,
    cfg: Dict[str, Any],
    device: torch.device,
    num_batches: int = 4,
) -> torch.Tensor:
    """Extract frozen VLA token embeddings from random synthetic observations."""
    rt_cfg = cfg.get("rl_token", {}) or {}
    vla_cfg = cfg.get("vla", {}) or {}
    env_cfg = cfg.get("env", {}) or {}
    batch_size = max(1, int(rt_cfg.get("batch_size", 64)))
    # DummyVLAWrapper handles small images; real SmolVLA expects env size.
    if isinstance(vla, DummyVLAWrapper):
        image_size = int(vla_cfg.get("mock_image_size", 64))
    else:
        image_size = int(env_cfg.get("image_size", 256))
    features: List[torch.Tensor] = []
    with torch.no_grad():
        for _ in range(max(1, int(num_batches))):
            obs_batch = _synthetic_obs_batch(batch_size, image_size, device)
            z = vla.extract_embeddings(obs_batch)
            if z.dim() == 2:
                z = z.unsqueeze(1)
            features.append(z.detach().float().cpu())
    return torch.cat(features, dim=0)


def save_rl_token_checkpoint(
    output_path: str | Path,
    model: RLTokenEncoderDecoder,
    cfg: Dict[str, Any],
    vla_embed_dim: int,
    step: int,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": cfg,
        "state_dict": model.state_dict(),
        "step": int(step),
        "embed_dim": int(vla_embed_dim),
        "token_dim": int(model.token_dim),
        "num_encoder_layers": int(model.num_encoder_layers),
        "num_decoder_layers": int(model.num_decoder_layers),
        "num_heads": int(model.num_heads),
        "mlp_ratio": float(model.mlp_ratio),
        "dropout": float(model.dropout),
    }
    torch.save(payload, str(output_path))
    return output_path


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(args: argparse.Namespace) -> Path:
    cfg = load_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    set_seed(seed)

    device = resolve_device(args.device, args.mock_vla, cfg)
    vla = build_vla_wrapper(cfg, args.mock_vla, device)
    embed_dim = int(vla.embed_dim)

    rt_cfg = cfg.get("rl_token", {}) or {}
    steps = int(args.steps if args.steps is not None else rt_cfg.get("steps", 4000))
    batch_size = int(args.batch_size if args.batch_size is not None else rt_cfg.get("batch_size", 64))
    lr = float(args.lr if args.lr is not None else rt_cfg.get("lr", 3e-4))
    weight_decay = float(rt_cfg.get("weight_decay", 1e-4))
    grad_clip = float(rt_cfg.get("grad_clip_norm", 1.0))
    log_freq = max(1, int(args.log_freq if args.log_freq is not None else rt_cfg.get("log_freq", 50)))
    save_freq = int(rt_cfg.get("save_freq", 1000))

    output_path = Path(args.output if args.output is not None else cfg.get("paths", {}).get("rl_token_ckpt", "./ckpt/rl_token/rl_token.pt"))
    demos_dir = args.demos_dir if args.demos_dir is not None else cfg.get("paths", {}).get("demos_dir", "./demo_data_test_tube")

    # 1) Collect frozen VLA token embeddings (stop-gradient source).
    if args.synthetic_demo or demos_dir is None:
        print(f"[Stage1] Extracting synthetic frozen VLA features (embed_dim={embed_dim}, mock={args.mock_vla})")
        z_pool = collect_synthetic_embeddings(vla, cfg, device, num_batches=4)
    else:
        print(f"[Stage1] Loading demo embeddings from {demos_dir} (embed_dim={embed_dim}, mock={args.mock_vla})")
        try:
            z_pool = collect_demo_embeddings(vla, cfg, demos_dir, device, max_frames=args.max_frames)
        except (FileNotFoundError, KeyError) as exc:
            print(f"[Stage1] Could not load demo data ({exc}); falling back to synthetic tensors because --synthetic-demo behavior was requested / smoke mode.")
            if not args.allow_synthetic_fallback:
                raise
            z_pool = collect_synthetic_embeddings(vla, cfg, device, num_batches=4)

    if z_pool.dim() != 3:
        raise RuntimeError(f"VLA extract_embeddings must return (B, M, E), got {tuple(z_pool.shape)}")
    if z_pool.shape[-1] != embed_dim:
        embed_dim = int(z_pool.shape[-1])
    n_pool, num_tokens, _ = z_pool.shape
    print(
        f"[Stage1] Feature pool: {tuple(z_pool.shape)} (frames={n_pool}, tokens={num_tokens}, "
        f"embed_dim={embed_dim}); training {steps} steps, batch_size={batch_size}, lr={lr}"
    )

    model = build_rl_token_model(cfg, embed_dim, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()

    losses: List[float] = []
    for step in range(1, steps + 1):
        idx = torch.randint(0, n_pool, (min(batch_size, max(1, n_pool)),))
        z = z_pool[idx].to(device)
        loss, _ = model.compute_loss(z)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite RL token loss at step {step}: {loss.item()}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        loss_val = float(loss.detach().cpu().item())
        losses.append(loss_val)

        if step == 1 or step % log_freq == 0 or step == steps:
            recent = float(np.mean(losses[-min(len(losses), log_freq):]))
            print(
                f"[Stage1] step {step:6d}/{steps} | recon_loss={loss_val:.6f} "
                f"| avg_last={recent:.6f}"
            )
        if save_freq > 0 and step % save_freq == 0 and step != steps:
            ckpt_path = save_rl_token_checkpoint(output_path, model, cfg, embed_dim, step)
            print(f"[Stage1] intermediate checkpoint saved -> {ckpt_path}")

    # Report loss decrease across the run.
    if len(losses) >= 2:
        head = float(np.mean(losses[: max(1, min(10, len(losses) // 5 or 1))]))
        tail = float(np.mean(losses[max(1, len(losses) - max(1, min(10, len(losses) // 5 or 1))):]))
        print(
            f"[Stage1] recon loss summary: start_avg={head:.6f} end_avg={tail:.6f} "
            f"delta={tail - head:+.6f}"
        )

    ckpt_path = save_rl_token_checkpoint(output_path, model, cfg, embed_dim, steps)
    print(f"[Stage1] Saved RL token checkpoint to {ckpt_path}")
    return ckpt_path


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RLT Stage 1: train RL token encoder-decoder")
    parser.add_argument("--config", type=str, default="configs/rlt_smolvla_testtube.yaml")
    parser.add_argument("--mock-vla", action="store_true", help="Use DummyVLAWrapper instead of SmolVLA")
    parser.add_argument("--demos-dir", type=str, default=None, help="Directory containing demo .npz files")
    parser.add_argument("--synthetic-demo", action="store_true", help="Use random synthetic observations")
    parser.add_argument(
        "--allow-synthetic-fallback",
        action="store_true",
        help="Fall back to synthetic observations if demo data cannot be loaded",
    )
    parser.add_argument("--output", type=str, default=None, help="Checkpoint output path")
    parser.add_argument("--steps", type=int, default=None, help="Override rl_token.steps")
    parser.add_argument("--batch-size", type=int, default=None, help="Override rl_token.batch_size")
    parser.add_argument("--lr", type=float, default=None, help="Override rl_token.lr")
    parser.add_argument("--log-freq", type=int, default=None, help="Logging frequency in steps")
    parser.add_argument("--max-frames", type=int, default=None, help="Cap on demo frames loaded")
    parser.add_argument("--device", type=str, default=None, help="Torch device (cpu/cuda)")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
