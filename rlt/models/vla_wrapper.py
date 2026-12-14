"""VLA wrappers used by the RLT pipeline.

The wrappers expose two things to the RL side:
  * ``extract_embeddings(obs_batch)`` -> (B, M, embed_dim) final-layer VLA
    token embeddings ``z_{1:M}`` (under ``torch.no_grad``).
  * ``sample_reference_chunk(obs_batch, chunk_size)`` -> (B, C, action_dim)
    action chunk predicted by the frozen VLA (under ``torch.no_grad``).

``SmolVLAWrapper`` imports ``lerobot`` lazily inside ``__init__`` so this
module can be imported in environments where ``lerobot`` is not installed
(e.g. CPU smoke tests with ``DummyVLAWrapper``).
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Small tensor conversion helpers
# ---------------------------------------------------------------------------
def _as_tensor(value: Any, device: torch.device) -> Optional[torch.Tensor]:
    """Best-effort conversion of tensors/arrays/lists to a torch tensor."""
    if isinstance(value, torch.Tensor):
        return value.to(device=device)
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value).to(device=device)
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return None
        if all(isinstance(v, (torch.Tensor, np.ndarray)) for v in value):
            tensors = [
                v.detach().clone() if isinstance(v, torch.Tensor) else torch.from_numpy(v)
                for v in value
            ]
            try:
                # Also handles list of per-sample CHW images -> (B, C, H, W)
                if all(t.dim() == 3 for t in tensors):
                    return torch.stack(tensors, dim=0).to(device=device)
                if all(t.dim() == 1 for t in tensors):
                    return torch.stack(tensors, dim=0).to(device=device)
            except Exception:
                return None
        return None
    return None


def _to_image_batch(t: torch.Tensor) -> torch.Tensor:
    """Normalize an image tensor to (B, C, H, W) float32."""
    if t.dim() == 2:  # (H, W)
        t = t.unsqueeze(0).unsqueeze(0)
    elif t.dim() == 3:
        # CHW (single image) / HWC / BCH
        if t.shape[0] in (1, 3, 4):
            t = t.unsqueeze(0)
        elif t.shape[-1] in (1, 3, 4):
            t = t.permute(2, 0, 1).unsqueeze(0)
        else:
            t = t.unsqueeze(0)
    elif t.dim() == 4:
        # BCHW vs BHWC
        if t.shape[1] not in (1, 3, 4) and t.shape[-1] in (1, 3, 4):
            t = t.permute(0, 3, 1, 2)
    elif t.dim() > 4:
        t = t.reshape(-1, *t.shape[-3:])
    else:
        raise ValueError(f"Unsupported image tensor shape: {tuple(t.shape)}")
    if t.is_floating_point():
        t = t.to(dtype=torch.float32)
        with torch.no_grad():
            if t.numel() > 0 and float(t.detach().amax()) > 2.0:
                t = t / 255.0
    else:
        t = t.to(dtype=torch.float32) / 255.0
    return t


def _unwrap_tensor(value: Any) -> Optional[torch.Tensor]:
    """Unwrap tensor outputs from tuples/dicts/BaseModelOutput objects."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value
    if hasattr(value, "last_hidden_state") and isinstance(
        getattr(value, "last_hidden_state"), torch.Tensor
    ):
        return value.last_hidden_state
    if isinstance(value, dict):
        for key in ("last_hidden_state", "hidden_states", "embeddings", "actions", "action"):
            if key in value:
                found = _unwrap_tensor(value[key])
                if found is not None:
                    return found
        return None
    if isinstance(value, (tuple, list)):
        for item in value:
            found = _unwrap_tensor(item)
            if found is not None:
                return found
    return None


def _extract_token_tensor(
    output: Any, expected_dim: Optional[int] = None, _depth: int = 0
) -> Optional[torch.Tensor]:
    """Extract a 3D token-embedding tensor (B, M, E) from any module output."""
    if output is None or _depth > 4:
        return None
    if isinstance(output, torch.Tensor):
        if output.dim() == 3 and (
            expected_dim is None or expected_dim <= 0 or output.shape[-1] == expected_dim
        ):
            return output
        return None
    if hasattr(output, "last_hidden_state"):
        lh = getattr(output, "last_hidden_state")
        found = _extract_token_tensor(lh, expected_dim, _depth + 1)
        if found is not None:
            return found
    if hasattr(output, "hidden_states"):
        hs = getattr(output, "hidden_states")
        if isinstance(hs, (tuple, list)) and len(hs) > 0:
            found = _extract_token_tensor(hs[-1], expected_dim, _depth + 1)
            if found is not None:
                return found
    if isinstance(output, dict):
        for key in ("last_hidden_state", "hidden_states", "embeddings"):
            if key in output:
                found = _extract_token_tensor(output[key], expected_dim, _depth + 1)
                if found is not None:
                    return found
        return None
    if isinstance(output, (tuple, list)):
        # Prefer later entries (final hidden states / outputs) but skip obvious
        # scalar losses and 2D logits.
        candidates = []
        for item in output:
            found = _extract_token_tensor(item, expected_dim, _depth + 1)
            if found is not None:
                candidates.append(found)
        return candidates[-1] if candidates else None
    return None


# ---------------------------------------------------------------------------
# Base wrapper
# ---------------------------------------------------------------------------
class BaseVLAWrapper(ABC):
    """Abstract interface of a frozen VLA backbone wrapper."""

    embed_dim: int
    chunk_size: int
    action_dim: int
    device: torch.device

    @abstractmethod
    def extract_embeddings(self, obs_batch: Dict[str, Any]) -> torch.Tensor:
        """Return final-layer token embeddings z_{1:M} of shape (B, M, embed_dim)."""
        raise NotImplementedError

    @abstractmethod
    def sample_reference_chunk(
        self, obs_batch: Dict[str, Any], chunk_size: Optional[int] = None
    ) -> torch.Tensor:
        """Return the VLA reference action chunk of shape (B, C, action_dim)."""
        raise NotImplementedError

    # Convenience: freeze an nn.Module held by subclasses.
    @staticmethod
    def _freeze(module: nn.Module) -> None:
        for p in module.parameters():
            p.requires_grad_(False)
        module.eval()


# ---------------------------------------------------------------------------
# SmolVLA wrapper
# ---------------------------------------------------------------------------
class SmolVLAWrapper(BaseVLAWrapper):
    """Wrapper around a frozen LeRobot ``SmolVLAPolicy``.

    Args:
        pretrained_path: local checkpoint directory or HF repo id, e.g.
            ``lerobot/smolvla_base``.
        device: torch device string.
        chunk_size: RL action chunk length C (the VLA chunk is cropped/padded).
        action_dim: action dimensionality (7 for joint angles + gripper).
        hook_module_path: optional dotted attribute path on the policy (e.g.
            ``"model.vlm.model"``) whose forward output provides the token
            embeddings. Auto-detected when ``None``.
    """

    # Candidate dotted paths tried during auto-detection (most specific first).
    _HOOK_CANDIDATES: Tuple[str, ...] = (
        "model.vlm.model",
        "vlm.model",
        "model.vlm",
        "vlm",
        "model.vlm_with_expert.vlm",
        "model.vlm_with_expert.vlm.model",
        "model.paligemma",
        "model.paligemma.model",
        "model.language_model",
        "language_model",
    )

    def __init__(
        self,
        pretrained_path: str,
        device: str = "cuda",
        chunk_size: int = 5,
        action_dim: int = 7,
        hook_module_path: Optional[str] = None,
    ) -> None:
        # Lazy import of lerobot: importing this module must not require lerobot.
        try:
            from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        except Exception:
            try:
                from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
            except Exception:
                try:
                    from lerobot.common.policies.smolvla import SmolVLAPolicy
                except Exception as exc:  # pragma: no cover - depends on lerobot version
                    raise ImportError(
                        "SmolVLAWrapper requires lerobot with SmolVLAPolicy. "
                        "Install lerobot or use DummyVLAWrapper for smoke tests."
                    ) from exc

        self.device = torch.device(device)
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.pretrained_path = str(pretrained_path)

        policy = SmolVLAPolicy.from_pretrained(pretrained_path)
        try:
            policy = policy.to(self.device)
        except Exception:
            pass
        self._freeze(policy)
        self.policy = policy
        # Aliases some callers may look for.
        self.model = policy

        self.embed_dim = self._infer_embed_dim(policy)

        self._captured_embeddings: Optional[torch.Tensor] = None
        self._hook_handles: List[Any] = []
        self._hook_module = self._resolve_hook_module(policy, hook_module_path)
        if self._hook_module is not None:
            handle = self._hook_module.register_forward_hook(self._forward_hook)
            self._hook_handles.append(handle)

    # ------------------------------------------------------------------
    # Hook management
    # ------------------------------------------------------------------
    @staticmethod
    def _safe_getattr_path(root: Any, path: str) -> Any:
        obj = root
        for part in path.split("."):
            if not part:
                continue
            # Support "layers[3]" style components.
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)?(?:\[(\d+)\])?$", part)
            if m and m.group(1):
                if not hasattr(obj, m.group(1)):
                    raise AttributeError(path)
                obj = getattr(obj, m.group(1))
            else:
                obj = obj
            if m and m.group(2) is not None:
                obj = obj[int(m.group(2))]
        return obj

    def _resolve_hook_module(
        self, policy: nn.Module, hook_module_path: Optional[str]
    ) -> Optional[nn.Module]:
        if hook_module_path:
            try:
                module = self._safe_getattr_path(policy, hook_module_path)
            except Exception as exc:
                raise ValueError(
                    f"Could not resolve hook_module_path='{hook_module_path}' on policy"
                ) from exc
            if not isinstance(module, nn.Module):
                raise ValueError(
                    f"hook_module_path='{hook_module_path}' resolved to "
                    f"{type(module).__name__}, not nn.Module"
                )
            return module

        # 1) Try known candidate paths.
        for path in self._HOOK_CANDIDATES:
            try:
                module = self._safe_getattr_path(policy, path)
            except Exception:
                continue
            if isinstance(module, nn.Module):
                return module

        # 2) Generic auto-detection: find a VLM/backbone module by name/class.
        name_hits: List[Tuple[int, str, nn.Module]] = []
        class_hits: List[Tuple[int, str, nn.Module]] = []
        keywords = ("vlm", "paligemma", "vision_language", "visionlanguage")
        class_keywords = ("paligemma", "vlm", "visionlanguage", "vision_language")
        for name, module in policy.named_modules():
            lname = name.lower()
            cname = type(module).__name__.lower()
            if any(k in lname for k in keywords):
                name_hits.append((len(name), name, module))
            elif any(k in cname for k in class_keywords):
                class_hits.append((len(name), name, module))
        hits = name_hits or class_hits
        if hits:
            # Shortest module path is usually the top-level backbone wrapper.
            hits.sort(key=lambda item: item[0])
            return hits[0][2]
        return None

    def _infer_embed_dim(self, policy: nn.Module) -> int:
        """Best-effort discovery of the VLM hidden size."""
        candidate_paths = (
            "config.vlm_config.text_config.hidden_size",
            "config.vlm_config.hidden_size",
            "config.text_config.hidden_size",
            "config.hidden_size",
            "model.config.vlm_config.text_config.hidden_size",
            "model.vlm.config.text_config.hidden_size",
            "model.vlm.config.hidden_size",
            "model.vlm.model.config.text_config.hidden_size",
            "model.vlm.model.config.hidden_size",
        )
        for path in candidate_paths:
            try:
                value = self._safe_getattr_path(policy, path)
            except Exception:
                continue
            if isinstance(value, int) and value > 0:
                return int(value)
        # Fallback: search config object for a numeric hidden_size.
        config = getattr(policy, "config", None)
        if config is not None:
            for key in ("hidden_size", "d_model"):
                value = getattr(config, key, None)
                if isinstance(value, int) and value > 0:
                    return int(value)
        return 0  # updated lazily from the captured tensor

    def _forward_hook(self, module: nn.Module, inputs: Any, output: Any) -> None:
        emb = _extract_token_tensor(output, expected_dim=self.embed_dim)
        if emb is not None:
            self._captured_embeddings = emb.detach()
        elif self._captured_embeddings is None:
            # Keep a best-effort fallback if the expected dim was unknown/wrong.
            emb_any = _extract_token_tensor(output, expected_dim=None)
            if emb_any is not None:
                self._captured_embeddings = emb_any.detach()

    def remove_hooks(self) -> None:
        for handle in self._hook_handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._hook_handles = []

    # ------------------------------------------------------------------
    # Observation preparation
    # ------------------------------------------------------------------
    def _prepare_obs(self, obs_batch: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(obs_batch, dict):
            raise TypeError("obs_batch must be a dict of observation arrays/tensors")

        prepared: Dict[str, Any] = {}
        tasks = None
        batch_size: Optional[int] = None

        for key, value in obs_batch.items():
            if key == "task":
                if isinstance(value, str):
                    tasks = [value]
                elif isinstance(value, (list, tuple)):
                    tasks = [str(v) for v in value]
                else:
                    tasks = [str(value)]
                continue

            tensor = _as_tensor(value, self.device)
            if tensor is None:
                prepared[key] = value
                continue

            if "image" in key:
                tensor = _to_image_batch(tensor)
            else:
                if tensor.is_floating_point():
                    tensor = tensor.to(dtype=torch.float32)
                if tensor.dim() == 1:
                    tensor = tensor.unsqueeze(0)
                elif tensor.dim() > 2:
                    # Keep leading batch dim if plausible, else flatten trailing.
                    tensor = tensor.reshape(tensor.shape[0], -1)
            prepared[key] = tensor
            if tensor.dim() >= 2:
                if batch_size is None:
                    batch_size = tensor.shape[0]
                elif tensor.shape[0] != batch_size and tensor.shape[0] == 1:
                    pass

        if batch_size is None:
            batch_size = 1 if tasks is None else len(tasks)

        # Common lerobot camera aliases.
        if "observation.image" in prepared and "observation.images.camera1" not in prepared:
            prepared["observation.images.camera1"] = prepared["observation.image"]
        if (
            "observation.wrist_image" in prepared
            and "observation.images.camera2" not in prepared
        ):
            prepared["observation.images.camera2"] = prepared["observation.wrist_image"]

        if "observation.state" in prepared:
            state = prepared["observation.state"]
            if state.dim() == 1:
                state = state.unsqueeze(0)
            prepared["observation.state"] = state

        if tasks is None:
            tasks = ["Insert the test tube into the rack."] * batch_size
        elif len(tasks) == 1 and batch_size > 1:
            tasks = tasks * batch_size
        prepared["task"] = tasks
        return prepared

    # ------------------------------------------------------------------
    # Policy execution helpers
    # ------------------------------------------------------------------
    def _call_policy_for_action_chunk(
        self, prepared: Dict[str, Any], chunk_size: int
    ) -> Optional[torch.Tensor]:
        policy = self.policy
        errors: List[Exception] = []

        # 1) Direct chunk prediction API (preferred in recent lerobot).
        if hasattr(policy, "predict_action_chunk"):
            try:
                out = policy.predict_action_chunk(prepared)
                tensor = _unwrap_tensor(out)
                if tensor is not None:
                    return tensor
            except Exception as exc:
                errors.append(exc)

        # 2) Repeated select_action (policy keeps an internal chunk queue).
        if hasattr(policy, "select_action"):
            try:
                if hasattr(policy, "reset"):
                    try:
                        policy.reset()
                    except Exception:
                        pass
                actions = []
                for _ in range(chunk_size):
                    out = policy.select_action(prepared)
                    tensor = _unwrap_tensor(out)
                    if tensor is None:
                        break
                    actions.append(tensor)
                if actions:
                    return torch.stack(actions, dim=1)
            except Exception as exc:
                errors.append(exc)

        # 3) Direct forward (some mocked policies simply return actions).
        try:
            out = policy(prepared)
            tensor = _unwrap_tensor(out)
            if tensor is not None:
                return tensor
        except Exception as exc:
            errors.append(exc)

        if errors:
            raise RuntimeError(
                "Failed to obtain action chunk from SmolVLAPolicy: "
                + "; ".join(f"{type(e).__name__}: {e}" for e in errors)
            )
        return None

    def _trigger_embeddings_forward(self, prepared: Dict[str, Any]) -> None:
        policy = self.policy
        errors: List[Exception] = []

        if hasattr(policy, "predict_action_chunk"):
            try:
                policy.predict_action_chunk(prepared)
                if self._captured_embeddings is not None:
                    return
            except Exception as exc:
                errors.append(exc)

        if hasattr(policy, "select_action"):
            try:
                policy.select_action(prepared)
                if self._captured_embeddings is not None:
                    return
            except Exception as exc:
                errors.append(exc)

        try:
            policy(prepared)
            if self._captured_embeddings is not None:
                return
        except Exception as exc:
            errors.append(exc)

        detail = "; ".join(f"{type(e).__name__}: {e}" for e in errors)
        raise RuntimeError(
            "Failed to capture VLA token embeddings. Provide a valid "
            f"hook_module_path or verify the policy forward API. Errors: {detail}"
        )

    @staticmethod
    def _format_action_chunk(
        action_chunk: torch.Tensor,
        batch_size: int,
        chunk_size: int,
        action_dim: int,
        device: torch.device,
    ) -> torch.Tensor:
        if not isinstance(action_chunk, torch.Tensor):
            action_chunk = torch.as_tensor(action_chunk)
        action_chunk = action_chunk.to(device=device, dtype=torch.float32)
        if action_chunk.dim() == 1:
            action_chunk = action_chunk.unsqueeze(0)
        if action_chunk.dim() == 2:
            action_chunk = action_chunk.unsqueeze(1)
        while action_chunk.dim() > 3:
            action_chunk = action_chunk[:, 0]
        if action_chunk.dim() == 1:
            action_chunk = action_chunk.unsqueeze(0).unsqueeze(0)
        if action_chunk.shape[0] != batch_size:
            if action_chunk.shape[0] == 1:
                action_chunk = action_chunk.expand(batch_size, -1, -1)
            else:
                action_chunk = action_chunk[:batch_size]
        # Align action dimension.
        if action_chunk.shape[-1] != action_dim:
            if action_chunk.shape[-1] > action_dim:
                action_chunk = action_chunk[..., :action_dim]
            else:
                pad = torch.zeros(
                    *action_chunk.shape[:-1],
                    action_dim - action_chunk.shape[-1],
                    dtype=action_chunk.dtype,
                    device=action_chunk.device,
                )
                action_chunk = torch.cat([action_chunk, pad], dim=-1)
        # Crop or left-pad (repeat last action) to chunk_size.
        if action_chunk.shape[1] >= chunk_size:
            action_chunk = action_chunk[:, :chunk_size]
        else:
            pad_len = chunk_size - action_chunk.shape[1]
            last = action_chunk[:, -1:, :].expand(-1, pad_len, -1)
            action_chunk = torch.cat([action_chunk, last], dim=1)
        return action_chunk.contiguous()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def extract_embeddings(self, obs_batch: Dict[str, Any]) -> torch.Tensor:
        if self._hook_module is None:
            raise RuntimeError(
                "No hook module registered for SmolVLAWrapper. Set hook_module_path."
            )
        prepared = self._prepare_obs(obs_batch)
        self._captured_embeddings = None
        with torch.no_grad():
            self._trigger_embeddings_forward(prepared)
        emb = self._captured_embeddings
        if emb is None:
            raise RuntimeError("Forward hook did not capture token embeddings.")
        if emb.dim() != 3:
            raise RuntimeError(f"Expected 3D token embeddings, got {tuple(emb.shape)}")
        if self.embed_dim <= 0:
            self.embed_dim = int(emb.shape[-1])
        elif emb.shape[-1] != self.embed_dim:
            # Trust the actual captured tensor shape.
            self.embed_dim = int(emb.shape[-1])
        return emb.to(device=self.device, dtype=torch.float32)

    def sample_reference_chunk(
        self, obs_batch: Dict[str, Any], chunk_size: Optional[int] = None
    ) -> torch.Tensor:
        c = int(chunk_size) if chunk_size is not None else int(self.chunk_size)
        prepared = self._prepare_obs(obs_batch)
        with torch.no_grad():
            chunk = self._call_policy_for_action_chunk(prepared, c)
        if chunk is None:
            raise RuntimeError("SmolVLAPolicy returned no action chunk.")
        batch_size = chunk.shape[0] if chunk.dim() >= 2 else prepared["task"].__len__()
        return self._format_action_chunk(
            chunk, batch_size, c, self.action_dim, self.device
        )

    def __del__(self) -> None:  # pragma: no cover - cleanup best effort
        try:
            self.remove_hooks()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Dummy VLA wrapper (deterministic CPU smoke-test backbone)
# ---------------------------------------------------------------------------
class _DummyVLAModel(nn.Module):
    """Tiny deterministic CNN + MLP standing in for a VLA backbone."""

    def __init__(self, embed_dim: int, num_tokens: int, action_dim: int) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_tokens = int(num_tokens)
        self.action_dim = int(action_dim)

        def make_image_encoder() -> nn.Module:
            return nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
                nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(32, self.embed_dim),
                nn.LayerNorm(self.embed_dim),
                nn.SiLU(),
            )

        self.image_encoder = make_image_encoder()
        self.wrist_encoder = make_image_encoder()
        self.state_encoder = nn.Sequential(
            nn.Linear(self.action_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.SiLU(),
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
        )
        self.fusion = nn.Sequential(
            nn.Linear(3 * self.embed_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.SiLU(),
            nn.Linear(self.embed_dim, self.embed_dim),
        )
        # Learned per-token positional embeddings so tokens are distinct.
        self.token_pos = nn.Parameter(
            torch.randn(1, self.num_tokens, self.embed_dim) * 0.02
        )
        # Token mixing layer (cheap self-attention-like MLP mixing).
        self.token_mix = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(
        self,
        image: torch.Tensor,
        wrist_image: torch.Tensor,
        state_vec: torch.Tensor,
    ) -> torch.Tensor:
        img_feat = self.image_encoder(image)
        wrist_feat = self.wrist_encoder(wrist_image)
        state_feat = self.state_encoder(state_vec)
        fused = self.fusion(torch.cat([img_feat, wrist_feat, state_feat], dim=-1))
        # (B, E) -> (B, num_tokens, E)
        tokens = fused.unsqueeze(1).expand(-1, self.num_tokens, -1)
        tokens = tokens + self.token_pos.to(dtype=tokens.dtype, device=tokens.device)
        tokens = tokens + self.token_mix(torch.tanh(tokens))
        return tokens


class DummyVLAWrapper(BaseVLAWrapper):
    """Deterministic lightweight PyTorch VLA mock for CPU/CI tests."""

    def __init__(
        self,
        embed_dim: int = 128,
        num_tokens: int = 16,
        chunk_size: int = 5,
        action_dim: int = 7,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.embed_dim = int(embed_dim)
        self.num_tokens = int(num_tokens)
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)

        self.model = _DummyVLAModel(self.embed_dim, self.num_tokens, self.action_dim)
        self.model = self.model.to(self.device)
        self._freeze(self.model)

    # ------------------------------------------------------------------
    def _get_image(self, obs_batch: Dict[str, Any], key: str, batch_size: int) -> torch.Tensor:
        value = obs_batch.get(key, None)
        if value is None:
            # 3x64x64 zero fallback so missing cameras still work.
            return torch.zeros(
                batch_size, 3, 64, 64, dtype=torch.float32, device=self.device
            )
        tensor = _as_tensor(value, self.device)
        if tensor is None:
            return torch.zeros(
                batch_size, 3, 64, 64, dtype=torch.float32, device=self.device
            )
        tensor = _to_image_batch(tensor)
        if tensor.shape[0] != batch_size:
            tensor = tensor.expand(batch_size, -1, -1, -1)
        return tensor.float()

    def _get_state(self, obs_batch: Dict[str, Any], batch_size: int) -> torch.Tensor:
        value = obs_batch.get("observation.state", None)
        if value is None:
            value = obs_batch.get("proprio", None)
        if value is None:
            return torch.zeros(
                batch_size, self.action_dim, dtype=torch.float32, device=self.device
            )
        tensor = _as_tensor(value, self.device)
        if tensor is None:
            return torch.zeros(
                batch_size, self.action_dim, dtype=torch.float32, device=self.device
            )
        tensor = tensor.to(dtype=torch.float32)
        if tensor.dim() == 1:
            tensor = tensor.unsqueeze(0)
        elif tensor.dim() > 2:
            tensor = tensor.reshape(tensor.shape[0], -1)
        if tensor.shape[0] != batch_size:
            if tensor.shape[0] == 1:
                tensor = tensor.expand(batch_size, -1)
            else:
                tensor = tensor[:batch_size]
        return tensor

    def _base_action_vector(self, state: torch.Tensor) -> torch.Tensor:
        """Build a (B, action_dim) current-pose action vector from state."""
        b = state.shape[0]
        base = torch.zeros(b, self.action_dim, dtype=torch.float32, device=self.device)
        n_joints = max(0, self.action_dim - 1)
        n_copy = min(n_joints, state.shape[1])
        if n_copy > 0:
            base[:, :n_copy] = state[:, :n_copy]
        # Gripper: take state[n_joints] if available, else default open (1.0).
        if state.shape[1] > n_joints:
            base[:, n_joints] = state[:, n_joints]
        else:
            base[:, n_joints] = 1.0
        return base

    def extract_embeddings(self, obs_batch: Dict[str, Any]) -> torch.Tensor:
        if not isinstance(obs_batch, dict):
            raise TypeError("obs_batch must be a dict")
        # Infer batch size from state/images.
        batch_size = 1
        for key in ("observation.state", "observation.image", "observation.wrist_image"):
            if key in obs_batch:
                tensor = _as_tensor(obs_batch[key], self.device)
                if tensor is not None:
                    if "image" in key:
                        tensor = _to_image_batch(tensor)
                        batch_size = max(batch_size, int(tensor.shape[0]))
                    else:
                        batch_size = max(batch_size, int(tensor.shape[0]) if tensor.dim() > 1 else 1)
        image = self._get_image(obs_batch, "observation.image", batch_size)
        wrist = self._get_image(obs_batch, "observation.wrist_image", batch_size)
        state = self._get_state(obs_batch, batch_size)
        state_vec = self._base_action_vector(state)
        with torch.no_grad():
            tokens = self.model(image, wrist, state_vec)
        return tokens.to(dtype=torch.float32, device=self.device)

    def sample_reference_chunk(
        self, obs_batch: Dict[str, Any], chunk_size: Optional[int] = None
    ) -> torch.Tensor:
        if not isinstance(obs_batch, dict):
            raise TypeError("obs_batch must be a dict")
        c = int(chunk_size) if chunk_size is not None else int(self.chunk_size)
        batch_size = 1
        if "observation.state" in obs_batch:
            state_t = _as_tensor(obs_batch["observation.state"], self.device)
            if state_t is not None:
                batch_size = int(state_t.shape[0]) if state_t.dim() > 1 else 1
        elif "observation.image" in obs_batch:
            img_t = _as_tensor(obs_batch["observation.image"], self.device)
            if img_t is not None:
                batch_size = int(_to_image_batch(img_t).shape[0])
        state = self._get_state(obs_batch, batch_size)
        base = self._base_action_vector(state)  # (B, A)

        # Smooth, deterministic reference chunk centered on current joints:
        # gentle sine-shaped drift with zero offset at endpoints.
        t = torch.linspace(0.0, 1.0, steps=max(c, 1), device=self.device)
        envelope = torch.sin(math.pi * t)  # (C,)
        joint_dir = torch.linspace(
            -1.0, 1.0, steps=self.action_dim, device=self.device
        )
        offset = 0.02 * envelope.unsqueeze(-1) * joint_dir.unsqueeze(0)  # (C, A)
        if self.action_dim > 0:
            offset[:, -1] = 0.0  # keep gripper command constant
        chunk = base.unsqueeze(1) + offset.unsqueeze(0)  # (B, C, A)
        return chunk.to(dtype=torch.float32, device=self.device).contiguous()
