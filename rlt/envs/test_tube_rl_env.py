"""RL wrapper around the MuJoCo test-tube pick-and-insert environment.

The wrapper exposes a fixed-frequency (20 Hz) chunked interface used by the
RLT (RL Token) online RL pipeline:

* ``reset(mode='full')`` resets the full pick-and-insert task.
* ``reset(mode='critical')`` reproduces the paper's critical-phase setting:
  the test tube is already firmly gripped above the target rack hole, with a
  randomized XY / Z offset, so RL only has to learn the precision-critical
  insertion segment.
* ``step_chunk(action_chunk)`` executes a chunk of ``(C, 7)`` joint-angle +
  gripper actions, each held for 25 physics steps (500 Hz -> 20 Hz).

Observation dictionary keys:
    ``observation.image``       : (3, H, W) float32 in [0, 1] (agentview)
    ``observation.wrist_image`` : (3, H, W) float32 in [0, 1] (egocentric)
    ``observation.state``       : (6,) float32 arm joint angles (SmolVLA)
    ``proprio``                 : (13,) float32 [qpos(6), qvel(6), gripper(1)]
    ``task``                    : str language instruction
"""

import os
import random
import sys
import types

import numpy as np

# Make sure the repository root is importable regardless of the current
# working directory / how the module is imported.
_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# ---------------------------------------------------------------------------
# Headless-import shims (same rationale as verify_test_tube_task.py):
# ``mujoco_env`` imports ``pyautogui`` at package-import time, which raises on
# display-less machines.  Stub it (and the unused tkinter) before importing
# the environment modules.
# ---------------------------------------------------------------------------
try:
    import pyautogui as _pyautogui  # noqa: F401
except Exception:  # noqa: BLE001 - missing X11 / import-time display probe
    _pyautogui_stub = types.ModuleType('pyautogui')
    _pyautogui_stub.size = lambda: (1920, 1080)
    sys.modules['pyautogui'] = _pyautogui_stub

try:
    import tkinter as _tkinter  # noqa: F401
except Exception:  # noqa: BLE001 - some slim images ship without libtk
    sys.modules['tkinter'] = types.ModuleType('tkinter')

from mujoco_env.ik import solve_ik  # noqa: E402
from mujoco_env.test_tube_env import (  # noqa: E402
    BODY_TCP,
    BODY_TUBE,
    TestTubeEnv,
)
from mujoco_env.transforms import rpy2r  # noqa: E402

DEFAULT_XML_PATH = './asset/example_scene_test_tube.xml'

# Critical-phase constants.
CRITICAL_TCP_Z = 0.995
CRITICAL_TCP_TO_TUBE_BOTTOM = 0.143
CRITICAL_TCP_RPY_DEG = (90.0, 0.0, 90.0)
GRIPPER_CLOSED_Q = np.array([0.85, 0.68, 0.85, 0.68], dtype=np.float64)
GRIPPER_JOINT_NAMES = ['rh_r1', 'rh_r2', 'rh_l1', 'rh_l2']

PHYSICS_STEPS_PER_CONTROL = 25  # 500 Hz physics -> 20 Hz control


def _resize_rgb_to_uint8(image, image_size):
    """Convert an RGB image to contiguous uint8 ``(image_size, image_size, 3)``."""
    img = np.asarray(image)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.shape[-1] == 4:
        img = img[..., :3]
    if img.dtype != np.uint8:
        img = np.asarray(img, dtype=np.float32)
        if img.size > 0 and float(np.max(img)) <= 1.5:
            img = np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            img = np.clip(img, 0.0, 255.0).astype(np.uint8)
    h, w = img.shape[:2]
    if (h, w) != (image_size, image_size):
        resized = None
        try:
            from PIL import Image
            resized = np.asarray(
                Image.fromarray(img).resize(
                    (image_size, image_size), Image.BILINEAR),
                dtype=np.uint8,
            )
        except Exception:  # noqa: BLE001 - optional PIL
            try:
                import cv2
                resized = cv2.resize(
                    img, (image_size, image_size),
                    interpolation=cv2.INTER_LINEAR)
                resized = np.asarray(resized, dtype=np.uint8)
            except Exception:  # noqa: BLE001 - optional cv2
                ys = np.linspace(0, h - 1, image_size).astype(np.int32)
                xs = np.linspace(0, w - 1, image_size).astype(np.int32)
                resized = img[np.ix_(ys, xs)]
        img = resized
    return np.ascontiguousarray(img, dtype=np.uint8)


def _rgb_to_chw_float(image, image_size):
    """Resize an RGB image and return ``(3, image_size, image_size)`` float32."""
    img = _resize_rgb_to_uint8(image, image_size)
    arr = img.astype(np.float32) / 255.0
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)), dtype=np.float32)


class TestTubeRLEnv:
    """Chunked joint-angle RL environment for the test-tube insertion task."""

    def __init__(self,
                 xml_path=DEFAULT_XML_PATH,
                 chunk_size=5,
                 target_hole_idx=1,
                 randomize_hole=False,
                 mode='critical',
                 reward_mode='sparse',
                 max_chunks=60,
                 image_size=256,
                 headless=True,
                 seed=None):
        if mode not in ('full', 'critical'):
            raise ValueError("mode must be 'full' or 'critical' (got %r)"
                             % (mode,))
        if reward_mode not in ('sparse', 'dense'):
            raise ValueError("reward_mode must be 'sparse' or 'dense' (got %r)"
                             % (reward_mode,))

        self.xml_path = xml_path
        self.chunk_size = int(chunk_size)
        self.action_dim = 7
        self.proprio_dim = 13
        self.state_dim = 6
        self.target_hole_idx = int(target_hole_idx)
        self.randomize_hole = bool(randomize_hole)
        self.mode = mode
        self.reward_mode = reward_mode
        self.max_chunks = int(max_chunks)
        self.image_size = int(image_size)
        self.headless = bool(headless)
        self.seed = seed

        # Underlying environment: 7-D joint_angle actions [j1..j6, gripper].
        self.base_env = TestTubeEnv(
            xml_path=xml_path,
            action_type='joint_angle',
            state_type='joint_angle',
            target_hole_idx=int(target_hole_idx),
            randomize_hole=bool(randomize_hole),
            headless=bool(headless),
            seed=seed,
        )

        self._gripper_joint_names = list(GRIPPER_JOINT_NAMES)
        self._all_joint_names = (
            list(self.base_env.joint_names) + self._gripper_joint_names)

        self._last_obs = None
        self.episode_mode = None
        self.control_step = 0
        self.chunk_step = 0
        self.p_tcp_init = None
        self.p_tube_init = None
        self.p_hole_entry = None
        self.p_hole_bottom = None

        # Put the wrapper into its initial state immediately.
        self.reset(seed=seed, mode=mode)

    # ------------------------------------------------------------------
    # Reset / critical-phase reset
    # ------------------------------------------------------------------
    def _bookkeeping_reset(self):
        self.control_step = 0
        self.chunk_step = 0

    def reset(self, seed=None, target_hole_idx=None, mode=None):
        """Reset the environment and return the initial observation dict.

        Args:
            seed: optional RNG seed (seeds both numpy and python ``random``).
            target_hole_idx: optional target hole override (0/1/2).
            mode: ``'full'`` for the full pick-and-insert task, ``'critical'``
                for the paper's critical-phase insertion setting.  ``None``
                uses the constructor default.
        """
        actual_mode = self.mode if mode is None else mode
        if actual_mode not in ('full', 'critical'):
            raise ValueError("mode must be 'full' or 'critical' (got %r)"
                             % (actual_mode,))

        if seed is not None:
            seed = int(seed)
            np.random.seed(seed)
            random.seed(seed)
            self.seed = seed

        # Regular reset selects/resamples the target hole and randomizes the
        # tube on the table.
        self.base_env.reset(seed=seed, target_hole_idx=target_hole_idx)
        self.target_hole_idx = int(self.base_env.target_hole_idx)
        self.target_hole_name = self.base_env.target_hole_name
        p_entry, p_bottom = self.base_env.get_target_hole_sites()
        self.p_hole_entry = np.asarray(p_entry, dtype=np.float64).copy()
        self.p_hole_bottom = np.asarray(p_bottom, dtype=np.float64).copy()

        self.episode_mode = actual_mode
        self._bookkeeping_reset()

        if actual_mode == 'critical':
            obs = self.reset_to_insert_phase(xy_jitter=0.012, z_jitter=0.006)
        else:
            obs = self.get_obs()

        self._last_obs = obs
        return obs

    def reset_to_insert_phase(self, xy_jitter=0.012, z_jitter=0.006):
        """Place the already-gripped tube above the target hole (critical phase).

        The arm is teleported to a randomized TCP position above the target
        hole with a locked top-down orientation ``rpy = [90, 0, 90]`` deg.
        The test tube is placed vertically at the gripper pad center, then
        25 physics steps are run so the contact forces settle.
        """
        base = self.base_env
        p_entry, p_hole_bottom = base.get_target_hole_sites()
        self.p_hole_entry = np.asarray(p_entry, dtype=np.float64).copy()
        self.p_hole_bottom = np.asarray(p_hole_bottom, dtype=np.float64).copy()
        p_hole_bottom = self.p_hole_bottom

        p_tcp = np.array([
            p_hole_bottom[0] + np.random.uniform(-xy_jitter, xy_jitter),
            p_hole_bottom[1] + np.random.uniform(-xy_jitter, xy_jitter),
            CRITICAL_TCP_Z + np.random.uniform(-z_jitter, z_jitter),
        ], dtype=np.float64)

        R_tcp = rpy2r(np.deg2rad(np.asarray(CRITICAL_TCP_RPY_DEG,
                                            dtype=np.float64)))
        q_arm, ik_err_stack, _ = solve_ik(
            env=base.env,
            joint_names_for_ik=base.joint_names,
            body_name_trgt=BODY_TCP,
            q_init=np.zeros(6, dtype=np.float64),
            p_trgt=p_tcp,
            R_trgt=R_tcp,
            max_ik_tick=500,
            ik_err_th=1e-3,
            ik_stepsize=1.0,
            ik_eps=1e-2,
            ik_th=np.radians(5.0),
            render=False,
            verbose_warning=False,
        )
        q_arm = np.asarray(q_arm, dtype=np.float64).reshape(6)

        # Closed gripper command: [rh_r1, rh_r2, rh_l1, rh_l2].
        full_q = np.concatenate([q_arm, GRIPPER_CLOSED_Q.copy()])
        base.env.forward(
            q=full_q,
            joint_names=self._all_joint_names,
            increase_tick=False,
        )

        # Tube upright (R = I), bottom 0.143 m below the TCP (pad center).
        p_tube = np.array([
            p_tcp[0],
            p_tcp[1],
            p_tcp[2] - CRITICAL_TCP_TO_TUBE_BOTTOM,
        ], dtype=np.float64)
        base.env.set_p_base_body(BODY_TUBE, p_tube)
        base.env.set_R_base_body(BODY_TUBE, np.eye(3))

        # Clear residual velocities from the reset settle loop.
        base.env.data.qvel[:] = 0.0
        base.env.data.qacc[:] = 0.0
        base.env.forward(increase_tick=False)

        # Synchronize the underlying controller state.
        base.q = full_q.copy()
        base.compute_q = q_arm.copy()
        base.last_q = q_arm.copy()
        base.p0, base.R0 = base.env.get_pR_body(BODY_TCP)
        base.ik_err = float(np.linalg.norm(np.asarray(ik_err_stack)))
        base.gripper_state = True

        self.p_tcp_init = p_tcp.copy()
        self.p_tube_init = p_tube.copy()

        # Let contact forces settle while gripping the tube.
        for _ in range(PHYSICS_STEPS_PER_CONTROL):
            base.step_env()

        obs = self.get_obs()
        self._last_obs = obs
        return obs

    # ------------------------------------------------------------------
    # Observation accessors
    # ------------------------------------------------------------------
    def _get_qpos_qvel_gripper(self):
        env = self.base_env.env
        names = list(self.base_env.joint_names)
        qpos = np.asarray(
            env.get_qpos_joints(joint_names=names),
            dtype=np.float32,
        ).reshape(self.state_dim)
        try:
            qvel = np.array([
                float(env.data.qvel[env.model.joint(name).dofadr[0]])
                for name in names
            ], dtype=np.float32).reshape(self.state_dim)
        except Exception:  # noqa: BLE001 - fallback to parser helper
            qvel = np.asarray(
                env.get_qvel_joints(joint_names=names),
                dtype=np.float32,
            ).reshape(self.state_dim)
        gripper = float(
            np.asarray(env.get_qpos_joint('rh_r1')).reshape(-1)[0])
        return qpos, qvel, gripper

    def get_obs(self):
        """Return the current observation dictionary."""
        rgb_agent, rgb_ego = self.base_env.grab_image()
        image = _rgb_to_chw_float(rgb_agent, self.image_size)
        wrist_image = _rgb_to_chw_float(rgb_ego, self.image_size)

        qpos, qvel, gripper = self._get_qpos_qvel_gripper()
        state = qpos.astype(np.float32)
        proprio = np.concatenate([
            qpos,
            qvel,
            np.array([gripper], dtype=np.float32),
        ]).astype(np.float32)

        obs = {
            'observation.image': image,
            'observation.wrist_image': wrist_image,
            'observation.state': state,
            'proprio': proprio,
            'task': str(getattr(self.base_env, 'instruction', '')),
        }
        self._last_obs = obs
        return obs

    # ------------------------------------------------------------------
    # Chunked step
    # ------------------------------------------------------------------
    def step_chunk(self, action_chunk):
        """Execute a chunk of ``(C, 7)`` joint-angle + gripper actions.

        Returns:
            (obs, chunk_reward, done, info)
        """
        action_chunk = np.asarray(action_chunk, dtype=np.float64)
        if action_chunk.ndim == 1:
            action_chunk = action_chunk.reshape(1, -1)
        if action_chunk.ndim != 2 or action_chunk.shape[1] != self.action_dim:
            raise ValueError(
                'action_chunk must have shape (C, %d), got %s'
                % (self.action_dim, tuple(action_chunk.shape)))

        base = self.base_env
        max_control_steps = max(1, int(self.max_chunks)) * max(
            1, int(self.chunk_size))

        obs = self.get_obs()
        step_obs = [obs]
        step_actions = []
        step_rewards = []
        step_dones = []

        chunk_reward = 0.0
        success = False
        truncated = False
        done = False
        executed = 0
        n_requested = int(action_chunk.shape[0])

        for i in range(n_requested):
            if self.control_step >= max_control_steps:
                truncated = True
                done = True
                break

            action = action_chunk[i].astype(np.float64).reshape(self.action_dim)

            # Set joint targets, then advance 25 physics steps (20 Hz control).
            base.step(action)
            for _ in range(PHYSICS_STEPS_PER_CONTROL):
                base.step_env()
            self.control_step += 1

            success = bool(base.check_success())
            if self.reward_mode == 'dense':
                reward = float(base.compute_reward()[0])
            else:
                reward = 1.0 if success else 0.0

            obs = self.get_obs()
            truncated = bool(self.control_step >= max_control_steps)
            done = bool(success or truncated)

            step_obs.append(obs)
            step_actions.append(action.astype(np.float32))
            step_rewards.append(reward)
            step_dones.append(done)
            chunk_reward += reward
            executed += 1

            if done:
                break

        self.chunk_step += 1

        if executed > 0:
            step_actions_arr = np.asarray(
                step_actions, dtype=np.float32).reshape(executed,
                                                       self.action_dim)
            step_rewards_arr = np.asarray(
                step_rewards, dtype=np.float32).reshape(executed)
            step_dones_arr = np.asarray(step_dones, dtype=bool).reshape(
                executed)
        else:
            step_actions_arr = np.zeros((0, self.action_dim),
                                        dtype=np.float32)
            step_rewards_arr = np.zeros((0,), dtype=np.float32)
            step_dones_arr = np.zeros((0,), dtype=bool)
            if not done:
                success = bool(base.check_success())
                truncated = bool(self.control_step >= max_control_steps)
                done = bool(success or truncated)

        info = {
            'success': bool(success),
            'step_obs': step_obs,
            'step_actions': step_actions_arr,
            'step_rewards': step_rewards_arr,
            'step_dones': step_dones_arr,
            'executed_steps': int(executed),
            'truncated': bool(truncated),
            'target_hole_idx': int(self.target_hole_idx),
        }
        self._last_obs = obs
        return obs, float(chunk_reward), bool(done), info

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def close(self):
        """Release the underlying MuJoCo environment / renderer."""
        try:
            self.base_env.close()
        except Exception:  # noqa: BLE001 - best effort cleanup
            pass
