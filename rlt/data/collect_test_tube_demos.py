#!/usr/bin/env python3
"""Collect scripted demonstration trajectories for the test-tube task.

Uses the deterministic state-machine expert ``ScriptedTestTubePolicy`` from
``verify_test_tube_task.py`` to roll out successful pick-and-insert episodes
in headless mode, round-robin over the three rack holes (left / center /
right), and saves them either as:

* ``npz`` (default, zero extra dependencies):
    ``<output_dir>/episode_000000.npz`` + ``<output_dir>/meta.json``
    with keys:
        observation_image       uint8   (T, H, W, 3)
        observation_wrist_image uint8   (T, H, W, 3)
        observation_state       float32 (T, 6)
        proprio                 float32 (T, 13)
        action                  float32 (T, 7)
        reward                  float32 (T,)
        done                    bool    (T,)
        task                    str
* ``lerobot``:
    standard LeRobot dataset (``LeRobotDataset.create`` / ``add_frame`` /
    ``save_episode``) that can be fed directly to
    ``train_model.py --config_path=smolvla_omy.yaml`` (after pointing the
    dataset root config at the generated directory).

Example:
    python3 rlt/data/collect_test_tube_demos.py \
        --episodes 3 --output-dir ./demo_data_test_tube --format npz \
        --image-size 256 --seed 0
"""

import argparse
import json
import os
import random
import shutil
import sys
import types

import numpy as np

# ---------------------------------------------------------------------------
# Repository-root import path + headless-import shims.  These must happen
# before importing anything from ``mujoco_env``.
# ---------------------------------------------------------------------------
_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Prefer EGL when running without an X display (can be overridden by the user).
if not os.environ.get('DISPLAY') and 'MUJOCO_GL' not in os.environ:
    os.environ['MUJOCO_GL'] = 'egl'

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

from mujoco_env.test_tube_env import (  # noqa: E402
    SITE_TUBE_BOTTOM,
    TestTubeEnv,
)
from rlt.envs.test_tube_rl_env import _resize_rgb_to_uint8  # noqa: E402
from verify_test_tube_task import (  # noqa: E402
    HZ,
    MAX_CTRL_STEPS,
    ScriptedTestTubePolicy,
)

FPS = 20
HOLE_NAMES = ['left', 'center', 'right']
DEFAULT_OUTPUT_DIR = './demo_data_test_tube'
DEFAULT_REPO_ID = 'omy_test_tube'
DEFAULT_XML_PATH = './asset/example_scene_test_tube.xml'


# ---------------------------------------------------------------------------
# Observation / episode helpers
# ---------------------------------------------------------------------------
def _arm_qvel(env):
    """Return the 6 arm joint velocities from ``env.data.qvel``."""
    e = env.env
    names = list(env.joint_names)
    try:
        return np.array([
            float(e.data.qvel[e.model.joint(n).dofadr[0]]) for n in names
        ], dtype=np.float32).reshape(6)
    except Exception:  # noqa: BLE001 - fallback to parser helper
        return np.asarray(
            e.get_qvel_joints(joint_names=names), dtype=np.float32).reshape(6)


def capture_obs(env, image_size):
    """Capture one observation dict from a ``TestTubeEnv`` instance."""
    rgb_agent, rgb_ego = env.grab_image()
    image = _resize_rgb_to_uint8(rgb_agent, image_size)
    wrist_image = _resize_rgb_to_uint8(rgb_ego, image_size)

    e = env.env
    qpos = np.asarray(
        e.get_qpos_joints(joint_names=list(env.joint_names)),
        dtype=np.float32).reshape(6)
    qvel = _arm_qvel(env)
    gripper = float(np.asarray(e.get_qpos_joint('rh_r1')).reshape(-1)[0])
    proprio = np.concatenate([
        qpos, qvel, np.array([gripper], dtype=np.float32)
    ]).astype(np.float32)

    return {
        'image': image,
        'wrist_image': wrist_image,
        'state': qpos.astype(np.float32),
        'proprio': proprio,
        'task': str(getattr(env, 'instruction', '')),
    }


def build_episode_arrays(obs_buffer, action_buffer, success):
    """Stack buffered observations / actions into numpy episode arrays."""
    t = int(len(action_buffer))
    images = np.stack([o['image'] for o in obs_buffer], axis=0).astype(
        np.uint8)
    wrist = np.stack([o['wrist_image'] for o in obs_buffer], axis=0).astype(
        np.uint8)
    states = np.stack([o['state'] for o in obs_buffer], axis=0).astype(
        np.float32)
    proprio = np.stack([o['proprio'] for o in obs_buffer], axis=0).astype(
        np.float32)
    actions = np.stack(action_buffer, axis=0).astype(np.float32)

    rewards = np.zeros((t,), dtype=np.float32)
    dones = np.zeros((t,), dtype=bool)
    if t > 0:
        rewards[-1] = 1.0 if success else 0.0
        dones[-1] = bool(success)

    task = str(obs_buffer[0]['task']) if obs_buffer else ''
    return {
        'observation_image': images,
        'observation_wrist_image': wrist,
        'observation_state': states,
        'proprio': proprio,
        'action': actions,
        'reward': rewards,
        'done': dones,
        'task': task,
    }


def run_scripted_episode(env, hole, seed, image_size,
                         max_ctrl_steps=MAX_CTRL_STEPS):
    """Roll out one scripted episode; return ``(episode_data, success)``.

    Mirrors the verified control loop in ``verify_test_tube_task.py``:
    500 Hz physics stepping, ``ScriptedTestTubePolicy.act()`` every 20 Hz
    control tick, then a 100-step release/settle phase before success check.
    """
    env.reset(seed=seed, target_hole_idx=int(hole))
    policy = ScriptedTestTubePolicy(env)

    obs_buffer = []
    action_buffer = []
    ctrl_steps = 0

    while ctrl_steps < int(max_ctrl_steps):
        env.step_env()
        if not env.env.loop_every(HZ=HZ):
            continue

        eef_action, _, policy_done = policy.act()
        eef_action = np.asarray(eef_action, dtype=np.float32).reshape(7)

        # Observation at the current state s_t (before applying action a_t).
        obs = capture_obs(env, image_size)

        # Apply the eef-pose delta; TestTubeEnv solves IK and sets the joint
        # target in ``compute_q``.  Record the equivalent joint-angle action
        # [j1..j6, gripper] so the dataset matches TestTubeRLEnv's action
        # space (action_type='joint_angle').
        env.step(eef_action)
        joint_action = np.concatenate([
            np.asarray(env.compute_q, dtype=np.float32).reshape(6),
            np.array([eef_action[-1]], dtype=np.float32),
        ])
        joint_action = joint_action[:7].astype(np.float32)

        obs_buffer.append(obs)
        action_buffer.append(joint_action)
        ctrl_steps += 1

        if policy_done:
            break

    # Let the released tube settle and the servos converge.
    for _ in range(100):
        env.step_env()

    success = bool(env.check_success())
    if success and len(action_buffer) > 0:
        data = build_episode_arrays(obs_buffer, action_buffer, success=True)
        return data, True

    p_tube = env.get_site_pos(SITE_TUBE_BOTTOM)
    _, p_hole = env.get_target_hole_sites()
    err = float(np.linalg.norm(p_tube - p_hole))
    print('  [collect] episode failed: hole=%d seed=%d ctrl_steps=%d '
          'stage=%d aborted=%s timeout=%s bottom_err=%.2f mm'
          % (hole, seed, ctrl_steps, policy.stage, policy.aborted,
             policy.timed_out, err * 1e3))
    return None, False


# ---------------------------------------------------------------------------
# Dataset writers
# ---------------------------------------------------------------------------
class NPZWriter:
    """Zero-dependency ``episode_XXXXXX.npz`` + ``meta.json`` writer."""

    def __init__(self, output_dir, image_size):
        self.output_dir = output_dir
        self.image_size = int(image_size)
        os.makedirs(self.output_dir, exist_ok=True)
        self.episodes = []
        self.total_frames = 0

    def write_episode(self, episode_index, data, hole, seed):
        t = int(data['action'].shape[0])
        filename = 'episode_%06d.npz' % int(episode_index)
        path = os.path.join(self.output_dir, filename)
        np.savez_compressed(
            path,
            observation_image=np.asarray(data['observation_image'],
                                          dtype=np.uint8),
            observation_wrist_image=np.asarray(
                data['observation_wrist_image'], dtype=np.uint8),
            observation_state=np.asarray(data['observation_state'],
                                         dtype=np.float32),
            proprio=np.asarray(data['proprio'], dtype=np.float32),
            action=np.asarray(data['action'], dtype=np.float32),
            reward=np.asarray(data['reward'], dtype=np.float32),
            done=np.asarray(data['done'], dtype=bool),
            task=np.asarray(str(data['task'])),
        )
        entry = {
            'episode_index': int(episode_index),
            'file': filename,
            'num_frames': t,
            'target_hole_idx': int(hole),
            'target_hole_name': HOLE_NAMES[int(hole)],
            'seed': int(seed),
            'task': str(data['task']),
            'success': True,
            'terminal_reward': float(data['reward'][-1]) if t > 0 else 0.0,
        }
        self.episodes.append(entry)
        self.total_frames += t
        self._write_meta()
        return entry

    def _write_meta(self):
        meta = {
            'format': 'npz',
            'fps': FPS,
            'control_hz': FPS,
            'physics_hz': 500,
            'image_size': self.image_size,
            'num_episodes': len(self.episodes),
            'total_frames': int(self.total_frames),
            'state_dim': 6,
            'proprio_dim': 13,
            'action_dim': 7,
            'features': {
                'observation_image': {
                    'dtype': 'uint8',
                    'shape': [self.image_size, self.image_size, 3],
                    'names': ['height', 'width', 'channels'],
                },
                'observation_wrist_image': {
                    'dtype': 'uint8',
                    'shape': [self.image_size, self.image_size, 3],
                    'names': ['height', 'width', 'channels'],
                },
                'observation_state': {
                    'dtype': 'float32',
                    'shape': [6],
                    'names': ['joint1', 'joint2', 'joint3',
                              'joint4', 'joint5', 'joint6'],
                },
                'proprio': {
                    'dtype': 'float32',
                    'shape': [13],
                    'names': ['qpos(6)', 'qvel(6)', 'gripper_qpos(1)'],
                },
                'action': {
                    'dtype': 'float32',
                    'shape': [7],
                    'names': ['joint1', 'joint2', 'joint3', 'joint4',
                              'joint5', 'joint6', 'gripper'],
                },
                'reward': {'dtype': 'float32', 'shape': [1]},
                'done': {'dtype': 'bool', 'shape': [1]},
                'task': {'dtype': 'str', 'shape': []},
            },
            'episodes': list(self.episodes),
        }
        meta_path = os.path.join(self.output_dir, 'meta.json')
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    def close(self):
        self._write_meta()


class LeRobotWriter:
    """LeRobot v2 dataset writer (lazy ``lerobot`` import)."""

    def __init__(self, output_dir, image_size, repo_id,
                 overwrite=False):
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

        self.output_dir = output_dir
        self.image_size = int(image_size)
        self.repo_id = repo_id
        self.episodes = []
        self.total_frames = 0

        if os.path.isdir(self.output_dir):
            if overwrite:
                shutil.rmtree(self.output_dir)
            elif os.listdir(self.output_dir):
                raise RuntimeError(
                    'LeRobot output directory is not empty: %s '
                    '(pass --overwrite or choose a new --output-dir)'
                    % (self.output_dir,))

        features = {
            'observation.image': {
                'dtype': 'image',
                'shape': (self.image_size, self.image_size, 3),
                'names': ['height', 'width', 'channels'],
            },
            'observation.wrist_image': {
                'dtype': 'image',
                'shape': (self.image_size, self.image_size, 3),
                'names': ['height', 'width', 'channels'],
            },
            'observation.state': {
                'dtype': 'float32',
                'shape': (6,),
                'names': ['state'],
            },
            'proprio': {
                'dtype': 'float32',
                'shape': (13,),
                'names': ['proprio'],
            },
            'action': {
                'dtype': 'float32',
                'shape': (7,),
                'names': ['action'],
            },
        }
        self.dataset = LeRobotDataset.create(
            repo_id=repo_id,
            root=self.output_dir,
            robot_type='omy',
            fps=FPS,
            features=features,
        )

    def write_episode(self, episode_index, data, hole, seed):
        t = int(data['action'].shape[0])
        task = str(data['task'])
        for i in range(t):
            self.dataset.add_frame(
                {
                    'observation.image': data['observation_image'][i],
                    'observation.wrist_image':
                        data['observation_wrist_image'][i],
                    'observation.state': data['observation_state'][i],
                    'proprio': data['proprio'][i],
                    'action': data['action'][i],
                },
                task=task,
            )
        self.dataset.save_episode()
        entry = {
            'episode_index': int(episode_index),
            'num_frames': t,
            'target_hole_idx': int(hole),
            'target_hole_name': HOLE_NAMES[int(hole)],
            'seed': int(seed),
            'task': task,
            'success': True,
            'terminal_reward': float(data['reward'][-1]) if t > 0 else 0.0,
        }
        self.episodes.append(entry)
        self.total_frames += t
        return entry

    def close(self):
        meta = {
            'format': 'lerobot',
            'repo_id': self.repo_id,
            'fps': FPS,
            'image_size': self.image_size,
            'num_episodes': len(self.episodes),
            'total_frames': int(self.total_frames),
            'episodes': list(self.episodes),
        }
        with open(os.path.join(self.output_dir, 'collection_meta.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Collect scripted test-tube insertion demonstrations '
                    'in headless mode.')
    parser.add_argument('--episodes', type=int, default=3,
                        help='number of successful episodes to collect')
    parser.add_argument('--output-dir', type=str, default=DEFAULT_OUTPUT_DIR,
                        help='output dataset directory')
    parser.add_argument('--format', type=str, default='npz',
                        choices=['npz', 'lerobot'],
                        help="dataset format ('npz' or 'lerobot')")
    parser.add_argument('--image-size', type=int, default=256,
                        help='square image resolution (default: 256)')
    parser.add_argument('--seed', type=int, default=0,
                        help='base RNG seed (episode i uses seed + attempt)')
    parser.add_argument('--xml-path', type=str, default=DEFAULT_XML_PATH,
                        help='MJCF scene path')
    parser.add_argument('--repo-id', type=str, default=DEFAULT_REPO_ID,
                        help='LeRobot repo_id (only used with --format lerobot)')
    parser.add_argument('--max-attempts-per-episode', type=int, default=5,
                        help='maximum retries (new seeds) per successful '
                             'episode before giving up')
    parser.add_argument('--max-ctrl-steps', type=int, default=MAX_CTRL_STEPS,
                        help='hard cap on 20 Hz control steps per episode')
    parser.add_argument('--overwrite', action='store_true',
                        help='allow deleting an existing LeRobot output dir')
    return parser.parse_args(argv)


def _resolve_xml_path(xml_path):
    if os.path.isabs(xml_path):
        return xml_path
    candidate = os.path.join(_REPO_ROOT, xml_path)
    if os.path.exists(candidate):
        return candidate
    return os.path.abspath(xml_path)


def main(argv=None):
    args = parse_args(argv)
    if args.episodes <= 0:
        print('ERROR: --episodes must be positive')
        return 1
    if args.image_size <= 0:
        print('ERROR: --image-size must be positive')
        return 1

    xml_path = _resolve_xml_path(args.xml_path)
    if not os.path.exists(xml_path):
        print('ERROR: scene XML not found: %s' % (xml_path,))
        return 1

    output_dir = os.path.abspath(args.output_dir)

    print('=' * 70)
    print('Collecting test-tube demonstrations (ScriptedTestTubePolicy)')
    print('  xml        : %s' % (xml_path,))
    print('  output dir : %s' % (output_dir,))
    print('  format     : %s' % (args.format,))
    print('  episodes   : %d' % (args.episodes,))
    print('  image size : %d' % (args.image_size,))
    print('  base seed  : %d' % (args.seed,))
    print('  control    : %d Hz (%s)' % (FPS, 'headless'))
    print('=' * 70)

    env = None
    writer = None
    try:
        env = TestTubeEnv(
            xml_path=xml_path,
            action_type='eef_pose',
            state_type='joint_angle',
            seed=args.seed,
            target_hole_idx=0,
            randomize_hole=False,
            headless=True,
        )

        if not env.is_offscreen_rendering_available():
            print('[collect] WARNING: off-screen MuJoCo rendering is '
                  'unavailable; observations will be black images. '
                  'Set MUJOCO_GL=egl (or osmesa) if this is unexpected.')

        if args.format == 'npz':
            writer = NPZWriter(output_dir, args.image_size)
        else:
            writer = LeRobotWriter(
                output_dir, args.image_size, args.repo_id,
                overwrite=args.overwrite)

        max_attempts = max(1, int(args.max_attempts_per_episode))
        total_attempts_allowed = int(args.episodes) * max_attempts
        n_success = 0
        attempt = 0

        while n_success < int(args.episodes) and attempt < total_attempts_allowed:
            # Round-robin over the three rack holes for the saved episodes.
            hole = int(n_success % 3)
            seed = int(args.seed + attempt)
            attempt += 1
            print('\n[collect] attempt %d/%d -> episode %d: hole=%d (%s) '
                  'seed=%d'
                  % (attempt, total_attempts_allowed, n_success, hole,
                     HOLE_NAMES[hole], seed))

            data, success = run_scripted_episode(
                env, hole, seed, args.image_size,
                max_ctrl_steps=args.max_ctrl_steps)
            if not success:
                continue

            entry = writer.write_episode(n_success, data, hole, seed)
            t = entry['num_frames']
            print('  [collect] SUCCESS: saved episode_%06d (%d frames, '
                  'hole=%s, task=%r)'
                  % (n_success, t, HOLE_NAMES[hole], data['task']))
            n_success += 1

        if n_success < int(args.episodes):
            print('\nERROR: only collected %d/%d successful episodes after '
                  '%d attempts'
                  % (n_success, args.episodes, attempt))
            return 1

        print('\n' + '=' * 70)
        print('DONE: collected %d successful episodes (%d frames total)'
              % (n_success, writer.total_frames))
        print('  saved to: %s' % (output_dir,))
        if args.format == 'npz':
            print('  files   : episode_XXXXXX.npz + meta.json')
        else:
            print('  files   : LeRobot dataset (data/ + meta/) + '
                  'collection_meta.json')
        print('=' * 70)
        return 0
    finally:
        if writer is not None:
            try:
                writer.close()
            except Exception:  # noqa: BLE001 - best effort cleanup
                pass
        if env is not None:
            try:
                env.close()
            except Exception:  # noqa: BLE001 - best effort cleanup
                pass


if __name__ == '__main__':
    try:
        exit_code = main()
    except KeyboardInterrupt:
        print('\nInterrupted.')
        exit_code = 130
    except Exception:
        import traceback
        traceback.print_exc()
        exit_code = 1
    sys.exit(exit_code)
