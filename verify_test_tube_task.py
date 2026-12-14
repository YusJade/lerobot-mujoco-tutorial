#!/usr/bin/env python3
"""
Closed-loop, headless verification of the test-tube pick-and-insert task.

The script drives ``TestTubeEnv`` with a state-machine expert controller
(``ScriptedTestTubePolicy``) at 20 Hz on top of the 500 Hz physics loop, for
all three rack holes (left / center / right), and exits with code 0 only if
all three episodes satisfy ``TestTubeEnv.check_success()``.

Kinematic budget (measured in the plan, tcp_link at rpy = [90, 0, 90]):

    reset / home tcp z            1.020
    tube top                      ~0.941   (tube bottom 0.801 + 0.140)
    approach (top + 0.08)         ~1.021
    grasp    (top + 0.003)        ~0.944   (r1/l1 clear above tube top,
                                            r2/l2 pads wrap upper 30 mm)
    lift tcp z                     1.060 nominal, or the highest reachable
                                   height from {1.06..1.01} (e.g. 1.030 for
                                   the right hole, which is outside the arm
                                   reach at 1.06). Tube bottom stays >= 20 mm
                                   above the rack chamfer at 0.861.
    insert tcp z                   0.952   (tube bottom ~0.809, 3 mm above the
                                            hole floor at 0.806; ~43 mm of the
                                            tube sits inside the 55 mm hole)
    release, then retract tcp z    1.020   (> 0.98 required by check_success)

Run:
    python3 verify_test_tube_task.py
    python3 verify_test_tube_task.py --no-headless      # interactive window
"""

import argparse
import os
import sys
import traceback
import types

import numpy as np

# ``mujoco_env/__init__.py`` imports ``utils.py``, which imports ``pyautogui``
# at module load.  In a truly display-less container that import raises, even
# though this script only needs MuJoCo physics / off-screen rendering.  Stub
# it (and the unused tkinter) *before* importing the mujoco_env package so the
# verifier works with no X server.  On a desktop these imports simply succeed.
try:
    import pyautogui as _pyautogui  # noqa: F401
except Exception:  # noqa: BLE001
    _stub = types.ModuleType('pyautogui')
    _stub.size = lambda: (1920, 1080)
    sys.modules['pyautogui'] = _stub
try:
    import tkinter as _tkinter  # noqa: F401
except Exception:  # noqa: BLE001
    sys.modules['tkinter'] = types.ModuleType('tkinter')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from mujoco_env.test_tube_env import (  # noqa: E402
    TestTubeEnv,
    BODY_TUBE,
    BODY_TCP,
    SITE_TUBE_BOTTOM,
    SITE_TUBE_TOP,
    RACK_CHAMFER_TOP_Z,
)
from mujoco_env.transforms import rpy2r, r2w  # noqa: E402

HZ = 20
PHYSICS_HZ = 500

# Desired, locked top-down grasp orientation: rpy = [90, 0, 90] deg.
TARGET_R = rpy2r(np.deg2rad([90.0, 0.0, 90.0]))

# Stage budget / safety limits.
MAX_CTRL_STEPS = 900          # 45 s at 20 Hz
MAX_STAGE_STEPS = [220, 220, 30, 140, 240, 220, 50, 180]

# Stage descriptions (for logging / image labels)
STAGE_NAMES = [
    'Move Above Tube',
    'Descend to Grasp',
    'Close Gripper',
    'Lift Vertically',
    'Align Above Target Hole',
    'Insert into Hole',
    'Release Gripper',
    'Retract Upward',
    'Done',
]


def _clip_norm(vec, max_norm):
    """Scale ``vec`` down to at most ``max_norm`` (keeps direction)."""
    norm = float(np.linalg.norm(vec))
    if norm > max_norm and norm > 1e-12:
        return vec * (max_norm / norm)
    return vec


def _rotation_error(action_space_R, target_R):
    """Body-frame rotation vector that rotates ``action_space_R`` to target."""
    R_err = action_space_R.T @ target_R
    return r2w(R_err)


class ScriptedTestTubePolicy:
    """Deterministic state-machine expert for pick-and-insert.

    Every ``act()`` returns a 7-D ``eef_pose`` delta ``[dx,dy,dz,dr,dp,dy,g]``
    that is closed-loop on the *measured* ``tcp_link`` pose.  Translation and
    rotation are rate limited, so the trajectory stays smooth and the tube is
    never whipped sideways.
    """

    # Per-stage translational rate limits [m / 20 Hz control step]
    STAGE_MAX_DPOS = [0.008, 0.004, 0.0, 0.007, 0.004, 0.003, 0.0, 0.007]
    MAX_DROT = 0.08          # [rad / control step]
    ROT_DEADBAND = 0.004     # [rad]

    def __init__(self, env):
        self.env = env
        self.reset()

    # ------------------------------------------------------------------
    # Setup / stage transitions
    # ------------------------------------------------------------------
    def reset(self):
        self.stage = 0
        self.stage_step = 0
        self.done = False
        self.aborted = False
        self.timed_out = False
        self._align_hold = 0
        self.grasp_offset = 0.143      # updated after closing the fingers
        self.z_insert = 0.952          # updated from the measured grasp offset

        self.p_tube_bottom0 = self.env.get_site_pos(SITE_TUBE_BOTTOM).copy()
        self.p_tube_top0 = self.env.get_site_pos(SITE_TUBE_TOP).copy()
        self.p_hole_entry, self.p_hole_bottom = self.env.get_target_hole_sites()

        # Transfer height: 1.06 m is the plan's nominal budget, but the OMY
        # arm cannot reach the right-most hole (x=0.38, y=-0.12) at 1.06 m
        # with rpy=[90,0,90] (measured IK residual 21 mm; max ~1.03 m).
        # Pick the highest reachable height that keeps >= 20 mm clearance
        # between the tube bottom and the rack chamfer (0.861 m).
        self.z_transfer = self._select_transfer_height()

        top = self.p_tube_top0
        self.p_approach = np.array([top[0], top[1], top[2] + 0.080])
        self.p_grasp = np.array([top[0], top[1], top[2] + 0.003])
        self.p_lift = np.array([self.p_grasp[0], self.p_grasp[1],
                                self.z_transfer])
        self.p_align = np.array([self.p_hole_bottom[0],
                                 self.p_hole_bottom[1], self.z_transfer])
        self.p_insert = np.array([self.p_hole_bottom[0],
                                  self.p_hole_bottom[1], 0.952])
        self.p_retract = np.array([self.p_hole_bottom[0],
                                   self.p_hole_bottom[1], 1.020])

        self._log_budget()
        self._print_stage_banner()

    def _select_transfer_height(self):
        """Highest z in [1.01, 1.06] reachable at both tube and hole xy."""
        from mujoco_env.ik import solve_ik

        e = self.env.env
        q_cur = e.get_qpos_joints(self.env.joint_names)
        xy_list = [self.p_tube_top0[:2], self.p_hole_bottom[:2]]
        min_z = RACK_CHAMFER_TOP_Z + 0.143 + 0.020   # >= 20 mm clearance
        for z in (1.060, 1.050, 1.040, 1.030, 1.020, 1.010):
            if z < min_z:
                continue
            worst_err = 0.0
            reachable = True
            for xy in xy_list:
                p = np.array([xy[0], xy[1], z])
                _, err, _ = solve_ik(
                    env=e,
                    joint_names_for_ik=self.env.joint_names,
                    body_name_trgt=BODY_TCP,
                    q_init=q_cur,
                    p_trgt=p,
                    R_trgt=TARGET_R,
                    max_ik_tick=300,
                    ik_err_th=1e-4,
                    verbose_warning=False,
                )
                e_err = float(np.linalg.norm(err))
                worst_err = max(worst_err, e_err)
                if e_err > 1e-3:
                    reachable = False
                    break
            if reachable:
                print('  [policy] transfer height z=%.3f m '
                      '(IK residual %.4f m, tube-bottom clearance %.1f mm)'
                      % (z, worst_err,
                         (z - 0.143 - RACK_CHAMFER_TOP_Z) * 1e3))
                return float(z)
        print('  [policy] WARNING: no reachable transfer height found; '
              'falling back to z=1.020 m')
        return 1.020

    def _log_budget(self):
        print('  [policy] tube bottom/top : %s / %s'
              % (np.round(self.p_tube_bottom0, 4),
                 np.round(self.p_tube_top0, 4)))
        print('  [policy] hole entry/bottom: %s / %s'
              % (np.round(self.p_hole_entry, 4),
                 np.round(self.p_hole_bottom, 4)))
        print('  [policy] approach %.4f  grasp %.4f  lift %.4f  insert %.4f'
              % (self.p_approach[2], self.p_grasp[2],
                 self.p_lift[2], self.p_insert[2]))

    def _print_stage_banner(self):
        p_tcp = self.env.env.get_p_body(BODY_TCP)
        p_tube = self.env.get_site_pos(SITE_TUBE_BOTTOM)
        print('  [stage %d] %-24s tcp=%s tube_bottom=%s'
              % (self.stage, STAGE_NAMES[self.stage],
                 np.round(p_tcp, 4), np.round(p_tube, 4)))

    def _enter(self, stage):
        self.stage = int(stage)
        self.stage_step = 0
        self._align_hold = 0
        if self.stage == 5:
            # Measure the actual tcp -> tube-bottom offset after the lift (the
            # tube is in the air here). Under nominal conditions this is
            # 0.143 m, giving z_insert == 0.806 + 0.143 + 0.003 == 0.952 m.
            self.grasp_offset = float(self._tcp_z() - self._tube_bottom_z())
            self.grasp_offset = float(np.clip(self.grasp_offset, 0.135, 0.155))
            self.z_insert = (self.p_hole_bottom[2] + self.grasp_offset + 0.003)
            self.p_insert = np.array([self.p_hole_bottom[0],
                                      self.p_hole_bottom[1], self.z_insert])
            print('  [policy] measured grasp offset %.4f m -> insert tcp z %.4f'
                  % (self.grasp_offset, self.z_insert))
        self._print_stage_banner()

    # ------------------------------------------------------------------
    # Measurements
    # ------------------------------------------------------------------
    def _tcp_pose(self):
        return self.env.env.get_pR_body(BODY_TCP)

    def _tcp_z(self):
        return float(self.env.env.get_p_body(BODY_TCP)[2])

    def _tube_bottom_z(self):
        return float(self.env.get_site_pos(SITE_TUBE_BOTTOM)[2])

    def _tube_xy(self):
        return self.env.get_site_pos(SITE_TUBE_BOTTOM)[:2]

    def _hole_xy(self):
        return self.p_hole_bottom[:2]

    # ------------------------------------------------------------------
    # Target selection
    # ------------------------------------------------------------------
    def _stage_target_and_limits(self):
        """Return ``(target_p, max_dpos, gripper_cmd)`` for the current stage."""
        s = self.stage
        p_tcp = self.env.env.get_p_body(BODY_TCP)

        if s == 0:      # Move Above Tube
            return self.p_approach.copy(), self.STAGE_MAX_DPOS[0], 0.0
        if s == 1:      # Descend to Grasp
            return self.p_grasp.copy(), self.STAGE_MAX_DPOS[1], 0.0
        if s == 2:      # Close Gripper (hold position)
            p = np.array([p_tcp[0], p_tcp[1], self.p_grasp[2]])
            return p, self.STAGE_MAX_DPOS[2], 0.0
        if s == 3:      # Lift Vertically
            return self.p_lift.copy(), self.STAGE_MAX_DPOS[3], 0.85
        if s == 4:      # Align Above Target Hole
            return self.p_align.copy(), self.STAGE_MAX_DPOS[4], 0.85
        if s == 5:      # Insert into Hole (slow, lateral lock once inside)
            target = np.array([self.p_hole_bottom[0],
                               self.p_hole_bottom[1], self.z_insert])
            return target, self.STAGE_MAX_DPOS[5], 0.85
        if s == 6:      # Release Gripper (hold at insertion height)
            return self.p_insert.copy(), self.STAGE_MAX_DPOS[6], 0.0
        if s == 7:      # Retract Upward
            return self.p_retract.copy(), self.STAGE_MAX_DPOS[7], 0.0
        return p_tcp.copy(), 0.0, 0.0

    def _gripper_command(self):
        """Smoothly ramp the gripper for the close / release stages."""
        s = self.stage
        if s == 2:
            # Ramp 0 -> 0.85 over 6 steps, then hold for ~15 steps total.
            return 0.85 * min(1.0, (self.stage_step + 1) / 6.0)
        if s == 6:
            # Ramp 0.85 -> 0 over 5 steps, then stay open for ~12 steps.
            return 0.85 * max(0.0, 1.0 - (self.stage_step + 1) / 5.0)
        if 3 <= s <= 5:
            return 0.85
        return 0.0

    # ------------------------------------------------------------------
    # Main control step
    # ------------------------------------------------------------------
    def act(self):
        """Return ``(action, stage, done)``; called at every 20 Hz tick."""
        if self.done:
            return np.zeros(7, dtype=np.float32), self.stage, True

        p_actual, R_actual = self._tcp_pose()

        # Safety net: TestTubeEnv integrates p0/R0 open-loop like SimpleEnv.
        # If an IK target was unreachable, p0 would run away from the actual
        # pose; snap the command frame back to reality before continuing.
        if getattr(self.env, 'ik_err', 0.0) > 2e-3:
            self.env.p0 = p_actual.copy()
            self.env.R0 = R_actual.copy()

        target, max_dpos, _ = self._stage_target_and_limits()
        gripper = self._gripper_command()

        # --- translation: closed loop on the measured pose -----------------
        dp = target - p_actual
        if max_dpos <= 0.0:
            dp = np.zeros(3)
        else:
            dp = _clip_norm(dp, max_dpos)
            if np.linalg.norm(dp) < 1e-5:
                dp = np.zeros(3)

        # --- rotation: lock the tcp to rpy = [90, 0, 90] deg ----------------
        w = _rotation_error(R_actual, TARGET_R)
        if np.linalg.norm(w) < self.ROT_DEADBAND:
            w = np.zeros(3)
        else:
            w = _clip_norm(w, self.MAX_DROT)

        action = np.concatenate([dp, w, [gripper]]).astype(np.float32)

        # --- stage bookkeeping (uses the pre-action measured state) --------
        self.stage_step += 1
        advanced = self._maybe_advance(p_actual)
        if not advanced:
            self._check_timeout()
        return action, self.stage, self.done

    def _maybe_advance(self, p_actual):
        s = self.stage
        p_tube = self.env.get_site_pos(SITE_TUBE_BOTTOM)
        dxy_hole = float(np.linalg.norm(p_tube[:2] - self._hole_xy()))

        if s == 0:
            if np.linalg.norm(p_actual - self.p_approach) < 0.006:
                self._enter(1)
                return True
        elif s == 1:
            dz = abs(float(p_actual[2]) - self.p_grasp[2])
            dxy = float(np.linalg.norm(p_actual[:2] - self.p_grasp[:2]))
            if dz < 0.002 and dxy < 0.003:
                self._enter(2)
                return True
        elif s == 2:
            # ~15 control steps at 20 Hz for the fingers to settle.
            if self.stage_step >= 15:
                self._enter(3)
                return True
        elif s == 3:
            dz = abs(float(p_actual[2]) - self.p_lift[2])
            dxy = float(np.linalg.norm(p_actual[:2] - self.p_lift[:2]))
            if dz < 0.002 and dxy < 0.004:
                self._enter(4)
                return True
        elif s == 4:
            dxy = float(np.linalg.norm(p_actual[:2] - self.p_align[:2]))
            dz = abs(float(p_actual[2]) - self.p_align[2])
            if dxy < 0.002 and dz < 0.003:
                self._align_hold += 1
                if self._align_hold >= 3:
                    self._enter(5)
                    return True
            else:
                self._align_hold = 0
        elif s == 5:
            tcp_z = float(p_actual[2])
            tube_z = float(p_tube[2])
            reached = (abs(tcp_z - self.z_insert) < 0.0015
                       or tube_z <= self.p_hole_bottom[2] + 0.004)
            # Safety: the gripper keeps descending but the tube does not
            # follow -> it is jammed on the rack. Abort instead of pushing.
            if (self.stage_step > 8 and tcp_z < 0.944
                    and tube_z > self.p_hole_bottom[2] + 0.025):
                print('  [policy] ABORT: tube jammed at z=%.4f (tcp=%.4f)'
                      % (tube_z, tcp_z))
                self.aborted = True
                self.done = True
                return True
            if reached and dxy_hole < 0.006:
                self._enter(6)
                return True
        elif s == 6:
            if self.stage_step >= 12:
                self._enter(7)
                return True
        elif s == 7:
            if float(p_actual[2]) >= 1.018:
                self.done = True
                self.stage = 8
                print('  [stage 8] Done (retracted, success check follows)')
                return True
        return False

    def _check_timeout(self):
        if self.stage_step < MAX_STAGE_STEPS[self.stage]:
            return
        self.timed_out = True
        s = self.stage
        print('  [policy] WARNING: stage %d (%s) timed out after %d steps'
              % (s, STAGE_NAMES[s], self.stage_step))
        if s in (0, 1, 3, 4):
            self._enter(s + 1)
        elif s == 2:
            self._enter(3)
        elif s == 5:
            self.aborted = True
            self.done = True
        elif s == 6:
            self._enter(7)
        elif s == 7:
            self.done = True


# ---------------------------------------------------------------------------
# Verification / reporting helpers
# ---------------------------------------------------------------------------
def _metrics(env):
    p_tube = env.get_site_pos(SITE_TUBE_BOTTOM)
    _, p_hole = env.get_target_hole_sites()
    R_tube = env.env.get_R_body(BODY_TUBE)
    dxy = float(np.linalg.norm(p_tube[:2] - p_hole[:2]))
    dz = float(p_tube[2] - p_hole[2])
    dist = float(np.linalg.norm(p_tube - p_hole))
    tilt = float(np.degrees(np.arccos(np.clip(R_tube[2, 2], -1.0, 1.0))))
    gripper = float(np.squeeze(env.env.get_qpos_joint('rh_r1')))
    tcp_z = float(env.env.get_p_body(BODY_TCP)[2])
    success = bool(env.check_success())
    reward, info = env.compute_reward()
    return {
        'tube_bottom': p_tube,
        'hole_bottom': p_hole,
        'dxy': dxy,
        'dz': dz,
        'dist': dist,
        'tilt_deg': tilt,
        'gripper': gripper,
        'tcp_z': tcp_z,
        'success': success,
        'reward': reward,
        'reward_info': info,
    }


def _print_metrics(hole, seed, m, policy):
    name = ['left', 'center', 'right'][hole]
    print('  ------------------------------------------------------------')
    print('  hole %d (%s)  seed=%s  final stage=%d  aborted=%s  timeout=%s'
          % (hole, name, seed, policy.stage, policy.aborted, policy.timed_out))
    print('  initial tube bottom : %s'
          % np.round(policy.p_tube_bottom0, 4))
    print('  final tube bottom   : %s   hole bottom: %s'
          % (np.round(m['tube_bottom'], 4), np.round(m['hole_bottom'], 4)))
    print('  bottom error        : xy %.2f mm | z %+.2f mm | 3D %.2f mm'
          % (m['dxy'] * 1000.0, m['dz'] * 1000.0, m['dist'] * 1000.0))
    print('  tilt angle          : %.2f deg' % m['tilt_deg'])
    print('  gripper qpos / tcp_z: %.3f / %.4f'
          % (m['gripper'], m['tcp_z']))
    print('  reward              : %.3f  (approach %.2f, grasp %.2f, lift %.2f,'
          ' align %.2f, insert %.2f, release %.2f, success %.1f)'
          % (m['reward'], m['reward_info']['approach'],
             m['reward_info']['grasp'], m['reward_info']['lift'],
             m['reward_info']['align'], m['reward_info']['insert'],
             m['reward_info']['release'],
             m['reward_info']['success_bonus']))
    print('  check_success()     : %s' % m['success'])
    print('  ------------------------------------------------------------')


def _capture(env, frames, label):
    """Grab agent + egocentric frames; return True if rendering worked."""
    agent, ego = env.grab_image()
    if env.headless and not env.is_offscreen_rendering_available():
        return False
    frames.append((label, np.asarray(agent), np.asarray(ego)))
    return True


def _compose_image(frames, out_path):
    """Stack agentview / egocentric frames into one verification PNG."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 20)
        title_font = ImageFont.truetype('DejaVuSans.ttf', 26)
    except Exception:
        font = ImageFont.load_default()
        title_font = font

    img_h, img_w = frames[0][1].shape[:2]
    title_h = 44
    col_h = 30
    row_h = 28 + img_h
    width = img_w * 2
    height = title_h + col_h + len(frames) * row_h

    canvas = Image.new('RGB', (width, height), (16, 16, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), 'TestTubeEnv closed-loop verification '
                       '(agentview | egocentric)', fill=(255, 255, 255),
              font=title_font)
    draw.text((12, title_h + 4), 'Agent View', fill=(160, 220, 255),
              font=font)
    draw.text((img_w + 12, title_h + 4), 'Egocentric View',
              fill=(160, 220, 255), font=font)

    for row, (label, agent, ego) in enumerate(frames):
        y = title_h + col_h + row * row_h
        draw.text((12, y + 3), label, fill=(255, 235, 150), font=font)
        for col, image in enumerate((agent, ego)):
            x = col * img_w
            pil = Image.fromarray(np.ascontiguousarray(image))
            if pil.size != (img_w, img_h):
                pil = pil.resize((img_w, img_h))
            canvas.paste(pil, (x, y + 28))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path)
    return out_path


def run_episode(env, hole, seed, collect_images=False):
    """Run one scripted episode; returns ``(metrics, policy, image_path)``."""
    print('\n=== Episode: hole %d (%s), seed %d ==='
          % (hole, ['left', 'center', 'right'][hole], seed))
    env.reset(seed=seed, target_hole_idx=hole)
    print('  initial tube bottom: %s'
          % np.round(env.get_site_pos(SITE_TUBE_BOTTOM), 4))

    policy = ScriptedTestTubePolicy(env)
    frames = []
    if collect_images:
        _capture(env, frames, 'Initial (tube on table, target hole %d)' % hole)

    last_stage = policy.stage
    ctrl_steps = 0
    while ctrl_steps < MAX_CTRL_STEPS:
        if not env.headless and not env.env.is_viewer_alive():
            break
        env.step_env()
        if not env.env.loop_every(HZ=HZ):
            continue

        action, _, done = policy.act()
        env.step(action)
        ctrl_steps += 1

        if not env.headless:
            env.grab_image()
            env.render(teleop=False)

        if policy.stage != last_stage:
            last_stage = policy.stage
            if collect_images:
                if policy.stage == 4:
                    _capture(env, frames,
                             'Grasp + vertical lift (tcp z=%.3f)' % env.env
                             .get_p_body(BODY_TCP)[2])
                elif policy.stage == 5:
                    p_tcp = env.env.get_p_body(BODY_TCP)
                    _capture(env, frames,
                             'Aligned above hole (xy err %.1f mm)'
                             % (np.linalg.norm(p_tcp[:2]
                                               - env.p_hole_bottom[:2]) * 1e3))
        if done:
            break

    # Let the released tube settle and the servos converge.
    for _ in range(100):
        if not env.headless and not env.env.is_viewer_alive():
            break
        env.step_env()
        if not env.headless and env.env.loop_every(HZ=HZ):
            env.grab_image()
            env.render(teleop=False)

    if collect_images:
        _capture(env, frames,
                 'Inserted + retracted (tcp z=%.3f)'
                 % env.env.get_p_body(BODY_TCP)[2])

    metrics = _metrics(env)
    metrics['ctrl_steps'] = ctrl_steps
    _print_metrics(hole, seed, metrics, policy)

    image_path = None
    if collect_images and frames:
        image_path = _compose_image(
            frames, os.path.join(SCRIPT_DIR, 'media',
                                 'test_tube_verification.png'))
        print('  saved verification image: %s' % image_path)

    return metrics, policy, image_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Headless closed-loop verification of TestTubeEnv')
    parser.add_argument('--xml_path',
                        default='./asset/example_scene_test_tube.xml',
                        help='MJCF scene path')
    parser.add_argument('--seeds', default='11,22,33',
                        help='comma separated seed per hole (left,center,right)')
    parser.add_argument('--no-headless', action='store_true',
                        help='open the interactive GLFW viewer')
    parser.add_argument('--no-media', action='store_true',
                        help='skip verification image capture')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    headless = not args.no_headless
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    if len(seeds) != 3:
        print('ERROR: --seeds must contain exactly 3 comma separated integers')
        return 1

    xml_path = args.xml_path
    if not os.path.isabs(xml_path):
        xml_path = os.path.join(SCRIPT_DIR, xml_path)
    if not os.path.exists(xml_path):
        print('ERROR: scene XML not found: %s' % xml_path)
        print('       (asset/example_scene_test_tube.xml is produced by the '
              'MJCF asset task)')
        return 1

    print('=' * 70)
    print('TestTubeEnv closed-loop verification')
    print('  xml      : %s' % xml_path)
    print('  headless : %s' % headless)
    print('  control  : %d Hz on top of %d Hz physics' % (HZ, PHYSICS_HZ))
    print('=' * 70)

    env = TestTubeEnv(xml_path=xml_path, action_type='eef_pose',
                            state_type='joint_angle', seed=seeds[0],
                            target_hole_idx=1, randomize_hole=False,
                            headless=headless)
    results = []
    try:
        for hole in (0, 1, 2):
            collect = (hole == 1 and not args.no_media)
            metrics, policy, _ = run_episode(
                env, hole, seeds[hole], collect_images=collect)
            results.append(metrics)
    finally:
        env.close()

    n_success = sum(1 for m in results if m['success'])
    print('\n' + '=' * 70)
    print('SUMMARY: %d/3 holes succeeded' % n_success)
    for hole, m in enumerate(results):
        print('  hole %d (%s): success=%-5s xy=%.2f mm dz=%+.2f mm '
              'tilt=%.2f deg reward=%.2f'
              % (hole, ['left', 'center', 'right'][hole], m['success'],
                 m['dxy'] * 1e3, m['dz'] * 1e3, m['tilt_deg'], m['reward']))
    print('=' * 70)
    return 0 if n_success == 3 else 1


if __name__ == '__main__':
    try:
        exit_code = main()
    except KeyboardInterrupt:
        print('\nInterrupted.')
        exit_code = 130
    except Exception:
        traceback.print_exc()
        exit_code = 1
    sys.exit(exit_code)
