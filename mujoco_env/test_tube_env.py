"""
Test-tube pick-and-insert environment for the Robotis OMY + MuJoCo tabletop setup.

The class mirrors the public interface of ``mujoco_env.y_env.SimpleEnv`` and
``mujoco_env.y_env2.SimpleEnv2`` so that it can be used as a drop-in
environment in the LeRobot data-collection / training / deployment notebooks::

    from mujoco_env.test_tube_env import TestTubeEnv
    env = TestTubeEnv('./asset/example_scene_test_tube.xml', seed=0)

In addition to the interactive (GLFW) mode it supports a fully headless mode
which lazily creates a ``mujoco.Renderer`` for off-screen ``grab_image()``.

Scene contract (must be provided by ``asset/example_scene_test_tube.xml``):

    body  body_obj_test_tube        free joint, origin at the tube bottom centre
    site  tube_bottom_site          local (0, 0, 0.000)
    site  tube_grasp_site           local (0, 0, 0.120)
    site  tube_top_site             local (0, 0, 0.140)
    body  test_tube_rack            static, world pos (0.34, -0.12, 0.80)
    site  rack_hole_{k}_entry       k = 0 (left), 1 (center), 2 (right)
    site  rack_hole_{k}_bottom      k = 0 (left), 1 (center), 2 (right)
"""

import copy
import random
import sys
import types

import numpy as np

import glfw

# ---------------------------------------------------------------------------
# Headless-import shims
# ---------------------------------------------------------------------------
# ``mujoco_env.utils`` imports ``pyautogui`` (and an unused ``tkinter``) at
# module import time.  On a display-less machine ``pyautogui`` raises
# ``Xlib.error.DisplayConnectionError`` while merely being imported, which
# would make this environment impossible to use for pure physics.  Provide a
# minimal stub only when the real import fails; on a desktop nothing changes.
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

from mujoco_env.mujoco_parser import MuJoCoParserClass
from mujoco_env.utils import rotation_matrix, add_title_to_img
from mujoco_env.ik import solve_ik
from mujoco_env.transforms import rpy2r, r2rpy

# ---------------------------------------------------------------------------
# Scene naming contract
# ---------------------------------------------------------------------------
BODY_TUBE = 'body_obj_test_tube'
BODY_TCP = 'tcp_link'
SITE_TUBE_BOTTOM = 'tube_bottom_site'
SITE_TUBE_GRASP = 'tube_grasp_site'
SITE_TUBE_TOP = 'tube_top_site'

HOLE_NAMES = ['left', 'center', 'right']

RACK_POS = np.array([0.34, -0.12, 0.80])
TUBE_HEIGHT = 0.140
TABLE_TOP_Z = 0.800
HOLE_BOTTOM_Z = 0.806
HOLE_TOP_Z = 0.855       # straight wall top (rack local z = 0.055)
RACK_CHAMFER_TOP_Z = 0.861

# Nominal vertical offset between tcp_link and the tube bottom while the tube
# is held: tube_top = z_tcp - 0.003 and tube_bottom = tube_top - 0.140.
TCP_TO_TUBE_BOTTOM = 0.143

# Default robot pose (top-down grasp, fingers open along world +/-y)
HOME_P = np.array([0.30, 0.0, 1.02])
HOME_R = rpy2r(np.deg2rad([90.0, 0.0, 90.0]))

# Tube sampling region (on the table, clear of the rack)
TUBE_X_RANGE = (0.26, 0.35)
TUBE_Y_RANGE = (0.06, 0.18)
TUBE_Z = 0.801


class _HeadlessViewerStub:
    """Minimal stand-in so ``env.env.is_viewer_alive()`` is safe headless.

    The data-collection notebooks poll ``PnPEnv.env.is_viewer_alive()`` and
    finish with ``PnPEnv.env.close_viewer()``.  Providing a stub keeps those
    calls working when no GLFW window exists.
    """

    is_alive = True

    def close(self):
        self.is_alive = False

    def render(self):
        pass


def _build_parser(xml_path, headless):
    """Create a ``MuJoCoParserClass`` even when no X display is available.

    ``MuJoCoParserClass.__init__`` unconditionally calls ``pyautogui.size()``
    (via ``get_monitor_size``).  On a truly display-less machine that raises,
    so for headless mode we temporarily substitute a safe monitor size.  The
    patch is scoped to the constructor call and restored immediately.
    """
    if not headless:
        return MuJoCoParserClass(name='TestTube', rel_xml_path=xml_path,
                                 verbose=False)

    import mujoco_env.mujoco_parser as _parser

    original = _parser.get_monitor_size
    _parser.get_monitor_size = lambda: (1920, 1080)
    try:
        return MuJoCoParserClass(name='TestTube', rel_xml_path=xml_path,
                                 verbose=False)
    finally:
        _parser.get_monitor_size = original


class TestTubeEnv:
    """Pick up a test tube and insert it into one of the three rack holes."""

    def __init__(self,
                 xml_path='./asset/example_scene_test_tube.xml',
                 action_type='eef_pose',
                 state_type='joint_angle',
                 seed=None,
                 target_hole_idx=1,
                 randomize_hole=False,
                 headless=False):
        """
        Args:
            xml_path: path to the MJCF scene.
            action_type: 'eef_pose', 'delta_joint_angle' or 'joint_angle'.
            state_type: 'joint_angle', 'ee_pose' or 'delta_q'.
            seed: RNG seed; fixed seed reproduces tube positions.
            target_hole_idx: 0='left', 1='center', 2='right'.
            randomize_hole: sample the target hole on every reset.
            headless: do not open a GLFW window; use mujoco.Renderer instead.
        """
        if action_type not in ('eef_pose', 'delta_joint_angle', 'joint_angle'):
            raise ValueError('action_type not recognized: %s' % (action_type,))
        if state_type not in ('joint_angle', 'ee_pose', 'delta_q'):
            raise ValueError('state_type not recognized: %s' % (state_type,))

        self.xml_path = xml_path
        self.action_type = action_type
        self.state_type = state_type
        self.seed = seed
        self.headless = bool(headless)
        self.randomize_hole = bool(randomize_hole)
        self.target_hole_idx = int(target_hole_idx)
        self._validate_hole_idx(self.target_hole_idx)

        self.joint_names = ['joint1', 'joint2', 'joint3',
                            'joint4', 'joint5', 'joint6']

        # Off-screen rendering state (lazily initialised)
        self._renderer = None
        self._renderer_failed = False
        self._renderer_error = ''
        self._warned_no_renderer = False

        self.env = _build_parser(xml_path, self.headless)

        if self.headless:
            # Keep notebook-style viewer queries harmless.
            self.env.viewer = _HeadlessViewerStub()
        else:
            self.init_viewer()

        # Attributes expected by the notebooks / SimpleEnv code paths.
        self.gripper_state = False
        self.past_chars = []

        self.reset(seed=seed)

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_hole_idx(idx):
        if int(idx) not in (0, 1, 2):
            raise ValueError('target_hole_idx must be 0, 1 or 2 (got %s)'
                             % (idx,))

    def init_viewer(self):
        """Initialise the interactive GLFW viewer (same look as SimpleEnv)."""
        self.env.reset()
        self.env.init_viewer(
            distance=2.0,
            elevation=-30,
            transparent=False,
            black_sky=True,
            use_rgb_overlay=False,
            loc_rgb_overlay='top right',
        )

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self, seed=None, target_hole_idx=None):
        """Reset the robot, resample the tube and select the target hole."""
        # Fix the original repository bug (np.random.seed(seed=0)).
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
            self.seed = seed

        if target_hole_idx is not None:
            self._validate_hole_idx(target_hole_idx)
            self.target_hole_idx = int(target_hole_idx)
        elif self.randomize_hole:
            self.target_hole_idx = random.randint(0, 2)
        self._validate_hole_idx(self.target_hole_idx)

        # Instruction (also refreshes self.target_hole_name)
        self.set_instruction()

        # Fully reset the physics state, then move the arm to the home pose.
        self.env.reset(step=False)
        q_init = np.zeros(6)
        q_zero, ik_err_stack, _ = solve_ik(
            env=self.env,
            joint_names_for_ik=self.joint_names,
            body_name_trgt=BODY_TCP,
            q_init=q_init,
            p_trgt=HOME_P.copy(),
            R_trgt=HOME_R.copy(),
            max_ik_tick=500,
            ik_err_th=1e-3,
            ik_stepsize=1.0,
            ik_eps=1e-2,
            ik_th=np.radians(5.0),
            render=False,
            verbose_warning=False,
        )
        self.env.forward(q=q_zero, joint_names=self.joint_names,
                         increase_tick=False)
        self.ik_err_reset = float(np.linalg.norm(ik_err_stack))

        # Randomise the test tube on the table, upright.
        p_tube = np.array([
            np.random.uniform(*TUBE_X_RANGE),
            np.random.uniform(*TUBE_Y_RANGE),
            TUBE_Z,
        ])
        self.env.set_p_base_body(BODY_TUBE, p_tube)
        self.env.set_R_base_body(BODY_TUBE, np.eye(3))
        self.env.forward(increase_tick=False)

        # Robot control state
        self.last_q = copy.deepcopy(q_zero)
        self.compute_q = copy.deepcopy(q_zero)
        self.q = np.concatenate([q_zero, np.zeros(4)])
        self.p0, self.R0 = self.env.get_pR_body(BODY_TCP)

        # Let the tube settle and the position servos converge.
        for _ in range(50):
            self.step_env()

        self.p0, self.R0 = self.env.get_pR_body(BODY_TCP)
        self.ik_err = self.ik_err_reset

        # 6-D object init pose: [tube_bottom(3), hole_bottom(3)].
        p_tube_init = self.get_site_pos(SITE_TUBE_BOTTOM)
        p_hole_entry, p_hole_bottom = self.get_target_hole_sites()
        self.p_tube_init = p_tube_init.copy()
        self.p_hole_bottom = p_hole_bottom.copy()
        self.p_hole_entry = p_hole_entry.copy()
        self.obj_init_pose = np.concatenate(
            [p_tube_init, p_hole_bottom], dtype=np.float32)

        self.gripper_state = False
        self.past_chars = []
        self.step_count = 0
        self.ik_err = self.ik_err_reset

        print('[TestTubeEnv] reset: seed=%s hole=%d(%s) tube_init=%s'
              % (self.seed, self.target_hole_idx, self.target_hole_name,
                 np.round(p_tube_init, 4)))
        return None

    def set_instruction(self, given=None):
        """Build the language instruction and (optionally) parse a given one."""
        if given is None:
            name = HOLE_NAMES[int(self.target_hole_idx)]
            self.instruction = (
                'Pick up the test tube and insert it into the %s hole of the '
                'rack.' % name)
        else:
            self.instruction = given
            lowered = given.lower()
            for idx, name in enumerate(HOLE_NAMES):
                if name in lowered:
                    self.target_hole_idx = idx
                    break
        self.target_hole_name = HOLE_NAMES[int(self.target_hole_idx)]
        return self.instruction

    # ------------------------------------------------------------------
    # Action interface
    # ------------------------------------------------------------------
    def step(self, action):
        """Apply a 7-D action ``[dx,dy,dz,droll,dpitch,dyaw,gripper]``.

        Returns the state selected by ``state_type`` (same semantics as
        ``SimpleEnv.step``).
        """
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.shape[0] < 1:
            raise ValueError('action must contain at least the gripper command')

        if self.action_type == 'eef_pose':
            if action.shape[0] != 7:
                raise ValueError('eef_pose action must have shape (7,)')
            q = self.env.get_qpos_joints(joint_names=self.joint_names)
            self.p0 = self.p0 + action[:3]
            self.R0 = self.R0.dot(rpy2r(action[3:6]))
            q, ik_err_stack, _ = solve_ik(
                env=self.env,
                joint_names_for_ik=self.joint_names,
                body_name_trgt=BODY_TCP,
                q_init=q,
                p_trgt=self.p0,
                R_trgt=self.R0,
                # Tighter than the original 50 / 1e-2 so that the 4 mm
                # per-side hole clearance can be hit reliably.
                max_ik_tick=100,
                ik_err_th=1e-3,
                ik_stepsize=1.0,
                ik_eps=1e-2,
                ik_th=np.radians(5.0),
                render=False,
                verbose_warning=False,
            )
            self.ik_err = float(np.linalg.norm(ik_err_stack))
        elif self.action_type == 'delta_joint_angle':
            if action.shape[0] != 7:
                raise ValueError('delta_joint_angle action must have shape (7,)')
            q = action[:-1] + self.last_q
        elif self.action_type == 'joint_angle':
            if action.shape[0] != 7:
                raise ValueError('joint_angle action must have shape (7,)')
            q = action[:-1]
        else:  # pragma: no cover - validated in __init__
            raise ValueError('action_type not recognized')

        gripper_cmd = np.array([action[-1]] * 4, dtype=np.float64)
        gripper_cmd[[1, 3]] *= 0.8

        self.compute_q = q
        self.q = np.concatenate([q, gripper_cmd])

        if self.state_type == 'joint_angle':
            return self.get_joint_state()
        elif self.state_type == 'ee_pose':
            return self.get_ee_pose()
        elif self.state_type == 'delta_q' or self.action_type == 'delta_joint_angle':
            return self.get_delta_q()
        raise ValueError('state_type not recognized')

    def step_env(self):
        """Advance the physics by exactly one simulation step."""
        self.env.step(self.q)
        self.step_count = getattr(self, 'step_count', 0) + 1

    # ------------------------------------------------------------------
    # Geometry helpers (exact world coordinates from MuJoCo)
    # ------------------------------------------------------------------
    def get_site_pos(self, site_name):
        """World position of a named site, read from ``data.site_xpos``."""
        site_id = self.env.model.site(site_name).id
        return np.array(self.env.data.site_xpos[site_id], dtype=np.float64).copy()

    def get_target_hole_sites(self):
        """Return ``(p_entry, p_bottom)`` for the currently selected hole."""
        k = int(self.target_hole_idx)
        p_entry = self.get_site_pos('rack_hole_%d_entry' % k)
        p_bottom = self.get_site_pos('rack_hole_%d_bottom' % k)
        return p_entry, p_bottom

    def get_tube_pose(self):
        """Return the world pose ``(p_bottom, R)`` of the test tube."""
        return (self.env.get_p_body(BODY_TUBE),
                self.env.get_R_body(BODY_TUBE))

    # ------------------------------------------------------------------
    # Task evaluation
    # ------------------------------------------------------------------
    def check_success(self):
        """Five-condition success test for a completed insertion.

        1) tube bottom xy within 15 mm of the hole bottom xy
        2) tube bottom z < 0.820 m (deep inside the 55 mm hole)
        3) tube is upright: R[2, 2] > 0.96
        4) gripper has released: rh_r1 < 0.15
        5) tcp has retracted above 0.98 m
        """
        try:
            p_tube_bottom = self.get_site_pos(SITE_TUBE_BOTTOM)
            _, p_hole_bottom = self.get_target_hole_sites()
            R_tube = self.env.get_R_body(BODY_TUBE)
            gripper = float(np.squeeze(self.env.get_qpos_joint('rh_r1')))
            tcp_z = float(self.env.get_p_body(BODY_TCP)[2])
        except Exception:
            return False

        c1 = np.linalg.norm(p_tube_bottom[:2] - p_hole_bottom[:2]) < 0.015
        c2 = p_tube_bottom[2] < 0.820
        c3 = R_tube[2, 2] > 0.96
        c4 = gripper < 0.15
        c5 = tcp_z > 0.98
        return bool(c1 and c2 and c3 and c4 and c5)

    def compute_reward(self):
        """Staged dense reward, mainly for RL / trajectory quality scoring.

        Stages: approach grasp height -> close fingers -> lift vertically ->
        align above the hole while upright -> insert -> release -> success.

        Returns:
            (total_reward, info) where ``info`` contains every sub-term.
        """
        p_tube_bottom = self.get_site_pos(SITE_TUBE_BOTTOM)
        p_tube_top = self.get_site_pos(SITE_TUBE_TOP)
        _, p_hole_bottom = self.get_target_hole_sites()
        R_tube = self.env.get_R_body(BODY_TUBE)
        p_tcp = self.env.get_p_body(BODY_TCP)
        gripper = float(np.squeeze(self.env.get_qpos_joint('rh_r1')))

        # Vertical grasp point: 3 mm above the tube top.
        p_grasp = p_tube_top + np.array([0.0, 0.0, 0.003])
        d_grasp = float(np.linalg.norm(p_tcp - p_grasp))

        upright = float(np.clip((R_tube[2, 2] - 0.85) / 0.15, 0.0, 1.0))
        dxy_hole = float(np.linalg.norm(
            p_tube_bottom[:2] - p_hole_bottom[:2]))

        # 1) approach the grasp height
        r_approach = 2.0 * max(0.0, 1.0 - d_grasp / 0.20)

        # 2) fingers closed around the tube (closed + tube actually follows)
        closed = np.clip((gripper - 0.20) / 0.40, 0.0, 1.0)
        held = (abs(float(p_tube_bottom[2] - (p_tcp[2] - TCP_TO_TUBE_BOTTOM)))
                < 0.015) and (np.linalg.norm(p_tube_bottom[:2] - p_tcp[:2])
                              < 0.03)
        r_grasp = 1.0 * closed * (1.0 if held else 0.0)

        # 3) vertical lift off the table
        lift = float(np.clip((p_tube_bottom[2] - 0.802) / 0.100, 0.0, 1.0))
        r_lift = 2.0 * lift * (0.5 + 0.5 * upright)

        # 4) aligned above the target hole and upright
        above = p_tube_bottom[2] > 0.880
        r_align = (2.0 * np.exp(-dxy_hole / 0.05) * upright
                   if above else 0.0)

        # 5) inserted towards the hole bottom (gated on alignment)
        insert = float(np.clip((0.820 - p_tube_bottom[2]) / 0.014, 0.0, 1.0))
        r_insert = 3.0 * insert if dxy_hole < 0.020 else 0.0

        # 6) released after insertion
        released = (dxy_hole < 0.020 and gripper < 0.15
                    and p_tube_bottom[2] < 0.820)
        r_release = 0.5 if released else 0.0

        # 7) terminal success
        success = self.check_success()
        r_success = 10.0 if success else 0.0

        total = float(r_approach + r_grasp + r_lift + r_align
                      + r_insert + r_release + r_success)
        info = {
            'total': total,
            'approach': float(r_approach),
            'grasp': float(r_grasp),
            'lift': float(r_lift),
            'align': float(r_align),
            'insert': float(r_insert),
            'release': float(r_release),
            'success_bonus': float(r_success),
            'success': success,
            'dist_grasp': d_grasp,
            'dist_xy_hole': dxy_hole,
            'tube_bottom_z': float(p_tube_bottom[2]),
            'tube_bottom_error': float(np.linalg.norm(
                p_tube_bottom - p_hole_bottom)),
            'upright': upright,
            'gripper_qpos': gripper,
            'tcp_z': float(p_tcp[2]),
        }
        return total, info

    # ------------------------------------------------------------------
    # Images / rendering
    # ------------------------------------------------------------------
    def _init_renderer(self):
        """Lazily create ``mujoco.Renderer`` (never breaks pure physics)."""
        if self._renderer is not None or self._renderer_failed:
            return
        try:
            import mujoco
            self._renderer = mujoco.Renderer(
                self.env.model, height=480, width=640)
        except Exception as exc:  # noqa: BLE001 - GL errors vary by platform
            self._renderer_failed = True
            self._renderer_error = str(exc)
            print('[TestTubeEnv] Off-screen rendering unavailable: %s' % exc)
            print('[TestTubeEnv] Physics simulation continues normally. '
                  'Set MUJOCO_GL=egl (or osmesa) to enable headless images.')

    def is_offscreen_rendering_available(self):
        """Try to create the off-screen renderer; return True on success."""
        if not self.headless:
            return True
        self._init_renderer()
        return self._renderer is not None

    def _render_camera(self, cam_name):
        if self._renderer is None:
            return None
        try:
            self._renderer.update_scene(self.env.data, camera=cam_name)
            return self._renderer.render()
        except Exception as exc:  # noqa: BLE001
            self._renderer_error = str(exc)
            print('[TestTubeEnv] render(%s) failed: %s' % (cam_name, exc))
            return None

    def grab_image(self):
        """Return ``(rgb_agent, rgb_ego)`` and cache ``rgb_side``.

        Interactive mode uses the GLFW viewer framebuffer (identical to
        SimpleEnv).  Headless mode uses ``mujoco.Renderer``.  If no GL context
        can be created, black frames are returned so that pure physics and
        data plumbing keep working.
        """
        if not self.headless:
            self.rgb_agent = self.env.get_fixed_cam_rgb(cam_name='agentview')
            self.rgb_ego = self.env.get_fixed_cam_rgb(cam_name='egocentric')
            self.rgb_side = self.env.get_fixed_cam_rgb(cam_name='sideview')
            return self.rgb_agent, self.rgb_ego

        self._init_renderer()
        if self._renderer is None:
            if not self._warned_no_renderer:
                self._warned_no_renderer = True
                print('[TestTubeEnv] grab_image() without off-screen GL: '
                      'returning black placeholders.')
            black = np.zeros((480, 640, 3), dtype=np.uint8)
            self.rgb_agent = black
            self.rgb_ego = black.copy()
            self.rgb_side = black.copy()
            return self.rgb_agent, self.rgb_ego

        rgb_agent = self._render_camera('agentview')
        rgb_ego = self._render_camera('egocentric')
        rgb_side = self._render_camera('sideview')

        black = np.zeros((480, 640, 3), dtype=np.uint8)
        self.rgb_agent = rgb_agent if rgb_agent is not None else black
        self.rgb_ego = rgb_ego if rgb_ego is not None else black.copy()
        self.rgb_side = rgb_side if rgb_side is not None else black.copy()
        return self.rgb_agent, self.rgb_ego

    def render(self, teleop=False):
        """Display the scene (same overlays as SimpleEnv2)."""
        if self.headless:
            # No window: just refresh cached images for callers that render
            # in a headless loop.
            try:
                self.grab_image()
            except Exception:
                pass
            return

        self.env.plot_time()
        p_current, R_current = self.env.get_pR_body(body_name=BODY_TCP)
        R_current = R_current @ np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
        self.env.plot_sphere(p=p_current, r=0.02, rgba=[0.95, 0.05, 0.05, 0.5])
        self.env.plot_capsule(p=p_current, R=R_current, r=0.01, h=0.2,
                              rgba=[0.05, 0.95, 0.05, 0.5])
        rgb_egocentric_view = add_title_to_img(
            self.rgb_ego, text='Egocentric View', shape=(640, 480))
        rgb_agent_view = add_title_to_img(
            self.rgb_agent, text='Agent View', shape=(640, 480))

        self.env.viewer_rgb_overlay(rgb_agent_view, loc='top right')
        self.env.viewer_rgb_overlay(rgb_egocentric_view, loc='bottom right')
        if teleop:
            rgb_side_view = add_title_to_img(
                self.rgb_side, text='Side View', shape=(640, 480))
            self.env.viewer_rgb_overlay(rgb_side_view, loc='top left')
            self.env.viewer_text_overlay(
                text1='Key Pressed',
                text2='%s' % (self.env.get_key_pressed_list()))
            self.env.viewer_text_overlay(
                text1='Key Repeated',
                text2='%s' % (self.env.get_key_repeated_list()))
        if getattr(self, 'instruction', None) is not None:
            self.env.viewer_text_overlay(
                text1='Language Instructions', text2=self.instruction)
        self.env.render()

    # ------------------------------------------------------------------
    # State accessors (interface-compatible with SimpleEnv)
    # ------------------------------------------------------------------
    def get_joint_state(self):
        """``[j1..j6, gripper]`` with a binary gripper flag."""
        qpos = self.env.get_qpos_joints(joint_names=self.joint_names)
        gripper = self.env.get_qpos_joint('rh_r1')
        gripper_cmd = 1.0 if gripper[0] > 0.5 else 0.0
        return np.concatenate([qpos, [gripper_cmd]], dtype=np.float32)

    def get_ee_pose(self):
        """``[px, py, pz, roll, pitch, yaw]`` of ``tcp_link``."""
        p, R = self.env.get_pR_body(body_name=BODY_TCP)
        rpy = r2rpy(R)
        return np.concatenate([p, rpy], dtype=np.float32)

    def get_delta_q(self):
        """``[dj1..dj6, gripper]`` since the previous call."""
        delta = self.compute_q - self.last_q
        self.last_q = copy.deepcopy(self.compute_q)
        gripper = self.env.get_qpos_joint('rh_r1')
        gripper_cmd = 1.0 if gripper[0] > 0.5 else 0.0
        return np.concatenate([delta, [gripper_cmd]], dtype=np.float32)

    def get_obj_pose(self):
        """Return ``(p_tube_bottom, p_hole_bottom)`` (6-D, obj_init format)."""
        p_tube = self.get_site_pos(SITE_TUBE_BOTTOM)
        _, p_hole = self.get_target_hole_sites()
        return p_tube, p_hole

    def set_obj_pose(self, p_tube, p_hole_bottom=None):
        """Teleport the tube (the rack is static; ``p_hole_bottom`` ignored)."""
        p_tube = np.asarray(p_tube, dtype=np.float64).reshape(3)
        self.env.set_p_base_body(body_name=BODY_TUBE, p=p_tube)
        self.env.set_R_base_body(body_name=BODY_TUBE, R=np.eye(3, 3))
        self.step_env()

    def teleop_robot(self):
        """Keyboard tele-operation (interactive mode only)."""
        if self.headless:
            raise RuntimeError('teleop_robot() requires headless=False '
                               '(no GLFW window/keyboard available).')
        dpos = np.zeros(3)
        drot = np.eye(3)
        if self.env.is_key_pressed_repeat(key=glfw.KEY_S):
            dpos += np.array([0.007, 0.0, 0.0])
        if self.env.is_key_pressed_repeat(key=glfw.KEY_W):
            dpos += np.array([-0.007, 0.0, 0.0])
        if self.env.is_key_pressed_repeat(key=glfw.KEY_A):
            dpos += np.array([0.0, -0.007, 0.0])
        if self.env.is_key_pressed_repeat(key=glfw.KEY_D):
            dpos += np.array([0.0, 0.007, 0.0])
        if self.env.is_key_pressed_repeat(key=glfw.KEY_R):
            dpos += np.array([0.0, 0.0, 0.007])
        if self.env.is_key_pressed_repeat(key=glfw.KEY_F):
            dpos += np.array([0.0, 0.0, -0.007])
        if self.env.is_key_pressed_repeat(key=glfw.KEY_LEFT):
            drot = rotation_matrix(angle=0.1 * 0.3,
                                   direction=[0.0, 1.0, 0.0])[:3, :3]
        if self.env.is_key_pressed_repeat(key=glfw.KEY_RIGHT):
            drot = rotation_matrix(angle=-0.1 * 0.3,
                                   direction=[0.0, 1.0, 0.0])[:3, :3]
        if self.env.is_key_pressed_repeat(key=glfw.KEY_DOWN):
            drot = rotation_matrix(angle=0.1 * 0.3,
                                   direction=[1.0, 0.0, 0.0])[:3, :3]
        if self.env.is_key_pressed_repeat(key=glfw.KEY_UP):
            drot = rotation_matrix(angle=-0.1 * 0.3,
                                   direction=[1.0, 0.0, 0.0])[:3, :3]
        if self.env.is_key_pressed_repeat(key=glfw.KEY_Q):
            drot = rotation_matrix(angle=0.1 * 0.3,
                                   direction=[0.0, 0.0, 1.0])[:3, :3]
        if self.env.is_key_pressed_repeat(key=glfw.KEY_E):
            drot = rotation_matrix(angle=-0.1 * 0.3,
                                   direction=[0.0, 0.0, 1.0])[:3, :3]
        if self.env.is_key_pressed_once(key=glfw.KEY_Z):
            return np.zeros(7, dtype=np.float32), True
        if self.env.is_key_pressed_once(key=glfw.KEY_SPACE):
            self.gripper_state = not self.gripper_state
        drot = r2rpy(drot)
        action = np.concatenate(
            [dpos, drot, np.array([self.gripper_state], dtype=np.float32)],
            dtype=np.float32)
        return action, False

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def close(self):
        """Release the off-screen renderer and (if open) the viewer."""
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
        if not self.headless:
            try:
                self.env.close_viewer()
            except Exception:
                pass
