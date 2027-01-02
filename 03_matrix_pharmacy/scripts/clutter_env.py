# -*- coding: utf-8 -*-
"""Clutter grasping RL environment (G1 dual-arm: cluttered bin -> target pad, v2 staged reward).

Action (14 dims)
  right arm: [dx, dy, dz, droll, dpitch, dyaw, gripper_cmd]   (0:7)
  left  arm: [dx, dy, dz, droll, dpitch, dyaw, gripper_cmd]   (7:14)
    * pos increments: ACT_POS m/step (0.015), clipped to the arm workspace
    * rotation increments: ACT_ROT rad/step (0.06); roll about current approach axis,
      pitch about current closing axis, yaw about world Z
    * gripper_cmd in [-1,1] -> absolute closure command 0..1 (0=open, 1=closed, physical
      torque limit +/-0.7 N*m in the MJCF -> no crush on its own)
  Control at 50 Hz (CTRL_SUBSTEPS=5 physics steps at dt=0.004).

Actor observation (OBS_DIM, sensor-based ONLY -- no simulator ground truth):
  encoders (arms -> FK TCP pose/axes, gripper closure), finger contact forces (2 per hand),
  BOTH wrists RGB-D + YOLO perception (object centre / up / front, tracked over frames),
  proprioceptive memory of the held object (relative rotation captured at grasp time),
  static cell map (target pads + bin from scene discovery / manifest), prev action, time.
Critic observation (CRITIC_OBS_DIM = OBS_DIM + 34): actor obs + ground-truth features per arm
  (asymmetric actor-critic).

Reward (current constants, see module level):
  r = K_PHI * dPhi + milestones (+5 grasp / +5 lift / +10 orient / +120 place)
      - R_TIME - R_PATH * path - R_SMOOTH * smooth - R_LOOKAWAY (cam up, empty-handed)
      - R_OVER_FORCE - R_NO_GRASP (empty-handed > 150 steps) - R_DROP (5)
      - R_DISTURB (5, knocked placed object) - 20 crush / fell
  Phi = 0.15 approach + 0.15 grasp force + 0.20 lift + 0.20 orient + 0.15 carry + 0.15 place

Run smoke test (with the motrixsim venv python, e.g. set as <SIM_PY>):
  & '<SIM_PY>' scripts/clutter_env.py --episodes 2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)

import motrixsim as mx
import scene_discovery as SD
import identity as _identity  # v10 pluggable drug-identity source
# v9: safety-layer import failures must never be silent (v8 review #12:
# except-Exception fallbacks could disable force control without a trace).
# Every optional import records ok/error here; ClutterEnv refuses to start
# with a requested safety layer whose implementation failed to import, and
# the status is surfaced in step info as info['safety_status'].
SAFETY_IMPORT_STATUS = {}


def _record_import(name, exc=None):
    SAFETY_IMPORT_STATUS[name] = ('ok' if exc is None
                                  else 'FAILED: %r' % (exc,))
    if exc is not None:
        print('[clutter_env] WARNING: %s import failed: %r -- dependent '
              'safety/reward layers are UNAVAILABLE, not silently off; '
              'ClutterEnv will refuse requested-but-unavailable layers.'
              % (name, exc), file=sys.stderr, flush=True)


try:
    import perception_yolo as P
    _record_import('perception_yolo')
except Exception as _exc:  # v6: pose-oracle / headless runs must not need PIL/YOLO deps
    P = None
    _record_import('perception_yolo', _exc)
from g1_dual_arm_ik import DualArmIK, axis_angle, rot_err, rot_z
from robot_env import quat_from_yaw, quat_xyzw_to_mat

XML = os.path.join(PROJ, 'mjcf', 'pharmacy_clutter.xml')
MAN = os.path.join(PROJ, 'mjcf', 'pharmacy_clutter.json')

SIDES = ('right', 'left')
ACT_DIM = 14
ACT_POS = 0.015          # m per control step
ACT_ROT = 0.06           # rad per control step
GRIPPER_CMD_MAX = 1.703  # actuator ctrl at command 1.0
CTRL_SUBSTEPS = 5        # physics steps (0.004 s) per control step -> 50 Hz
try:
    from anti_collapse_cfg import K_PHI as _AC_K_PHI, R_PLACE as _AC_R_PLACE, \
        R_NO_GRASP as _AC_R_NO_GRASP, FORCE_SHIELD as _AC_FORCE_SHIELD, \
        force_shield_action as _force_shield_action, over_force_penalty as _over_force_penalty, \
        rate_limit_action as _rate_limit_action, grasp_force_limits as _grasp_force_limits
    _record_import('anti_collapse_cfg')
except Exception as _exc:  # pragma: no cover
    _record_import('anti_collapse_cfg', _exc)
    _AC_K_PHI, _AC_R_PLACE, _AC_R_NO_GRASP, _AC_FORCE_SHIELD = 5.0, 10.0, 0.03, True
    _force_shield_action = None
    _over_force_penalty = None
    _rate_limit_action = None
    _grasp_force_limits = None
try:
    # v5: hard force clamp + reward redesign (skill_cfg is pure NumPy)
    from skill_cfg import HARD_CLAMP as _HARD_CLAMP, \
        hard_clamp_action as _hard_clamp_action, \
        clamp_target_pose as _clamp_target_pose, \
        shield_escape_step as _shield_escape_step, \
        lead_limits as _lead_limits, \
        escape_decision as _escape_decision, \
        shield_escape_step_v36 as _shield_escape_step_v36, \
        q_step_limit as _q_step_limit, ik_accept as _ik_accept, \
        v37_dynamics as _v37_dynamics, \
        v37_escape_decision as _v37_escape_decision, \
        V36_Q_STEP_RAD as _V36_Q_STEP_RAD, \
        V36_IK_PE_MAX as _V36_IK_PE_MAX, \
        V36_IK_AE_MAX as _V36_IK_AE_MAX, \
        wrist_dmin as _wrist_dmin, \
        terminal_penalty as _terminal_penalty, lift_shaping as _lift_shaping, \
        grasp_no_lift_penalty as _grasp_no_lift_penalty, \
        force_penalty_v8 as _force_penalty_v8, force_cross_penalty as _force_cross_penalty, \
        FORCE_LIMIT_N as _FORCE_LIMIT_N, SCENE_TIERS as _SCENE_TIERS
    _record_import('skill_cfg')
except Exception as _exc:  # pragma: no cover
    _record_import('skill_cfg', _exc)
    _HARD_CLAMP = False
    _hard_clamp_action = None
    _clamp_target_pose = None
    _shield_escape_step = None
    _lead_limits = None
    _escape_decision = None
    _shield_escape_step_v36 = None
    _q_step_limit = None
    _ik_accept = None
    # v37 fallback if skill_cfg failed to import: v36 dynamics dict
    # (the guard implementations above are None anyway, so windup /
    # escape stay off; IK gate / q_step keep their v36 thresholds)
    def _v37_dynamics(expert_lead, environ=None):
        return {'expert_lead': bool(expert_lead), 'policy_v33': False,
                'windup': 'v36', 'escape': 'v36',
                'ik_pe_max': 0.02, 'ik_ae_max': 0.15,
                'q_step_rad': 0.10, 'expert_extreme': False}

    def _v37_escape_decision(dyn, level, fmax, prev_fmax, f_crush,
                             crush_streak):
        return 'none', 'none'
    _V36_Q_STEP_RAD, _V36_IK_PE_MAX, _V36_IK_AE_MAX = 0.10, 0.02, 0.15
    _wrist_dmin = None
    _terminal_penalty = None
    _lift_shaping = None
    _grasp_no_lift_penalty = None
    _force_penalty_v8 = None
    _force_cross_penalty = None
    _FORCE_LIMIT_N = 18.0
    _SCENE_TIERS = {'extended': {'yaw_range': 0.45, 'tilt_range': 0.15,
                                 'pos_xy_m': 0.015}}
K_PHI = float(_AC_K_PHI)  # anti-collapse: 20 -> 5 (phi in [0, 1])
R_TIME = 0.01            # per-step time cost (T-06: 0.03 -> 0.01; stalling must cost less than exploring)
R_SMOOTH = 0.002
R_OVER_FORCE = 0.2       # log-scale over-force penalty coefficient (round 2, see anti_collapse_cfg)
R_DROP = 5.0
R_CRUSH = 60.0  # v5: was 20 with termination = cheap exit; see skill_cfg.terminal_penalty
R_FELL = 40.0
R_LOOKAWAY = 0.03        # empty-handed and the wrist camera is tilted up (optical axis z > LOOKUP_Z)
LOOKUP_Z = 0.10
R_NO_GRASP = float(_AC_R_NO_GRASP)  # per-step penalty when empty-handed and nothing grasped for > GRASP_GRACE_STEPS (anti-collapse: 0.20 -> 0.03)
GRASP_GRACE_STEPS = 60   # 1.2 s at 50 Hz control rate (T-06: 150 -> 60)
R_PATH = 0.08            # per meter of TCP travel (both arms) (T-06: 0.6 -> 0.08, no longer punishes reaching)
R_DISTURB = 5.0          # knocking / tipping an already placed medicine
M_GRASP, M_LIFT, M_ORIENT, M_PLACE = 5.0, 8.0, 10.0, float(_AC_R_PLACE)  # round 3: lift 5 -> 8 (lift was the bottleneck)
M_SUCCESS = 20.0         # round 3: bonus when every active object is placed
UPZ_OK = 0.97
COSF_OK = 0.94
HOLD_NEED = 8
GRIP_CLOSED_Q = 0.08     # gripper joint opening above this = closed on something (encoder)
GRIP_CONTACT_F = 0.4     # finger contact force (min of both fingers) above this = pinching
HELD_LIFT_DZ = 0.05      # held estimate raised > this above its grasp-onset height = lifted (FK)
HELD_ON_STEPS = 3        # consecutive pinched steps (with a perceived object at hand) to activate
HELD_OFF_STEPS = 3       # consecutive unpinched steps to release the held estimate

# observation layout (actor): per-arm primary object blocks + per-arm static map + wrist depth
DEPTH_GRID = (6, 8)      # wrist depth map downsampled to 6 x 8 cells per arm
TARGET_FEAT_DIM = 28     # per-arm explicit base-frame target coordinates (grasp target, pads, candidates)
PRIM_EXTRA = 1           # per-arm staleness (age since last fresh detection, fused map memory)
OBS_DIM = 100 + 2 * DEPTH_GRID[0] * DEPTH_GRID[1] + 2 * PRIM_EXTRA + 2 * TARGET_FEAT_DIM
CRITIC_EXTRA = 34        # 17 GT extras per arm
CRITIC_OBS_DIM = OBS_DIM + CRITIC_EXTRA

# default held-object rotation relative to the gripper base link (object aligned with gripper:
# front = -approach, up = +Z  <->  local columns [X_obj, Y_obj, Z_obj] in gripper-base coords)
R_HELD_PRIOR = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=float)


def rot_to_quat_xyzw(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([x, y, z, w], dtype=float)


def _clip(v, lo, hi):
    return float(min(hi, max(lo, v)))


# v38 scene-distribution switch (114/115号): 'current' is the historical
# curriculum placement, bit-identical RNG draws included; 'extended'
# widens yaw/tilt/xy to the skill_env extended tier
# (skill_cfg.SCENE_TIERS['extended']: yaw +-0.45 rad, tilt +-0.15 rad
# per axis, extra uniform xy +-0.015 m on top of the +-0.003 m slot
# jitter, clipped inside the bin). The full-task skill spec has
# start_noise pos 0, so no extra gaussian xy term belongs here --
# that term is grasp-skill interface noise, not scene distribution.
DISTRIBUTIONS = ('current', 'extended')
_CURRICULUM_YAW = ((0, 0.08), (1, 0.20))   # curriculum >= 2 -> 0.30
_CURRENT_TILT = 0.03
_SLOT_XY_JITTER = 0.003


def distribution_params(curriculum, distribution='current'):
    """Placement ranges for one (curriculum, distribution) cell.

    Pure function (synthetic-testable, no simulator): returns
    {distribution, yaw_range, tilt_range, pos_xy_m, slot_xy_jitter}.
    'current' reproduces the pre-v38 ranges exactly for every
    curriculum; 'extended' overrides yaw/tilt/pos_xy from
    SCENE_TIERS['extended'] regardless of curriculum (the box count
    still comes from the curriculum). Unknown names raise -- a typo
    must never silently run current under an extended label."""
    if distribution not in DISTRIBUTIONS:
        raise ValueError('unknown distribution %r (want %s)'
                         % (distribution, '/'.join(DISTRIBUTIONS)))
    yaw = 0.30
    for stage, rng_ in _CURRICULUM_YAW:
        if int(curriculum) <= stage:
            yaw = rng_
            break
    if distribution == 'extended':
        tier = _SCENE_TIERS['extended']
        return {'distribution': distribution,
                'yaw_range': float(tier['yaw_range']),
                'tilt_range': float(tier['tilt_range']),
                'pos_xy_m': float(tier['pos_xy_m']),
                'slot_xy_jitter': _SLOT_XY_JITTER}
    return {'distribution': distribution, 'yaw_range': yaw,
            'tilt_range': _CURRENT_TILT, 'pos_xy_m': 0.0,
            'slot_xy_jitter': _SLOT_XY_JITTER}


class ClutterEnv:
    def __init__(self, seed=0, curriculum=2, use_perception=True, perception_every=5,
                 max_steps=1600, ctrl_substeps=CTRL_SUBSTEPS, det_conf=0.15,
                 hold_need=HOLD_NEED, xml=XML, manifest=MAN, render_gui=False,
                 force_shield=None, hard_clamp=None, crush_terminates=True,
                 distribution='current'):
        self.xml, self.man = xml, manifest
        self.sc = SD.discover(xml, manifest)
        self.man_data = self.sc['manifest']
        self.ik = DualArmIK(xml, tuple(self.sc['base_pose']))
        self.rng = np.random.default_rng(seed)
        self.curriculum = int(curriculum)
        # v38 distribution switch; validated here so a bad name fails
        # at construction, not after a 100-episode run is mislabeled.
        # reset(distribution=...) may switch it per episode (ablation /
        # mixed training collection); default 'current' = pre-v38.
        distribution_params(self.curriculum, distribution)
        self.distribution = distribution
        self.use_perception = bool(use_perception)
        self.perception_every = int(perception_every)
        self.max_steps = int(max_steps)
        # v10: crush_terminates=False (chained/full eval) records the spike
        # for the force caliber but does not end the episode or drop the
        # box: expert p95 peak is 45.2 N, so terminating on one held frame
        # >F_crush made placed_count>=N unreachable on expert-grade
        # trajectories. Training keeps True (terminal-penalty economics).
        self.crush_terminates = bool(crush_terminates)
        self._crush_penalized = set()
        self.ctrl_substeps = int(ctrl_substeps)
        self.hold_need = int(hold_need)
        self.seed = int(seed)
        # Round-2 controller-layer force shield (default from anti_collapse_cfg).
        self.force_shield = bool(_AC_FORCE_SHIELD if force_shield is None else force_shield)
        self.shield_triggers = {s: 0 for s in SIDES}
        self.shield_crush_triggers = {s: 0 for s in SIDES}
        self._shield_step = [0, 0]
        self._prev_forces = {s: np.zeros(2) for s in SIDES}  # v4 predictive shield
        # v5 hard clamp: measured-force command freeze / contact e-stop, default on
        # whenever the shield is on; independently switchable for ablation
        self.hard_clamp = bool(_HARD_CLAMP if hard_clamp is None else hard_clamp)
        # v9: requested-but-unavailable safety layer = hard error, never a
        # silent no-op. Escape hatch is explicit: force_shield=False /
        # hard_clamp=False (ablation), which is then visible in config/logs.
        self.safety_status = dict(SAFETY_IMPORT_STATUS)
        self.safety_status['force_shield'] = (
            'on' if self.force_shield and _force_shield_action is not None
            else 'off(requested)' if not self.force_shield
            else 'UNAVAILABLE(import failed)')
        self.safety_status['hard_clamp'] = (
            'on' if self.hard_clamp and _hard_clamp_action is not None
            else 'off(requested)' if not self.hard_clamp
            else 'UNAVAILABLE(import failed)')
        _unavail = [k for k in ('force_shield', 'hard_clamp')
                    if self.safety_status[k].startswith('UNAVAILABLE')]
        if _unavail:
            raise RuntimeError(
                'safety layer(s) %s requested but implementation import '
                'failed (%s); refusing to run with force control silently '
                'disabled. Fix the import or explicitly pass '
                'force_shield=False/hard_clamp=False for ablation.'
                % (_unavail, SAFETY_IMPORT_STATUS))
        print('[clutter_env] safety_status=%s' % (self.safety_status,),
              flush=True)
        self.hard_clamp_triggers = {s: 0 for s in SIDES}
        self._clamp_step = [0, 0]
        # v35 anti-windup / shield-escape state (105号 B)
        self.anti_windup_triggers = {s: 0 for s in SIDES}
        self.shield_escape_triggers = {s: 0 for s in SIDES}
        self._escape_latched = {s: False for s in SIDES}
        # v36 guard counters (108号 logging): escape hold vs latch,
        # IK rejects, q step limiting, crush streak per arm
        self.escape_hold_steps = {s: 0 for s in SIDES}
        self.ik_reject_triggers = {s: 0 for s in SIDES}
        self.q_step_limit_triggers = {s: 0 for s in SIDES}
        self._crush_streak = {s: 0 for s in SIDES}
        self._v36_expert_lead = False
        # v37 (111号): extreme-escape latch counters + previous
        # pre-step fmax per arm (expert df>=25N rise term)
        self.v37_expert_extreme_triggers = {s: 0 for s in SIDES}
        self.v37_policy_extreme_triggers = {s: 0 for s in SIDES}
        self._v37_prev_fmax = {s: None for s in SIDES}

        # ---------- model ----------
        if self.use_perception or render_gui:
            if P is None:
                raise RuntimeError('perception requested but perception_yolo '
                                   'failed to import (missing PIL/YOLO deps?)')
            self.world = P.make_render_world(xml)
            self.model = self.world.build()
        else:
            self.world = None
            self.model = mx.load_model(xml)
        self.model.reports.contact_forces = True
        self.data = mx.SceneData(self.model)
        for _ in range(300):
            self.model.step(self.data)

        # ---------- robot handles ----------
        rb = self.sc['robot']
        self.base_body = self.model.get_body(rb['base_body'])
        self.fb_base = self.base_body.floatingbase
        self.rest_base_z = float(np.asarray(self.fb_base.get_translation(self.data), dtype=float)[2])
        self.hold_names = [n for n in self.model.actuator_names if not n.startswith('wheel')]
        self.hold_joints = [self.model.get_joint(n) for n in self.hold_names]
        self.hold_acts = [self.model.get_actuator(n) for n in self.hold_names]
        self.rest_q = [np.asarray(j.get_dof_pos(self.data), dtype=float).copy() for j in self.hold_joints]
        self.rest_q_map = {n: q for n, q in zip(self.hold_names, self.rest_q)}
        self.wheel_acts = [self.model.get_actuator('wheel%d_joint' % i) for i in range(1, 5)]
        self.wheel_joints = [self.model.get_joint('wheel%d_joint' % i) for i in range(1, 5)]
        self.arm_joints = {s: [self.model.get_joint(n) for n in rb['arm_joints'][s]] for s in SIDES}
        self.arm_acts = {s: [self.model.get_actuator(n) for n in rb['arm_joints'][s]] for s in SIDES}
        self.grip_act = {s: self.model.get_actuator(rb['gripper_actuators'][s]) for s in SIDES}
        self.grip_joint = {s: self.model.get_joint(rb['gripper_joints'][s]) for s in SIDES}
        self.finger_links = {s: [self.model.get_link(n).index for n in rb['finger_links'][s]] for s in SIDES}

        # ---------- scene geometry (from discovery / manifest) ----------
        c = self.sc['container']
        self.ix0, self.ix1 = c['inner_x']
        self.iy0, self.iy1 = c['inner_y']
        self.floor_top = float(c['floor_top_z'])
        self.bin_center = np.array(c['center'], dtype=float)
        self.bin_size = np.array([self.ix1 - self.ix0, self.iy1 - self.iy0], dtype=float)
        # target pads: every object gets its own slot; pads left of the bin belong to the left
        # arm, pads right of the bin to the right arm (division of labour)
        self.slots = []
        for tg in (self.sc.get('targets') or []):
            self.slots.append({'name': tg['name'],
                               'xy': np.array(tg['center'][:2], dtype=float),
                               'z': float(tg['center'][2] + tg['half'][2]),   # top surface
                               'r': float(tg['radius']), 'arm': tg.get('arm', 'right')})
        if not self.slots:
            t = self.sc['target']
            self.slots = [{'name': 'place_target_pad', 'xy': np.array(t['center'][:2], dtype=float),
                           'z': float(t['center'][2] + t['half'][2]), 'r': float(t['radius']),
                           'arm': 'right'}]
        self.pad_xy = self.slots[0]['xy']
        self.pad_z = self.slots[0]['z']
        self.pad_r = self.slots[0]['r']
        # canonical pad order per arm: deepest first, then frontwards (ties -> smaller x).
        # The env and the expert both use this order (row 0 of the bin -> pad 0, ...), so the
        # placement order is always deep -> front and both sides agree on every object's pad.
        self.pads_by_arm = {s: sorted([sl for sl in self.slots if sl['arm'] == s],
                                      key=lambda sl: (-float(sl['xy'][1]), float(sl['xy'][0])))
                            for s in SIDES}
        self.arm_of = {}
        self.slot_of = {}
        self.base_xy = np.array(self.sc['base_pose'][:2], dtype=float)
        self.base_yaw = float(self.sc['base_pose'][2])
        self.base_pose = tuple(self.sc['base_pose'])

        f = self.sc['force']
        self.F_tgt = (float(f['F_target'][0]), float(f['F_target'][1]))
        self.F_safe = {k: float(f[k]['F_safe']) for k in ('box', 'bottle')}
        self.F_crush = {k: float(f[k]['F_crush']) for k in ('box', 'bottle')}
        # v4: robot/layout profile from the manifest so a different robot (finals also use
        # Fourier GR-3) or a new competition layout is a config change, not a code change.
        # robot_profile: {name, force_scale, pinch_ahead, grasp_z_offset{box,bottle}}
        # expert: {max_attempts, select_rescan_cycles}
        self.robot_profile = dict(self.man_data.get('robot_profile') or {})
        _fscale = float(self.robot_profile.get('force_scale', 1.0))
        if _fscale != 1.0:
            self.F_safe = {k: v * _fscale for k, v in self.F_safe.items()}
            self.F_crush = {k: v * _fscale for k, v in self.F_crush.items()}
        self.expert_cfg = dict(self.man_data.get('expert') or {})
        g = self.man_data.get('gripper', {})
        self.pinch_ahead = float(self.robot_profile.get('pinch_ahead',
                                                         g.get('pinch_ahead', 0.020)))
        gz = g.get('grasp_z_offset', {'box': 0.005, 'bottle': 0.0})
        self.grasp_z_off = {'box': float(gz.get('box', 0.005)), 'bottle': float(gz.get('bottle', 0.0))}

        # ---------- objects ----------
        self.objs = self.sc['objects']
        self.obj_by_name = {o['name']: o for o in self.objs}
        self.obj_fb = {o['name']: self.model.get_body(o['name']).floatingbase for o in self.objs}
        self.kind = {o['name']: o['kind'] for o in self.objs}
        self.half_h = {o['name']: 0.5 * float(o['size'][2]) for o in self.objs}
        self.obj_half_h = {}
        for o in self.objs:
            self.obj_half_h.setdefault(o['kind'], 0.5 * float(o['size'][2]))
        self.obj_mass = {o['name']: float(o['mass']) for o in self.objs}
        self.active = []          # names placed in the bin this episode
        # 停放位姿（本回合不在 bin 内的物体）与每臂工作空间盒都从 manifest 读取，缺失时回退到原常量
        pk = self.man_data.get('parking') or {}
        pk_org = np.array(pk.get('origin', [-2.0, -1.0, 0.12]), dtype=float)
        pk_gap = float(pk.get('spacing', 0.20))
        self.park_pos = {o['name']: pk_org + np.array([-pk_gap * i, 0.0, 0.0])
                         for i, o in enumerate(self.objs)}

        # ---------- IK observe pose + rest ----------
        self.q_obs = self._solve_obs_pose()
        ws = self.man_data.get('workspace') or {}
        ws_lo_def = {'right': [1.04, 2.16, 0.745], 'left': [0.84, 2.16, 0.745]}
        ws_hi_def = {'right': [1.66, 2.82, 1.16], 'left': [1.38, 2.82, 1.16]}
        self.ws_lo = {s: np.array((ws.get(s) or {}).get('lo', ws_lo_def[s]), dtype=float) for s in SIDES}
        self.ws_hi = {s: np.array((ws.get(s) or {}).get('hi', ws_hi_def[s]), dtype=float) for s in SIDES}

        # ---------- perception (one wrist RGB-D + YOLO pipeline per arm) ----------
        self.render = None
        self.cam_io = {}
        self.perc = {}
        self.perc_objects = []          # right arm's list (kept for the live view / compat)
        self.perc_raw = 0
        self.last_rgb = None
        self.last_depth = None
        self.perc_objects_by_side = {s: [] for s in SIDES}
        self.perc_raw_by_side = {s: 0 for s in SIDES}
        self.last_rgb_by_side = {s: None for s in SIDES}
        self.last_depth_by_side = {s: None for s in SIDES}
        self.last_perc_step = -10 ** 9
        if self.use_perception:
            from motrixsim.render import RenderApp
            self.render = RenderApp(headless=not render_gui)
            try:
                from motrixsim.render import RenderSettings
                # the 3D preview does not need global illumination / SSAO / shadows: they cost
                # ~0.2 s per rendered frame here and made the preview window feel frozen
                rs = RenderSettings(simplify_render_mesh=True, enable_oit=False,
                                    share_lights_between_envs=False,
                                    enable_ssgi=False, enable_ssao=False, enable_shadow=False)
                self.render.launch(self.model, render_settings=rs)
            except Exception as exc:
                print('[env] render settings not applied:', repr(exc), flush=True)
                self.render.launch(self.model)
            # both wrist images are detected by ONE detector shared across the two cameras
            # (one batched GPU request per perception tick, one local ORT session only if the
            # remote GPU worker is unavailable); no pose model is loaded (never used here)
            shared_det = None
            for s in ('right', 'left'):
                cam = '%s_wrist_camera' % s
                self.cam_io[s] = P.WristCameraIO(self.render, self.model, self.data, cam)
                self.perc[s] = P.WristPerception(self.model, self.data, cam_name=cam, det_conf=det_conf,
                                                 det=shared_det)
                if shared_det is None:
                    shared_det = self.perc[s].det
                # robot collision geoms are excluded from the wrist depth raycast (geom group filter
                # in the MJCF), so depth only measures the scene; keep everything beyond 3 cm
                self.perc[s].min_depth = 0.03
                # remember last-seen object poses for ~4 s so the policy is not blind when the
                # wrist camera turns away from the bin
                self.perc[s].tracker.max_miss = 40
                # static bin interior (from scene discovery): drops bin walls / table / floor points
                self.perc[s].region = (self.ix0, self.ix1, self.iy0, self.iy1, self.floor_top)

        # ---------- state ----------
        self.steps = 0
        self.done = False
        self.tcp = {s: np.zeros(3) for s in SIDES}
        self.Rtcp = {s: np.eye(3) for s in SIDES}
        self.forces = {s: np.zeros(2) for s in SIDES}
        self.grip_q = {s: 0.0 for s in SIDES}
        self.tgt_pos = {s: np.zeros(3) for s in SIDES}
        self.tgt_R = {s: np.eye(3) for s in SIDES}
        self.q_cmd = {s: None for s in SIDES}
        self.tcp_vel = {s: np.zeros(3) for s in SIDES}
        self.prev_action = np.zeros(ACT_DIM)
        self.gt = {}
        self.z0 = {}
        self.focus = {'right': None, 'left': None}
        self.obj_map = []          # fused world-frame object map from both wrist cameras
        self.prev_phi = 0.0
        self.phi = 0.0
        self.ever_lifted = set()
        self.ever_grasped = set()
        self.lift_prog = {}
        self.milestones = set()
        self.obj_ms = {}
        self.ok_count = {}
        self.orient_count = {}
        self.placed = set()
        self.airborne = set()
        self._held_prev = set()
        self.last_grasp_step = 0
        self._held_streak = 0
        self.held = set()          # names currently pinched (internal GT helper for reward)
        self.held_by = {'right': set(), 'left': set()}
        self.held_est = {s: {'active': False, 'kind': 'box', 'center': np.zeros(3), 'R': np.eye(3),
                             'front_conf': 0.0, 'conf': 0.0, 'z_grasp': None, 'lifted': False,
                             'pad': None, 'pinch_cnt': 0, 'rel_cnt': 0, 'last_step': None}
                         for s in SIDES}
        self.held_rel_R = {s: R_HELD_PRIOR.copy() for s in SIDES}
        self.held_rel_name = {s: None for s in SIDES}
        self.obs = np.zeros(OBS_DIM)
        self.critic_obs = np.zeros(CRITIC_OBS_DIM)
        self.info = {}

    # ------------------------------------------------------------------ helpers
    def _solve_obs_pose(self):
        # per-arm observe pose: right arm over the bin centre, left arm front-left looking at the
        # left bin column (each wrist camera must see the objects its arm is responsible for)
        obs = {}
        for side, pos, yaw in (('right', np.array([self.bin_center[0], 2.40, 0.90]), 0.0),
                               ('left', np.array([self.bin_center[0] - 0.13, 2.38, 0.92]), -0.14)):
            q, pe, ae = self.ik.solve_best(side, pos, yaw, restarts=60, seed=3)
            if pe > 0.004 or ae > 0.03:
                raise RuntimeError('observe pose IK failed side=%s pe=%.4f ae=%.4f' % (side, pe, ae))
            obs[side] = q
        return obs

    def close(self):
        try:
            if self.render is not None:
                self.render.close()
        except Exception:
            pass
        self.render = None

    def _q_arm(self, side):
        return np.array([float(np.asarray(j.get_dof_pos(self.data), dtype=float)[0]) for j in self.arm_joints[side]])

    def _set_arm(self, side, q, grip_q=0.0):
        for j, a, v in zip(self.arm_joints[side], self.arm_acts[side], q):
            j.set_dof_pos(self.data, np.array([float(v)]))
            j.set_dof_vel(self.data, np.array([0.0]))
            a.set_ctrl(self.data, float(v))
        self.grip_joint[side].set_dof_pos(self.data, np.array([float(grip_q)]))
        self.grip_joint[side].set_dof_vel(self.data, np.array([0.0]))
        self.grip_act[side].set_ctrl(self.data, float(grip_q))

    def _hold_step(self, n=1):
        for _ in range(n):
            for wa in self.wheel_acts:
                wa.set_ctrl(self.data, 0.0)
            self.model.step(self.data)

    def _sync_ik(self):
        bp = np.asarray(self.fb_base.get_translation(self.data), dtype=float)
        bq = np.asarray(self.fb_base.get_rotation(self.data), dtype=float)
        extra = {n: float(np.asarray(self.rest_q_map[n])[0]) for n in self.ik._sync_joints if n in self.rest_q_map}
        self.ik.sync(bp, bq, extra_q=extra)
        return bp, bq

    def _fk(self, side):
        q = self._q_arm(side)
        return self.ik.fk(side, q)

    def _update_proprio(self):
        bp, bq = self._sync_ik()
        self.base_pos = bp
        self.base_quat = bq
        f = np.asarray(self.model.get_link_net_contact_forces(self.data), dtype=float)
        for s in SIDES:
            self.tcp[s], self.Rtcp[s] = self._fk(s)
            self.forces[s] = np.array([float(np.linalg.norm(f[i, :3])) for i in self.finger_links[s]])
            self.grip_q[s] = float(np.asarray(self.grip_joint[s].get_dof_pos(self.data), dtype=float)[0])

    def _obj_pose(self, name):
        p = np.asarray(self.obj_fb[name].get_translation(self.data), dtype=float)
        R = quat_xyzw_to_mat(np.asarray(self.obj_fb[name].get_rotation(self.data), dtype=float))
        return p, R

    # ------------------------------------------------------------------ episode setup
    def _reset_robot(self):
        bp = self.sc['base_pose']
        self.fb_base.set_translation(self.data, np.array([bp[0], bp[1], self.rest_base_z]))
        self.fb_base.set_rotation(self.data, quat_from_yaw(bp[2]))
        self.fb_base.set_global_linear_velocity(self.data, np.zeros(3))
        self.fb_base.set_global_angular_velocity(self.data, np.zeros(3))
        for j, a, q in zip(self.hold_joints, self.hold_acts, self.rest_q):
            j.set_dof_pos(self.data, q)
            j.set_dof_vel(self.data, np.zeros_like(q))
            a.set_ctrl(self.data, float(q[0]))
        for wj, wa in zip(self.wheel_joints, self.wheel_acts):
            wj.set_dof_vel(self.data, np.zeros(1))
            wa.set_ctrl(self.data, 0.0)
        for s in SIDES:
            self._set_arm(s, self.q_obs[s], 0.0)

    def _place_objects(self, rng, curriculum, distribution=None):
        """Curriculum-staged slot placement (2 box columns x 3 rows, 3 per arm, no stacking):
        stage 0: one light box per arm in the front row, tiny yaw jitter
        stage 1: two boxes per arm (front + middle rows), moderate yaw jitter
        stage 2: six medicines (4 boxes + 2 bottles in the back row), random yaw +-17 deg
        Columns are pushed outward so the open gripper (fingers at +-0.0685 inner / +-0.089 outer
        reach) clears both the bin walls and the neighbouring column's boxes.

        v38 distribution (distribution_params): 'current' (default)
        keeps the ranges AND the RNG draw sequence above exactly --
        yaw, slot xy jitter, then per-object tilt xy, nothing else.
        'extended' widens yaw to +-0.45 rad and tilt to +-0.15 rad
        (skill_cfg.SCENE_TIERS['extended'], the skill_env extended
        tier), adds a uniform +-0.015 m xy perturbation per box
        (drawn only in extended, after that box's slot jitter), and
        clips the result inside the bin by the rotated half-extent
        with rest height floor+ext_z+0.002 -- at tilt 0.15 the old
        floor+half_h height would penetrate the floor and pop out
        during the settle hold (same fix as skill_env._randomize_poses)."""
        if distribution is None:
            distribution = getattr(self, 'distribution', 'current')
        par = distribution_params(curriculum, distribution)
        yaw_rng = par['yaw_range']
        tilt_rng = par['tilt_range']
        pos_xy = par['pos_xy_m']
        jit = par['slot_xy_jitter']
        boxes = [o for o in self.objs if o['kind'] == 'box']
        bottles = [o for o in self.objs if o['kind'] == 'bottle']
        cols_x = [self.ix0 + 0.088, self.ix1 - 0.088]
        rows_y = [self.iy0 + 0.030, self.bin_center[1], self.iy1 - 0.030]
        if curriculum <= 0:
            light = [o for o in boxes if o.get('name') in ('clutter_box_01', 'clutter_box_03')]
            active = light
            assign = [('left', 0, light[0]), ('right', 0, light[1])]
        elif curriculum == 1:
            active = boxes[:4]
            assign = [('left', 0, boxes[0]), ('left', 1, boxes[1]),
                      ('right', 0, boxes[2]), ('right', 1, boxes[3])]
        else:
            n_bot = min(2, len(bottles))
            n_box = min(6 - n_bot, len(boxes))
            active = boxes[:n_box] + bottles[:n_bot]
            assign = [('left', 0, boxes[0]), ('left', 1, boxes[1]),
                      ('right', 0, boxes[2]), ('right', 1, boxes[3]),
                      ('left', 2, bottles[0]), ('right', 2, bottles[1])]
        names = {o['name'] for o in active}
        yaws = {}
        pos = {}
        for s_arm, r, o in assign:
            ci = 0 if s_arm == 'left' else 1
            sx, sy = cols_x[ci], rows_y[r]
            yaws[o['name']] = float(rng.uniform(-yaw_rng, yaw_rng))
            px = sx + float(rng.uniform(-jit, jit))
            py = sy + float(rng.uniform(-jit, jit))
            if pos_xy > 0.0:   # extended only; current draws nothing here
                px += float(rng.uniform(-pos_xy, pos_xy))
                py += float(rng.uniform(-pos_xy, pos_xy))
            pos[o['name']] = np.array(
                [px, py, self.floor_top + self.half_h[o['name']] + 0.002])
        for o in self.objs:
            n = o['name']
            b = self.obj_fb[n]
            if n not in names:
                b.set_translation(self.data, self.park_pos[n])
                b.set_rotation(self.data, np.array([0.0, 0.0, 0.0, 1.0]))
            else:
                R0 = rot_z(yaws[n])
                tilt = axis_angle([1, 0, 0],
                                  float(rng.uniform(-tilt_rng, tilt_rng))) @ \
                    axis_angle([0, 1, 0],
                               float(rng.uniform(-tilt_rng, tilt_rng))) @ R0
                p = pos[n]
                if pos_xy > 0.0:
                    # extended: keep the rotated box inside the bin and
                    # resting on its rotated extent (see docstring)
                    half = 0.5 * np.asarray(o['size'], dtype=float)
                    ext = np.abs(tilt) @ half
                    p = p.copy()
                    for ax, (lo_b, hi_b) in enumerate(
                            ((self.ix0, self.ix1), (self.iy0, self.iy1))):
                        lo = lo_b + ext[ax] + 0.002
                        hi = hi_b - ext[ax] - 0.002
                        p[ax] = float(np.clip(p[ax], lo, hi)) if lo <= hi \
                            else 0.5 * (lo_b + hi_b)
                    p[2] = self.floor_top + float(ext[2]) + 0.002
                b.set_translation(self.data, p)
                b.set_rotation(self.data, rot_to_quat_xyzw(tilt))
            b.set_global_linear_velocity(self.data, np.zeros(3))
            b.set_global_angular_velocity(self.data, np.zeros(3))
        self.active = [o['name'] for o in active]
        return self.active

    def reset(self, seed=None, curriculum=None, distribution=None):
        if seed is not None:
            self.seed = int(seed)
            self.rng = np.random.default_rng(self.seed)
        if curriculum is not None:
            self.curriculum = int(curriculum)
        if distribution is not None:
            # per-episode ablation switch; validated before any state
            # changes so a bad name cannot half-reset the env
            distribution_params(self.curriculum, distribution)
            self.distribution = distribution
        rng = self.rng
        # clear any "failed" numerical status left by a previous episode's hard contact spike
        # (MotrixSim requires resetting failed states before the data is reused)
        try:
            self.data.reset(self.model)
        except Exception:
            pass
        self._reset_robot()
        self._place_objects(rng, self.curriculum)
        self._hold_step(45)                 # let the pile settle
        self._reset_robot()                 # re-assert the observe pose (teleport arms only)
        self._hold_step(8)
        self.steps = 0
        self.done = False
        self._crush_penalized = set()
        self.prev_action = np.zeros(ACT_DIM)
        self.ever_lifted = set()
        self.ever_grasped = set()
        self.lift_prog = {n: 0.0 for n in self.active}
        self.milestones = set()
        self.obj_ms = {n: set() for n in self.active}
        self.ok_count = {n: 0 for n in self.active}
        self.orient_count = {n: 0 for n in self.active}
        self.placed = set()
        self.disturbed = set()
        self.placed_by = {'right': False, 'left': False}
        self.airborne = set()
        self._held_prev = set()
        self.last_grasp_step = 0
        self._held_streak = 0
        self.held = set()
        self.shield_triggers = {s: 0 for s in SIDES}
        self.shield_crush_triggers = {s: 0 for s in SIDES}
        self._shield_step = [0, 0]
        self._prev_forces = {s: np.zeros(2) for s in SIDES}
        self.hard_clamp_triggers = {s: 0 for s in SIDES}
        self._clamp_step = [0, 0]
        self.anti_windup_triggers = {s: 0 for s in SIDES}
        self.shield_escape_triggers = {s: 0 for s in SIDES}
        self._escape_latched = {s: False for s in SIDES}
        # v36 guard counters (108号 logging): escape hold vs latch,
        # IK rejects, q step limiting, crush streak per arm
        self.escape_hold_steps = {s: 0 for s in SIDES}
        self.ik_reject_triggers = {s: 0 for s in SIDES}
        self.q_step_limit_triggers = {s: 0 for s in SIDES}
        self._crush_streak = {s: 0 for s in SIDES}
        self._v36_expert_lead = False
        # v37 (111号): extreme-escape latch counters + previous
        # pre-step fmax per arm (expert df>=25N rise term)
        self.v37_expert_extreme_triggers = {s: 0 for s in SIDES}
        self.v37_policy_extreme_triggers = {s: 0 for s in SIDES}
        self._v37_prev_fmax = {s: None for s in SIDES}
        self._held_steps = {s: 0 for s in SIDES}      # v5 grasp-no-lift ramp
        self._force_streak = {s: 0 for s in SIDES}    # v8 sustained over-force
        self._force_cum_over = {s: 0 for s in SIDES}  # v9 transient budget use
        self._peak_force_ep = 0.0                     # v8 18N crossing charge
        self._lift_best_z = {n: 0.0 for n in self.active}  # v5 lift shaping (max progress)
        self.held_by = {'right': set(), 'left': set()}
        self.held_est = {s: {'active': False, 'kind': 'box', 'center': np.zeros(3), 'R': np.eye(3),
                             'front_conf': 0.0, 'conf': 0.0, 'z_grasp': None, 'lifted': False,
                             'pad': None, 'pinch_cnt': 0, 'rel_cnt': 0, 'last_step': None}
                         for s in SIDES}
        self.held_rel_R = {s: R_HELD_PRIOR.copy() for s in SIDES}
        self.held_rel_name = {s: None for s in SIDES}
        self.focus = {'right': None, 'left': None}
        self.obj_map = []          # fused world-frame object map from both wrist cameras
        self.prev_phi = 0.0
        self.phi = 0.0
        self._update_proprio()
        self.tcp_obs = {s: self.tcp[s].copy() for s in SIDES}     # observe-pose TCP (per arm)
        self.R_obs = {s: self.Rtcp[s].copy() for s in SIDES}
        self.tgt_pos = {s: self.tcp[s].copy() for s in SIDES}
        self.tgt_R = {s: self.Rtcp[s].copy() for s in SIDES}
        self.q_cmd = {s: self._q_arm(s) for s in SIDES}
        self.tcp_vel = {s: np.zeros(3) for s in SIDES}
        self.gt = {n: self._obj_pose(n) for n in self.active}
        self.z0 = {n: float(self.gt[n][0][2]) for n in self.active}
        self._assign_slots()
        # perception
        for s in SIDES:
            self.perc_objects_by_side[s] = []
            self.perc_raw_by_side[s] = 0
            self.last_rgb_by_side[s] = None
            self.last_depth_by_side[s] = None
        self.perc_objects = []
        self.last_perc_step = -10 ** 9
        if self.use_perception:
            for s in SIDES:
                self.perc[s].tracker.reset()
            self._perceive()
        else:
            self._perceive_gt()
        self._update_focus()
        self.prev_phi = float(sum(self._phi_obj(n) for n in self.active))
        self.phi = self.prev_phi
        self._build_obs()
        self.info = {'success': False, 'steps': 0, 'fail': None, 'phi': self.phi,
                     'distribution': getattr(self, 'distribution', 'current'),
                     'curriculum': self.curriculum}
        return self.obs.copy(), self.info

    def _assign_slots(self, rng=None):
        """Each active object gets its own target pad (v10 identity source).

        Default 'position' (unchanged): arm by bin half, objects sorted by
        bin y take that arm's pads in canonical order. Manifest identity
        block {"identity": {"source": ..., "map": {...}}} switches to
        manifest/scene_name/ocr assignment (identity.py) -- contest
        scoring is by drug identity, so a shuffled hidden scene must not
        be assigned by row. Non-position sources raise on unresolved
        objects instead of silently falling back to position."""
        self.arm_of = {}
        self.slot_of = {}
        cx = 0.5 * (self.ix0 + self.ix1)
        source, id_map = _identity.identity_config(
            getattr(self, 'man_data', None),
            override_source=getattr(self, 'identity_source', None),
            override_map=getattr(self, 'identity_map', None))
        self.identity_source_resolved = source
        objects = [{'name': n, 'center': self.gt[n][0],
                    'kind': self.kind.get(n),
                    'drug_name': self.obj_by_name.get(n, {}).get('drug_name')}
                   for n in self.active]
        assigned = _identity.assign_slots(
            objects, self.pads_by_arm, cx, source=source,
            identity_map=id_map,
            ocr_labels=getattr(self, 'ocr_labels', None),
            all_pads=self.slots)
        for n, (arm, pad) in assigned.items():
            self.arm_of[n] = arm
            self.slot_of[n] = pad

    # ------------------------------------------------------------------ perception
    def _perceive(self):
        cap = {s: self.cam_io[s].capture() for s in SIDES}
        # both wrist images go to the GPU detector in ONE batched request (infer_batch)
        dets_by = {}
        try:
            dl = self.perc['right'].det.infer_batch([cap['right'][0], cap['left'][0]])
            dets_by = {'right': dl[0], 'left': dl[1]}
        except Exception as exc:
            # the detector itself retries / falls back to CPU internally; if it still fails,
            # keep going with the previous tracks (aged) instead of killing the episode
            if self.steps - getattr(self, '_last_det_warn', -10 ** 9) > 50:
                self._last_det_warn = self.steps
                print('[env] detect failed at step %d: %r -> keep previous tracks' % (self.steps, exc),
                      flush=True)
            dets_by = {}
        for s in SIDES:
            rgb, depth, cam_pose = cap[s]
            a_w = self.Rtcp[s] @ self.ik.arm[s]['B_l'][:, 0]
            try:
                res = self.perc[s].estimate(rgb, depth, cam_pose, use_tracker=True, use_pose=False,
                                            gripper_tcp=self.tcp[s], approach=a_w,
                                            dets=dets_by.get(s))
                self.perc_objects_by_side[s] = res['objects']
                self.perc_raw_by_side[s] = res['n_raw']
            except Exception as exc:
                if self.steps - getattr(self, '_last_det_warn', -10 ** 9) > 50:
                    self._last_det_warn = self.steps
                    print('[env] perceive failed (%s) at step %d: %r -> keep previous tracks' % (
                        s, self.steps, exc), flush=True)
                # age the existing tracks so stale objects eventually drop out
                aged = []
                for t in self.perc_objects_by_side.get(s, []):
                    t = dict(t)
                    t['miss'] = int(t.get('miss', 0)) + 1
                    if t['miss'] <= self.perc[s].tracker.max_miss:
                        aged.append(t)
                self.perc_objects_by_side[s] = aged
                self.perc_raw_by_side[s] = 0
            self.last_rgb_by_side[s] = rgb
            self.last_depth_by_side[s] = np.array(depth[..., 0], dtype=float).copy()
        self._update_obj_map()
        self.perc_objects = self.perc_objects_by_side['right']
        self.perc_raw = self.perc_raw_by_side['right']
        self.last_rgb = self.last_rgb_by_side['right']
        self.last_depth = self.last_depth_by_side['right']
        self.last_perc_step = self.steps
        return self.perc_objects

    def _update_obj_map(self):
        """Fuse the two wrist cameras' 3D estimates (depth + YOLO) into one persistent world-frame
        object map. Objects stay in the map with their last known coordinates when neither camera
        sees them (e.g. an arm lifted up), so the policy always knows where the medicines are."""
        if not hasattr(self, 'obj_map'):
            self.obj_map = []
        fresh = []
        held_c0 = [self.held_est[s]['center'] for s in SIDES if self.held_est[s]['active']]
        for s in SIDES:
            for t in self.perc_objects_by_side[s]:
                if t.get('miss', 0) > 0:
                    continue
                c0 = np.asarray(t['center'], dtype=float)
                # ignore floor fragments and airborne (held) detections; pose-oracle
                # entries are exact, and a side-lying box centre (~+12.5 mm) sits
                # on the old +12 mm bound, so gt_pose bypasses the z filter (v6)
                if t.get('source') != 'gt_pose' and \
                        (c0[2] < self.floor_top + 0.012 or c0[2] > self.floor_top + 0.10):
                    continue
                if any(float(np.linalg.norm(c0 - hc)) < 0.06 for hc in held_c0):
                    continue
                fresh.append((s, t))
        used = set()
        cx = 0.5 * (self.ix0 + self.ix1)
        own_ttl = 2 * int(getattr(self, 'perception_every', 8))
        for s, t in fresh:
            c = np.asarray(t['center'], dtype=float)
            owner = 'left' if c[0] < cx else 'right'   # the camera on the object's own side
            best = None
            for i, e in enumerate(self.obj_map):
                if i in used or e['kind'] != t['kind']:
                    continue
                d = float(np.linalg.norm(e['center'] - c))
                if d < 0.05 and (best is None or d < best[0]):
                    best = (d, i)
            if best is not None:
                i = best[1]
                e = self.obj_map[i]
                # the far camera sees the object at a grazing angle and its estimate is biased
                # by ~1 cm in x (enough to pinch the box end / miss it): while the own-side
                # camera has seen this object recently, ignore the far camera's samples
                if s != owner and (self.steps - int(e.get('own_seen', -10 ** 9))) <= own_ttl:
                    continue
                used.add(i)
                if s == owner:
                    e['own_seen'] = self.steps
                # median of the last 5 fresh estimates: rejects 1-2cm jitter from partial occlusion
                samp = e.setdefault('samples', [])
                if samp:
                    c_med = np.median(np.stack(samp), axis=0)
                    if float(np.linalg.norm(c - c_med)) > 0.04:
                        samp.clear()          # the object really moved: restart the window
                samp.append(c.copy())
                if len(samp) > 5:
                    del samp[0]
                e['center'] = np.median(np.stack(samp), axis=0)
                e['up'] = np.asarray(t['up'], dtype=float)
                # both cameras may see the same object in one frame: keep the *most confident*
                # front estimate (the far camera sees the marker at a grazing angle and would
                # otherwise overwrite a clear 0.95 with ~0.3 and starve the expert's feasibility)
                if float(t['front_conf']) >= float(e.get('front_conf', 0.0)):
                    e['front'] = np.asarray(t['front'], dtype=float)
                    e['front_conf'] = float(t['front_conf'])
                e['conf'] = float(t['conf'])
                e['dims'] = t.get('dims', e.get('dims'))
                e['geom_conf'] = float(t.get('geom_conf', e.get('geom_conf', 0.0)))
                e['source'] = t.get('source', e.get('source', 'yolo'))
                if t.get('name') is not None:
                    e['name'] = t['name']  # v36: pose-oracle identity
                e['n_pts'] = int(t.get('n_pts', 0))
                e['top_z'] = t.get('top_z')
                e['last_seen'] = self.steps
                e['seen_by'] = s
                e['hits'] = int(e.get('hits', 1)) + 1
            else:
                self.obj_map.append({
                    'center': c.copy(), 'kind': t['kind'],
                    'up': np.asarray(t['up'], dtype=float), 'front': np.asarray(t['front'], dtype=float),
                    'front_conf': float(t['front_conf']), 'conf': float(t['conf']),
                    'dims': t.get('dims'), 'geom_conf': float(t.get('geom_conf', 0.0)),
                    'source': t.get('source', 'yolo'),
                    'name': t.get('name'),
                    'n_pts': int(t.get('n_pts', 0)), 'top_z': t.get('top_z'),
                    'last_seen': self.steps, 'seen_by': s, 'samples': [c.copy()], 'hits': 1,
                    'own_seen': self.steps if s == owner else -10 ** 9})
        # drop entries picked up (held) or moved out of the bin (placed on a pad)
        bx0, bx1 = self.bin_center[0] - 0.19, self.bin_center[0] + 0.19
        by0, by1 = self.bin_center[1] - 0.14, self.bin_center[1] + 0.14
        held_c = [self.held_est[s]['center'] for s in SIDES if self.held_est[s]['active']]
        keep = []
        unconfirmed_ttl = 2 * int(getattr(self, 'perception_every', 8))
        for e in sorted(self.obj_map, key=lambda x: -x['last_seen']):
            c = e['center']
            # a one-off detection that was never confirmed by a second frame is a false positive
            # (e.g. YOLO firing on the gripper while carrying an object); it must not linger in
            # the map and block the expert's approach corridors forever
            if int(e.get('hits', 1)) < 2 and self.steps - e['last_seen'] > unconfirmed_ttl:
                continue
            if not (bx0 <= c[0] <= bx1 and by0 <= c[1] <= by1):
                continue
            if e.get('source') != 'gt_pose' and \
                    (c[2] < self.floor_top + 0.012 or c[2] > self.floor_top + 0.10):
                continue
            if any(float(np.linalg.norm(c - hc)) < 0.045 for hc in held_c):
                continue
            # merge near-duplicate entries (same object seen slightly differently by the two cameras)
            if any(m['kind'] == e['kind'] and float(np.linalg.norm(m['center'] - c)) < 0.035
                   for m in keep):
                continue
            keep.append(e)
        self.obj_map = keep

    def _perceive_gt(self):
        """Pose-oracle perception: read the active medicine-box poses directly (allowed by the
        competition rules) and feed them into the same object map as the camera pipeline, so a
        pose-input policy can be trained/evaluated without wrist cameras or YOLO."""
        cx = 0.5 * (self.ix0 + self.ix1)
        self.perc_objects_by_side = {s: [] for s in SIDES}
        self.perc_raw_by_side = {s: 0 for s in SIDES}
        for n in self.active:
            p, R = self._obj_pose(n)
            p = np.asarray(p, dtype=float)
            R = np.asarray(R, dtype=float)
            size = np.asarray(self.obj_by_name[n]['size'], dtype=float)
            extent_z = float(np.abs(R[2, :]) @ (0.5 * size))
            t = {'kind': self.kind.get(n, 'box'), 'center': p,
                 'up': R[:, 2].copy(), 'front': (-R[:, 1]).copy(),
                 'front_conf': 1.0, 'conf': 1.0, 'n_pts': 12, 'miss': 0,
                 'geom_conf': 1.0, 'source': 'gt_pose', 'name': n,
                 'top_z': float(p[2] + extent_z), 'dims': size.copy()}
            side = 'left' if p[0] < cx else 'right'
            self.perc_objects_by_side[side].append(t)
            self.perc_raw_by_side[side] += 1
        self.last_perc_step = self.steps
        self._update_obj_map()
        self.perc_objects = self.perc_objects_by_side['right']
        self.perc_raw = self.perc_raw_by_side['right']

    # ------------------------------------------------------------------ focus / held
    def _pinch_point(self, side='right'):
        a_w = self.Rtcp[side] @ self.ik.arm[side]['B_l'][:, 0]
        return self.tcp[side] + self.pinch_ahead * a_w

    def _update_focus(self):
        """GT helper for reward: per-arm held set and the object each arm is working on."""
        held = set()
        self.held_by = {'right': set(), 'left': set()}
        for s in SIDES:
            pp = self._pinch_point(s)
            closed = self.grip_q[s] > GRIP_CLOSED_Q
            for n in self.active:
                p, _ = self.gt[n]
                if closed and self.forces[s].min() > GRIP_CONTACT_F and \
                        float(np.linalg.norm(p - pp)) < 0.045:
                    held.add(n)
                    self.held_by[s].add(n)
        self.held = held
        for s in SIDES:
            cand = [n for n in self.active if self.arm_of.get(n) == s and n not in self.placed]
            hb = sorted(self.held_by[s] & set(cand)) or sorted(self.held_by[s])
            if hb:
                # v36: keep the previously focused held box while it
                # stays held -- sorted() let a peer box (01) steal
                # focus from the grasped box (03) mid-lift (108号)
                prev = self.focus.get(s)
                self.focus[s] = prev if prev in hb and os.environ.get(
                    'EPR_V36_TARGET_LATCH', '1') != '0' else hb[0]
            else:
                pp = self._pinch_point(s)
                best, bd = None, 1e9
                for n in cand:
                    d = float(np.linalg.norm(self.gt[n][0] - pp))
                    if d < bd:
                        best, bd = n, d
                self.focus[s] = best
            # proprioceptive held-object estimate (sensor-based, for actor obs)
            self._update_held_est(s)

    def _held_onset(self, s):
        """Grasp-onset snapshot for arm `s`, perception only (no GT): the nearest wrist track
        within 0.06 m of the pinch point (None if nothing is perceived there -> not a real
        grasp), its relative rotation/kind/conf, and the target pad locked from the sensor
        `_sensor_slots` assignment (nearest assigned object to the track, else the default pad)."""
        pp = self._pinch_point(s)
        best = None
        for t in self.perc_objects_by_side[s]:
            d = float(np.linalg.norm(t['center'] - pp))
            if d < 0.06 and (best is None or d < best[0]):
                best = (d, t)
        if best is None:
            return None
        t = best[1]
        rel = R_HELD_PRIOR.copy()
        fconf = 0.0
        kind = 'box'
        conf = 1.0
        if t['front_conf'] > 0.15:
            # object frame from perceived up/front: X = front x up ... build [X, Y, Z]
            up = t['up'] / (np.linalg.norm(t['up']) + 1e-9)
            fr = t['front'] - float(t['front'] @ up) * up
            fr = fr / (np.linalg.norm(fr) + 1e-9)
            Y = -fr
            X = np.cross(Y, up)
            R_obj = np.column_stack([X, Y, up])
            rel = self.Rtcp[s].T @ R_obj     # object frame expressed in the gripper base frame
            fconf = float(t['front_conf'])
            kind = t['kind']
            conf = float(t['conf'])
        # 锁存目标垫：该臂感知"物体->垫"分配中距感知 track 最近的物体所对应的垫，匹配不到用默认垫
        pads = self.pads_by_arm.get(s) or [sl for sl in self.slots if sl['arm'] == s] or self.slots
        pad = pads[0]
        tc = np.asarray(t['center'], dtype=float)
        best_pad = None
        for e, sl in self._sensor_slots(s):
            d = float(math.hypot(tc[0] - float(e['center'][0]), tc[1] - float(e['center'][1])))
            if d <= 0.06 and (best_pad is None or d < best_pad[0]):
                best_pad = (d, sl)
        if best_pad is not None:
            pad = best_pad[1]
        return {'rel': rel, 'kind': kind, 'fconf': fconf, 'conf': conf,
                'pad': pad, 'name': t.get('name')}

    def _update_held_est(self, s):
        """Estimate the object held by arm `s` from proprioception + memory of the grasp.

        纯传感器判定（不读 GT held_by），带去抖/滞回：
          * 激活：连续 HELD_ON_STEPS 步满足"夹爪开度 > GRIP_CLOSED_Q 且两指节接触力 min >
            GRIP_CONTACT_F"，且 pinch 点 0.06 m 内有感知 track（排除夹箱壁/货架/另一只手的
            伪夹持）；激活时由感知 track 估相对旋转 held_rel_R 并锁存目标垫 'pad'；
          * 释放：连续 HELD_OFF_STEPS 步不满足夹持条件才清空（搬运中接触力瞬时跌落不会
            打断估计）；释放清空 pad/lifted/z_grasp；
          * lifted 在本次夹持期间锁存不回落，z_grasp 只在本次夹持首次激活时记录；
          * 之后中心/姿态由 FK 更新。`_update_held_est` 每步被调用两次（_update_focus 与
            step 末尾）：用 self.steps 去重，同一步第二次调用只做 FK 更新，不改去抖计数/锁存。"""
        he = self.held_est[s]
        pinched = (self.grip_q[s] > GRIP_CLOSED_Q) and \
            (float(self.forces[s].min()) > GRIP_CONTACT_F)
        first_call = (he.get('last_step') != self.steps)
        if first_call:
            he['last_step'] = self.steps
            if pinched:
                he['pinch_cnt'] = int(he.get('pinch_cnt', 0)) + 1
                he['rel_cnt'] = 0
            else:
                he['rel_cnt'] = int(he.get('rel_cnt', 0)) + 1
                he['pinch_cnt'] = 0
        if not he['active']:
            if first_call and int(he.get('pinch_cnt', 0)) >= HELD_ON_STEPS:
                onset = self._held_onset(s)
                if onset is None:
                    # 附近没有感知物体（夹箱壁 / 另一只手等）：不激活，重新计数
                    he['pinch_cnt'] = 0
                else:
                    self.held_rel_R[s] = onset['rel']
                    self.held_rel_name[s] = onset['kind']
                    he.update({'active': True, 'kind': onset['kind'], 'center': np.zeros(3),
                               'R': np.eye(3), 'front_conf': onset['fconf'],
                               'conf': onset['conf'],
                               # 纯传感器抬升记忆：抓取时刻 FK 中心高度 + 本次夹持锁存的垫
                               'z_grasp': None, 'lifted': False, 'pad': onset['pad'],
                               'name': onset.get('name')})
            if not he['active']:
                return
        elif first_call and int(he.get('rel_cnt', 0)) >= HELD_OFF_STEPS:
            # released: forget the held object
            he.update({'active': False, 'pad': None, 'pinch_cnt': 0, 'rel_cnt': 0,
                       'name': None})
            self.held_rel_name[s] = None
            return
        # update with FK
        R_est = self.Rtcp[s] @ self.held_rel_R[s]
        a_w = self.Rtcp[s] @ self.ik.arm[s]['B_l'][:, 0]
        zoff = self.grasp_z_off[self.held_rel_name[s] or 'box']
        center = self.tcp[s] + self.pinch_ahead * a_w - np.array([0.0, 0.0, zoff])
        if he.get('z_grasp') is None:
            he['z_grasp'] = float(center[2])
        # 纯传感器抬升判定：FK 估计中心相对抓取时刻升高超过阈值（与 GT ever_lifted 的 0.05 m 一致）
        if float(center[2]) - float(he['z_grasp']) > HELD_LIFT_DZ:
            he['lifted'] = True
        he['active'] = True
        he['center'] = center
        he['R'] = R_est

    def _held_by(self, side):
        return len(self.held_by.get(side, ())) > 0

    # ------------------------------------------------------------------ reward
    def _phi_obj(self, name):
        """Staged potential for one object; the arm that owns it (arm_of) is the actor."""
        if name is None or name not in self.gt:
            return 0.0
        s = self.arm_of.get(name, 'right')
        sl = self.slot_of.get(name) or self.slots[0]
        p, R = self.gt[name]
        kind = self.kind[name]
        zoff = self.grasp_z_off[kind]
        g = p + np.array([0.0, -self.pinch_ahead, zoff])
        tcp = self.tcp[s]
        d_app = float(np.linalg.norm(tcp - g))
        grasped = name in self.ever_grasped
        lifted = name in self.ever_lifted
        held = name in self.held
        # T-06: widen the approach shaping scale (0.25 -> 0.60 m) so phi has gradient from the
        # initial arm pose all the way into the bin, and widen the contact gate (0.07 -> 0.12 m).
        # T-06b (diag): add a sharp near-target term inside 6 cm (expert closes at d_app ~ 2 cm);
        # the far-only 0.60 m scale gave almost no potential gain for the final 3-8 cm approach.
        if grasped:
            phi1 = 0.15
        else:
            phi1 = 0.15 * (0.5 * _clip(1.0 - d_app / 0.60, 0.0, 1.0) +
                           0.5 * _clip(1.0 - d_app / 0.06, 0.0, 1.0))
        if grasped:
            phi2 = 0.15
        else:
            near = d_app < 0.12 or held
            fmin = float(self.forces[s].min()) if near else 0.0
            # T-06b (diag): reward closing the gripper near the object, not only contact force
            # (the policy hovered at d ~ 5-10 cm with cmd=-1.0 / grip_q=0 for the whole episode).
            close_frac = _clip((self.grip_q[s] - 0.05) / 0.45, 0.0, 1.0) if near else 0.0
            phi2 = 0.15 * (0.5 * _clip(fmin / 6.0, 0.0, 1.0) + 0.5 * close_frac)
        z_rel = float(p[2] - self.z0[name])
        lift_now = _clip(z_rel / 0.12, 0.0, 1.0) if held else 0.0
        self.lift_prog[name] = max(self.lift_prog.get(name, 0.0), lift_now)
        phi3 = 0.20 * self.lift_prog[name]
        up_z = float(R[2, 2])
        front = -R[:, 1]
        cos_front = float(-front[1])
        if lifted:
            phi4 = 0.20 * (0.5 * _clip((up_z - 0.60) / 0.37, 0.0, 1.0) +
                           0.5 * _clip((cos_front - 0.40) / 0.54, 0.0, 1.0))
            dxy = float(math.hypot(p[0] - sl['xy'][0], p[1] - sl['xy'][1]))
            phi5 = 0.15 * _clip(1.0 - dxy / 0.25, 0.0, 1.0)
            zerr = abs(float(p[2]) - (sl['z'] + self.half_h[name]))
            phi6 = 0.15 * _clip(1.0 - dxy / 0.06, 0.0, 1.0) * _clip(1.0 - zerr / 0.08, 0.0, 1.0)
        else:
            phi4 = phi5 = phi6 = 0.0
        return _clip(phi1 + phi2 + phi3 + phi4 + phi5 + phi6, 0.0, 1.0)

    def _check_placed(self, name):
        """GT check: resting on its own slot, upright, front -Y, released."""
        sl = self.slot_of.get(name) or self.slots[0]
        p, R = self.gt[name]
        up_z = float(R[2, 2])
        front = -R[:, 1]
        cos_front = float(-front[1])
        dxy = float(math.hypot(p[0] - sl['xy'][0], p[1] - sl['xy'][1]))
        zerr = abs(float(p[2]) - (sl['z'] + self.half_h[name]))
        rel = True
        for s in SIDES:
            if float(np.linalg.norm(p - self.tcp[s])) < 0.085 and self.grip_q[s] > 0.05:
                rel = False
        if name in self.held:
            rel = False
        return (dxy <= sl['r'] + 0.02) and (zerr <= 0.02) and (up_z > UPZ_OK) and \
            (cos_front > COSF_OK) and rel

    # ------------------------------------------------------------------ step
    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float).reshape(ACT_DIM), -1.0, 1.0)
        self._shield_step = [0, 0]
        self._clamp_step = [0, 0]
        if self.force_shield and _rate_limit_action is not None:
            a = _rate_limit_action(a, self.prev_action)
        if (self.force_shield and _force_shield_action is not None) or \
                (self.hard_clamp and _hard_clamp_action is not None):
            f_safe, f_crush = [], []
            for s in SIDES:
                kind_s = self.kind[self.focus[s]] if self.focus.get(s) else 'box'
                dims_s = None
                if _grasp_force_limits is not None:
                    # measured size of the nearest mapped object on this arm's side scales
                    # the limits (unseen medicines are not the reference size)
                    pp = self._pinch_point(s)
                    near = [e for e in getattr(self, 'obj_map', [])
                            if e.get('dims') is not None
                            and float(np.linalg.norm(np.asarray(e['center']) - pp)) < 0.09]
                    if near:
                        dims_s = min(near, key=lambda e: float(
                            np.linalg.norm(np.asarray(e['center']) - pp)))['dims']
                    fs_s, fc_s = _grasp_force_limits(kind_s, dims_s, self.F_safe, self.F_crush)
                else:
                    fs_s, fc_s = self.F_safe[kind_s], self.F_crush[kind_s]
                f_safe.append(fs_s)
                f_crush.append(fc_s)
            if self.force_shield and _force_shield_action is not None:
                a, self._shield_step = _force_shield_action(
                    a, [self.forces[s] for s in SIDES], [self.grip_q[s] for s in SIDES],
                    f_safe, f_crush, gripper_cmd_max=GRIPPER_CMD_MAX,
                    prev_forces=[self._prev_forces[s] for s in SIDES])
            # v5 hard clamp stacks on top: measured force >= F_safe freezes closing,
            # >= 0.75*F_crush e-stops. The predictive layer alone left crush at 10/20.
            if self.hard_clamp and _hard_clamp_action is not None:
                a, self._clamp_step = _hard_clamp_action(
                    a, [self.forces[s] for s in SIDES], [self.grip_q[s] for s in SIDES],
                    f_safe, f_crush, gripper_cmd_max=GRIPPER_CMD_MAX)
                for s, lvl in zip(SIDES, self._clamp_step):
                    if lvl >= 1:
                        self.hard_clamp_triggers[s] += 1
            self._prev_forces = {s: np.asarray(self.forces[s], dtype=float).copy()
                                 for s in SIDES}
            for s, lvl in zip(SIDES, self._shield_step):
                if lvl >= 1:
                    self.shield_triggers[s] += 1
                if lvl >= 2:
                    self.shield_crush_triggers[s] += 1
        # v37 dynamics split (111号, skill_cfg.v37_dynamics):
        # ClutterExpert.act(advance=True) flags the next env step as
        # expert-driven; consumed here so policy steps after expert
        # steps are model steps. Policy steps default to v33 dynamics
        # (EPR_V37_POLICY_V33=1: anti-windup off, shield escape only
        # at fmax>=10*F_crush, IK gate 0.05/0.30, q_step off);
        # expert steps keep v36 escape/IK/q_step with v35 windup by
        # default (EPR_V37_EXPERT_WINDUP) plus the expert extreme
        # layer (EPR_V37_EXPERT_EXTREME). Legacy switches
        # EPR_V35_SHIELD_ESCAPE / EPR_V36_SHIELD_ESCAPE /
        # EPR_V35_ANTI_WINDUP / EPR_V36_ANTI_WINDUP /
        # EPR_V36_IK_GATE / EPR_V36_Q_STEP_RAD are resolved inside
        # v37_dynamics (expert steps, and policy steps when
        # EPR_V37_POLICY_V33=0).
        _expert_lead = bool(getattr(self, '_v36_expert_lead', False))
        self._v36_expert_lead = False
        _dyn = _v37_dynamics(_expert_lead)
        # v35 shield escape latch (105号 B) / v36 sustained-crush
        # decision (108号): latch an active unwind until force falls
        # below half the crush limit (hysteresis). v37 routes the
        # decision through skill_cfg.v37_escape_decision; a latch set
        # on an expert/extreme step keeps executing on following
        # policy steps until the hysteresis clears (safety layer,
        # not policy dynamics).
        for i, s in enumerate(SIDES):
            lvl = max(self._shield_step[i], self._clamp_step[i])
            kind_s = self.kind[self.focus[s]] if self.focus.get(s) else 'box'
            fmax_s = float(self.forces[s].max())
            fc_s = float(self.F_crush[kind_s])
            if lvl >= 2 and fmax_s >= 0.8 * fc_s:
                self._crush_streak[s] += 1
            else:
                self._crush_streak[s] = 0
            if _shield_escape_step is None and \
                    _shield_escape_step_v36 is None:
                dec, _reason = 'none', 'none'
            else:
                dec, _reason = _v37_escape_decision(
                    _dyn, lvl, fmax_s,
                    getattr(self, '_v37_prev_fmax', {}).get(s),
                    fc_s, self._crush_streak[s])
            if dec == 'escape':
                if not self._escape_latched[s]:
                    self.shield_escape_triggers[s] += 1
                    if _reason == 'expert_extreme':
                        self.v37_expert_extreme_triggers[s] += 1
                    elif _reason == 'policy_extreme':
                        self.v37_policy_extreme_triggers[s] += 1
                self._escape_latched[s] = True
            elif dec == 'hold':
                self.escape_hold_steps[s] += 1
                if self._escape_latched[s] and fmax_s < 0.5 * fc_s:
                    self._escape_latched[s] = False
            elif self._escape_latched[s] and fmax_s < 0.5 * fc_s:
                self._escape_latched[s] = False
            self._v37_prev_fmax[s] = fmax_s
        self.steps += 1
        for i, side in enumerate(SIDES):
            idx = i * 7
            prev_pos = self.tgt_pos[side].copy()
            prev_R = self.tgt_R[side].copy()
            kind_s = self.kind[self.focus[side]] \
                if self.focus.get(side) else 'box'
            fmax_s = float(self.forces[side].max())
            _v35_aw = _dyn['windup'] == 'v35' \
                and _clamp_target_pose is not None
            _v36_aw = _dyn['windup'] == 'v36' \
                and _clamp_target_pose is not None \
                and _lead_limits is not None
            if _v35_aw:
                # v35 anti-windup (105号 B): clamp BEFORE integrating
                # (+-20 mm / 0.1 rad); effective lead = clamp +
                # increment (27.5 mm model / 35 mm expert). v37
                # expert-step default (3a evidence, 111号).
                prev_pos, prev_R, _clamped = _clamp_target_pose(
                    prev_pos, self.tcp[side], prev_R, self.Rtcp[side])
                if _clamped:
                    self.anti_windup_triggers[side] += 1
            if self._escape_latched[side]:
                # active脱困: freeze pos+rot increments, never close
                # further (shield/clamp micro-release already
                # applied; latch holds until force < 0.5*F_crush).
                # v36 retreats tgt along -(tgt-tcp) (against the
                # contact force) <=3 mm/step to a 4 mm lead floor,
                # instead of v35's halfway-to-tcp yank.
                if _dyn['escape'] != 'v35' and \
                        _shield_escape_step_v36 is not None:
                    prev_pos, prev_R, _moved = _shield_escape_step_v36(
                        prev_pos, self.tcp[side], prev_R,
                        self.Rtcp[side])
                elif _shield_escape_step is not None:
                    prev_pos, prev_R = _shield_escape_step(
                        prev_pos, self.tcp[side], prev_R,
                        self.Rtcp[side])
                a[idx:idx + 6] = 0.0
                closure = float(np.clip(
                    float(self.grip_q[side]) / GRIPPER_CMD_MAX, 0.0, 1.0))
                cmd_now = 0.5 * (a[idx + 6] + 1.0)
                a[idx + 6] = 2.0 * min(cmd_now, closure) - 1.0
            pos = np.clip(prev_pos + a[idx:idx + 3] * ACT_POS, self.ws_lo[side], self.ws_hi[side])
            R = prev_R
            a_w = R @ self.ik.arm[side]['B_l'][:, 0]
            c_w = R @ self.ik.arm[side]['B_l'][:, 1]
            droll, dpitch, dyaw = a[idx + 3:idx + 6] * ACT_ROT
            R_new = axis_angle([0.0, 0.0, 1.0], dyaw) @ axis_angle(c_w, dpitch) @ \
                axis_angle(a_w, droll) @ R
            if _v36_aw:
                # v36 anti-windup (108号): clamp AFTER integrating, so
                # the LEAD itself (tgt-tcp penetration) is bounded,
                # graded by measured contact force (free 28 mm keeps
                # grasp approach dynamics; over-force 5 mm cannot
                # build 10^3 N penetration). Expert-driven steps get
                # the tighter expert table. EPR_V36_LEAD_SCALE sweeps.
                _pos_lim, _rot_lim = _lead_limits(
                    fmax_s, float(self.F_crush[kind_s]),
                    expert=_expert_lead,
                    scale=float(os.environ.get(
                        'EPR_V36_LEAD_SCALE', '1.0')))
                pos, R_new, _clamped = _clamp_target_pose(
                    pos, self.tcp[side], R_new, self.Rtcp[side],
                    pos_lim=_pos_lim, rot_lim=_rot_lim)
                if _clamped:
                    self.anti_windup_triggers[side] += 1
            q_cur = self._q_arm(side)
            q_sol, pe, ae = self.ik.solve_R(side, pos, R_new, q_init=q_cur, iters=6, lam=0.05,
                                            pos_tol=0.0008, rot_tol=0.012)
            # IK accept gate from v37 dynamics: policy steps back to
            # v33 0.05/0.30, expert steps keep v36 0.02/0.15
            # (EPR_V36_IK_GATE=0 restores 0.05/0.30 there too).
            if _ik_accept is not None:
                _ik_ok = _ik_accept(pe, ae, _dyn['ik_pe_max'],
                                    _dyn['ik_ae_max'])
            else:
                _ik_ok = not (pe > _dyn['ik_pe_max']
                              or ae > _dyn['ik_ae_max'])
            if not _ik_ok:
                # IK could not follow: keep the previous target & hold joints
                self.ik_reject_triggers[side] += 1
                self.tgt_pos[side] = prev_pos
                self.tgt_R[side] = prev_R
                q_sol = q_cur
            else:
                self.tgt_pos[side] = pos
                self.tgt_R[side] = R_new
                # q_cmd single-step limit (IK branch-flip guard):
                # expert steps keep v36 (EPR_V36_Q_STEP_RAD, 0
                # disables); policy steps default off (v33, 111号).
                if _q_step_limit is not None and \
                        _dyn['q_step_rad'] > 0:
                    q_sol, _qlim, _qd = _q_step_limit(
                        q_sol, q_cur, _dyn['q_step_rad'])
                    if _qlim:
                        self.q_step_limit_triggers[side] += 1
            self.q_cmd[side] = q_sol
            for act, v in zip(self.arm_acts[side], q_sol):
                act.set_ctrl(self.data, float(v))
            cmd = 0.5 * (a[idx + 6] + 1.0)
            self.grip_act[side].set_ctrl(self.data, float(cmd) * GRIPPER_CMD_MAX)

        prev_tcp = {s: self.tcp[s].copy() for s in SIDES}
        obs_prev = self.obs.copy()
        bp_pin = self.sc['base_pose']
        sim_failed = False
        for _ in range(self.ctrl_substeps):
            for wa in self.wheel_acts:
                wa.set_ctrl(self.data, 0.0)
            try:
                self.model.step(self.data)
            except RuntimeError:
                # MotrixSim numerical failure under a hard contact spike: end the episode as a
                # failure instead of crashing the training/eval worker; reset() restores state
                sim_failed = True
                break
            # pin the wheeled base at its fixed-base pose: contact reaction forces (over-force
            # releases, shelf contact) otherwise push the free base away and the IK targets
            # built in the initial base frame become unreachable
            self.fb_base.set_translation(self.data, np.array([bp_pin[0], bp_pin[1], self.rest_base_z]))
            self.fb_base.set_rotation(self.data, quat_from_yaw(bp_pin[2]))
            self.fb_base.set_global_linear_velocity(self.data, np.zeros(3))
            self.fb_base.set_global_angular_velocity(self.data, np.zeros(3))
        if sim_failed:
            self.steps += 1
            self.done = True
            info = {'success': False, 'steps': self.steps, 'fail': 'sim_unstable',
                    'phi': float(getattr(self, 'phi', 0.0)), 'milestones': sorted(self.milestones),
                    'focus': self.focus.get('right'), 'focus_left': self.focus.get('left'),
                    'placed': sorted(self.placed), 'placed_by': dict(self.placed_by),
                    'shield_level': list(self._shield_step),
                    'shield_triggers': dict(self.shield_triggers),
                    'shield_crush_triggers': dict(self.shield_crush_triggers),
                    'clamp_level': list(self._clamp_step),
                    'hard_clamp_triggers': dict(self.hard_clamp_triggers),
                    'anti_windup_triggers': dict(getattr(self, 'anti_windup_triggers', {})),
                    'shield_escape_triggers': dict(getattr(self, 'shield_escape_triggers', {})),
                    'escape_hold_steps': dict(getattr(self, 'escape_hold_steps', {})),
                    'ik_reject_triggers': dict(getattr(self, 'ik_reject_triggers', {})),
                    'q_step_limit_triggers': dict(getattr(self, 'q_step_limit_triggers', {})),
                    'v37_expert_extreme_triggers': dict(getattr(self, 'v37_expert_extreme_triggers', {})),
                    'v37_policy_extreme_triggers': dict(getattr(self, 'v37_policy_extreme_triggers', {})),
                    'safety_status': dict(getattr(self, 'safety_status', {}))}
            self.info = info
            try:
                self.data.reset(self.model)
            except Exception:
                pass
            return obs_prev, 0.0, True, info
        self._update_proprio()
        for s in SIDES:
            self.tcp_vel[s] = (self.tcp[s] - prev_tcp[s]) / (self.ctrl_substeps * 0.004)
        self.gt = {n: self._obj_pose(n) for n in self.active}
        self._update_focus()
        # flags
        for n in self.active:
            if n not in self.held:
                continue
            for s in SIDES:
                if n in self.held_by[s]:
                    if float(self.forces[s].min()) >= 2.5:
                        self.ever_grasped.add(n)
                    if self.gt[n][0][2] - self.z0[n] > 0.05:
                        self.ever_lifted.add(n)
        # perception (decimated); pose-oracle mode uses allowed medicine-box poses instead of cameras
        if self.use_perception and (self.steps - self.last_perc_step) >= self.perception_every:
            self._perceive()
        elif not self.use_perception:
            self._perceive_gt()
        for s in SIDES:
            self._update_held_est(s)

        # ---------- reward ----------
        r = 0.0
        phi = float(sum(self._phi_obj(n) for n in self.active))
        r += K_PHI * (phi - self.prev_phi)
        self.prev_phi = phi
        self.phi = phi
        r -= R_TIME
        r -= R_PATH * float(sum(np.linalg.norm(self.tcp[s] - prev_tcp[s]) for s in SIDES))
        r -= R_SMOOTH * float(np.mean((a - self.prev_action) ** 2))
        # the wrist cameras are the only sensors: empty-handed, neither may tilt up at the ceiling
        if not self.held:
            for s in SIDES:
                look = self.Rtcp[s] @ self.ik.arm[s]['B_l'][:, 0]
                if float(look[2]) > LOOKUP_Z:
                    r -= R_LOOKAWAY
        # over-force, per arm, against the safe force of the object that arm is working on;
        # T-06: scale the penalty with the relative overshoot so light contact is not punished
        # as harshly as crushing.
        for s in SIDES:
            fmax = float(self.forces[s].max())
            fn = self.focus.get(s)
            f_safe = self.F_safe[self.kind[fn] if fn else 'box']
            # v8: segmented penalty, 18 N hard boundary, transient vs sustained
            self._force_streak[s] = self._force_streak[s] + 1 if fmax > f_safe else 0
            if fmax > _FORCE_LIMIT_N:
                self._force_cum_over[s] += 1  # v9: budget never refills
            if _force_penalty_v8 is not None:
                r -= _force_penalty_v8(fmax, f_safe, limit=_FORCE_LIMIT_N,
                                       streak=max(1, self._force_streak[s]),
                                       cum_over_steps=self._force_cum_over[s])
                r -= _force_cross_penalty(self._peak_force_ep, fmax, limit=_FORCE_LIMIT_N)
            elif fmax > f_safe:
                r -= (_over_force_penalty(fmax, f_safe) if _over_force_penalty is not None
                      else R_OVER_FORCE * _clip((fmax - f_safe) / max(f_safe, 1e-6), 0.0, 1.0))
            self._peak_force_ep = max(self._peak_force_ep, fmax)
        # no-grasp timeout: empty-handed for more than GRASP_GRACE_STEPS -> penalty every step.
        # The grace only restarts on a *sustained* grip (10 consecutive steps), not on a 1-step
        # pinch squirted out by random actions.
        if self.held:
            self._held_streak = getattr(self, '_held_streak', 0) + 1
            if self._held_streak == 10:
                self.last_grasp_step = self.steps
        else:
            self._held_streak = 0
        self._held_prev = set(self.held)
        if not self.held and (self.steps - self.last_grasp_step) > GRASP_GRACE_STEPS:
            r -= R_NO_GRASP
        # v5: continuous lift shaping + escalating grasp-no-lift penalty. The lift
        # milestone (+8) was unreachable, so nothing rewarded raising the box;
        # timeout_grasp_no_lift was 52% of failures.
        if _lift_shaping is not None:
            for n in self.active:
                if n in self.held:
                    z_rel = float(self.gt[n][0][2] - self.z0[n])
                    r += _lift_shaping(self._lift_best_z.get(n, 0.0), z_rel)
                    self._lift_best_z[n] = max(self._lift_best_z.get(n, 0.0), z_rel)
        if _grasp_no_lift_penalty is not None:
            for s in SIDES:
                held_unlifted = any(n in self.held_by[s] and n not in self.ever_lifted
                                    for n in self.active)
                self._held_steps[s] = self._held_steps[s] + 1 if held_unlifted else 0
                r -= _grasp_no_lift_penalty(self._held_steps[s])
        # per-object milestones + drop watch
        for n in self.active:
            ms = self.obj_ms[n]
            if 'grasp' not in ms and n in self.ever_grasped:
                ms.add('grasp'); self.milestones.add('grasp'); r += M_GRASP
            if 'lift' not in ms and n in self.ever_lifted:
                ms.add('lift'); self.milestones.add('lift'); r += M_LIFT
            if 'orient' not in ms and n in self.held and n in self.ever_lifted:
                p, R = self.gt[n]
                up_z = float(R[2, 2])
                cos_front = float(R[1, 1])  # -front_y = R[1,1]
                if up_z > UPZ_OK and cos_front > COSF_OK:
                    self.orient_count[n] += 1
                    if self.orient_count[n] >= 5:
                        ms.add('orient'); self.milestones.add('orient'); r += M_ORIENT
                else:
                    self.orient_count[n] = 0
            # drop penalty: an object that was lifted and is released again -> penalty unless it
            # comes to rest on its own target slot (a placement is not a drop)
            if n in self.held and n in self.ever_lifted:
                self.airborne.add(n)
            elif n in self.airborne and n not in self.held:
                self.airborne.discard(n)
                sl = self.slot_of.get(n) or self.slots[0]
                p = self.gt[n][0]
                on_slot = (math.hypot(p[0] - sl['xy'][0], p[1] - sl['xy'][1]) <= sl['r'] + 0.03 and
                           float(p[2]) <= sl['z'] + self.half_h[n] + 0.035)
                if not on_slot:
                    self.milestones.add('drop')
                    r -= R_DROP
        # already placed medicines must stay untouched: knocking / tipping one -> penalty
        for n in self.placed:
            p, R = self.gt[n]
            sl = self.slot_of.get(n) or self.slots[0]
            dxy = math.hypot(p[0] - sl['xy'][0], p[1] - sl['xy'][1])
            up_z = float(R[2, 2])
            if up_z < 0.90 or dxy > sl['r'] + 0.02 or p[2] > sl['z'] + self.half_h[n] + 0.045:
                if n not in self.disturbed:
                    self.disturbed.add(n)
                    self.milestones.add('disturb')
                    r -= R_DISTURB
        # ---------- termination ----------
        fail = None
        info = {'success': False, 'steps': self.steps, 'fail': None, 'phi': phi,
                'milestones': sorted(self.milestones), 'focus': self.focus.get('right'),
                'focus_left': self.focus.get('left'),
                'placed': sorted(self.placed), 'placed_by': dict(self.placed_by),
                'shield_level': list(self._shield_step),
                'shield_triggers': dict(self.shield_triggers),
                'shield_crush_triggers': dict(self.shield_crush_triggers),
                    'clamp_level': list(self._clamp_step),
                    'hard_clamp_triggers': dict(self.hard_clamp_triggers),
                    'anti_windup_triggers': dict(getattr(self, 'anti_windup_triggers', {})),
                    'shield_escape_triggers': dict(getattr(self, 'shield_escape_triggers', {})),
                    'escape_hold_steps': dict(getattr(self, 'escape_hold_steps', {})),
                    'ik_reject_triggers': dict(getattr(self, 'ik_reject_triggers', {})),
                    'q_step_limit_triggers': dict(getattr(self, 'q_step_limit_triggers', {})),
                    'v37_expert_extreme_triggers': dict(getattr(self, 'v37_expert_extreme_triggers', {})),
                    'v37_policy_extreme_triggers': dict(getattr(self, 'v37_policy_extreme_triggers', {}))}
        # crush: a held object squeezed above its crush force by the arm holding it
        crush_now = [n for n in self.held for s in SIDES
                     if n in self.held_by[s]
                     and float(self.forces[s].max()) > self.F_crush[self.kind[n]]]
        if crush_now:
            info['crush'] = True
            info['crush_objects'] = sorted(set(crush_now))
            if self.crush_terminates:
                fail = 'crush'
            else:
                # v10 chained: force caliber already failed via peak;
                # charge the terminal penalty once per object, keep
                # holding/placing so placed credit remains reachable
                for n in sorted(set(crush_now)):
                    if n not in self._crush_penalized:
                        self._crush_penalized.add(n)
                        r -= (R_CRUSH if _terminal_penalty is None else
                              _terminal_penalty('crush', self.steps,
                                                self.max_steps,
                                                r_time=R_TIME,
                                                r_no_grasp=R_NO_GRASP))
        if fail is None:
            for n in self.active:
                p = self.gt[n][0]
                if p[2] < 0.55 or not (0.70 < p[0] < 1.75 and 2.25 < p[1] < 3.05):
                    fail = 'fell'
                    break
        if fail is not None:
            # v5: crush/fell also pays the remaining steps' unavoidable costs, so
            # terminating early is never a cheap exit (was flat -20, episode over)
            if _terminal_penalty is not None:
                r -= _terminal_penalty(fail, self.steps, self.max_steps,
                                       r_time=R_TIME, r_no_grasp=R_NO_GRASP)
            else:
                r -= (R_CRUSH if fail == 'crush' else R_FELL)
            self.done = True
            info['fail'] = fail
        else:
            # placement: each object must rest on its own slot for hold_need steps; the episode
            # succeeds when every active object has been placed
            for n in self.active:
                if n in self.placed:
                    continue
                if self._check_placed(n):
                    self.ok_count[n] += 1
                else:
                    self.ok_count[n] = 0
                if self.ok_count[n] >= self.hold_need:
                    self.placed.add(n)
                    self.placed_by[self.arm_of.get(n, 'right')] = True
                    self.obj_ms[n].add('place')
                    self.milestones.add('place')
                    r += M_PLACE
                    self.last_grasp_step = self.steps
            info['placed'] = sorted(self.placed)
            info['placed_by'] = dict(self.placed_by)
            # success: ALL six medicines placed on their own pads (three per arm)
            if len(self.placed) >= len(self.active) and len(self.active) > 0:
                self.done = True
                info['success'] = True
                r += M_SUCCESS
            elif self.steps >= self.max_steps:
                self.done = True
                info['fail'] = 'timeout'
        self.prev_action = a.copy()
        self.info = info
        self._build_obs()
        return self.obs.copy(), float(r), bool(self.done), info

    # ------------------------------------------------------------------ observation
    def _base_frame(self, p):
        """World point -> base frame (x right, y forward, z up) relative to base xy."""
        d = np.asarray(p, dtype=float)[:3] - np.array([self.base_xy[0], self.base_xy[1], 0.0])
        c, s = math.cos(-self.base_yaw), math.sin(-self.base_yaw)
        return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])

    def _sensor_slots(self, side):
        """纯传感器版"物体 -> 目标垫"分配，与 GT `_assign_slots` 同构但只用感知地图
        `self.obj_map`（不读 focus / gt / slot_of）：取该臂半区（bin 左半 -> left 臂，右半 ->
        right 臂）的感知条目，按 center[1]（bin y，前排先）升序排序，第 r 个物体对应
        pads_by_arm[side][r]（越界忽略）。返回 [(obj_map_entry, slot_dict), ...]。"""
        pads = self.pads_by_arm.get(side) or []
        if not pads:
            pads = [sl for sl in self.slots if sl['arm'] == side] or self.slots
        cx_half = 0.5 * (self.ix0 + self.ix1)
        objs = [t for t in self.obj_map
                if (float(t['center'][0]) < cx_half) == (side == 'left')]
        objs.sort(key=lambda t: float(t['center'][1]))
        out = []
        for r, t in enumerate(objs):
            if r >= len(pads):
                break
            out.append((t, pads[r]))
        return out

    def _obs_pad(self, side, prim):
        """Actor observation target pad, chosen from sensor-available info only (never reads
        focus / gt / slot_of, which are ground-truth helpers).

        * prim 来自持物估计（held_est 激活）：用抓取起始时锁存的垫 `held_est[side]['pad']`
          （该次夹持期间一直沿用，释放清空）；
        * 否则 prim 来自感知地图：在 `_sensor_slots(side)` 的感知分配里匹配与 prim 中心
          最近（xy 容差 0.04 m）的物体并取对应垫；
        * 没有 prim 或匹配不到：回退该臂默认垫 pads[0]（= 旧版 next(...) 默认的最深垫）。"""
        pads = self.pads_by_arm.get(side) or []
        if not pads:
            pads = [sl for sl in self.slots if sl['arm'] == side] or self.slots
        if not pads:
            return None
        if prim is None:
            return pads[0]
        if prim.get('held'):
            pad = self.held_est.get(side, {}).get('pad')
            if pad is not None:
                return pad
            # v36 pinch-preference prim before held_est activation:
            # no latched pad yet -- match by centre below instead of
            # defaulting to pads[0] (wrong pad = lift chases it)
        c = np.asarray(prim['center'], dtype=float)
        best = None
        for t, sl in self._sensor_slots(side):
            tc = t['center']
            d = float(math.hypot(c[0] - float(tc[0]), c[1] - float(tc[1])))
            if d <= 0.04 and (best is None or d < best[0]):
                best = (d, sl)
        return best[1] if best is not None else pads[0]

    def _build_obs(self):
        o = np.zeros(OBS_DIM, dtype=float)
        k = 0
        # --- per arm 12 dims ---
        for s in SIDES:
            R = self.Rtcp[s]
            a_w = R @ self.ik.arm[s]['B_l'][:, 0]
            c_w = R @ self.ik.arm[s]['B_l'][:, 1]
            o[k:k + 3] = self._base_frame(self.tcp[s]); k += 3
            o[k:k + 3] = a_w; k += 3
            o[k:k + 3] = c_w; k += 3
            o[k] = self.grip_q[s] / GRIPPER_CMD_MAX; k += 1
            o[k:k + 2] = np.clip(self.forces[s] / 15.0, 0.0, 1.5); k += 2
        # --- primary object block per arm (14 dims each) ---
        prims = {}
        axes = {}
        for s in SIDES:
            R = self.Rtcp[s]
            a_w = R @ self.ik.arm[s]['B_l'][:, 0]
            c_w = R @ self.ik.arm[s]['B_l'][:, 1]
            n_w = np.cross(a_w, c_w)
            axes[s] = (a_w, c_w, n_w)
            he = self.held_est[s]
            prim = None
            if he['active']:
                prim = {'kind': he['kind'], 'center': he['center'], 'up': he['R'][:, 2],
                        'front': -he['R'][:, 1], 'front_conf': he['front_conf'], 'conf': 1.0,
                        'n_pts': 10, 'held': 1, 'name': he.get('name')}
            elif os.environ.get('EPR_V36_TARGET_LATCH', '1') != '0' and \
                    self.grip_q[s] > GRIP_CLOSED_Q and \
                    float(self.forces[s].min()) > GRIP_CONTACT_F:
                # v36 pinch preference (108号): arm is pinching but
                # held_est has not activated yet (debounce/onset
                # miss) or just deactivated on an fmin dip -- prim
                # must stay the pinched box (nearest track to the
                # pinch point), not switch to the nearest bin box
                # (01) that lift then chases. Falls through to the
                # score pick when nothing is at the pinch point.
                pp = self._pinch_point(s)
                near = [(float(np.linalg.norm(
                    np.asarray(t['center'], dtype=float) - pp)), t)
                    for t in self.obj_map]
                near = [(d, t) for d, t in near if d < 0.06]
                if near:
                    prim = dict(min(near, key=lambda x: x[0])[1])
                    prim['held'] = 1
            if prim is None:
                best = None
                best_any = None
                for t in self.obj_map:
                    # each arm only handles the objects in its own half of the bin
                    if (t['center'][0] < self.bin_center[0]) != (s == 'left'):
                        continue
                    rel = t['center'] - self.tcp[s]
                    along = float(rel @ a_w)
                    d = float(np.linalg.norm(rel))
                    if d > 0.75:
                        continue
                    score = d - 0.05 * t['conf'] - 0.04 * t['front_conf']
                    if best_any is None or score < best_any[0]:
                        best_any = (score, t)
                    if along < -0.04:
                        continue
                    if best is None or score < best[0]:
                        best = (score, t)
                # fall back to the remembered (tracked) target when nothing is in front of the
                # camera, so the policy can still bring the arm / camera back to the workspace
                if best is None:
                    best = best_any
                if best is not None:
                    prim = dict(best[1]); prim['held'] = 0
            prims[s] = prim
            if prim is not None:
                o[k] = 1.0; k += 1
                o[k] = 1.0 if prim['kind'] == 'box' else 0.0; k += 1
                rel = prim['center'] - self.tcp[s]
                o[k] = float(rel @ a_w); o[k + 1] = float(rel @ c_w); o[k + 2] = float(rel @ n_w); k += 3
                o[k:k + 3] = prim['up']; k += 3
                o[k:k + 3] = prim['front']; k += 3
                o[k] = float(prim['front_conf']); k += 1
                o[k] = float(prim['conf']); k += 1
                o[k] = 1.0 if prim['n_pts'] >= 4 else 0.0; k += 1
                # staleness: 0 = fresh detection, grows when only remembered from the fused map
                age = (self.steps - prim.get('last_seen', self.steps)) / float(max(1, self.perception_every) * 10)
                o[k] = min(1.0, float(age)); k += 1
            else:
                k += 15
        # --- wrist view summary per arm (2 dims each) ---
        for s in SIDES:
            a_w = axes[s][0]
            live = [t for t in self.perc_objects_by_side[s] if t['miss'] <= 2]
            o[k] = min(1.0, len(live) / 4.0); k += 1
            # v35: dmin over the PRIMARY object only (105号 A: chained,
            # middle-row / already-placed boxes were nearer along a_w
            # than the target and shifted this dim off distribution).
            # EPR_V35_WRIST_DMIN_PRIM=0 restores all-live-tracks.
            if _wrist_dmin is not None:
                prim = prims[s]
                o[k] = _wrist_dmin(
                    prim['center'] if prim is not None else None,
                    self.tcp[s], a_w,
                    [t['center'] for t in live],
                    prim_only=os.environ.get(
                        'EPR_V35_WRIST_DMIN_PRIM', '1') != '0')
            else:
                o[k] = 1.0
            k += 1
        # --- static map: own target slot + bin centre rel to each TCP, bin width ---
        bin_w = np.array([self.bin_center[0], self.bin_center[1], self.floor_top])
        for s in SIDES:
            tb = self._base_frame(self.tcp[s])
            sl = self._obs_pad(s, prims[s])
            slot_w = np.array([sl['xy'][0], sl['xy'][1], sl['z']])
            o[k:k + 3] = self._base_frame(slot_w) - tb; k += 3
            o[k:k + 3] = self._base_frame(bin_w) - tb; k += 3
        o[k] = self.bin_size[0] / 0.34; k += 1
        # --- prev action 14 ---
        o[k:k + ACT_DIM] = self.prev_action; k += ACT_DIM
        # --- time 1 --- (index 85 = skill_cfg.TIME_OBS_INDEX; training:
        # steps reset per skill, max_steps = skill horizon. Chained
        # selector rewrites this dim skill-relative before policy act.)
        assert k == 85, 'time obs index drifted: %d' % k
        o[k] = min(1.0, self.steps / float(max(1, self.max_steps))); k += 1
        # --- tcp velocities 6 ---
        for s in SIDES:
            o[k:k + 3] = np.clip(self.tcp_vel[s] / 0.5, -2.0, 2.0); k += 3
        # --- contact flags 2 ---
        for s in SIDES:
            o[k] = 1.0 if self.forces[s].max() > 0.5 else 0.0; k += 1
        # --- lift flag per arm 2 (sensor estimate: gripper closed + finger contact and the
        #     FK-estimated held centre rose > 0.05 m above its grasp-onset height) ---
        for s in SIDES:
            he = self.held_est[s]
            o[k] = 1.0 if (he.get('active') and he.get('lifted')) else 0.0; k += 1
        # --- focus up_z / cos_front per arm 4 ---
        for s in SIDES:
            pr = prims[s]
            if pr is not None:
                o[k] = float(pr['up'][2]); o[k + 1] = float(-pr['front'][1]); k += 2
            else:
                k += 2
        # --- xy dist to own target slot per arm 2 ---
        for s in SIDES:
            pr = prims[s]
            sl = self._obs_pad(s, pr)
            if pr is not None and sl is not None:
                o[k] = min(1.0, float(math.hypot(pr['center'][0] - sl['xy'][0],
                                                 pr['center'][1] - sl['xy'][1])) / 0.3); k += 1
            else:
                o[k] = 1.0; k += 1
        # --- wrist depth camera grid per arm (6 x 8 cells, normalized distance; 1.5 = invalid) ---
        for s in SIDES:
            d = self.last_depth_by_side[s]
            gh, gw = DEPTH_GRID
            if d is None:
                o[k:k + gh * gw] = 1.5; k += gh * gw
                continue
            h, w = d.shape
            for iy in range(gh):
                r0, r1 = iy * h // gh, (iy + 1) * h // gh
                for ix in range(gw):
                    c0, c1 = ix * w // gw, (ix + 1) * w // gw
                    cell = d[r0:r1, c0:c1]
                    v = cell[cell > 0.0]
                    if v.size == 0:
                        o[k] = 1.5
                    else:
                        o[k] = min(1.5, float(np.median(v)) / 0.6)
                    k += 1
        # --- explicit base-frame spatial coordinates of the targets per arm (28 dims each):
        #     grasp target (absolute + relative to TCP), its sensor-chosen pad, all 3 pads, and
        #     the two next-best candidate objects (relative to TCP) ---
        if not hasattr(self, 'slots_by_arm'):
            self.slots_by_arm = {s: sorted([sl for sl in self.slots if sl['arm'] == s],
                                            key=lambda x: x['name']) for s in SIDES}
        for s in SIDES:
            tb = self._base_frame(self.tcp[s])
            pr = prims[s]
            if pr is not None:
                pc = self._base_frame(pr['center'])
                o[k:k + 3] = pc; k += 3                       # grasp target position (base frame)
                o[k:k + 3] = pc - tb; k += 3                  # grasp target relative to TCP
            else:
                k += 6
            sl = self._obs_pad(s, pr)
            if sl is not None:
                o[k:k + 3] = self._base_frame([sl['xy'][0], sl['xy'][1], sl['z']]); k += 3
            else:
                k += 3
            pads = self.slots_by_arm[s][:3]
            for sl2 in pads:
                o[k:k + 3] = self._base_frame([sl2['xy'][0], sl2['xy'][1], sl2['z']]); k += 3
            k += 3 * (3 - len(pads))
            cands = []
            for t in self.obj_map:
                if (t['center'][0] < self.bin_center[0]) != (s == 'left'):
                    continue
                if pr is not None and float(np.linalg.norm(t['center'] - pr['center'])) < 0.03:
                    continue
                cands.append(t)
            cands.sort(key=lambda t: float(np.linalg.norm(t['center'] - self.tcp[s])))
            for i in range(2):
                if i < len(cands):
                    t = cands[i]
                    o[k:k + 3] = self._base_frame(t['center']) - tb; k += 3
                    o[k] = 1.0 if t['kind'] == 'box' else 0.0; k += 1
                    o[k] = float(t.get('front_conf', 0.0)); k += 1
                else:
                    k += 5
        assert k == OBS_DIM, 'obs layout mismatch %d' % k
        self.obs = o
        self.critic_obs = self._build_critic_obs(o)

    def _build_critic_obs(self, o):
        """Critic obs = actor obs + per-arm GT extras (asymmetric actor-critic: GT is allowed
        for the critic only, the actor obs above is sensor-based)."""
        c = np.zeros(CRITIC_OBS_DIM, dtype=float)
        c[:OBS_DIM] = o
        j = OBS_DIM
        for s in SIDES:
            f = self.focus.get(s)
            if f is not None and f in self.gt:
                p, R = self.gt[f]
                sl = self.slot_of.get(f) or self.slots[0]
                rel = p - self.tcp[s]
                c[j:j + 3] = rel; j += 3
                c[j:j + 3] = R[:, 2]; j += 3
                c[j:j + 3] = -R[:, 1]; j += 3
                c[j] = float(R[2, 2]); j += 1
                c[j] = float(-R[1, 1]); j += 1
                c[j] = float(p[2] - self.z0[f]); j += 1
                c[j] = float(math.hypot(p[0] - sl['xy'][0], p[1] - sl['xy'][1])); j += 1
                c[j] = 1.0 if self.kind[f] == 'box' else 0.0; j += 1
                c[j] = 1.0 if self._held_by('right') else 0.0; j += 1
                c[j] = 1.0 if self._held_by('left') else 0.0; j += 1
                c[j] = float(self._phi_obj(f)); j += 1
            else:
                j += 17
        assert j == CRITIC_OBS_DIM, 'critic obs layout mismatch %d' % j
        return c


# ---------------------------------------------------------------------- smoke test
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=2)
    ap.add_argument('--curriculum', type=int, default=2)
    ap.add_argument('--perception-every', type=int, default=5)
    ap.add_argument('--no-perception', action='store_true')
    ap.add_argument('--max-steps', type=int, default=60)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--distribution', choices=DISTRIBUTIONS,
                    default='current',
                    help='v38 scene distribution (extended: yaw +-0.45, '
                         'tilt +-0.15, xy +-0.015; default current = '
                         'pre-v38 placement)')
    args = ap.parse_args()
    t0 = time.time()
    env = ClutterEnv(seed=args.seed, curriculum=args.curriculum, use_perception=not args.no_perception,
                     perception_every=args.perception_every, max_steps=args.max_steps,
                     distribution=args.distribution)
    print('env built in %.2fs  obs_dim=%d critic_dim=%d act_dim=%d  pad=(%.3f,%.3f,%.3f) r=%.3f  floor_z=%.3f' % (
        time.time() - t0, OBS_DIM, CRITIC_OBS_DIM, ACT_DIM, env.pad_xy[0], env.pad_xy[1], env.pad_z,
        env.pad_r, env.floor_top))
    for ep in range(args.episodes):
        t1 = time.time()
        obs, info = env.reset(seed=args.seed + ep)
        tp = time.time() - t1
        print('[ep %d] reset %.2fs  active=%d  perc_tracks=%d raw_dets=%d  focus=%s z0=%.3f' % (
            ep, tp, len(env.active), len(env.perc_objects), env.perc_raw, env.focus['right'],
            env.z0.get(env.focus['right'], 0.0)))
        for t in env.perc_objects:
            p = t['center']
            print('    track %-6s conf=%.2f center=(%.3f,%.3f,%.3f) up_z=%.2f front=(%.2f,%.2f) fconf=%.2f miss=%d' % (
                t['kind'], t['conf'], p[0], p[1], p[2], t['up'][2], t['front'][0], t['front'][1],
                t['front_conf'], t['miss']))
        rng = np.random.default_rng(ep + 7)
        ts = time.time()
        tot = 0.0
        while not env.done:
            a = rng.uniform(-0.3, 0.3, ACT_DIM)
            a[6] = 0.0
            a[13] = 0.0
            obs, r, done, info = env.step(a)
            tot += r
        print('    rollout %d steps in %.2fs (%.1f ms/step)  return=%.2f  fail=%s  phi=%.3f' % (
            info['steps'], time.time() - ts, 1000 * (time.time() - ts) / max(1, info['steps']),
            tot, info['fail'], info['phi']))
    env.close()


if __name__ == '__main__':
    main()
