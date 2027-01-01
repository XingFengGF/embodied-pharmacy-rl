# -*- coding: utf-8 -*-
"""v7 synthetic checks: skill horizon / distribution / pre-roll / force trace /
snapshot restore. No simulator: clutter_env/clutter_expert are stubbed with a
fake env that reproduces the step/hold/force contract SkillEnv relies on.
Run: python test_v7_skill_horizon.py"""
import math
import os
import sys
import types

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)

import skill_cfg as sk  # noqa: E402

passed = 0


def check(name, cond):
    global passed
    assert cond, 'FAIL: %s' % name
    passed += 1
    print('ok -', name)


def read(name):
    with open(os.path.join(SCRIPTS, name), encoding='utf-8') as f:
        return f.read()


# ------------------------------------------------------------------ horizons
check('grasp horizon covers close+approach',
      # v24: descend mirror 140 -> 240 (expert timeout since v20)
      sk.SKILLS['grasp']['max_steps'] == 140 + 240 + 380 + 20
      and sk.SKILLS['grasp']['max_steps'] > 380)
check('lift_carry horizon is phase-timeout sum + margin',
      sk.SKILLS['lift_carry']['max_steps'] == 80 + 140 + 160 + 180 + 20)
check('preroll budget is select..reorient + one retry cycle (v12)',
      sk.PREROLL_MAX_STEPS == 160 + 140 + 240 + 380 + 80 + 140 + 160
      + sk.RETRY_CYCLE_STEPS)
expert_src = read('clutter_expert.py')
check('phase timeout table mirrors expert literals',
      all(('t_phase > %d' % v) in expert_src
          for k, v in sk.EXPERT_PHASE_TIMEOUTS.items()
          if k != 'descend')
      # v24: descend bound is descend_ctrl.descend_timeout (240
      # since v20); the literal-only check hid the mirror drift
      and 'descend_timeout(speed_on)' in expert_src
      and sk.EXPERT_PHASE_TIMEOUTS['descend'] == 240)

# ------------------------------------------------------------- carry success
check('carry_ready band',
      sk.carry_ready(0.05, 0.035) and sk.carry_ready(0.0, 0.085)
      and sk.carry_ready(0.02, 0.13)
      and not sk.carry_ready(0.051, 0.085)
      and not sk.carry_ready(0.02, 0.034)
      and not sk.carry_ready(0.02, 0.20)
      and not sk.carry_ready(float('inf'), 0.085)
      and not sk.carry_ready(None, None))
check('lifted-only no longer passes lift_carry',
      not sk.skill_success('lift_carry', {'lifted': True, 'held': True}))
check('carry arrival passes lift_carry',
      sk.skill_success('lift_carry',
                       {'held': True, 'carry_dist_xy': 0.02,
                        'carry_clearance_m': 0.085})
      and sk.skill_success('lift_carry', {'held': True, 'carry_ready': True}))
check('carry arrival still needs held / no drop / force ok',
      not sk.skill_success('lift_carry', {'held': False, 'carry_ready': True})
      and not sk.skill_success('lift_carry',
                               {'held': True, 'carry_ready': True,
                                'dropped': True})
      and not sk.skill_success('lift_carry',
                               {'held': True, 'carry_ready': True,
                                'peak_force': 30.0, 'f_crush': 18.0}))

# ------------------------------------------------------------------ grasp_z
# tilted box: centre 0.78, extent_z 0.0458 -> top 0.8258, half_h 0.025
z_up = sk.grasp_z(0.78, 0.8258, 0.025, 0.005, 1.0)
z_side = sk.grasp_z(0.78, 0.8258, 0.025, 0.005, 0.0)
z_tilt = sk.grasp_z(0.78, 0.8258, 0.025, 0.005, 0.88)
check('grasp_z upright uses top face', abs(z_up - (0.8258 - 0.025 + 0.005)) < 1e-9)
check('grasp_z abnormal uses centre', abs(z_side - 0.785) < 1e-9)
check('grasp_z up_z=0.88 corrected toward centre',
      z_side < z_tilt < z_up and z_up - z_tilt > 0.005)
check('grasp_z continuous at 0.80 and monotone',
      abs(sk.grasp_z(0.78, 0.8258, 0.025, 0.005, 0.8001)
          - sk.grasp_z(0.78, 0.8258, 0.025, 0.005, 0.7999)) < 1e-4
      and all(sk.grasp_z(0.78, 0.8258, 0.025, 0.005, u)
              <= sk.grasp_z(0.78, 0.8258, 0.025, 0.005, u + 0.05) + 1e-12
              for u in np.arange(0.0, 1.0, 0.05)))
check('grasp_z no top -> centre',
      sk.grasp_z(0.78, None, 0.025, 0.005, 1.0) == 0.785)
check('expert uses continuous grasp_z in both places',
      expert_src.count('_grasp_z(') == 2
      and 'top_z is not None and up_z >=' not in expert_src)

# ------------------------------------------------------- collect accounting
stats = [{'success': True, 'preroll_ok': True}] * 9 + \
        [{'success': False, 'preroll_ok': False}]
cs = sk.collect_stats(stats)
check('preroll fail excluded from collect denominator',
      cs['collect_success'] == 1.0 and cs['usable'] == 9
      and abs(cs['preroll_fail_rate'] - 0.1) < 1e-9)
check('gate passes at preroll boundary', sk.expert_gate_ok(stats, 0.90))
check('gate fails on high preroll fail despite perfect collect',
      not sk.expert_gate_ok(
          [{'success': True, 'preroll_ok': True}] * 8
          + [{'success': False, 'preroll_ok': False}] * 2, 0.90))
check('gate fails with no usable episodes',
      not sk.expert_gate_ok([{'success': False, 'preroll_ok': False}] * 5))
check('gate fails on low usable collect',
      not sk.expert_gate_ok(
          [{'success': True, 'preroll_ok': True}] * 8
          + [{'success': False, 'preroll_ok': True}] * 2, 0.90))

# ------------------------------------------------------------- force trace
trace = [('env_reset_hold', 1.0), ('env_reset_hold', 25.0),
         ('randomize_hold', 2.0), ('preroll', 8.0)]
summ = sk.summarize_reset_trace(trace)
check('reset peak has negative step + phase',
      summ['peak_force'] == 25.0 and summ['peak_step'] == -3
      and summ['peak_phase'] == 'env_reset_hold'
      and summ['first_forces'][1] == 25.0)
check('merge_peak reset wins / skill wins',
      sk.merge_peak(summ, 9.0, 40)['peak_step'] == -3
      and sk.merge_peak(summ, 30.0, 40) == {'peak_force': 30.0,
                                            'peak_step': 40,
                                            'peak_phase': 'skill'})
import diagnose_skills as diag  # noqa: E402
dstats = [{'success': True, 'preroll_ok': True, 'peak_force': 25.0,
           'fail': None, 'peak_step': -3, 'peak_phase': 'env_reset_hold',
           'first_forces': [25.0]},
          {'success': False, 'preroll_ok': False, 'peak_force': 9.0,
           'fail': 'preroll_failed', 'peak_step': 80, 'peak_phase': 'skill',
           'first_forces': [0.1]}]
dsumm = diag.summarize(dstats)
check('diagnose hist has reset bin + usable denominator',
      dsumm['peak_step_hist']['reset(<0)'] == 1
      and dsumm['peak_step_hist']['>50'] == 1
      # 25N peak: placed caliber passes, force caliber (expert_success) fails
      and dsumm['expert_placed_success'] == 1.0
      and dsumm['expert_success'] == 0.0
      and dsumm['preroll_fail_rate'] == 0.5
      and dsumm['peak_phase_hist']['env_reset_hold'] == 1)

# ---------------------------------------------------------- fake env wiring
SIDES = ('right', 'left')


class FakeFB:
    def __init__(self):
        self.lin = np.zeros(3)
        self.ang = np.zeros(3)

    def set_translation(self, data, p):
        self.pos = np.asarray(p, dtype=float)

    def set_rotation(self, data, q):
        self.quat = q

    def set_global_linear_velocity(self, data, v):
        self.lin = np.asarray(v, dtype=float)

    def set_global_angular_velocity(self, data, v):
        self.ang = np.asarray(v, dtype=float)

    def get_global_linear_velocity(self, data):
        return self.lin

    def get_global_angular_velocity(self, data):
        return self.ang


class FakeEnv:
    def __init__(self, seed=0, curriculum=1, use_perception=False,
                 perception_every=6, max_steps=300, render_gui=False,
                 force_shield=True, hard_clamp=True, crush_terminates=True):
        self.crush_terminates = crush_terminates
        self.curriculum = curriculum
        self.use_perception = use_perception
        self.max_steps = max_steps
        self.data = None
        self.active = ['box_r', 'box_l']
        self.kind = {n: 'box' for n in self.active}
        self.obj_by_name = {n: {'size': np.array([0.1, 0.025, 0.05])}
                            for n in self.active}
        self.obj_fb = {n: FakeFB() for n in self.active}
        self.floor_top = 0.754
        self.ix0, self.ix1, self.iy0, self.iy1 = 1.088, 1.412, 2.508, 2.692
        self.bin_center = np.array([1.25, 2.60, 0.754])
        self.slots = [{'name': 'pad_r', 'xy': np.array([1.54, 2.56]),
                       'z': 0.753, 'r': 0.045, 'arm': 'right'},
                      {'name': 'pad_l', 'xy': np.array([0.95, 2.56]),
                       'z': 0.753, 'r': 0.045, 'arm': 'left'}]
        self.pads_by_arm = {'right': [self.slots[0]], 'left': [self.slots[1]]}
        self.slot_of = {'box_r': self.slots[0], 'box_l': self.slots[1]}
        self.arm_of = {'box_r': 'right', 'box_l': 'left'}
        self.half_h = {n: 0.025 for n in self.active}
        self.obj_half_h = {'box': 0.025}
        self.grasp_z_off = {'box': 0.005}
        self.F_crush = {'box': 18.0}
        self.forces = {s: np.zeros(2) for s in SIDES}
        self.grip_q = {s: 0.0 for s in SIDES}
        self.tcp = {s: np.zeros(3) for s in SIDES}
        self.Rtcp = {s: np.eye(3) for s in SIDES}
        self.tgt_pos = {s: np.zeros(3) for s in SIDES}
        self.tgt_R = {s: np.eye(3) for s in SIDES}
        self.q_cmd = {s: np.zeros(7) for s in SIDES}
        self.prev_action = np.zeros(14)
        self.gt = {'box_r': (np.array([1.32, 2.56, 0.78]), np.eye(3)),
                   'box_l': (np.array([1.17, 2.56, 0.78]), np.eye(3))}
        self.z0 = {n: 0.78 for n in self.active}
        self.focus = {'right': 'box_r', 'left': 'box_l'}
        self.obj_map = []
        self.perc_objects_by_side = {s: [] for s in SIDES}
        self.perc_objects = []
        self.last_perc_step = -10 ** 9
        self.held, self.held_by = set(), {s: set() for s in SIDES}
        self.ever_grasped, self.ever_lifted, self.placed = set(), set(), set()
        self.placed_by = {s: False for s in SIDES}
        self.disturbed, self.milestones, self.airborne = set(), set(), set()
        self.obj_ms = {n: set() for n in self.active}
        self.ok_count = {n: 0 for n in self.active}
        self.orient_count = {n: 0 for n in self.active}
        self.lift_prog = {n: 0.0 for n in self.active}
        self._lift_best_z = {n: 0.0 for n in self.active}
        self.held_est = {s: {'active': False, 'last_step': None}
                         for s in SIDES}
        self.held_rel_R = {s: np.eye(3) for s in SIDES}
        self.held_rel_name = {s: None for s in SIDES}
        self._held_prev, self._held_streak = set(), 0
        self._held_steps = {s: 0 for s in SIDES}
        self.last_grasp_step = 0
        self.shield_triggers = {s: 0 for s in SIDES}
        self.shield_crush_triggers = {s: 0 for s in SIDES}
        self.hard_clamp_triggers = {s: 0 for s in SIDES}
        self._prev_forces = {s: np.zeros(2) for s in SIDES}
        self.obs, self.critic_obs = np.zeros(10), np.zeros(12)
        self.info = {'success': False, 'steps': 0, 'fail': None}
        self.steps, self.done, self.hold_calls = 0, False, 0
        self.phi = self.prev_phi = 0.0

    def _hold_step(self, n=1):
        for _ in range(n):
            self.hold_calls += 1
            # teleport/settle spike on the 3rd hold tick of the episode
            f = 25.0 if self.hold_calls == 3 else 1.0
            self.forces = {s: np.array([f, f]) for s in SIDES}

    def _update_proprio(self):
        pass

    def _reset_robot(self):
        pass

    def reset(self, seed=None, curriculum=None):
        self.steps, self.done, self.hold_calls = 0, False, 0
        self.held, self.held_by = set(), {s: set() for s in SIDES}
        self.ever_grasped, self.ever_lifted, self.placed = set(), set(), set()
        self._hold_step(45)
        self._hold_step(8)
        self.info = {'success': False, 'steps': 0, 'fail': None}
        return self.obs.copy(), self.info

    def step(self, action):
        self.steps += 1
        self.forces = {s: np.array([2.0, 2.0]) for s in SIDES}
        if self.steps >= self.max_steps:
            self.done = True
        self.info = {'success': False, 'steps': self.steps, 'fail': None}
        return self.obs.copy(), 0.0, self.done, self.info

    def _obj_pose(self, name):
        p, R = self.gt[name]
        return p.copy(), R.copy()

    def _q_arm(self, side):
        return np.zeros(7)

    def _set_arm(self, side, q, grip_q=0.0):
        self.grip_q[side] = float(grip_q)

    def _phi_obj(self, name):
        return 0.0

    def _build_obs(self):
        pass

    def _assign_slots(self):
        pass

    def _perceive_gt(self):
        self.obj_map = [{'center': self.gt[n][0].copy(), 'last_seen': 0,
                         'own_seen': 0} for n in self.active]

    def _perceive(self):
        self._perceive_gt()

    def _update_focus(self):
        pass

    def close(self):
        pass


class FakeArm:
    def __init__(self):
        self.last_perc = -1


class FakeExpert:
    def __init__(self, env, allow_abnormal=False):
        self.env = env
        self.phase = 'select'
        self.failed = False
        self.counter = 0
        self.phase_after = 1
        self.fail_after = None
        self.arms = {s: FakeArm() for s in SIDES}

    def reset(self):
        self.phase, self.failed, self.counter = 'select', False, 0

    @property
    def phases(self):
        return {'right': self.phase, 'left': 'done'}

    def act(self, env, advance=True):
        if advance:
            self.counter += 1
            if self.fail_after is not None and self.counter >= self.fail_after:
                self.failed = True
                self.phase = 'done'
            elif self.counter >= self.phase_after:
                self.phase = 'carry'
                env.held = {'box_r'}
                env.held_by = {'right': {'box_r'}, 'left': set()}
        return np.zeros(14)

    def snapshot(self):
        return {'phase': self.phase,
                'last_perc': self.arms['right'].last_perc}

    def restore(self, snap):
        self.phase = snap['phase']
        self.arms['right'].last_perc = snap.get('last_perc', -1)


def _stub(name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


def _axis_angle(axis, ang):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


_stub('clutter_env', ClutterEnv=FakeEnv, SIDES=SIDES,
      rot_to_quat_xyzw=lambda R: np.array([0.0, 0.0, 0.0, 1.0]),
      ACT_DIM=14, OBS_DIM=10, CRITIC_OBS_DIM=12)
_stub('clutter_expert', ClutterExpert=FakeExpert)
_stub('g1_dual_arm_ik', axis_angle=_axis_angle,
      rot_z=lambda a: _axis_angle([0, 0, 1], a))
_stub('ppo_numpy', PPOAgent=object)
_stub('train_clutter_rl', fit_policy=lambda *a, **k: None)

import skill_env as se  # noqa: E402
import train_skills as ts  # noqa: E402

# pre-roll longer than the old 300-step skill horizon must not truncate
senv = se.SkillEnv('place', seed=0)
senv.expert.phase_after = 400
obs, info = senv.reset(seed=1)
check('preroll runs past skill horizon on its own budget',
      info['preroll_ok'] and senv.expert.counter >= 400
      and not senv.done and senv.env.steps == 0
      and senv.env.max_steps == sk.SKILLS['place']['max_steps'])
check('reset hold spike traced with negative step + phase',
      info['reset_peak_force'] == 25.0 and info['reset_peak_step'] < 0
      and info['reset_peak_phase'] == 'env_reset_hold'
      and info['first_forces_reset'][2] == 25.0)

# pre-roll failure: terminated, explicitly flagged, does not run the skill
senv2 = se.SkillEnv('place', seed=0)
senv2.expert.phase_after = 99999
senv2.expert.fail_after = 10
obs, info = senv2.reset(seed=2)
check('preroll failure terminates episode',
      not info['preroll_ok'] and senv2.done
      and info['fail'] == 'preroll_failed')
res = ts._skill_episode(senv2, senv2.expert, None, 2, 0.0,
                        np.random.default_rng(0))
check('train episode early-returns on preroll failure',
      res['stat']['fail'] == 'preroll_failed'
      and res['stat']['success'] is False
      and res['obs'].shape[0] == 0
      and res['stat']['peak_step'] < 0
      and res['stat']['peak_phase'] == 'env_reset_hold')

# grasp randomize settle holds are traced under their own phase
senv3 = se.SkillEnv('grasp', seed=0)
obs, info = senv3.reset(seed=3)
phases_seen = {ph for ph, _f in senv3._reset_trace}
check('randomize hold traced',
      'randomize_hold' in phases_seen and 'env_reset_hold' in phases_seen
      and len(senv3._reset_trace) == 45 + 8 + 30 + 8)

# normal train episode: overall peak is the reset spike, not skill contact
res = ts._skill_episode(senv, senv.expert, None, 1, 0.0,
                        np.random.default_rng(0))
check('train stat peak covers reset',
      res['stat']['peak_force'] == 25.0
      and res['stat']['skill_peak_force'] == 2.0
      and res['stat']['peak_step'] < 0
      and res['stat']['peak_phase'] == 'env_reset_hold'
      and res['stat']['first_forces'][2] == 25.0)

# carry geometry in _state: own pad + carry height only
senv4 = se.SkillEnv('lift_carry', seed=0)
env = senv4.env
env.held, env.held_by = {'box_r'}, {'right': {'box_r'}, 'left': set()}
env.gt['box_r'] = (np.array([1.54, 2.56, 0.753 + 0.025 + 0.085]), np.eye(3))
st = senv4._state()
check('state carry_ready above own pad',
      st['carry_ready'] and st['carry_dist_xy'] == 0.0
      and abs(st['carry_clearance_m'] - 0.085) < 1e-9)
env.gt['box_r'] = (np.array([1.32, 2.56, 0.753 + 0.025 + 0.085]), np.eye(3))
check('state not carry_ready over bin', not senv4._state()['carry_ready'])
env.gt['box_r'] = (np.array([1.54, 2.56, 0.753 + 0.025 + 0.20]), np.eye(3))
check('state not carry_ready at air height',
      not senv4._state()['carry_ready'])
env.gt['box_r'] = (np.array([1.54, 2.56, 0.753 + 0.025 + 0.085]), np.eye(3))
env.held_by = {'right': set(), 'left': {'box_r'}}
check('state not carry_ready on wrong arm pad',
      not senv4._state()['carry_ready'])

# snapshot / restore: complete state, no inherited false success
senv5 = se.SkillEnv('place', seed=0)
senv5.expert.phase_after = 1
senv5.reset(seed=5)
env = senv5.env
env.steps = 123
env.placed = {'box_l'}
env.ever_grasped, env.ever_lifted = {'box_r'}, {'box_r'}
env.z0 = {'box_r': 0.78, 'box_l': 0.79}
env.held, env.held_by = {'box_r'}, {'right': {'box_r'}, 'left': set()}
env.obj_map = [{'center': np.array([1.3, 2.5, 0.8]), 'last_seen': 120,
                'own_seen': 121, 'hits': 3}]
env.last_perc_step = 122
senv5.expert.arms['right'].last_perc = 122
snap = se.snapshot_state(env, senv5.expert)
# trash live state the way an unrelated reset would leave it
env.placed, env.ever_grasped, env.ever_lifted = {'box_r'}, set(), set()
env.z0 = {'box_r': 0.99, 'box_l': 0.99}
env.held, env.held_by, env.obj_map = set(), {s: set() for s in SIDES}, []
se.restore_state(senv5, snap)
st = senv5._state()
check('restore brings back z0/placed/held/obj_map',
      env.z0 == {'box_r': 0.78, 'box_l': 0.79}
      and env.placed == {'box_l'} and env.held == {'box_r'}
      and len(env.obj_map) == 1 and env.obj_map[0]['hits'] == 3)
check('restore shifts step stamps to skill clock',
      env.steps == 0 and env.obj_map[0]['last_seen'] == -3
      and env.last_perc_step == -1
      and senv5.expert.arms['right'].last_perc == -1
      and env.max_steps == sk.SKILLS['place']['max_steps'])
check('snapshot milestones do not fake skill success',
      st['placed'] is False and st['grasped'] is False
      and st['lifted'] is False
      and not sk.skill_success('place', st))
env.placed.add('box_r')
check('new placement after restore counts',
      senv5._state()['placed'] is True)

print('\n%d v7 checks passed' % passed)
