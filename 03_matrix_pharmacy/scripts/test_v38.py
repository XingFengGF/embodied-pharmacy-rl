# -*- coding: utf-8 -*-
"""v38 synthetic checks (114/115号): hybrid closing gate, no simulator.

A 2cm cap (dev + submission limits, every ablation mode bounded)
B place node wired but default OFF (dev + submission)
C expert-lead step (hybrid step = expert dynamics; force guard decay)
D ablation semantics A-F judgment set + G/H/R attribution extras
E extended distribution switch (clutter_env ranges, current identical
  to the pre-v38 placement draw-for-draw, train mixed >=50% extended)
F orient deferred/degraded (skill line + submission optional weights)
G identity vendored into the submission package (body-identical,
  four sources, unresolved non-position raises)
H 114/115 doc alignment (ablation definitions + commands vs --help)
Run: python scripts/test_v38.py   (from 03_matrix_pharmacy/)
"""
import importlib.util
import logging
import os
import subprocess
import sys
import tempfile
import types

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
ROOT = os.path.dirname(PROJ)
sys.path.insert(0, SCRIPTS)
sys.modules.setdefault('motrixsim', types.ModuleType('motrixsim'))

import numpy as np  # noqa: E402

import clutter_env as ce  # noqa: E402
import eval_hybrid as eh  # noqa: E402
import hybrid_residual as hy  # noqa: E402
import skill_cfg as cfg  # noqa: E402
import train_hybrid_residual as thr  # noqa: E402
from g1_dual_arm_ik import axis_angle, rot_z  # noqa: E402
from robot_env import quat_xyzw_to_mat  # noqa: E402

passed = 0


def check(name, cond):
    global passed
    assert cond, 'FAIL: %s' % name
    passed += 1
    print('ok -', name)


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding='utf-8') as f:
        return f.read()


STATE = {'up_z': 0.9, 'cos_front': 0.8, 'peak_force': 5.0,
         'target_yaw': 0.4, 'rel_pos': [0.05, -0.03, 0.1],
         'forces': [4, 5], 'grip_frac': 0.4}
PHASES_ALL = list(hy.PHASES) + ['select', 'release', 'retreat', 'hold',
                                'done']


def saturated_weights(path):
    pol = hy.ResidualPolicy(seed=3)
    pol.W2[:] = 0.0
    pol.b2[:] = 5.0            # raw() ~ +1 on every channel
    pol.save(path)
    return path


# ---- A: 2cm cap -----------------------------------------------------------
check('A residual limits: pos channels all 2cm, dyaw 0.15',
      list(hy.RESIDUAL_LIMITS) == [0.02, 0.02, 0.15, 0.02, 0.02])
with tempfile.TemporaryDirectory() as td:
    wpath = saturated_weights(os.path.join(td, 'residual.npz'))
    for letter in 'ABCDEFGHR':
        pol = hy.make_ablation_policy(letter, weights=wpath)
        bounded = True
        for phase in PHASES_ALL:
            res = pol.act(STATE, phase)
            bounded &= all(abs(res[k]) <= hy.RESIDUAL_LIMITS[i] + 1e-12
                           for i, k in enumerate(hy.RESIDUAL_NAMES))
            for _ in range(30):     # applied offset integrates, still capped
                pol.apply_to_action(np.zeros(14), STATE, phase,
                                    arm='right', offset=0)
                applied = pol.applied_offset('right')
                bounded &= all(
                    abs(applied[k]) <= hy.RESIDUAL_LIMITS[i] + 1e-12
                    for i, k in enumerate(hy.RESIDUAL_NAMES))
            pol.reset()
        check('A mode %s desired+applied always within cap' % letter,
              bounded)
    # lift_dz specifically: the skeleton's 3cm must not come back
    pol = hy.make_ablation_policy('B', weights=wpath)
    check('A lift_dz desired == 2cm cap (not 3cm)',
          abs(pol.act(STATE, 'lift')['lift_dz'] - 0.02) < 1e-4)

# submission limits mirror
sys.path.insert(0, os.path.join(ROOT, 'competition_submission'))
from src import control_policy as sub_ctrl  # noqa: E402
from src import identity as sub_identity  # noqa: E402
from src import model_policy as sub_model  # noqa: E402

check('A submission RESIDUAL_LIMITS all pos <= 2cm',
      sub_ctrl.RESIDUAL_LIMITS == {'dx': 0.02, 'dy': 0.02, 'dyaw': 0.15,
                                   'dz': 0.02, 'place_dxy': 0.02})
check('A submission clip_residual enforces cap + node scoping',
      sub_ctrl.clip_residual('descend', {'dx': 1.0, 'dz': 1.0})
      == {'dx': 0.02, 'dy': 0.0, 'dyaw': 0.0})

# ---- B: place default off --------------------------------------------------
check('B dev DEFAULT_ACTIVE_NODES = grasp+lift',
      hy.DEFAULT_ACTIVE_NODES == ('grasp', 'lift'))
check('B submission DEFAULT_ACTIVE_NODES = grasp+lift',
      sub_ctrl.DEFAULT_ACTIVE_NODES == ('grasp', 'lift'))
with tempfile.TemporaryDirectory() as td:
    wpath = saturated_weights(os.path.join(td, 'residual.npz'))
    pol = hy.make_ablation_policy('B', weights=wpath)
    place_zero = all(pol.act(STATE, ph)['place_dxy'] == 0.0
                     for ph in PHASES_ALL)
    a = np.zeros(14)
    for ph in ('carry', 'lower', 'release'):
        a, _ = pol.apply_to_action(a, STATE, ph, arm='right', offset=0)
    check('B place_dxy desired+applied zero by default (all phases)',
          place_zero and pol.applied_offset('right')['place_dxy'] == 0.0
          and np.all(a == 0.0))
    # wiring still exists when explicitly enabled (separate decision)
    pol_on = hy.ResidualPolicy(mode='fixed',
                               fixed_residual={'place_dxy': 0.02},
                               active_nodes=('grasp', 'lift', 'place'))
    check('B place wiring live when explicitly enabled',
          pol_on.act(STATE, 'carry')['place_dxy'] == 0.02)
    # submission skeleton: same default, even with weights present
    root = os.path.join(td, 'pkg')
    os.makedirs(os.path.join(root, 'model', 'weights'))
    rng = np.random.default_rng(0)
    np.savez(os.path.join(root, 'model', 'weights',
                          'ckpt_residual_best.npz'),
             a_W0=rng.normal(size=(10, 8)), a_b0=np.ones(8),
             a_W1=rng.normal(size=(8, 5)), a_b1=np.ones(5))
    sub = sub_model.HybridResidualPolicy(
        sub_model.Path(root), logging.getLogger('test_v38'))
    check('B submission residual available but place phase zero',
          sub.available
          and sub.residual('carry', np.ones(10)) == {'place_dxy': 0.0}
          and sub.residual('lower', np.ones(10)) == {'place_dxy': 0.0}
          and any(v != 0.0
                  for v in sub.residual('descend', np.ones(10)).values()))

# ---- C: expert-lead step ---------------------------------------------------
class StubArm:
    def __init__(self, side, phase):
        self.side, self.phase = side, phase
        self.desc_stage = 1
        self.target = {'center': np.array([0.1, 0.2, 0.8]),
                       'up': np.array([0, 0, 1.0]),
                       'front': np.array([0.4, -0.9, 0.0])}
        self.slot = None
        self.guard_trigger_count = 0
        self.log = []


class StubExpert:
    """Mimics the ClutterExpert.act contract that matters here:
    advance=True sets env._v36_expert_lead (expert dynamics for the
    next env.step); advance=False must not."""

    def __init__(self, phases=('descend', 'lift')):
        self.arms = {'right': StubArm('right', phases[0]),
                     'left': StubArm('left', phases[1])}
        self.phase, self.failed, self.t_phase = phases[0], False, 0
        self.base_action = np.linspace(-0.5, 0.5, 14)

    def reset(self):
        pass

    def snapshot(self):
        return {}

    def restore(self, snap):
        pass

    def act(self, env, advance=True):
        if advance:
            env._v36_expert_lead = True
        return self.base_action.copy()


with tempfile.TemporaryDirectory() as td:
    wpath = saturated_weights(os.path.join(td, 'residual.npz'))
    for letter in ('A', 'B'):
        env = types.SimpleNamespace(_v36_expert_lead=False,
                                    tcp={'right': np.zeros(3),
                                         'left': np.zeros(3)},
                                    forces={'right': np.array([4.0, 5.0]),
                                            'left': np.array([4.0, 5.0])},
                                    grip_q={'right': 0.2, 'left': 0.2},
                                    held_est={})
        expert = StubExpert()
        hybrid = hy.HybridExpert(
            expert, hy.make_ablation_policy(letter, weights=wpath))
        action = hybrid.act(env)
        check('C mode %s hybrid step is expert-lead (flag set for env.step)'
              % letter, env._v36_expert_lead is True)
        if letter == 'A':
            check('C mode A action bit-for-bit expert',
                  np.array_equal(action, expert.base_action))
        else:
            diff = np.abs(action - expert.base_action)
            check('C mode B residual folds in, gripper/roll/pitch untouched',
                  diff.max() > 0
                  and all(diff[i] == 0 for i in (3, 4, 6, 10, 11, 13)))
    # advance=False: DAgger label, no flag, servo frozen
    env = types.SimpleNamespace(_v36_expert_lead=False)
    hybrid = hy.HybridExpert(StubExpert(),
                             hy.make_ablation_policy('B', weights=wpath))
    hybrid.act(env, advance=False)
    check('C advance=False sets no expert-lead flag, servo not advanced',
          env._v36_expert_lead is False
          and all(v == 0.0
                  for v in hybrid.policy.applied_offset('right').values()))
# source contract: real expert sets it, real env consumes+clears it
expert_src = read('03_matrix_pharmacy', 'scripts', 'clutter_expert.py')
env_src = read('03_matrix_pharmacy', 'scripts', 'clutter_env.py')
check('C clutter_expert.act(advance=True) sets _v36_expert_lead',
      'env._v36_expert_lead = True' in expert_src)
check('C clutter_env.step consumes and clears the expert-lead flag',
      "_expert_lead = bool(getattr(self, '_v36_expert_lead', False))"
      in env_src and 'self._v36_expert_lead = False' in env_src)
# force guard: residual decays to expert target under load (L4 wrapper side)
pol = hy.ResidualPolicy(mode='fixed',
                        fixed_residual={'grasp_dx': 0.02, 'grasp_dy': 0.02})
for _ in range(20):
    pol.apply_to_action(np.zeros(7), STATE, 'descend')
loaded = dict(STATE, peak_force=hy.FORCE_GUARD_N + 1.0)
for _ in range(20):
    _a, res = pol.apply_to_action(np.zeros(7), loaded, 'descend')
check('C force guard zeroes desired and decays applied under load',
      all(v == 0.0 for v in res.values())
      and pol.applied_offset('right')['grasp_dx'] == 0.0)

# ---- D: ablation semantics -------------------------------------------------
with tempfile.TemporaryDirectory() as td:
    wpath = saturated_weights(os.path.join(td, 'residual.npz'))
    a_pol = hy.make_ablation_policy('A', weights=wpath)
    check('D A disabled: zero residual, action bit-for-bit',
          all(v == 0.0 for ph in PHASES_ALL
              for v in a_pol.act(STATE, ph).values())
          and np.array_equal(
              a_pol.apply_to_action(np.linspace(-1, 1, 14), STATE,
                                    'descend')[0],
              np.linspace(-1, 1, 14)))
    b_pol = hy.make_ablation_policy('B', weights=wpath)
    check('D B trained: nonzero grasp+lift, zero place',
          b_pol.act(STATE, 'descend')['grasp_dx'] > 0.019
          and b_pol.act(STATE, 'lift')['lift_dz'] > 0.019
          and b_pol.act(STATE, 'carry')['place_dxy'] == 0.0)
    c_pol = hy.make_ablation_policy('C', weights=wpath)
    check('D C zero: wiring live, output forced zero',
          c_pol.enabled and c_pol.mode == 'zero'
          and all(v == 0.0 for ph in PHASES_ALL
                  for v in c_pol.act(STATE, ph).values()))
    d_pol = hy.make_ablation_policy('D', weights=wpath)
    fresh = hy.ResidualPolicy(seed=0, mode='untrained')
    check('D D untrained: fresh init at seed 0, weights ignored',
          np.array_equal(d_pol.W1, fresh.W1)
          and not np.array_equal(d_pol.b2, b_pol.b2))
    e_pol = hy.make_ablation_policy('E')
    check('D E fixed: constant half-limit, state-independent, node-scoped',
          e_pol.act(STATE, 'descend') == e_pol.act(
              dict(STATE, target_yaw=-0.4), 'descend')
          and e_pol.act(STATE, 'descend')['grasp_dx'] == 0.01
          and e_pol.act(STATE, 'descend')['lift_dz'] == 0.0)
    f_pol = hy.make_ablation_policy('F', weights=wpath)
    # saturated net is permutation-invariant; use a trained-shaped net
    rng = np.random.default_rng(7)
    shaped = hy.ResidualPolicy(seed=7)
    shaped.W2[:] = rng.normal(0, 0.5, shaped.W2.shape)
    shaped.save(wpath)
    b2 = hy.make_ablation_policy('B', weights=wpath)
    f2 = hy.make_ablation_policy('F', weights=wpath)
    check('D F shuffled: same weights, permuted features change decision',
          np.array_equal(b2.W1, f2.W1)
          and b2.act(STATE, 'descend') != f2.act(STATE, 'descend'))
    g_pol = hy.make_ablation_policy('G', weights=wpath)
    h_pol = hy.make_ablation_policy('H', weights=wpath)
    check('D G grasp-only: grasp live, lift zero',
          g_pol.active_nodes == ('grasp',)
          and any(v != 0.0 for v in g_pol.act(STATE, 'descend').values())
          and g_pol.act(STATE, 'lift')['lift_dz'] == 0.0)
    check('D H lift-only: lift live, grasp zero',
          h_pol.active_nodes == ('lift',)
          and h_pol.act(STATE, 'lift')['lift_dz'] != 0.0
          and all(v == 0.0 for v in h_pol.act(STATE, 'descend').values()))
    r1 = hy.make_ablation_policy('R', seed=5)
    r2 = hy.make_ablation_policy('R', seed=5)
    seq1 = [r1.act(STATE, 'descend') for _ in range(5)]
    seq2 = [r2.act(STATE, 'descend') for _ in range(5)]
    check('D R random: seeded stream reproducible, bounded, place zero',
          seq1 == seq2
          and all(abs(v) <= 0.02 + 1e-12
                  for r in seq1 for k, v in r.items() if k != 'grasp_dyaw')
          and all(r['place_dxy'] == 0.0 and r['lift_dz'] == 0.0
                  for r in seq1))
    for letter in 'BFGH':
        try:
            hy.make_ablation_policy(letter)
            ok = False
        except ValueError:
            ok = True
        check('D mode %s without weights raises' % letter, ok)
    try:
        hy.make_ablation_policy('X')
        ok = False
    except ValueError:
        ok = True
    check('D unknown ablation letter raises', ok)
check('D ABLATION_MODES = A-F judgment + G/H/R extras',
      set(hy.ABLATION_MODES) == set('ABCDEFGHR')
      and eh.JUDGMENT_MODES == 'ABCDEF' and eh.EXTRA_MODES == 'GHR')
check('D judge: extras do not complete a judgment',
      not eh.judge({'B': [{'success_force': 1, 'success_placed': 1,
                           'peak_force': 1.0}],
                    'G': [{'success_force': 1, 'success_placed': 1,
                           'peak_force': 1.0}]})['judgment_complete'])
check('D parse_modes keeps order, rejects typos',
      eh.parse_modes('ABCDEF,GHR') == list('ABCDEFGHR'))
try:
    eh.parse_modes('ABCX')
    ok = False
except ValueError:
    ok = True
check('D parse_modes unknown letter raises', ok)

# ---- E: extended distribution switch ---------------------------------------
tier = cfg.SCENE_TIERS['extended']
for cur, yaw in ((0, 0.08), (1, 0.20), (2, 0.30)):
    par = ce.distribution_params(cur, 'current')
    check('E current curriculum %d ranges = pre-v38' % cur,
          par == {'distribution': 'current', 'yaw_range': yaw,
                  'tilt_range': 0.03, 'pos_xy_m': 0.0,
                  'slot_xy_jitter': 0.003})
    par = ce.distribution_params(cur, 'extended')
    check('E extended curriculum %d = SCENE_TIERS extended tier' % cur,
          par['yaw_range'] == tier['yaw_range'] == 0.45
          and par['tilt_range'] == tier['tilt_range'] == 0.15
          and par['pos_xy_m'] == tier['pos_xy_m'] == 0.015)
try:
    ce.distribution_params(1, 'extened')
    ok = False
except ValueError:
    ok = True
check('E unknown distribution raises (no silent current)', ok)
check('E ClutterEnv default distribution current + reset switch wired',
      "distribution='current'" in env_src
      and 'def reset(self, seed=None, curriculum=None, distribution=None)'
      in env_src)
check('E eval MAX_REGRESS: extended B>A, current B>=A-5ep',
      eh.MAX_REGRESS_VS_A == {'current': 5, 'extended': -1})
check('E train mixed alternates extended-first, >=50% extended',
      [thr.seed_distribution(i, 'mixed') for i in range(5)]
      == ['extended', 'current', 'extended', 'current', 'extended']
      and thr.seed_distribution(3, 'extended') == 'extended'
      and thr.seed_distribution(3, 'current') == 'current')


class FakeBody:
    def __init__(self):
        self.pos = self.quat = None

    def set_translation(self, data, p):
        self.pos = np.asarray(p, dtype=float).copy()

    def set_rotation(self, data, q):
        self.quat = np.asarray(q, dtype=float).copy()

    def set_global_linear_velocity(self, data, v):
        pass

    def set_global_angular_velocity(self, data, v):
        pass


def stub_env(distribution):
    env = ce.ClutterEnv.__new__(ce.ClutterEnv)
    env.objs = [{'name': 'clutter_box_0%d' % i, 'kind': 'box',
                 'size': [0.09, 0.05, 0.04]} for i in range(1, 5)] + \
               [{'name': 'bottle_0%d' % i, 'kind': 'bottle',
                 'size': [0.05, 0.05, 0.12]} for i in range(1, 3)]
    env.obj_fb = {o['name']: FakeBody() for o in env.objs}
    env.ix0, env.ix1, env.iy0, env.iy1 = 0.9, 1.3, 2.2, 2.6
    env.bin_center = np.array([1.1, 2.4, 0.8])
    env.floor_top = 0.75
    env.half_h = {o['name']: 0.5 * o['size'][2] for o in env.objs}
    env.park_pos = {o['name']: np.array([-2.0 - i, -1.0, 0.12])
                    for i, o in enumerate(env.objs)}
    env.data = None
    env.distribution = distribution
    return env


def legacy_place_cur1(seed):
    """Pre-v38 _place_objects draw sequence, curriculum 1, verbatim."""
    rng = np.random.default_rng(seed)
    cols_x = [0.9 + 0.088, 1.3 - 0.088]
    rows_y = [2.2 + 0.030, 2.4, 2.6 - 0.030]
    assign = [('left', 0, 'clutter_box_01'), ('left', 1, 'clutter_box_02'),
              ('right', 0, 'clutter_box_03'), ('right', 1, 'clutter_box_04')]
    yaws, pos = {}, {}
    for s_arm, r, n in assign:
        sx, sy = cols_x[0 if s_arm == 'left' else 1], rows_y[r]
        yaws[n] = float(rng.uniform(-0.20, 0.20))
        pos[n] = np.array([sx + float(rng.uniform(-0.003, 0.003)),
                           sy + float(rng.uniform(-0.003, 0.003)),
                           0.75 + 0.02 + 0.002])
    out = {}
    for n in ['clutter_box_0%d' % i for i in range(1, 5)]:
        tilt = axis_angle([1, 0, 0], float(rng.uniform(-0.03, 0.03))) @ \
            axis_angle([0, 1, 0], float(rng.uniform(-0.03, 0.03))) @ \
            rot_z(yaws[n])
        out[n] = (pos[n], ce.rot_to_quat_xyzw(tilt))
    return out


env = stub_env('current')
env._place_objects(np.random.default_rng(970000), 1)
legacy = legacy_place_cur1(970000)
check('E current placement bit-identical to pre-v38 (pos+quat, seed 970000)',
      all(np.array_equal(env.obj_fb[n].pos, legacy[n][0])
          and np.array_equal(env.obj_fb[n].quat, legacy[n][1])
          for n in legacy))
# extended: ranges actually widen, boxes stay in-bin, paired determinism
slots = {'clutter_box_01': (0.988, 2.23), 'clutter_box_02': (0.988, 2.4),
         'clutter_box_03': (1.212, 2.23), 'clutter_box_04': (1.212, 2.4)}
max_dev, min_upz, in_bin = 0.0, 1.0, True
for seed in range(970000, 970200):
    e = stub_env('extended')
    e._place_objects(np.random.default_rng(seed), 1)
    for n, (sx, sy) in slots.items():
        p = e.obj_fb[n].pos
        max_dev = max(max_dev, abs(p[0] - sx), abs(p[1] - sy))
        R = quat_xyzw_to_mat(e.obj_fb[n].quat)
        min_upz = min(min_upz, float(R[2, 2]))
        ext = np.abs(R) @ np.array([0.045, 0.025, 0.02])
        in_bin &= (0.9 + ext[0] - 1e-9 <= p[0] <= 1.3 - ext[0] + 1e-9
                   and 2.2 + ext[1] - 1e-9 <= p[1] <= 2.6 - ext[1] + 1e-9
                   and abs(p[2] - (0.75 + ext[2] + 0.002)) < 1e-12)
check('E extended xy perturbation exceeds slot jitter (<=0.018 total)',
      0.003 < max_dev <= 0.018 + 1e-12)
check('E extended tilt widened (min up_z below current-tier floor)',
      min_upz < 0.99)
check('E extended boxes clipped in-bin at rotated extent height', in_bin)
e1, e2 = stub_env('extended'), stub_env('extended')
e1._place_objects(np.random.default_rng(970001), 1)
e2._place_objects(np.random.default_rng(970001), 1)
check('E extended same seed = same placement (paired across modes)',
      all(np.array_equal(e1.obj_fb[n].pos, e2.obj_fb[n].pos)
          and np.array_equal(e1.obj_fb[n].quat, e2.obj_fb[n].quat)
          for n in slots))
e1._place_objects(np.random.default_rng(970001), 1,
                  distribution='current')
check('E per-call distribution switch overrides env default',
      all(np.array_equal(e1.obj_fb[n].pos, legacy_place_cur1(970001)[n][0])
          for n in slots))

# ---- F: orient deferred / degraded -----------------------------------------
check('F orient skill deferred, excluded from active order',
      cfg.SKILLS['orient'].get('deferred') is True
      and 'orient' in cfg.DEFERRED_SKILLS
      and 'orient' not in cfg.ACTIVE_SKILL_ORDER)
check('F submission orient optional, grasp/lift/place required',
      sub_model.OPTIONAL_SKILLS == ('orient',)
      and sub_model.REQUIRED_SKILLS == ('grasp', 'lift_carry', 'place'))


def write_skill_weights(root, names):
    wdir = os.path.join(root, 'model', 'weights')
    os.makedirs(wdir, exist_ok=True)
    rng = np.random.default_rng(1)
    for name in names:
        np.savez(os.path.join(wdir, 'ckpt_skill_%s_best.npz' % name),
                 a_W0=rng.normal(size=(10, 8)), a_b0=np.zeros(8),
                 a_W1=rng.normal(size=(8, 14)), a_b1=np.zeros(14))


with tempfile.TemporaryDirectory() as td:
    write_skill_weights(td, ('grasp', 'lift_carry', 'place'))  # no orient
    pol = sub_model.ModelPolicy(sub_model.Path(td),
                                logging.getLogger('test_v38'))
    check('F missing orient weights degrade, do not raise',
          pol.degraded == ['orient'] and not pol.orient_available
          and set(pol.policies) == {'grasp', 'lift_carry', 'place'})
with tempfile.TemporaryDirectory() as td:
    write_skill_weights(td, ('lift_carry', 'place', 'orient'))  # no grasp
    try:
        sub_model.ModelPolicy(sub_model.Path(td),
                              logging.getLogger('test_v38'))
        ok = False
    except FileNotFoundError:
        ok = True
    check('F missing required skill weights still raise', ok)

# ---- G: identity into the submission package -------------------------------
sub_id_src = read('competition_submission', 'src', 'identity.py')
dev_id_src = read('03_matrix_pharmacy', 'scripts', 'identity.py')
check('G src/identity.py exists and body matches dev identity.py',
      sub_id_src[sub_id_src.index('"""'):]
      == dev_id_src[dev_id_src.index('"""'):])
check('G identity sources = position/manifest/scene_name/ocr',
      tuple(sub_identity.SOURCES)
      == ('position', 'manifest', 'scene_name', 'ocr'))
pads = {'left': [{'name': 'slot1', 'xy': [0.0, 0.0], 'drug_name': 'A'},
                 {'name': 'slot2', 'xy': [0.0, 1.0], 'drug_name': 'B'}],
        'right': [{'name': 'slot3', 'xy': [2.0, 0.0], 'drug_name': 'C'},
                  {'name': 'slot4', 'xy': [2.0, 1.0], 'drug_name': 'D'}]}
objs = [{'name': 'box_b', 'center': [0.1, 0.9, 0.8], 'drug_name': 'B'},
        {'name': 'box_a', 'center': [0.1, 0.1, 0.8], 'drug_name': 'A'},
        {'name': 'box_d', 'center': [1.9, 0.9, 0.8], 'drug_name': 'D'},
        {'name': 'box_c', 'center': [1.9, 0.1, 0.8], 'drug_name': 'C'}]
by_name = lambda assigned: {n: pad['name']  # noqa: E731
                            for n, (_arm, pad) in assigned.items()}
check('G identity position assignment by row',
      by_name(sub_identity.assign_slots(objs, pads, 1.0,
                                        source='position'))
      == {'box_a': 'slot1', 'box_b': 'slot2',
          'box_c': 'slot3', 'box_d': 'slot4'})
check('G identity manifest assignment by drug map',
      by_name(sub_identity.assign_slots(
          objs, pads, 1.0, source='manifest',
          identity_map={'box_a': 'slot4', 'box_b': 'slot3',
                        'box_c': 'slot2', 'box_d': 'slot1'}))
      == {'box_a': 'slot4', 'box_b': 'slot3',
          'box_c': 'slot2', 'box_d': 'slot1'})
check('G identity scene_name assignment by body name',
      by_name(sub_identity.assign_slots(
          [{'name': 'drug_A_box', 'center': [0, 0, 0]},
           {'name': 'drug_B_box', 'center': [0, 1, 0]},
           {'name': 'drug_C_box', 'center': [2, 0, 0]},
           {'name': 'drug_D_box', 'center': [2, 1, 0]}],
          pads, 1.0, source='scene_name',
          identity_map={'drug_A': 'slot1', 'drug_B': 'slot2',
                        'drug_C': 'slot3', 'drug_D': 'slot4'}))
      == {'drug_A_box': 'slot1', 'drug_B_box': 'slot2',
          'drug_C_box': 'slot3', 'drug_D_box': 'slot4'})
check('G identity ocr assignment by label',
      by_name(sub_identity.assign_slots(
          objs, pads, 1.0, source='ocr',
          ocr_labels={'box_a': 'D', 'box_b': 'C',
                      'box_c': 'B', 'box_d': 'A'}))
      == {'box_a': 'slot4', 'box_b': 'slot3',
          'box_c': 'slot2', 'box_d': 'slot1'})
try:
    sub_identity.assign_slots(
        [{'name': 'box_x', 'center': [0, 0, 0], 'drug_name': 'UNKNOWN'}],
        pads, 1.0, source='manifest', identity_map={})
    ok = False
except ValueError:
    ok = True
check('G unresolved non-position identity raises (no silent fallback)', ok)
ctrl = sub_ctrl.ControlPolicy(sub_ctrl.Path(ROOT),
                              logging.getLogger('test_v38'))
check('G control_policy.resolve_identity delegates to identity.py',
      by_name(ctrl.resolve_identity(objs, pads, 1.0))
      == {'box_a': 'slot1', 'box_b': 'slot2',
          'box_c': 'slot3', 'box_d': 'slot4'})

# ---- H: 114/115 doc alignment ----------------------------------------------
doc114 = read('01_文档', '114_v38Hybrid修正版调查与设计.md')
doc115 = read('01_文档', '115_给本地AI的任务说明-v38Hybrid.md')
for tag, doc in (('114', doc114), ('115', doc115)):
    check('H %s ablation A-F = expert/trained/zero/untrained/fixed/shuffled'
          % tag,
          all(k in doc for k in ('纯专家', '零残差', '未训练', '固定',
                                 '打乱')))
    check('H %s G/H/R extras = grasp-only/lift-only/random' % tag,
          all(k in doc for k in ('grasp-only', 'lift-only', '随机残差'))
          and '额外' in doc)
    check('H %s no stale C=grasp-only / D=lift-only definition' % tag,
          '只开 grasp 残差' not in doc and '只开 lift 残差' not in doc
          and 'C grasp-only' not in doc and 'D lift-only' not in doc)
check('H 115 judgment runs A-F in one paired --modes invocation',
      '--modes ABCDEF' in doc115 and '--mode $g' not in doc115)
check('H 115 selection includes G/H/R extras',
      '--modes ABCDEFGHR' in doc115)
check('H 115 train command uses mixed distribution + residual.npz path',
      '--distribution mixed' in doc115
      and 'logs/hybrid/residual_v38/residual.npz' in doc115)
check('H 115 extended distribution in both selection and judgment',
      doc115.count('--distribution extended') >= 2
      and doc115.count('--distribution current') >= 2)
# every flag used in 115 commands exists in the real --help
for script in ('eval_hybrid.py', 'train_hybrid_residual.py'):
    out = subprocess.run([sys.executable,
                          os.path.join(SCRIPTS, script), '--help'],
                         capture_output=True, text=True)
    check('H %s --help runs clean' % script, out.returncode == 0)
    used = {tok for line in doc115.splitlines() if script in line
            or line.strip().startswith('--')
            for tok in line.split() if tok.startswith('--')}
    # only flags on command lines of this script (continuation lines
    # included via the startswith rule, shared flags are in both helps)
    missing = {f for f in used if f not in out.stdout
               and f in ('--modes', '--distribution', '--episodes',
                         '--seed-base', '--allow-selection-seeds',
                         '--curriculum', '--max-steps', '--weights',
                         '--out-dir', '--collect-episodes', '--epochs',
                         '--seed')}
    check('H 115 flags for %s all exist in --help' % script, not missing)

print('\n%d v38 checks passed' % passed)
