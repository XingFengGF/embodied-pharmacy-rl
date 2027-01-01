# -*- coding: utf-8 -*-
"""v35 synthetic checks: chained breakpoints + force root fixes (105号).

A cap_policy_action rot cap, B anti-windup/escape/wrist-dmin pure
helpers, C selector confirm-hold/default, D observe-reset seam,
E expert finish-all + model burn cap + participation accounting,
F adopt cmd/hint/retreat_wait/R_final, G fixed slot + retreat
done_pads gating, H eval summary fields, I env wiring (source),
J vendored byte-identity. No simulator: motrixsim stubbed.
"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.modules.setdefault('motrixsim', types.ModuleType('motrixsim'))

import numpy as np

import skill_cfg as cfg
from skill_selector import SkillSelector
from eval_chained import summarize_chained

passed = 0


def check(name, cond):
    global passed
    assert cond, 'FAIL: %s' % name
    passed += 1
    print('ok -', name)


class EnvVar:
    def __init__(self, name, value):
        self.name, self.value = name, value

    def __enter__(self):
        self.old = os.environ.get(self.name)
        if self.value is None:
            os.environ.pop(self.name, None)
        else:
            os.environ[self.name] = self.value
        return self

    def __exit__(self, *exc):
        if self.old is None:
            os.environ.pop(self.name, None)
        else:
            os.environ[self.name] = self.old
        return False


# ---- A: rotation cap ------------------------------------------------------
a = cfg.cap_policy_action(np.ones(14))
check('pos cap 0.5 kept', abs(np.linalg.norm(a[0:3]) - 0.5) < 1e-9)
check('rot cap 0.35', abs(np.linalg.norm(a[3:6]) - 0.35) < 1e-9
      and abs(np.linalg.norm(a[10:13]) - 0.35) < 1e-9)
check('gripper untouched', a[6] == 1.0 and a[13] == 1.0)
a = cfg.cap_policy_action(np.ones(14), pos_cap=0)
check('pos cap off, rot still capped',
      abs(np.linalg.norm(a[0:3]) - np.sqrt(3)) < 1e-9
      and abs(np.linalg.norm(a[3:6]) - 0.35) < 1e-9)
a = cfg.cap_policy_action(np.ones(14), rot_cap=0)
check('rot cap off, pos still capped',
      abs(np.linalg.norm(a[0:3]) - 0.5) < 1e-9
      and abs(np.linalg.norm(a[3:6]) - np.sqrt(3)) < 1e-9)
small = np.full(14, 0.1)
check('small action unchanged',
      np.allclose(cfg.cap_policy_action(small), small))

# ---- B: anti-windup / escape / wrist dmin ---------------------------------
pos, R, clamped = cfg.clamp_target_pose(
    [0.10, 0, 0], [0, 0, 0], np.eye(3), np.eye(3))
check('tgt_pos clamped to 20mm', clamped
      and abs(np.linalg.norm(pos) - 0.020) < 1e-12)
pos, R, clamped = cfg.clamp_target_pose(
    [0.010, 0, 0], [0, 0, 0], np.eye(3), np.eye(3))
check('clean-path tgt untouched', not clamped and pos[0] == 0.010)
th = 0.5
Rz = np.array([[np.cos(th), -np.sin(th), 0],
               [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
pos, R, clamped = cfg.clamp_target_pose([0, 0, 0], [0, 0, 0], Rz, np.eye(3))
rv, ang = cfg._rotvec_of(R)
check('tgt_R clamped to 0.1rad', clamped and abs(ang - 0.1) < 1e-9)
pos, R, clamped = cfg.clamp_target_pose(
    [0.10, 0, 0], [0, 0, 0], Rz, np.eye(3), pos_lim=0, rot_lim=0)
check('anti-windup ablation off', not clamped and pos[0] == 0.10)
pos, R = cfg.shield_escape_step([0.04, 0, 0], [0, 0, 0], Rz, np.eye(3))
rv, ang = cfg._rotvec_of(R)
check('escape halves penetration', abs(pos[0] - 0.02) < 1e-12
      and abs(ang - 0.25) < 1e-9)
check('wrist dmin prim only',
      cfg.wrist_dmin([0.30, 0, 0], [0, 0, 0], [1, 0, 0],
                     [[0.05, 0, 0]]) == 0.30)
check('wrist dmin legacy all-live',
      cfg.wrist_dmin([0.30, 0, 0], [0, 0, 0], [1, 0, 0],
                     [[0.05, 0, 0]], prim_only=False) == 0.05)
check('wrist dmin no prim = 1',
      cfg.wrist_dmin(None, [0, 0, 0], [1, 0, 0], [[0.05, 0, 0]]) == 1.0)
check('wrist dmin behind = 1',
      cfg.wrist_dmin([-0.2, 0, 0], [0, 0, 0], [1, 0, 0]) == 1.0)

# ---- C/D/E: selector -------------------------------------------------------
class FakeAgent:
    def __init__(self, act=None):
        self.obs_seen = []
        self.act_vec = np.zeros(14) if act is None else act

    def act(self, obs, deterministic=True, rng=None):
        self.obs_seen.append(np.asarray(obs, dtype=float).copy())
        return self.act_vec.copy(), 0.0, 0.0


def make_agents(act=None):
    return {s: FakeAgent(act) for s in ('grasp', 'lift_carry', 'place')}


def base_state(**kw):
    st = {'up_z': 1.0, 'cos_front': 1.0, 'sin_front': 0.0, 'psi': 0.0,
          'held': False, 'held_side': None, 'held_name': None,
          'target_name': 'box_a',
          'cur_grasped': False, 'cur_lifted': False, 'cur_dropped': False,
          'cur_force': 0.0, 'cur_f_crush': 60.0, 'placed_count': 0,
          'peak_force': 0.0, 'carry_ready': False,
          'prev_action': [0.0] * 14}
    st.update(kw)
    return st


check('confirm default 2',
      SkillSelector(make_agents(), n_boxes=4).confirm_steps == 2)

# confirm-hold: predicate true, policy must NOT move during confirm
agents = make_agents(act=np.ones(14))
sel = SkillSelector(agents, n_boxes=4, seed=0)
sel.step(np.zeros(254), base_state())                    # enter grasp, act
check('grasp entered', sel.skill == 'grasp')
held = base_state(held=True, held_side='right', held_name='box_a',
                  cur_grasped=True, cur_force=5.0)
act, info = sel.step(np.zeros(254), held)               # confirm 1/2
check('confirm-hold holds pose', info['event'] == 'confirm_hold:grasp'
      and np.allclose(act[0:6], 0.0) and np.allclose(act[7:13], 0.0))
check('confirm-hold keeps gripper cmd', act[6] == sel._last_action[6])
act, info = sel.step(np.zeros(254), held)               # confirm 2/2
check('confirm 2 transitions', sel.skill == 'lift_carry'
      and info['event'] == 'skill_success:grasp')
check('confirm_hold_steps counted', sel.confirm_hold_steps == 1)
# confirm-hold off: policy acts during confirm (v34 behaviour)
agents = make_agents(act=np.full(14, 0.2))
sel = SkillSelector(agents, n_boxes=4, seed=0)
sel.step(np.zeros(254), base_state())
with EnvVar('EPR_V35_CONFIRM_HOLD', '0'):
    act, info = sel.step(np.zeros(254), held)
check('confirm-hold ablation off acts', np.any(act[0:3] != 0.0))

# observe-reset seam: empty + off-observe -> seam before grasp decide
obs_act = np.zeros(14); obs_act[0] = 0.5; obs_act[6] = -1.0; obs_act[13] = -1.0
agents = make_agents()
sel = SkillSelector(agents, n_boxes=4, seed=0)
st = base_state(observe_action=list(obs_act),
                at_observe={'right': False, 'left': True})
act, info = sel.step(np.zeros(254), st)
check('reset seam entered', sel.skill == 'reset_observe'
      and info['event'] == 'reset_observe' and act[0] == 0.5)
check('grasp agent not called during seam',
      len(agents['grasp'].obs_seen) == 0)
st2 = base_state(observe_action=list(obs_act),
                 at_observe={'right': True, 'left': True})
act, info = sel.step(np.zeros(254), st2)
check('seam exits at observe', info['event'] == 'reset_observe_done')
act, info = sel.step(np.zeros(254), st2)
check('grasp decides after seam', sel.skill == 'grasp')
check('reset_seam_steps counted', sel.reset_seam_steps >= 1)
# held -> no seam; switch off -> no seam; missing fields -> no seam
sel = SkillSelector(make_agents(), n_boxes=4, seed=0)
sel.step(np.zeros(254), base_state(held=True, observe_action=list(obs_act),
                                   at_observe={'right': False,
                                               'left': False}))
check('no seam while held', sel.skill == 'grasp')
sel = SkillSelector(make_agents(), n_boxes=4, seed=0)
with EnvVar('EPR_V35_OBSERVE_RESET', '0'):
    sel.step(np.zeros(254), st)
check('seam ablation off', sel.skill == 'grasp')
sel = SkillSelector(make_agents(), n_boxes=4, seed=0)
sel.step(np.zeros(254), base_state())
check('no seam without observe fields', sel.skill == 'grasp')

# expert finish-all: placed tick does not cut the expert mid-carry
takeovers = []
sel = SkillSelector(make_agents(),
                    expert_action=lambda o: np.zeros(14),
                    expert_takeover=lambda st_: takeovers.append(st_),
                    expert_status=lambda: {'right': ('carry', None),
                                           'left': ('select', None)},
                    n_boxes=4, seed=0)
sel.step(np.zeros(254), base_state())                   # grasp
sel._last_action = np.zeros(14); sel._last_action[6] = 0.8
sel._fail_attempt(base_state(), 'test')
sel._fail_attempt(base_state(), 'test')
sel._fail_attempt(base_state(), 'test')                 # retries -> expert
check('takeover entered expert', sel.skill == 'expert'
      and len(takeovers) == 1)
check('takeover carries last_action gripper truth',
      takeovers[0]['last_action'][6] == 0.8
      and takeovers[0]['finish_all'] is True)
act, info = sel.step(np.zeros(254), base_state(placed_count=1))
check('finish-all stays expert after placed',
      sel.skill == 'expert' and sel.boxes_expert == 1 and sel.box == 1)
act, info = sel.step(np.zeros(254), base_state(placed_count=3))
check('finish-all credits delta 2', sel.boxes_expert == 3 and sel.box == 3
      and sel.skill == 'expert')
act, info = sel.step(np.zeros(254), base_state(placed_count=4))
check('finish-all completes all boxes', sel.boxes_expert == 4
      and sel.box == 4 and sel.done)
summ = sel.summary()
check('summary participation fields',
      summ['expert_takeovers'] == 1 and 'model_participation' in summ
      and summ['confirm_steps'] == 2 and 'events_by_box' in summ
      and summ['attempts_per_box'])
# finish-all off: v34 per-box exit
sel = SkillSelector(make_agents(), expert_action=lambda o: np.zeros(14),
                    n_boxes=4, seed=0)
with EnvVar('EPR_V35_EXPERT_FINISH_ALL', '0'):
    sel._takeover(base_state(), 'grasp')
sel._enter('expert', 'test', base_state())
sel._capture_box_baselines(base_state())
sel.step(np.zeros(254), base_state(placed_count=1))
check('finish-all off = per-box exit', sel.boxes_expert == 1
      and sel.skill is None)
# expert terminal aborts remaining under finish-all
sel = SkillSelector(make_agents(), expert_action=lambda o: np.zeros(14),
                    expert_status=lambda: {'right': ('done', 'x'),
                                           'left': ('done', None)},
                    n_boxes=4, seed=0)
sel._takeover(base_state(), 'grasp')
sel._enter('expert', 'test', base_state())
sel._capture_box_baselines(base_state())
sel.step(np.zeros(254), base_state(placed_count=1))
# placed tick first (credit), still expert; next step terminal
act, info = sel.step(np.zeros(254), base_state(placed_count=1))
check('expert terminal aborts remaining', sel.boxes_expert == 1
      and sel.boxes_aborted == 3 and sel.done)

# model burn cap hands over with reserve intact
sel = SkillSelector(make_agents(), expert_action=lambda o: np.zeros(14),
                    n_boxes=4, total_step_budget=9000, seed=0)
with EnvVar('EPR_V35_MODEL_BOX_CAP', '10'):
    for _ in range(12):
        act, info = sel.step(np.zeros(254), base_state())
        if info.get('event') == 'model_box_cap':
            break
check('model box cap takeover', sel.skill == 'expert'
      and info.get('event') == 'model_box_cap')
check('model cap default formula',
      SkillSelector(make_agents(), expert_action=lambda o: np.zeros(14),
                    n_boxes=4, total_step_budget=9000,
                    seed=0)._model_box_cap() == 1650)
check('model cap off without expert',
      SkillSelector(make_agents(), n_boxes=4,
                    seed=0)._model_box_cap() == 0)

# ---- F/G: expert adopt / fixed slot / retreat gating -----------------------
from clutter_expert import ClutterExpert, _ArmExpert


class FakeEnv:
    def __init__(self, held_by):
        self.held_by = held_by
        self.placed = {'box_done'}
        self.slot_of = {
            'box_held': {'name': 'pad_r0', 'xy': np.array([1.0, 2.6]),
                         'z': 0.8, 'arm': 'right'},
            'box_done': {'name': 'pad_r1', 'xy': np.array([1.1, 2.6]),
                         'z': 0.8, 'arm': 'right'},
            'box_left': {'name': 'pad_l0', 'xy': np.array([0.9, 2.6]),
                         'z': 0.8, 'arm': 'left'},
        }
        self.arm_of = {'box_held': 'right', 'box_done': 'right',
                       'box_left': 'left'}
        self.kind = {'box_held': 'box', 'box_done': 'box',
                     'box_left': 'box'}
        self.gt = {'box_held': (np.array([1.0, 2.5, 0.9]), np.eye(3))}
        self.tcp = {'right': np.array([1.0, 2.5, 1.0]),
                    'left': np.array([0.9, 2.5, 1.0])}
        self.tgt_R = {'right': np.eye(3), 'left': np.eye(3)}
        self.grip_q = {'right': 0.17, 'left': 0.5}   # right closure ~0.1
        self.bin_center = np.array([1.0, 2.5])
        self.floor_top = 0.75
        self.pads_by_arm = {
            'right': [self.slot_of['box_held'], self.slot_of['box_done']],
            'left': [self.slot_of['box_left']]}
        self.curriculum = 1
        self.obj_map = []
        self.held_est = {'right': {'active': False},
                         'left': {'active': False}}
        self.ok_count = {}
        self.obj_half_h = {'box': 0.03}
        self.grasp_z_off = {'box': 0.0}
        self.pinch_ahead = 0.05
        self.ik = types.SimpleNamespace(arm={
            s: {'B_l': np.eye(3)} for s in ('right', 'left')})


env = FakeEnv({'right': {'box_held'}, 'left': set()})
exp = ClutterExpert.__new__(ClutterExpert)
exp.arms = {s: _ArmExpert.__new__(_ArmExpert) for s in ('right', 'left')}
for s, arm in exp.arms.items():
    arm.env, arm.side, arm.peer = env, s, None
    arm.allow_abnormal = True
    arm.reset()
exp.arms['right'].peer = exp.arms['left']
exp.arms['left'].peer = exp.arms['right']
la = [0.0] * 14; la[6] = 0.6            # commanded cmd 0.8
phases = exp.adopt(env, {'skill': 'lift_carry', 'carry_ready': False,
                         'last_action': la,
                         'held_side': 'right', 'held_name': 'box_held'})
check('adopt cmd from last_action not grip_q',
      abs(exp.arms['right'].cmd - 0.8) < 1e-9)
check('adopt lift_carry not-ready -> lift', phases['right'] == 'lift')
check('adopt empty closed gripper retreat_wait',
      exp.arms['left'].retreat_wait is True)
phases = exp.adopt(env, {'skill': 'lift_carry', 'carry_ready': True,
                         'last_action': la})
check('adopt lift_carry ready -> carry', phases['right'] == 'carry')
phases = exp.adopt(env, {'skill': 'place', 'last_action': la})
check('adopt place -> carry (never release)', phases['right'] == 'carry')
phases = exp.adopt(env, {'skill': 'orient', 'last_action': la})
check('adopt orient -> air', phases['right'] == 'air')
# R_final rebuilt from held_est
th = np.pi / 2
Robj = np.array([[np.cos(th), -np.sin(th), 0],
                 [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
env.held_est['right'] = {'active': True, 'R': Robj}
exp.adopt(env, {'skill': 'grasp', 'last_action': la})
check('adopt R_final from held_est',
      np.allclose(exp.arms['right'].R_final, Robj.T))

# fixed slot: named box moved to another row keeps its pad
arm = exp.arms['right']
arm.reset()
env2 = FakeEnv({'right': set(), 'left': set()})
env2.ix0, env2.ix1, env2.iy0, env2.iy1 = 0.8, 1.2, 2.3, 2.7
env2.bin_center = np.array([1.0, 2.5])
env2.obj_map = [
    {'kind': 'box', 'name': 'box_held',
     'center': np.array([1.05, 2.68, 0.78])},   # moved to deep row
    {'kind': 'box', 'name': 'box_done',
     'center': np.array([1.05, 2.33, 0.78])},   # placed box, front
]
env2.man_data = None
tasks = arm._sync_tasks(env2)
by_name = {t.get('name'): t for t in tasks}
check('fixed slot kept after move',
      by_name['box_held']['slot']['name'] == 'pad_r0')
check('placed named task done', by_name['box_done']['done'] is True)
# retreat gating: unconfirmed pad does not mark done
arm2 = exp.arms['left']
arm2.reset()
arm2.phase = 'retreat'
arm2.t_phase = 100
arm2.slot = {'name': 'pad_l0', 'xy': np.array([0.9, 2.6]), 'z': 0.8}
arm2.task = {'kind': 'box', 'name': 'box_left', 'slot': arm2.slot,
             'done': False}
arm2.retreat_pos = np.array([0.9, 2.5, 1.0])
arm2.R_final = np.eye(3)
env3 = FakeEnv({'right': set(), 'left': set()})
env3.tgt_pos = {'right': np.zeros(3), 'left': np.array([0.9, 2.5, 1.0])}
env3.tgt_R = {'right': np.eye(3), 'left': np.eye(3)}
env3.forces = {'right': np.zeros(2), 'left': np.zeros(2)}
env3.ik = types.SimpleNamespace(arm={
    s: {'B_l': np.eye(3)} for s in ('right', 'left')})
arm2.act(env3)
check('retreat unconfirmed pad not done',
      'pad_l0' not in arm2.done_pads and arm2.task['done'] is False)
env3.placed = {'box_left'}
arm2.phase = 'retreat'; arm2.t_phase = 100
arm2.act(env3)
check('retreat confirmed placed marks done',
      'pad_l0' in arm2.done_pads and arm2.task['done'] is True)

# ---- H: eval summary --------------------------------------------------------
rows = [{'eval_mode': 'selector_chained', 'placed_success': 1,
         'force_success': 1, 'model_only_force_success': 0,
         'placed_count': 4, 'active_count': 4, 'peak_force': 10.0,
         'peak_step': 3, 'first_frame_force': 0.0, 'boxes_by_model': 2,
         'boxes_by_expert': 2, 'boxes_aborted': 0,
         'boxes_force_failed': 0, 'expert_fallbacks': 1, 'fail': '',
         'steps': 100, 'model_steps': 60, 'expert_steps': 30,
         'reset_seam_steps': 10}]
summ = summarize_chained(rows)
check('summary participation totals',
      summ['model_steps_total'] == 60 and summ['expert_steps_total'] == 30
      and summ['reset_seam_steps_total'] == 10)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'eval_chained.py'), encoding='utf-8').read()
for token in ('confirm_steps', 'perception', 'ckpt_sha256',
              'v35_switches', 'EPR_V35_ANTI_WINDUP'):
    check('eval summary wiring %s' % token, token in src)
check('eval confirm default 2', "default=2" in src)

# ---- I: env wiring (source; sim not available here) -------------------------
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'clutter_env.py'), encoding='utf-8').read()
for token in ('EPR_V35_ANTI_WINDUP', 'EPR_V35_SHIELD_ESCAPE',
              'EPR_V35_WRIST_DMIN_PRIM', '_clamp_target_pose',
              '_shield_escape_step', '_escape_latched',
              'anti_windup_triggers'):
    check('env wiring %s' % token, token in src)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'skill_env.py'), encoding='utf-8').read()
for token in ('observe_action', 'at_observe', 'prev_action'):
    check('skill_env state %s' % token, token in src)

# ---- J: vendored byte-identity ----------------------------------------------
here = os.path.dirname(os.path.abspath(__file__))
for name in ('skill_cfg.py', 'skill_selector.py'):
    dev = open(os.path.join(here, name), encoding='utf-8').read()
    vend = open(os.path.join(here, '..', '..', 'competition_submission',
                             'src', name), encoding='utf-8').read()
    check('vendored %s v35' % name,
          vend.split('\n', 4)[4] == dev)

print('test_v35 %d passed' % passed)
