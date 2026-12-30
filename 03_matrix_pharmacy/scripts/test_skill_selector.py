# -*- coding: utf-8 -*-
"""Synthetic tests for skill_selector (no simulator). Run: python test_skill_selector.py"""
import math
import sys
import types

import numpy as np

from skill_cfg import SKILLS
from skill_selector import SkillSelector, load_skill_agents


class FakeAgent:
    def __init__(self, tag):
        self.tag = tag
        self.calls = 0

    def act(self, obs, deterministic=False, rng=None):
        self.calls += 1
        return np.full(14, 0.1), None, None


def make(**kw):
    agents = {s: FakeAgent(s) for s in ('grasp', 'orient', 'lift_carry', 'place')}
    return SkillSelector(agents, **kw), agents


def drive(sel, state, n):
    infos = []
    for _ in range(n):
        _, info = sel.step(np.zeros(254), dict(state))
        infos.append(info)
    return infos


BASE = {'peak_force': 5.0, 'f_crush': 18.0, 'up_z': 1.0, 'cos_front': 1.0}
passed = 0


def check(name, cond):
    global passed
    assert cond, 'FAIL: %s' % name
    passed += 1
    print('ok -', name)


# 1. normal pose -> grasp, confirm window, then lift_carry -> place -> box done
sel, agents = make(n_boxes=1, confirm_steps=3)
drive(sel, BASE, 2)
check('normal pose enters grasp', sel.skill == 'grasp' and agents['grasp'].calls == 2)
drive(sel, dict(BASE, grasped=True, held=True), 2)
check('flicker below confirm window does not switch', sel.skill == 'grasp')
drive(sel, dict(BASE, grasped=True, held=True), 1)
check('confirmed grasp switches to lift_carry', sel.skill == 'lift_carry')
drive(sel, dict(BASE, held=True, lifted=True, carry_ready=True,
                   carry_dist_xy=0.02, carry_clearance_m=0.085), 3)
check('lift_carry switches to place', sel.skill == 'place')
drive(sel, dict(BASE, held=False, placed=True), 3)
check('place finishes box', sel.boxes_done == 1 and sel.done)

# 2. abnormal pose -> orient first
sel, agents = make(n_boxes=1, confirm_steps=2)
drive(sel, dict(BASE, up_z=-1.0, cos_front=0.0), 1)
check('inverted box enters orient', sel.skill == 'orient')
drive(sel, dict(BASE, held=True, up_z=0.99, cos_front=0.98), 2)
check('orient success goes to lift_carry', sel.skill == 'lift_carry')

# 3. drop mid-carry -> re-decide, and dropped-inverted routes to orient
sel, agents = make(n_boxes=1, confirm_steps=1, max_retries_per_box=2)
drive(sel, BASE, 1)
drive(sel, dict(BASE, grasped=True, held=True), 1)          # -> lift_carry
drive(sel, dict(BASE, dropped=True, held=False, up_z=-0.9), 1)  # drop event
check('drop clears skill for re-decide', sel.skill is None and sel.retries == 1)
drive(sel, dict(BASE, up_z=-0.9, cos_front=0.1), 1)
check('dropped inverted box re-decides to orient', sel.skill == 'orient')

# 4. skill timeout -> retry cap -> expert fallback -> expert placed
sel, agents = make(n_boxes=1, confirm_steps=1, max_retries_per_box=1,
                   expert_action=lambda obs: np.full(14, -0.2))
drive(sel, BASE, SKILLS['grasp']['max_steps'] + 1)          # grasp budget
check('grasp timeout triggers retry', sel.retries == 1 and sel.skill is None)
drive(sel, BASE, SKILLS['grasp']['max_steps'] + 2)
check('retries exhausted falls back to expert', sel.skill == 'expert')
drive(sel, dict(BASE, placed=True), 1)
check('expert finish counted separately', sel.boxes_expert == 1 and sel.done)

# 5. no expert -> abort box, move on
sel, agents = make(n_boxes=2, confirm_steps=1, max_retries_per_box=0)
drive(sel, BASE, SKILLS['grasp']['max_steps'] + 2)
check('no expert: box aborted, next box starts', sel.boxes_aborted == 1 and sel.box == 1)

# 6. v10: force over line records caliber failure, does NOT abort/release
sel, agents = make(n_boxes=1)
_, info = sel.step(np.zeros(254), dict(BASE, peak_force=25.0))
check('force over 18 recorded, box continues',
      info['event'] == 'force_over_18' and sel.boxes_aborted == 0
      and sel.force_failed and sel.box == 0)

# 7. place timeout while still holding -> place retry before generic fail
sel, agents = make(n_boxes=1, confirm_steps=1, place_retries=1)
drive(sel, BASE, 1)
drive(sel, dict(BASE, grasped=True, held=True), 1)
drive(sel, dict(BASE, held=True, lifted=True, carry_ready=True,
                   carry_dist_xy=0.02, carry_clearance_m=0.085), 1)            # -> place
drive(sel, dict(BASE, held=True), SKILLS['place']['max_steps'] + 1)
check('place timeout retries place once', sel.skill == 'place' and sel.place_tries == 2)

# 8. global budget reserve: box 1 cannot starve later boxes
sel, agents = make(n_boxes=4, total_step_budget=2400, min_steps_per_box=600,
                   max_retries_per_box=99)
drive(sel, BASE, 700)
check('box budget reserve aborts greedy box', sel.box >= 1)

# 9. missing checkpoint is a loud error
try:
    load_skill_agents('/nonexistent-dir', lambda: None)
    check('missing ckpt raises', False)
except FileNotFoundError as e:
    check('missing ckpt raises', 'ckpt_skill_grasp' in str(e))

# 10. missing agent rejected at construction
try:
    SkillSelector({'grasp': FakeAgent('g')})
    check('missing agent raises', False)
except ValueError:
    check('missing agent raises', True)

# ---- v7-i: current-box scope (cumulative flags must not leak across boxes)
CUR = dict(BASE, placed_count=0, cur_grasped=False, cur_lifted=False,
           cur_dropped=False, cur_force=5.0, cur_f_crush=18.0,
           psi=0.0, sin_front=0.0)

# 11. two boxes: box 1 placed (placed_count=1, cumulative flags latched),
# box 2 must earn every transition itself -- no 5-step fake success
sel, agents = make(n_boxes=2, confirm_steps=5)
drive(sel, CUR, 1)
drive(sel, dict(CUR, grasped=True, held=True, cur_grasped=True), 5)
drive(sel, dict(CUR, grasped=True, lifted=True, held=True,
                cur_grasped=True, cur_lifted=True, carry_ready=True), 5)
drive(sel, dict(CUR, grasped=True, lifted=True, placed=True, placed_count=1), 5)
check('box1 placed via placed_count increase', sel.boxes_done == 1 and sel.box == 1)
stale = dict(CUR, grasped=True, lifted=True, placed=True, placed_count=1)
drive(sel, stale, 10)
check('box2 stale cumulative flags do not fake grasp',
      sel.skill == 'grasp' and sel.boxes_done == 1 and not sel.done)
drive(sel, dict(stale, held=True), 5)   # held but no current pinch/lift
check('box2 held alone does not fake grasp/lift', sel.skill == 'grasp')
drive(sel, dict(stale, held=True, cur_grasped=True), 5)
check('box2 cur_grasped confirms to lift_carry', sel.skill == 'lift_carry')
drive(sel, dict(stale, held=True, cur_grasped=True), 5)
check('box2 historic lifted does not fake lift', sel.skill == 'lift_carry')
drive(sel, dict(stale, held=True, cur_grasped=True, cur_lifted=True,
                carry_ready=True), 5)
check('box2 cur_lifted+carry_ready confirms to place', sel.skill == 'place')
drive(sel, stale, 5)                    # placed_count still 1
check('box2 historic placed does not fake place',
      sel.skill == 'place' and sel.boxes_done == 1)
drive(sel, dict(stale, placed_count=2), 5)
check('box2 placed_count increase finishes box', sel.boxes_done == 2 and sel.done)

# 12. v10: spike records force failure only; box stays placeable, gripper
# not released, historic peak never blocks later boxes or confirmation
sel, agents = make(n_boxes=2, confirm_steps=2)
action, info = sel.step(np.zeros(254), dict(
    CUR, held=True, held_side='right', cur_force=25.0, peak_force=25.0,
    cur_peak_force=25.0))
check('current spike recorded, no abort, no release',
      info['event'] == 'force_over_18' and sel.boxes_aborted == 0
      and sel.box == 0 and action[6] != -1.0 and sel.force_failed)
drive(sel, dict(CUR, peak_force=25.0, cur_force=5.0, cur_peak_force=25.0,
                held=True, cur_grasped=True), 2)
check('segment historic peak does not block confirmation (current force)',
      sel.skill == 'lift_carry' and sel.boxes_aborted == 0)
sel, agents = make(n_boxes=2, confirm_steps=2)
sel.step(np.zeros(254), dict(BASE, peak_force=25.0))       # legacy-only state
drive(sel, dict(BASE, peak_force=25.0), 3)
check('legacy historic peak does not abort',
      sel.skill == 'grasp' and sel.boxes_aborted == 0 and sel.force_failed)
_, info = sel.step(np.zeros(254), dict(BASE, peak_force=30.0))
check('legacy new peak still only records',
      sel.boxes_aborted == 0 and sel.box == 0)
sel, agents = make(n_boxes=1)
_, info = sel.step(np.zeros(254), dict(CUR, cur_force=25.0, peak_force=5.0))
check('current force over line recorded despite low historic peak',
      info['event'] == 'force_over_18' and sel.boxes_aborted == 0)

# 13. dropped -> re-grasp -> lift can succeed (dropped latch cleared)
sel, agents = make(n_boxes=1, confirm_steps=2, max_retries_per_box=2)
drive(sel, CUR, 1)
drive(sel, dict(CUR, held=True, cur_grasped=True), 2)      # -> lift_carry
drive(sel, dict(CUR, dropped=True, cur_dropped=True), 1)   # drop event
check('cur_dropped routes to re-decide', sel.skill is None and sel.retries == 1)
drive(sel, dict(CUR, dropped=True), 1)                     # re-decide grasp
drive(sel, dict(CUR, dropped=True, held=True, cur_grasped=True), 2)
check('re-grasp after drop confirms to lift_carry', sel.skill == 'lift_carry')
drive(sel, dict(CUR, dropped=True, held=True, cur_grasped=True), 3)
check('re-grasped but not re-lifted stays in lift_carry',
      sel.skill == 'lift_carry')
drive(sel, dict(CUR, dropped=True, held=True, cur_grasped=True,
                cur_lifted=True, carry_ready=True), 2)
check('dropped then re-lifted succeeds to place', sel.skill == 'place')

# 14. seam steps hold the gripper command (zero action = half-open gripper)
class GripAgent:
    def act(self, obs, deterministic=False, rng=None):
        action = np.full(14, 0.3)
        action[6], action[13] = 0.8, -0.6
        return action, None, None


sel = SkillSelector({s: GripAgent() for s in
                     ('grasp', 'orient', 'lift_carry', 'place')},
                    n_boxes=1, confirm_steps=2)
drive(sel, CUR, 1)
drive(sel, dict(CUR, held=True, cur_grasped=True), 1)
action, info = sel.step(np.zeros(254), dict(CUR, held=True, cur_grasped=True))
check('success seam holds gripper, zero arm deltas',
      sel.skill == 'lift_carry' and action[6] == 0.8 and action[13] == -0.6
      and np.allclose(np.delete(action, [6, 13]), 0.0))
drive(sel, dict(CUR, held=True, cur_grasped=True, cur_lifted=True,
                carry_ready=True), 2)
action, info = sel.step(np.zeros(254), dict(CUR, dropped=True, cur_dropped=True))
check('drop seam holds gripper command',
      info['event'] == 'dropped' and action[6] == 0.8 and action[13] == -0.6)

# 15. abnormal routing aligned with expert psi window [-55, 32] deg, up_z>=0.80
def decide_skill(psi_deg=None, up_z=1.0, sin_only=False):
    sel, _agents = make(n_boxes=1)
    state = dict(CUR, up_z=up_z)
    if psi_deg is not None:
        psi = math.radians(psi_deg)
        state.update(cos_front=math.cos(psi), sin_front=math.sin(psi))
        if sin_only:
            state.pop('psi')
        else:
            state['psi'] = psi
    drive(sel, state, 1)
    return sel.skill


check('psi -40deg goes to grasp (expert window)', decide_skill(-40) == 'grasp')
check('psi +40deg goes to orient', decide_skill(40) == 'orient')
check('sin_front-only -40deg goes to grasp',
      decide_skill(-40, sin_only=True) == 'grasp')
check('psi window boundaries grasp',
      decide_skill(-55) == 'grasp' and decide_skill(32) == 'grasp'
      and decide_skill(-56) == 'orient' and decide_skill(33) == 'orient')
check('inverted and side boxes go to orient',
      decide_skill(180, up_z=-1.0) == 'orient'
      and decide_skill(90, up_z=0.0) == 'orient'
      and decide_skill(-90, up_z=0.0) == 'orient')
check('up_z expert bound routes orient/grasp',
      decide_skill(0, up_z=0.79) == 'orient'
      and decide_skill(0, up_z=0.85) == 'grasp')

# 16. expert fallback finishes only when THIS box's placed_count moves
sel, agents = make(n_boxes=1, confirm_steps=1, max_retries_per_box=0,
                   expert_action=lambda obs: np.full(14, -0.2))
drive(sel, dict(CUR, placed=True, placed_count=1),
      SKILLS['grasp']['max_steps'] + 1)
check('retries exhausted enters expert', sel.skill == 'expert')
drive(sel, dict(CUR, placed=True, placed_count=1), 3)
check('expert not finished by historic placed_count',
      sel.skill == 'expert' and sel.boxes_expert == 0)
drive(sel, dict(CUR, placed=True, placed_count=2), 1)
check('expert finished by placed_count increase',
      sel.boxes_expert == 1 and sel.done)

# 17. place release resting on pad is not a drop; legacy lifted cannot fake
sel, agents = make(n_boxes=1, confirm_steps=2)
drive(sel, CUR, 1)
drive(sel, dict(CUR, held=True, cur_grasped=True), 2)
drive(sel, dict(CUR, held=True, cur_grasped=True, cur_lifted=True,
                carry_ready=True), 2)
drive(sel, dict(CUR, cur_dropped=True, cur_on_pad=True), 2)
check('release on pad does not count as drop',
      sel.skill == 'place' and sel.retries == 0)
drive(sel, dict(CUR, placed=True, placed_count=1), 2)
check('pad release then placed_count finishes', sel.boxes_done == 1)
sel, agents = make(n_boxes=2, confirm_steps=2)
drive(sel, BASE, 1)
drive(sel, dict(BASE, grasped=True, held=True), 2)
drive(sel, dict(BASE, held=True, lifted=True, carry_ready=True), 2)
drive(sel, dict(BASE, placed=True, placed_count=1), 2)
drive(sel, dict(BASE, grasped=True, lifted=True, placed=True,
                placed_count=1, held=True), 2)   # grasp: held is current
drive(sel, dict(BASE, grasped=True, lifted=True, placed=True,
                placed_count=1, held=True), 5)
check('legacy historic lifted does not fake box2 lift',
      sel.skill == 'lift_carry' and sel.boxes_done == 1)

# 18. SkillEnv._state cur_* derivation on a fake env (no simulator import:
# stub the simulator-backed modules skill_env imports)
for _name, _attrs in {
        'clutter_env': {'ClutterEnv': object, 'SIDES': ('right', 'left'),
                        'rot_to_quat_xyzw': lambda R: None},
        'clutter_expert': {'ClutterExpert': object},
        'g1_dual_arm_ik': {'axis_angle': lambda a, t: np.eye(3),
                           'rot_z': lambda t: np.eye(3)}}.items():
    _mod = types.ModuleType(_name)
    for _k, _v in _attrs.items():
        setattr(_mod, _k, _v)
    sys.modules.setdefault(_name, _mod)
import skill_env as skill_env_mod  # noqa: E402


class FakeEnv:
    def __init__(self):
        th = math.radians(-40.0)
        R = np.array([[math.cos(th), -math.sin(th), 0.0],
                      [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
        self.active = ['box_a', 'box_b']
        self.held = {'box_b'}
        self.held_by = {'right': {'box_b'}, 'left': set()}
        self.focus = {'right': 'box_b', 'left': None}
        self.gt = {'box_a': (np.array([0.0, 0.0, 0.7]), np.eye(3)),
                   'box_b': (np.array([0.0, 0.0, 0.82]), R)}
        self.ever_grasped = {'box_a', 'box_b'}
        self.ever_lifted = {'box_a', 'box_b'}
        self.placed = {'box_a'}
        self.F_crush = {'box': 18.0}
        self.kind = {'box_a': 'box', 'box_b': 'box'}
        self.forces = {'right': np.array([6.0, 7.0]),
                       'left': np.zeros(2)}
        self.z0 = {'box_a': 0.7, 'box_b': 0.7}
        self.ok_count = {'box_a': 0, 'box_b': 0}
        self.slot_of = {'box_a': {'arm': 'left', 'xy': (0.3, 0.3), 'z': 0.70},
                        'box_b': {'arm': 'right', 'xy': (0.0, 0.0), 'z': 0.70}}
        self.half_h = {'box_a': 0.05, 'box_b': 0.05}
        self.obj_half_h = {'box': 0.05}
        self.mutations = []

    def _check_placed(self, name):
        return False

    def step(self, action):
        if self.mutations:
            self.mutations.pop(0)(self)
        return np.zeros(254), 0.0, False, {}


fake = FakeEnv()
senv = skill_env_mod.SkillEnv.__new__(skill_env_mod.SkillEnv)
senv.skill = 'lift_carry'
senv.env = fake
senv.peak_force = 25.0        # historic episode peak
senv.dropped = True           # historic drop latch
senv.preroll_ok = True
senv._clear_cur_tracking()
senv._placed_baseline = 1
senv._baseline_grasped = {'box_a'}
senv._baseline_lifted = {'box_a'}
senv._baseline_placed = {'box_a'}
senv._held_names_prev = {'box_b'}
senv.reset_peak_force = 0.0
senv.reset_peak_step = None
senv.reset_peak_phase = None
senv.reset_first_forces = []
senv._prev_held_names = {'box_b'}
state = senv._state()
check('cur state: held box grasped/lifted, current force, psi sign',
      state['cur_grasped'] and state['cur_lifted']
      and state['cur_force'] == 7.0 and state['cur_f_crush'] == 18.0
      and state['held_name'] == 'box_b' and state['placed_count'] == 1
      and abs(math.degrees(state['psi']) + 40.0) < 1e-6
      and state['peak_force'] == 25.0)
fake.held, fake.held_by = set(), {'right': set(), 'left': set()}
fake.forces['right'] = np.array([30.0, 30.0])   # bin bump, holding nothing
fake.gt['box_b'] = (np.array([0.0, 0.0, 0.7]), fake.gt['box_b'][1])
senv._dropped_names = {'box_b'}
state = senv._state()
check('cur state: not held -> no crush force, cur_dropped set',
      state['cur_force'] == 0.0 and not state['cur_grasped']
      and not state['cur_lifted'] and state['cur_dropped'])


def _regrasp(env):
    env.held = {'box_b'}
    env.held_by = {'right': {'box_b'}, 'left': set()}
    env.forces['right'] = np.array([6.0, 7.0])
    env.gt['box_b'] = (np.array([0.0, 0.0, 0.82]), env.gt['box_b'][1])


fake.mutations = [_regrasp]
_obs, _r, _done, info = senv.step(np.zeros(14))
# stacked calibers: current-box predicate earned, but this skill episode's
# 25N peak fails the 18N force caliber (selector transitions are per-box;
# single-skill success is not)
check('skill_env: re-grasp earns placed predicate, 25N peak fails force',
      info['placed_success'] and not info['skill_success']
      and info['fail'] == 'force_over_18' and not senv.dropped
      and not senv._state()['cur_dropped'])
senv.peak_force = 0.0
_obs, _r, _done, info = senv.step(np.zeros(14))
check('skill_env: same state succeeds within 18N peak',
      info['skill_success'])


def _drop(env):
    env.held, env.held_by = set(), {'right': set(), 'left': set()}
    env.ok_count['box_b'] = 0


fake.mutations = [_drop]
senv.step(np.zeros(14))
check('skill_env: release off pad marks cur_dropped',
      senv._state()['cur_dropped'] and senv.dropped)
senv.skill = 'place'


def _pad_release(env):
    _regrasp(env)
    env.held, env.held_by = set(), {'right': set(), 'left': set()}
    env.ok_count['box_b'] = 1


fake.mutations = [_pad_release]
_obs, _r, _done, info = senv.step(np.zeros(14))
check('skill_env: pad release not dropped, not yet placed success',
      senv._state()['cur_on_pad'] and not senv._state()['cur_dropped']
      and not info['skill_success'])


def _placed(env):
    env.placed = {'box_a', 'box_b'}


fake.mutations = [_placed]
_obs, _r, _done, info = senv.step(np.zeros(14))
check('skill_env: place succeeds on placed_count past baseline',
      info['skill_success'])

print('\n%d checks passed' % passed)
