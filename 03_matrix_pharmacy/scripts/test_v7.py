# -*- coding: utf-8 -*-
"""v7 synthetic checks (no simulator): dual caliber, per-scene gate,
dispatch dict fix, metrics schema, chained selector wiring, model_policy.

Run: python test_v7.py
"""
import csv
import io
import logging
import os
import sys
import tempfile

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
REPO = os.path.dirname(PROJ)
sys.path.insert(0, SCRIPTS)

import skill_cfg as sk  # noqa: E402

passed = 0


def check(name, cond):
    global passed
    assert cond, 'FAIL: %s' % name
    passed += 1
    print('ok -', name)


def read(*parts):
    with open(os.path.join(*parts), encoding='utf-8') as f:
        return f.read()


# 1. dual caliber: placed vs force (18 N line, bottle f_crush=30 must not pass)
st = {'all_placed': True, 'peak_force': 25.0, 'f_crush': 30.0}
d = sk.dual_success('full', st)
check('placed but 25N: placed ok, force fail',
      d['placed_success'] and not d['force_success'] and not d['force_ok'])
check('skill_success is force caliber', not sk.skill_success('full', st))
check('exactly 18N passes',
      sk.skill_success('full', {'all_placed': True, 'peak_force': 18.0}))
check('18.01N fails',
      not sk.skill_success('full', {'all_placed': True, 'peak_force': 18.01}))
check('stricter f_crush still binds',
      not sk.force_ok({'peak_force': 15.0, 'f_crush': 12.0}))
check('grasp placed predicate force-free',
      sk.skill_placed_success('grasp', {'grasped': True, 'held': True,
                                        'peak_force': 99.0}))
rates = sk.dual_rates([
    {'placed_success': True, 'force_success': True, 'peak_force': 8.0},
    {'placed_success': True, 'force_success': False, 'peak_force': 25.0},
    {'placed_success': False, 'force_success': False, 'peak_force': 9.0},
    {'success': True, 'peak_force': 30.0},          # legacy stat
])
check('dual rates split', rates['placed_success_rate'] == 0.75
      and rates['force_success_rate'] == 0.25
      and rates['placed_but_force_fail'] == 2)
check('peak step hist', sk.peak_step_hist(
    [{'peak_step': 0}, {'peak_step': 5}, {'peak_step': 30},
     {'peak_step': 80}, {'peak_step': -1}]) ==
    {'0-2': 1, '3-10': 1, '11-50': 1, '>50': 1, 'unknown': 1})

# 2. per-scene gate: pooled average must not hide a failing orient slice
def cell(scene, n_ok, n):
    return [{'scene_type': scene, 'placed_success': i < n_ok,
             'force_success': i < n_ok, 'peak_force': 8.0}
            for i in range(n)]

stats = cell('inverted', 16, 16) + cell('side', 11, 16) + cell('tilted', 16, 16)
rep = sk.gate_by_scene(stats, 'orient', 0.90)
check('orient side slice blocks gate', not rep['_pass']
      and rep['side']['force_success_rate'] < 0.90
      and rep['inverted']['pass_'])
stats_ok = cell('inverted', 15, 16) + cell('side', 15, 16) + cell('tilted', 16, 16)
check('orient all slices pass', sk.gate_by_scene(stats_ok, 'orient', 0.90)['_pass'])
check('missing scene fails gate',
      not sk.gate_by_scene(cell('inverted', 16, 16), 'orient', 0.90)['_pass'])
check('scene breakdown string', 'side:' in sk.scene_breakdown_str(rep))
check('expected scenes', sk.expected_scenes('orient') ==
      ('inverted', 'side', 'tilted') and sk.expected_scenes('grasp') == ('normal',))

# 3. dispatch policy_prob dict (v6 undefined-variable crash)
check('resolve scalar', sk.resolve_policy_prob(0.5) == 0.5)
check('resolve dict by skill',
      sk.resolve_policy_prob({'grasp': 1.0, 'full': 0.0}, 'full') == 0.0)
check('resolve single-entry dict', sk.resolve_policy_prob({'full': 0.0}) == 0.0)
try:
    sk.resolve_policy_prob({'grasp': 1.0, 'full': 0.0})
    check('ambiguous dict raises', False)
except ValueError:
    check('ambiguous dict raises', True)
try:
    sk.resolve_policy_prob({'grasp': 1.0}, 'full')
    check('missing skill raises', False)
except KeyError:
    check('missing skill raises', True)

import train_skills as ts  # noqa: E402  (importable without motrixsim in v7)


class FakeConn:
    def __init__(self):
        self.sent = []
        self.inbox = []

    def send(self, msg):
        self.sent.append(msg)
        self.inbox.append({'stat': {'success': True}})

    def poll(self, _t):
        return bool(self.inbox)

    def recv(self):
        return self.inbox.pop(0)


pool = [{'conn': FakeConn()}]
res = ts.dispatch(pool, [1, 2], {'full': 0.0}, deterministic=True, skill='full')
check('dispatch dict prob runs', len(res) == 2
      and all(m[2] == 0.0 for m in pool[0]['conn'].sent))
res = ts.dispatch(pool, [3], 1.0)
check('dispatch scalar prob runs', len(res) == 1
      and pool[0]['conn'].sent[-1][2] == 1.0)

# 4. metrics schema: every row exactly header length (v6 passing row was 10/13)
row = sk.metrics_row(skill='grasp', round=0, episodes=48, eval_mode='policy')
check('metrics row full length', len(row) == len(sk.METRICS_FIELDS))
buf = io.StringIO()
w = csv.writer(buf)
w.writerow(sk.METRICS_FIELDS)
w.writerow(row)
w.writerow(sk.metrics_row(skill='full', eval_mode='expert_chained'))
rows = list(csv.reader(io.StringIO(buf.getvalue())))
check('metrics csv aligned', all(len(r) == len(sk.METRICS_FIELDS) for r in rows))
check('metrics dual+mode columns', 'eval_placed_success' in sk.METRICS_FIELDS
      and 'eval_force_success' in sk.METRICS_FIELDS
      and 'eval_mode' in sk.METRICS_FIELDS
      and 'scene_breakdown' in sk.METRICS_FIELDS)
try:
    sk.metrics_row(bogus=1)
    check('metrics unknown field raises', False)
except KeyError:
    check('metrics unknown field raises', True)
train_src = read(SCRIPTS, 'train_skills.py')
check('full row labelled expert_chained',
      "eval_mode='expert_chained'" in train_src
      and 'NOT selector' in train_src)
check('train gate per scene', 'gate_by_scene(stats, s' in train_src)

# 5. diagnose + eval_clutter dual summaries (importable without simulator)
import diagnose_skills as diag  # noqa: E402
summ = diag.summarize([
    {'success': True, 'placed_success': True, 'force_success': True,
     'preroll_ok': True, 'peak_force': 9.0, 'fail': None, 'peak_step': 80,
     'first_forces': [0.1], 'placed_count': 1},
    {'success': False, 'placed_success': True, 'force_success': False,
     'preroll_ok': True, 'peak_force': 25.0, 'fail': 'force_over_18',
     'peak_step': 0, 'first_forces': [20.0], 'placed_count': 1}])
check('diagnose dual', summ['expert_placed_success'] == 1.0
      and summ['expert_force_success'] == 0.5
      and summ['expert_success'] == 0.5
      and summ['placed_but_force_fail'] == 1)

import eval_clutter as ec  # noqa: E402
check('eval fail class force_over_18',
      ec.fail_class({'success': True}, 25.0) == 'force_over_18'
      and ec.fail_class({'success': True}, 9.0) == 'success')
check('eval csv dual fields', 'success_force' in ec.CSV_FIELDS
      and 'peak_step' in ec.CSV_FIELDS)

# 6. chained selector wiring against a fake cumulative-state env
import eval_chained as ech  # noqa: E402
from skill_selector import SkillSelector  # noqa: E402


class FakeAgent:
    def act(self, obs, deterministic=False, rng=None):
        return np.full(14, 0.1), None, None


class FakeChainedEnv:
    """2 boxes; each box needs grasp->lift->place phases driven by steps.
    Cumulative counters stay set after box 1 (the adapter must difference)."""

    def __init__(self, peak=8.0):
        self.peak = peak
        self.t = 0
        self.placed_count = 0
        self.grasped_count = 0
        self.lifted_count = 0

    def reset(self, seed=None):
        self.t = 0
        self.placed_count = self.grasped_count = self.lifted_count = 0
        return np.zeros(10)

    def state(self):
        # per-box phase from steps since last placement
        phase_t = self.t - 30 * self.placed_count
        held = 5 <= phase_t < 25
        return {'grasped_count': self.grasped_count,
                'lifted_count': self.lifted_count,
                'placed_count': self.placed_count, 'active_count': 2,
                'held': held, 'up_z': 1.0, 'cos_front': 1.0,
                'carry_ready': bool(held and phase_t >= 15),
                'cur_grasped': held, 'cur_lifted': bool(held and phase_t >= 15),
                'cur_dropped': False, 'cur_force': 5.0, 'cur_peak_force': 5.0,
                'cur_f_crush': 18.0, 'psi': 0.0, 'sin_front': 0.0,
                'peak_force': self.peak, 'f_crush': 18.0,
                'all_placed': self.placed_count >= 2}

    def step(self, action):
        self.t += 1
        phase_t = self.t - 30 * self.placed_count
        if phase_t == 5:
            self.grasped_count += 1
        if phase_t == 15:
            self.lifted_count += 1
        if phase_t == 25:
            self.placed_count += 1
        done = self.placed_count >= 2
        return np.zeros(10), 0.0, done, {'fail': None}


def make_selector(n_boxes, expert=None):
    agents = {s: FakeAgent() for s in ('grasp', 'orient', 'lift_carry', 'place')}
    return SkillSelector(agents, expert_action=expert, n_boxes=n_boxes,
                         total_step_budget=2000, confirm_steps=2,
                         min_steps_per_box=100)


row = ech.run_selector_episode(FakeChainedEnv(), make_selector, seed=1,
                               max_steps=500)
check('selector chained 2 boxes placed', row['placed_success'] == 1
      and row['placed_count'] == 2 and row['boxes_by_model'] == 2)
check('selector chained force ok', row['force_success'] == 1
      and row['model_only_force_success'] == 1
      and row['eval_mode'] == 'selector_chained')
row_hot = ech.run_selector_episode(FakeChainedEnv(peak=25.0), make_selector,
                                   seed=2, max_steps=500)
check('selector chained 25N force fail', row_hot['force_success'] == 0
      and row_hot['fail'] == 'force_over_18')
summ = ech.summarize_chained([row, row_hot])
check('chained summary dual', summ['placed_success_rate'] >= 0.5
      and summ['force_success_rate'] == 0.5
      and summ['placed_count_mean'] >= 1.0
      and 'peak_step_hist' in summ)
adapter = ech.ChainedStateAdapter()
raw = {'grasped_count': 1, 'lifted_count': 1, 'placed_count': 1,
       'held': False, 'peak_force': 5.0}
s0 = adapter.adapt(raw, 0)
s1 = adapter.adapt(raw, 1)   # new box: cumulative counters must re-baseline
check('adapter re-baselines per box', s0['placed'] is False
      and s1['grasped'] is False and s1['placed'] is False)

# 7. skill_env / selector source wiring
env_src = read(SCRIPTS, 'skill_env.py')
check('skill_env dual info', "'placed_success': dual['placed_success']" in env_src
      and "'scene_type':" in env_src)
check('orient one scene per episode', 'int(self._episode_seed or 0) % len(modes)'
      in env_src)
sel_src = read(SCRIPTS, 'skill_selector.py')
check('selector 18N guard', '_crush_now(state)' in sel_src
      and 'min(FORCE_LIMIT_N' in sel_src)

# 8. competition model_policy: runnable selector wiring, explicit errors
sys.path.insert(0, os.path.join(REPO, 'competition_submission'))
from src.model_policy import ModelPolicy  # noqa: E402
from src.sim_adapter import SceneSnapshot  # noqa: E402

logger = logging.getLogger('test_v7')
with tempfile.TemporaryDirectory() as td:
    root = os.path.join(td, 'sub')
    wdir = os.path.join(root, 'model', 'weights')
    os.makedirs(wdir)
    try:
        ModelPolicy(__import__('pathlib').Path(root), logger)
        check('missing weights raise', False)
    except FileNotFoundError as e:
        check('missing weights raise', 'ckpt_skill_grasp' in str(e))
    rng = np.random.default_rng(0)
    for name in ('grasp', 'orient', 'lift_carry', 'place'):
        np.savez(os.path.join(wdir, 'ckpt_skill_%s.npz' % name),
                 a_W0=rng.normal(0, 0.1, (6, 8)), a_b0=np.zeros(8),
                 a_W1=rng.normal(0, 0.1, (8, 14)), a_b1=np.zeros(14),
                 obs_mean=np.zeros(6), obs_std=np.ones(6))
    from pathlib import Path
    pol = ModelPolicy(Path(root), logger, n_boxes=1)
    snap = SceneSnapshot(sim_time_s=0.0, box_poses={}, slot_poses={},
                         robot_state={})
    try:
        pol.act(snap)
        check('missing obs/state raises clearly', False)
    except RuntimeError as e:
        check('missing obs/state raises clearly', '2027-01-01' in str(e))
    base = {'up_z': 1.0, 'cos_front': 1.0, 'peak_force': 5.0}
    snap = SceneSnapshot(0.0, {}, {}, {'obs': np.zeros(6), 'state': dict(base)})
    cmd = pol.act(snap)
    check('model act returns action+skill', len(cmd['action']) == 14
          and cmd['skill'] == 'grasp')
    # drive grasp -> lift_carry -> place -> done with confirm window
    for state in (dict(base, grasped=True, held=True),
                  dict(base, held=True, lifted=True, carry_ready=True),
                  dict(base, placed=True)):
        snap = SceneSnapshot(0.0, {}, {}, {'obs': np.zeros(6), 'state': state})
        for _ in range(5):
            cmd = pol.act(snap)
    check('model selector completes box', pol.boxes_done == 1
          and pol.act(snap) is None)
    pol2 = ModelPolicy(Path(root), logger, n_boxes=1)
    snap = SceneSnapshot(0.0, {}, {}, {'obs': np.zeros(6),
                                       'state': dict(base, peak_force=25.0)})
    cmd = pol2.act(snap)
    check('model 25N records force failure, box continues (v10)',
          cmd['event'] == 'force_over_18' and pol2.boxes_aborted == 0
          and pol2.selector.force_failed)
mp_src = read(REPO, 'competition_submission', 'src', 'model_policy.py')
check('model_policy no bare NotImplemented',
      'raise NotImplementedError' not in mp_src)

print('\n%d v7 checks passed' % passed)
