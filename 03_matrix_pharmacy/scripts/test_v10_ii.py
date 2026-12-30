# -*- coding: utf-8 -*-
"""v10-ii synthetic checks: expert takeover, best ckpt, time feature.

No simulator: motrixsim stubbed for clutter_expert import; fake env/agent.
Run: python test_v10_ii.py
"""
import os
import sys
import tempfile
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.modules.setdefault('motrixsim', types.ModuleType('motrixsim'))

from skill_cfg import SKILLS, TIME_OBS_INDEX, time_feature
from skill_selector import SkillSelector, load_skill_agents, skill_agent_paths
from clutter_expert import ClutterExpert

passed = 0


def check(name, cond):
    global passed
    assert cond, 'FAIL: %s' % name
    passed += 1
    print('ok -', name)


# ---- expert adopt: held box must not go through select/cmd 0 -------------
class FakeEnv:
    def __init__(self, held_by):
        self.held_by = held_by
        self.placed = {'box_done'}
        self.slot_of = {
            'box_held': {'name': 'pad_r0', 'xy': np.array([1.0, 2.6]),
                         'z': 0.8, 'r': 0.045, 'arm': 'right'},
            'box_done': {'name': 'pad_l0', 'xy': np.array([0.8, 2.6]),
                         'z': 0.8, 'r': 0.045, 'arm': 'left'},
        }
        self.kind = {'box_held': 'box', 'box_done': 'box'}
        self.gt = {'box_held': (np.array([1.1, 2.7, 0.9]), np.eye(3))}
        self.obj_map = []
        self.tcp = {'right': np.array([1.1, 2.7, 0.95]),
                    'left': np.array([0.8, 2.5, 0.95])}
        self.tgt_R = {'right': np.eye(3), 'left': np.eye(3)}
        self.grip_q = {'right': 0.85, 'left': 0.0}   # ~0.5 closure
        self.bin_center = np.array([1.0, 2.7])
        self.floor_top = 0.75
        self.curriculum = 1
        self.pads_by_arm = {
            'right': [self.slot_of['box_held']],
            'left': [self.slot_of['box_done']],
        }
        self.ix0, self.ix1, self.iy0, self.iy1 = 0.9, 1.1, 2.55, 2.85
        self.obj_half_h = {'box': 0.03}
        self.grasp_z_off = {'box': 0.005}
        self.pinch_ahead = 0.02
        self.ik = types.SimpleNamespace(arm={s: {'B_l': np.eye(3)}
                                             for s in ('right', 'left')})


env = FakeEnv({'right': {'box_held'}, 'left': set()})
expert = ClutterExpert.__new__(ClutterExpert)
from clutter_expert import _ArmExpert
expert.arms = {s: _ArmExpert.__new__(_ArmExpert) for s in ('right', 'left')}
for s, arm in expert.arms.items():
    arm.env, arm.side, arm.allow_abnormal = env, s, True
    arm.reset()
expert.arms['right'].peer = expert.arms['left']
expert.arms['left'].peer = expert.arms['right']
check('pre-adopt fallback sits in select cmd 0 (the v9 bug state)',
      expert.arms['right'].phase == 'select'
      and expert.arms['right'].cmd == 0.0)
phases = expert.adopt(env, {'held_name': 'box_held', 'held_side': 'right',
                            'skill': 'lift_carry'})
arm = expert.arms['right']
check('adopt held box -> lift, not select', phases['right'] == 'lift')
check('adopt preserves gripper closure cmd>0', arm.cmd > 0.4)
check('adopt syncs task/slot/target',
      arm.task['name'] == 'box_held' and arm.slot['name'] == 'pad_r0'
      and arm.target_kind == 'box')
check('adopt syncs done_pads from placed',
      'pad_l0' in arm.done_pads)
phases = expert.adopt(env, {'skill': 'place'})
check('adopt with place hint -> carry with place geometry',
      phases['right'] == 'carry' and arm.place_high is not None
      and arm.cmd > 0.4)
env2 = FakeEnv({'right': set(), 'left': set()})
phases = expert.adopt(env2, {})
check('adopt empty-handed -> select/done, cmd 0 ok',
      phases['right'] in ('select', 'done')
      and expert.arms['right'].cmd == 0.0)

# ---- selector takeover callback fires once with state ---------------------
class FakeAgent:
    def __init__(self):
        self.obs_seen = []

    def act(self, obs, deterministic=False, rng=None):
        self.obs_seen.append(np.asarray(obs, dtype=float).copy())
        return np.full(14, 0.1), None, None


agents = {s: FakeAgent() for s in ('grasp', 'orient', 'lift_carry', 'place')}
taken = []
sel = SkillSelector(agents, expert_action=lambda obs: np.zeros(14),
                    expert_takeover=lambda st: taken.append(st),
                    n_boxes=1, confirm_steps=1, max_retries_per_box=0)
CUR = {'placed_count': 0, 'cur_grasped': False, 'cur_lifted': False,
       'cur_dropped': False, 'cur_force': 5.0, 'cur_f_crush': 18.0,
       'peak_force': 5.0, 'up_z': 1.0, 'cos_front': 1.0, 'psi': 0.0,
       'held': True, 'held_name': 'box_held', 'held_side': 'right'}
for _ in range(SKILLS['grasp']['max_steps'] + 2):
    sel.step(np.zeros(254), dict(CUR))
check('takeover called on fallback entry with held state',
      len(taken) == 1 and taken[0]['held_name'] == 'box_held'
      and sel.skill == 'expert')

# ---- time feature: skill-relative, matches training -----------------------
check('time_feature endpoints', time_feature(0, 680) == 0.0
      and time_feature(680, 680) == 1.0 and time_feature(9999, 680) == 1.0)
agents = {s: FakeAgent() for s in ('grasp', 'orient', 'lift_carry', 'place')}
sel = SkillSelector(agents, n_boxes=1, confirm_steps=1)
obs = np.zeros(254)
obs[TIME_OBS_INDEX] = 0.99          # chained cumulative garbage
sel.step(obs, dict(CUR, held=False))
check('first grasp obs time rewritten to 0',
      agents['grasp'].obs_seen[-1][TIME_OBS_INDEX] == 0.0)
for _ in range(339):
    sel.step(obs, dict(CUR, held=False))
check('grasp step 340 time = 339/680 (skill-relative)',
      abs(agents['grasp'].obs_seen[-1][TIME_OBS_INDEX]
          - 339 / SKILLS['grasp']['max_steps']) < 1e-9)
check('time index is 85', TIME_OBS_INDEX == 85)

# ---- best checkpoint preferred --------------------------------------------
with tempfile.TemporaryDirectory() as d:
    for name in ('grasp', 'orient', 'lift_carry', 'place'):
        np.savez(os.path.join(d, 'ckpt_skill_%s.npz' % name), tag='last')
        np.savez(os.path.join(d, 'ckpt_skill_%s_best.npz' % name), tag='best')
    paths = skill_agent_paths(d)
    check('paths prefer _best', all(v.endswith('_best.npz')
                                    for v in paths.values()))
    paths = skill_agent_paths(d, prefer_best=False)
    check('prefer_best=False loads last round',
          all(not v.endswith('_best.npz') for v in paths.values()))

    loaded = []

    class Loader:
        def load(self, path):
            loaded.append(os.path.basename(path))
    load_skill_agents(d, Loader)
    check('load_skill_agents loads best by default',
          len(loaded) == 4 and all(x.endswith('_best.npz') for x in loaded))
    os.remove(os.path.join(d, 'ckpt_skill_orient_best.npz'))
    check('missing best falls back to plain',
          skill_agent_paths(d)['orient'].endswith('ckpt_skill_orient.npz'))

print('\n%d v10-ii checks passed' % passed)
