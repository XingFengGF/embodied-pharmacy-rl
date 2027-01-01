# -*- coding: utf-8 -*-
"""v13 synthetic checks: descend force guard / orient deferred /
selector abnormal->expert fallback. No simulator.
Run: python test_v13.py"""
import os
import sys

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
import skill_cfg as sk  # noqa: E402
from skill_selector import SkillSelector  # noqa: E402

passed = 0


def check(name, cond):
    global passed
    assert cond, 'FAIL: %s' % name
    passed += 1
    print('ok -', name)


def read(name):
    with open(os.path.join(SCRIPTS, name), encoding='utf-8') as f:
        return f.read()


# ---------------------------------------------------------- orient deferred
check('orient marked deferred', sk.SKILLS['orient'].get('deferred') is True)
check('DEFERRED_SKILLS = (orient,)', sk.DEFERRED_SKILLS == ('orient',))
check('active order excludes orient, keeps full',
      sk.ACTIVE_SKILL_ORDER == ('grasp', 'lift_carry', 'place', 'full'))
check('train default skills exclude orient',
      'ACTIVE_SKILL_ORDER' in read('train_skills.py'))
check('diagnose default skills exclude orient',
      "default='grasp,lift_carry,place'" in read('diagnose_skills.py'))

# ------------------------------------------------------- descend force guard
src = read('clutter_expert.py')
check('descend guard single-finger threshold present',
      'fmax_d > 6.0 and fmin_d < 0.35 * fmax_d' in src)
check('descend guard hard-load threshold present', 'fmax_d > 12.0' in src)
check('descend guard needs 3 sustained steps',
      'desc_contact_cnt >= 3' in src)
check('descend guard retries via select + retreat_wait',
      # v29: guard retry routed through _retry_or_select
      # (fast in-place or select; exhausted -> fail_or_skip)
      "_retry_or_select(env, 'descend_contact')" in src
      and 'descend single-finger contact' in src)
check('desc_contact_cnt in snapshot state keys',
      "'desc_contact_cnt'" in src.split('_STATE_KEYS')[1][:800])


# ------------------------------------------- selector abnormal -> expert
class DummyAgent:
    def act(self, obs, deterministic=True, rng=None):
        return np.zeros(14), None, None


def make_selector(with_orient=False, with_expert=True):
    agents = {s: DummyAgent() for s in ('grasp', 'lift_carry', 'place')}
    if with_orient:
        agents['orient'] = DummyAgent()
    expert = (lambda obs: np.zeros(14)) if with_expert else None
    return SkillSelector(agents, expert_action=expert)


state_abnormal = {'up_z': 0.0, 'psi': 0.0, 'held': False, 'placed': False,
                  'placed_count': 0, 'peak_force': 0.0, 'cur_force': 0.0,
                  'cur_grasped': False, 'cur_dropped': False}
state_normal = dict(state_abnormal, up_z=1.0)

sel = make_selector()
sel.step(np.zeros(254), dict(state_abnormal))
check('abnormal without orient agent -> expert fallback',
      sel.skill == 'expert')

sel = make_selector(with_orient=True)
sel.step(np.zeros(254), dict(state_abnormal))
check('abnormal with orient agent -> orient (unchanged)',
      sel.skill == 'orient')

sel = make_selector()
sel.step(np.zeros(254), dict(state_normal))
check('normal pose -> grasp (unchanged)', sel.skill == 'grasp')

sel = make_selector(with_expert=False)
sel.step(np.zeros(254), dict(state_abnormal))
check('abnormal, no orient/expert -> grasp attempt (no crash)',
      sel.skill == 'grasp')

# missing grasp still loud
try:
    SkillSelector({'lift_carry': DummyAgent(), 'place': DummyAgent()})
    check('missing grasp agent raises', False)
except ValueError:
    check('missing grasp agent raises', True)

print('\n%d checks passed' % passed)
