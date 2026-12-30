# -*- coding: utf-8 -*-
"""v10-i synthetic checks: chained budget + force caliber (no simulator).

Run: python test_v10_i.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skill_cfg import (CHAINED_STEP_BUDGET, CONTROL_HZ, CONTEST_TIME_LIMIT_S,
                       SERIAL_BOX_WORST_STEPS, SERIAL_WORST_STEPS_4BOX, SKILLS)
from skill_selector import SkillSelector

passed = 0


def check(name, cond):
    global passed
    assert cond, 'FAIL: %s' % name
    passed += 1
    print('ok -', name)


class FakeAgent:
    def act(self, obs, deterministic=False, rng=None):
        return np.full(14, 0.1), None, None


def make(**kw):
    return SkillSelector({s: FakeAgent() for s in
                          ('grasp', 'orient', 'lift_carry', 'place')}, **kw)


CUR = {'placed_count': 0, 'cur_grasped': False, 'cur_lifted': False,
       'cur_dropped': False, 'cur_force': 5.0, 'cur_peak_force': 5.0,
       'cur_f_crush': 18.0, 'peak_force': 5.0, 'f_crush': 18.0,
       'up_z': 1.0, 'cos_front': 1.0, 'sin_front': 0.0, 'psi': 0.0,
       'held': False}

# budget arithmetic: contest clock covers serial worst case
check('budget = 50Hz x 180s = 9000',
      CHAINED_STEP_BUDGET == 9000 == CONTROL_HZ * CONTEST_TIME_LIMIT_S)
check('serial box worst = 680+580+300 = 1560', SERIAL_BOX_WORST_STEPS == 1560)
check('4-box serial worst 6240 < budget 9000',
      SERIAL_WORST_STEPS_4BOX == 6240 < CHAINED_STEP_BUDGET)
check('full spec horizon is contest budget, not 900',
      SKILLS['full']['max_steps'] == CHAINED_STEP_BUDGET)
check('selector default budget is contest budget',
      make(n_boxes=4).total_step_budget == CHAINED_STEP_BUDGET)

# source-level: reset must not clobber episode budget; eval default 9000
here = os.path.dirname(os.path.abspath(__file__))
skill_env_src = open(os.path.join(here, 'skill_env.py'), encoding='utf-8').read()
check('SkillEnv episode_max_steps sticky',
      'self.episode_max_steps' in skill_env_src
      and "self.env.max_steps = int(self.spec['max_steps'])" not in skill_env_src)
check('SkillEnv full crush non-terminating default',
      "crush_terminates = skill != 'full'" in skill_env_src)
eval_src = open(os.path.join(here, 'eval_chained.py'), encoding='utf-8').read()
check('eval_chained default budget 9000 both modes',
      'default=CHAINED_STEP_BUDGET' in eval_src
      and 'max_steps=self.max_steps, crush_terminates=False' in eval_src)
env_src = open(os.path.join(here, 'clutter_env.py'), encoding='utf-8').read()
check('env crush_terminates switch present',
      'crush_terminates' in env_src and "info['crush'] = True" in env_src)

# spike while holding: recorded once, box continues, gripper not released,
# placed credit still reachable, force caliber failed in summary
sel = make(n_boxes=1, confirm_steps=2)
sel.step(np.zeros(254), dict(CUR))
_, info = sel.step(np.zeros(254), dict(
    CUR, held=True, held_side='right', cur_grasped=True,
    cur_force=45.0, cur_peak_force=45.0, peak_force=45.0))
check('45N held frame records force_over_18, no abort',
      info['event'] == 'force_over_18' and sel.boxes_aborted == 0
      and sel.box == 0 and sel.force_failed)
_, info = sel.step(np.zeros(254), dict(
    CUR, held=True, cur_grasped=True, cur_force=45.0,
    cur_peak_force=45.0, peak_force=45.0))
check('force event once per box', info['event'] != 'force_over_18')
# current force settles: confirmation uses current, not segment peak
for _ in range(2):
    sel.step(np.zeros(254), dict(
        CUR, held=True, cur_grasped=True, cur_force=6.0,
        cur_peak_force=45.0, peak_force=45.0))
check('confirmation after spike uses current force',
      sel.skill == 'lift_carry')
for _ in range(2):
    sel.step(np.zeros(254), dict(
        CUR, held=True, cur_grasped=True, cur_lifted=True,
        carry_ready=True, cur_force=6.0, cur_peak_force=45.0,
        peak_force=45.0))
check('lift confirms despite historic segment peak', sel.skill == 'place')
for _ in range(2):
    sel.step(np.zeros(254), dict(CUR, placed_count=1, peak_force=45.0))
summ = sel.summary()
check('box placed after spike (placed credit reachable)',
      summ['boxes_placed_by_model'] == 1 and sel.done)
check('summary force caliber failed separately',
      summ['force_failed'] and summ['boxes_force_failed'] == 1
      and summ['boxes_aborted'] == 0)

# exactly 18N passes; 18.01 records
sel = make(n_boxes=1, confirm_steps=1)
_, info = sel.step(np.zeros(254), dict(CUR, held=True, cur_force=18.0,
                                       peak_force=18.0))
check('exactly 18N not force failure',
      not sel.force_failed and info['event'] != 'force_over_18')
_, info = sel.step(np.zeros(254), dict(CUR, held=True, cur_force=18.01,
                                       peak_force=18.01))
check('18.01N records force failure', sel.force_failed)

print('\n%d v10-i checks passed' % passed)
