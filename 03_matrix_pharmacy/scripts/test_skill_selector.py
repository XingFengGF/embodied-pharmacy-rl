# -*- coding: utf-8 -*-
"""Synthetic tests for skill_selector (no simulator). Run: python test_skill_selector.py"""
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
drive(sel, dict(BASE, held=True, lifted=True), 3)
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

# 6. crush guard aborts immediately
sel, agents = make(n_boxes=1)
_, info = sel.step(np.zeros(254), dict(BASE, peak_force=25.0))
check('crush force aborts box', info['event'] == 'crush_abort' and sel.boxes_aborted == 1)

# 7. place timeout while still holding -> place retry before generic fail
sel, agents = make(n_boxes=1, confirm_steps=1, place_retries=1)
drive(sel, BASE, 1)
drive(sel, dict(BASE, grasped=True, held=True), 1)
drive(sel, dict(BASE, held=True, lifted=True), 1)            # -> place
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

print('\n%d checks passed' % passed)
