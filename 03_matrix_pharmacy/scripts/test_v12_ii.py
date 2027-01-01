# -*- coding: utf-8 -*-
"""v12-ii synthetic checks: grasp yaw force spike + place pre-roll budget/reason.
No simulator. Run: python test_v12_ii.py"""
import math
import os
import sys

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


exp_src = read('clutter_expert.py')
env_src = read('skill_env.py')

# ---------------------------------------------------------- grasp yaw spike
check('rel_yaw recorded at setup and pregrasp refine',
      exp_src.count('self.rel_yaw = float(') == 2
      and "'rel_yaw'" in exp_src)
check('hand yaw clamp unchanged (wall clearance)',
      exp_src.count('math.radians(8.0)') >= 4)


def ramp(rel_deg, side=False):
    r = 0.008 if side else 0.015
    return r * max(0.35, 1.0 - abs(math.radians(rel_deg))
                   / math.radians(25.0))


check('ramp full at zero rel yaw', abs(ramp(0) - 0.015) < 1e-12)
check('ramp at gate-B worst rel 14deg ~0.0066',
      abs(ramp(14) - 0.0066) < 0.0002)
check('ramp floor 0.35x', abs(ramp(40) - 0.015 * 0.35) < 1e-12)
check('expert ramp formula matches',
      'ramp *= max(0.35, 1.0 - abs(self.rel_yaw)' in exp_src)
check('corner-contact early brake before f_safe',
      'if fmax > f_hi and fmin < 0.35 * fmax:' in exp_src
      and 'self.cmd = max(0.0, self.cmd - 0.03)' in exp_src)
# brake ordering: corner brake branch precedes the f_safe branch
check('corner brake precedes f_safe branch',
      exp_src.index('fmin < 0.35 * fmax')
      < exp_src.index('elif fmax > f_safe:'))

# ------------------------------------------------------------- place preroll
check('preroll budget = clean path + retry cycle',
      sk.PREROLL_MAX_STEPS == 1300 + 920 == 2220)  # v24 descend mirror 240
check('preroll fail reasons recorded',
      all(k in env_src for k in ("'env_%s'", "'expert_%s'",
                                 "'empty_handed_at_%s'",
                                 "'budget_exhausted_at_%s'",
                                 "'jitter_drop'",
                                 "info['preroll_fail_reason']")))
ts_src = read('train_skills.py')
check('train stat carries preroll_fail_reason',
      "'preroll_fail_reason': info.get(" in ts_src)
diag_src = read('diagnose_skills.py')
check('diagnose summarizes preroll fail reasons',
      "'preroll_fail_reasons'" in diag_src)

print('\n%d v12-ii checks passed' % passed)
