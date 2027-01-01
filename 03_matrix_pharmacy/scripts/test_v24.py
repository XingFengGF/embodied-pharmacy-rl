# -*- coding: utf-8 -*-
"""v24 synthetic checks: timeout bottleneck (68号: spikes solved
force_over 24%->4% p95 9.9N; timeout current 16/100, extended
17/50; force=placed=0.84). Stage1 fast hover transit + align
tol 5mm + grasp horizon mirror correction 680->780.
Run: python test_v24.py"""
import os, sys
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
os.environ.pop('EPR_HORIZON_V23', None)
import descend_ctrl as dc
import skill_cfg as sk
passed = 0
def check(name, cond):
    global passed; assert cond, 'FAIL: ' + name; passed += 1
    print('ok -', name)
def read(n):
    with open(os.path.join(SCRIPTS, n), encoding='utf-8') as f:
        return f.read()

# stage1 fast only with corridor up; stage0 stays slow
check('stage1 cap v24 fast 4.5mm', dc.stage1_cap(True, True) == 0.0045)
check('stage1 cap no corridor -> v23 slow',
      dc.stage1_cap(True, False) == 0.0015)
check('stage1 cap v24 off -> v23 slow',
      dc.stage1_cap(False, True) == 0.0015)
check('stage1 cap speed off -> None',
      dc.stage1_cap(True, True, speed_on=False) is None)
check('stage1 pos_step v24 v22 gain',
      dc.stage1_pos_step(True, True) == 0.020
      and dc.stage1_pos_step(False, True) == 0.040
      and dc.stage1_pos_step(True, False) == 0.040)
check('stage0 cap unchanged slow', dc.stage01_cap(True) == 0.0015)
# analytic budget: 90mm stage1 58 -> 19 steps
slow = dc.stage1_steps_estimate(dc.stage1_cap(False, True),
                                dc.stage1_pos_step(False, True),
                                tol_m=dc.align_tol(False))
fast = dc.stage1_steps_estimate(dc.stage1_cap(True, True),
                                dc.stage1_pos_step(True, True),
                                tol_m=dc.align_tol(True))
check('stage1 steps v23 ~58', 55 <= slow <= 62)
check('stage1 steps v24 ~19, saves >=35', fast <= 22
      and slow - fast >= 35)
# align tol
check('align tol v24 5mm / v23 3mm',
      dc.align_tol(True) == 0.005 and dc.align_tol(False) == 0.003)
check('segment tol param honoured',
      dc.descend_segment(1, 0.004, 0.0) == 1
      and dc.descend_segment(1, 0.004, 0.0, xy_tol=0.005) == 2
      and dc.descend_segment(1, 0.006, 0.0, xy_tol=0.005) == 1)
check('segment stage0/2 unchanged',
      dc.descend_segment(0, 0.09, 0.001) == 1
      and dc.descend_segment(2, 0.09, 0.09) == 2)
# horizon mirror correction
check('descend timeout mirror = expert 240',
      sk.EXPERT_PHASE_TIMEOUTS['descend'] == 240
      == dc.descend_timeout(True))
check('grasp horizon 780', sk.SKILLS['grasp']['max_steps'] == 780)
check('grasp horizon covers clean timeout sum',
      sk.SKILLS['grasp']['max_steps'] >= 140 + 240 + 380)
check('orient horizon 2080', sk.SKILLS['orient']['max_steps'] == 2080)
check('retry cycle 920', sk.RETRY_CYCLE_STEPS == 920)
check('serial worst 1660 / 4box 6640 < 9000',
      sk.SERIAL_BOX_WORST_STEPS == 1660
      and sk.SERIAL_WORST_STEPS_4BOX == 6640 < sk.CHAINED_STEP_BUDGET)
# wiring
exp = read('clutter_expert.py')
for name in ('EPR_DESCEND_V24_STAGE1', 'EPR_DESCEND_V24_ALIGN'):
    check('expert wires ' + name, name in exp)
check('expert uses stage1 cap/ps + align_tol',
      'stage1_cap(' in exp and 'stage1_pos_step(' in exp
      and 'align_tol(' in exp)
diag = read('diagnose_skills.py')
for flag in ('--no-descend-v24-stage1', '--no-descend-v24-align',
             '--horizon-v23'):
    check('diagnose flag ' + flag, flag in diag)
for key in ('descend_v24_stage1', 'descend_v24_align', 'horizon_v23'):
    check('diagnose ablation ' + key, key in diag)
sel = read('skill_selector.py')
check('selector fallback horizons v24',
      "'grasp': {'max_steps': 780}" in sel
      and "'orient': {'max_steps': 2080}" in sel)
print('test_v24: %d passed' % passed)
