# -*- coding: utf-8 -*-
"""v21 synthetic checks: descend force limit / soft stiffness.
58号: speed cut p95 but force caliber flat, contact-stop harmful,
PD stiffness dominates one-step 30-49 N jumps.
Run: python test_v21.py"""
import os, sys
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
import descend_ctrl as dc
passed = 0
def check(name, cond):
    global passed; assert cond, 'FAIL: ' + name; passed += 1
    print('ok -', name)
def read(n):
    with open(os.path.join(SCRIPTS, n), encoding='utf-8') as f:
        return f.read()

# admittance: inert unloaded (gate A), lifts under load, capped,
# decays when clear, holds in the dead band
check('admit inert at 0N/0 lift', dc.admittance_lift(0.0, 0.0) == 0.0)
check('admit inert below threshold',
      dc.admittance_lift(0.8, 0.0) == 0.0)
check('admit lifts under load',
      dc.admittance_lift(5.0, 0.0) > 0.002)
check('admit lift capped',
      dc.admittance_lift(60.0, 0.0055) == dc.ADMIT_MAX_LIFT)
check('admit decays when clear',
      0.0 < dc.admittance_lift(0.0, 0.004) < 0.004
      and dc.admittance_lift(0.0, 0.0001) == 0.0)
check('admit holds in dead band',
      dc.admittance_lift(0.5, 0.003) == 0.003)
check('admit monotone in force',
      dc.admittance_lift(2.0, 0.0) < dc.admittance_lift(20.0, 0.0))
# soft gain: base far, softer near, capped
check('soft base far above grasp',
      dc.soft_pos_step(0.10, 0.050) == 0.10)
check('soft x1.5 mid zone',
      abs(dc.soft_pos_step(0.10, 0.020) - 0.15) < 1e-9)
check('soft x2.5 near grasp',
      abs(dc.soft_pos_step(0.10, 0.005) - 0.25) < 1e-9)
check('soft capped 0.40', dc.soft_pos_step(0.22, 0.0) == 0.40)
check('soft monotone as height shrinks',
      dc.soft_pos_step(0.10, 0.05) <= dc.soft_pos_step(0.10, 0.02)
      <= dc.soft_pos_step(0.10, 0.0))
# segmented approach: no descent before xy alignment
check('segment lift holds until hover z',
      dc.descend_segment(0, 0.05, 0.02) == 0
      and dc.descend_segment(0, 0.05, 0.001) == 1)
check('segment translate holds until xy aligned',
      dc.descend_segment(1, 0.02, 0.0) == 1
      and dc.descend_segment(1, 0.001, 0.0) == 2)
check('segment vertical is terminal',
      dc.descend_segment(2, 0.05, 0.05) == 2)
check('xy align tol tighter than v20 8mm bypass',
      dc.XY_ALIGN_TOL < 0.008)
# wiring
ex, tr, dg = read('clutter_expert.py'), read('train_skills.py'), \
    read('diagnose_skills.py')
for name in ('EPR_DESCEND_V21_SEGMENT', 'EPR_DESCEND_V21_ADMIT',
             'EPR_DESCEND_V21_SOFT'):
    check('expert ablation ' + name, name in ex)
    check('diagnose forwards ' + name, name in dg)
check('contact-stop default off (58号)',
      "_ablation('EPR_DESCEND_V20_CONTACT', False)" in ex
      and '--descend-v20-contact' in dg)
check('admittance wired', '_desc.admittance_lift' in ex
      and 'adm_events' in ex and 'adm_events' in tr
      and 'adm_events' in dg)
check('soft gain wired', '_desc.soft_pos_step' in ex)
check('segment wired', '_desc.descend_segment' in ex)
check('diagnose v21 flags',
      '--no-descend-v21-segment' in dg
      and '--no-descend-v21-admit' in dg
      and '--no-descend-v21-soft' in dg)
print('test_v21: %d checks passed' % passed)
