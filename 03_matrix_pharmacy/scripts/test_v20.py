# -*- coding: utf-8 -*-
"""v20 synthetic checks: descend contact-spike prevention.
Run: python test_v20.py"""
import os, sys
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
import descend_ctrl as dc
passed = 0
def check(name, cond):
    global passed; assert cond, 'FAIL: %s' % name; passed += 1; print('ok -', name)
def read(n):
    with open(os.path.join(SCRIPTS, n), encoding='utf-8') as f: return f.read()

# speed piece: staged caps, final 10 mm an order below v19 ~3.3mm/step
check('cap far 7.5mm', dc.step_cap(0.070) == 0.0075)
check('cap 25-40mm 3mm', dc.step_cap(0.030) == 0.003)
check('cap 10-25mm 1mm', dc.step_cap(0.015) == 0.001)
check('cap final 10mm 0.4mm', dc.step_cap(0.010) == 0.0004
      and dc.step_cap(0.002) == 0.0004)
check('cap monotone non-increasing as err shrinks',
      all(dc.step_cap(a) >= dc.step_cap(b) for a, b in
          zip((0.09, 0.04, 0.025, 0.01, 0.0),
              (0.04, 0.025, 0.01, 0.0, 0.0))))
check('hover cap 3mm', dc.HOVER_CAP == 0.003)
check('approach estimate within timeout budget',
      dc.approach_steps_estimate(0.070) < 60
      and dc.descend_timeout(True) == 240
      and dc.descend_timeout(False) == 140)
# contact piece: immediate stop above 1.5 N, inert below (gate A:
# upright pads straddle, no pad load in descend -> never fires)
check('contact stop at 1.6N', dc.contact_stop(1.6))
check('contact stop inert at 1.5N and 0N',
      not dc.contact_stop(1.5) and not dc.contact_stop(0.0))
# height piece
check('height floor raises biased-low z',
      abs(dc.grasp_z_floor(0.820, 0.850, 0.025, 0.005, 1.0)
          - 0.827) < 1e-9)
check('height raise capped +8mm',
      abs(dc.grasp_z_floor(0.800, 0.850, 0.025, 0.005, 1.0)
          - 0.808) < 1e-9)
check('height inert when z already at/above floor',
      dc.grasp_z_floor(0.830, 0.850, 0.025, 0.005, 1.0) == 0.830)
check('height inert without top_z / side-lying',
      dc.grasp_z_floor(0.800, None, 0.025, 0.005, 1.0) == 0.800
      and dc.grasp_z_floor(0.800, 0.850, 0.025, 0.005, 0.1) == 0.800)
# wiring
ex, tr, dg = read('clutter_expert.py'), read('train_skills.py'), \
    read('diagnose_skills.py')
for name in ('EPR_DESCEND_V20_SPEED', 'EPR_DESCEND_V20_CONTACT',
             'EPR_DESCEND_V20_HEIGHT'):
    check('expert ablation ' + name, name in ex)
    check('diagnose forwards ' + name, name in dg)
check('servo pos_cap hard limit', 'pos_cap' in ex
      and 'float(pos_cap) / step' in ex)
check('contact stop reuses directed retry',
      'contact_stop or self.desc_contact_cnt >= 3' in ex
      and 'desc_contact_stop_count' in ex)
check('height floor wired in refresh_grasp',
      '_desc.grasp_z_floor' in ex)
check('stage caps wired', '_desc.step_cap' in ex
      and ('_desc.HOVER_CAP' in ex or '_desc.stage01_cap' in ex)
      and '_desc.descend_timeout(speed_on)' in ex)
check('train contact-stop stat', 'desc_contact_stop_count' in tr)
check('diagnose contact-stop summary + flags',
      'desc_contact_stop_count' in dg
      and '--no-descend-v20-speed' in dg
      and '--no-descend-v20-contact' in dg
      and '--no-descend-v20-height' in dg)
print('test_v20: %d checks passed' % passed)
