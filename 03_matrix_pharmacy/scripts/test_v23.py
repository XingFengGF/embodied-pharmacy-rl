# -*- coding: utf-8 -*-
"""v23 synthetic checks: stage-0 corridor raise + stage0/1 cap/
soft gain + hard floor top-8mm. 64号 cluster A stage0 t=3
xy90mm, cluster B stage2 aligned. Run: python test_v23.py"""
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

TOP, HH = 0.804, 0.025
# cluster B: floor top-8, shallower than v22 top-12, side unchanged
check('v23 floor top-8mm',
      abs(dc.hard_floor_z(TOP, HH, 1.0, dc.HARD_BELOW_TOP_V23)
          - (TOP - 0.008)) < 1e-9)
check('v23 floor shallower than v22',
      dc.hard_floor_z(TOP, HH, 1.0, dc.HARD_BELOW_TOP_V23)
      > dc.hard_floor_z(TOP, HH, 1.0))
check('v23 floor default arg = v22 top-12',
      abs(dc.hard_floor_z(TOP, HH, 1.0) - (TOP - 0.012)) < 1e-9)
check('v23 floor side-lying unchanged top-6',
      abs(dc.hard_floor_z(TOP, HH, 0.0, dc.HARD_BELOW_TOP_V23)
          - (TOP - 0.006)) < 1e-9)
check('v23 floor pad overlap kept (below top, band >=10mm)',
      TOP - dc.hard_floor_z(TOP, HH, 1.0, dc.HARD_BELOW_TOP_V23)
      >= 0.005)
check('v23 hard_z_floor raises to top-8',
      abs(dc.hard_z_floor(0.780, TOP, HH, 1.0,
                          dc.HARD_BELOW_TOP_V23) - 0.796) < 1e-9)
check('v23 hard_z_floor never lowers',
      dc.hard_z_floor(0.800, TOP, HH, 1.0,
                      dc.HARD_BELOW_TOP_V23) == 0.800)
# cluster A corridor heights
check('pregrasp z off v23 55mm / v22 35mm',
      dc.pregrasp_z_off(True) == 0.055
      and dc.pregrasp_z_off(False) == 0.035)
grasp_z = TOP - 0.008
check('hover v23 top+60', abs(dc.hover_z(grasp_z, TOP, True)
                              - (TOP + 0.060)) < 1e-9)
check('hover v22 top+40', abs(dc.hover_z(TOP - 0.012, TOP, False)
                              - (TOP + 0.040)) < 1e-9)
check('hover unknown top uses grasp offset',
      abs(dc.hover_z(grasp_z, None, True) - (grasp_z + 0.050)) < 1e-9)
check('pregrasp finger-bottom clearance v23 >= 35mm nominal',
      (grasp_z + dc.pregrasp_z_off(True) - 0.005) - TOP >= 0.035)
check('hover clearance above pregrasp v23',
      dc.hover_z(grasp_z, TOP, True)
      > grasp_z + dc.pregrasp_z_off(True))
# stage0/1 cap + soft gain
check('stage01 cap v23 halved', dc.stage01_cap(True) == 0.0015
      and dc.stage01_cap(False) == dc.HOVER_CAP)
check('stage01 cap speed off -> None',
      dc.stage01_cap(True, speed_on=False) is None)
check('stage01 pos_step v23 softer',
      dc.stage01_pos_step(True) == 0.040
      and dc.stage01_pos_step(False) == 0.020)
# wiring
exp = read('clutter_expert.py')
for name in ('EPR_DESCEND_V23_HOVER', 'EPR_DESCEND_V23_STAGE0',
             'EPR_DESCEND_V23_ZFLOOR8'):
    check('expert wires ' + name, name in exp)
check('expert uses hover_z/pregrasp_z_off/stage01',
      'hover_z(' in exp and 'pregrasp_z_off(' in exp
      and 'stage01_cap(' in exp and 'stage01_pos_step(' in exp)
diag = read('diagnose_skills.py')
for flag in ('--no-descend-v23-hover', '--no-descend-v23-stage0',
             '--no-descend-v23-zfloor8'):
    check('diagnose flag ' + flag, flag in diag)
for key in ('descend_v23_hover', 'descend_v23_stage0',
            'descend_v23_zfloor8'):
    check('diagnose ablation ' + key, key in diag)
print('test_v23: %d passed' % passed)
