# -*- coding: utf-8 -*-
"""v22 synthetic checks: hard z floor + stronger admittance +
spike-window desc_stage/xy fields.
61号: force 0.75, 26 spike events unchanged (18-35 N); target z
20 mm below box top sets the PD press depth. Run: python test_v22.py"""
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

# geometry: box 100x25x50, half_h 25, centre 0.775, top 0.800,
# v21 pinch z centre+5 = 0.780 (20 below top)
TOP, HH = 0.800, 0.025
check('hard floor upright top-12mm',
      abs(dc.hard_floor_z(TOP, HH, 1.0) - (TOP - 0.012)) < 1e-9)
check('hard floor raises v21 pinch by 8mm',
      abs(dc.hard_z_floor(0.780, TOP, HH, 1.0) - 0.788) < 1e-9)
check('hard floor never lowers',
      dc.hard_z_floor(0.795, TOP, HH, 1.0) == 0.795)
check('hard floor tilted same as upright',
      dc.hard_floor_z(TOP, HH, 0.88) == dc.hard_floor_z(TOP, HH, 1.0))
check('hard floor inverted same footprint',
      dc.hard_floor_z(TOP, HH, -1.0) == dc.hard_floor_z(TOP, HH, 1.0))
# side-lying: top = centre+12.5, current pinch centre+6 = top-6.5;
# floor top-6 raises by only 0.5mm (floor clearance kept)
check('hard floor side top-6mm near-unchanged',
      abs(dc.hard_z_floor(0.7685, 0.775, HH, 0.0) - 0.769) < 1e-9)
check('hard floor unknown top -> unchanged',
      dc.hard_floor_z(None, HH, 1.0) is None
      and dc.hard_z_floor(0.780, None, HH, 1.0) == 0.780)
check('hard floor below top (pad overlap kept)',
      dc.hard_floor_z(TOP, HH, 1.0) < TOP - 0.010)
check('hard floor shallower than v21 pinch depth',
      TOP - dc.hard_floor_z(TOP, HH, 1.0) < 0.020)
# stronger admittance: earlier, faster, higher; inert unloaded;
# strong=False is exactly v21
check('admit2 inert unloaded', dc.admittance_lift2(0.0, 0.0) == 0.0)
check('admit2 triggers below v21 threshold',
      dc.admittance_lift2(0.6, 0.0) > 0.0
      and dc.admittance_lift(0.6, 0.0) == 0.0)
check('admit2 lifts more per step',
      dc.admittance_lift2(5.0, 0.0) > dc.admittance_lift(5.0, 0.0))
check('admit2 cap 12mm above v21 6mm',
      dc.ADMIT2_MAX_LIFT == 0.012
      and dc.admittance_lift2(60.0, 0.0115) == 0.012)
check('admit2 decays when clear',
      0.0 < dc.admittance_lift2(0.0, 0.008) < 0.008)
check('admit2 off == v21 curve',
      all(dc.admittance_lift2(f, l, strong=False)
          == dc.admittance_lift(f, l)
          for f, l in ((0.0, 0.0), (0.5, 0.003), (5.0, 0.0),
                       (60.0, 0.0055), (0.0, 0.004))))
check('admit2 monotone in force',
      dc.admittance_lift2(2.0, 0.0) < dc.admittance_lift2(20.0, 0.0))
# wiring
ex, dg = read('clutter_expert.py'), read('diagnose_skills.py')
for name in ('EPR_DESCEND_V22_ZFLOOR', 'EPR_DESCEND_V22_ADMIT2'):
    check('expert ablation ' + name, name in ex)
    check('diagnose forwards ' + name, name in dg)
check('hard floor wired in refresh + stage2',
      ex.count('_desc.hard_z_floor') >= 1
      and '_desc.hard_floor_z' in ex)
check('admit2 wired', '_desc.admittance_lift2' in ex)
check('spike window desc_stage field', "'desc_stage'" in ex)
check('spike window xy_err_mm field', "'xy_err_mm'" in ex)
check('diagnose v22 flags',
      '--no-descend-v22-zfloor' in dg
      and '--no-descend-v22-admit2' in dg)
print('test_v22: %d checks passed' % passed)
