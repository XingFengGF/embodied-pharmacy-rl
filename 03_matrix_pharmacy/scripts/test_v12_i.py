# -*- coding: utf-8 -*-
"""v12-i synthetic checks: orient horizon / segmented reorient / side pinch /
phase attribution logging. No simulator.
Run: python test_v12_i.py"""
import math
import os
import sys

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
import skill_cfg as sk  # noqa: E402
import diagnose_skills as diag  # noqa: E402

passed = 0


def check(name, cond):
    global passed
    assert cond, 'FAIL: %s' % name
    passed += 1
    print('ok -', name)


def read(name):
    with open(os.path.join(SCRIPTS, name), encoding='utf-8') as f:
        return f.read()


# ------------------------------------------------------------- orient horizon
check('retry cycle = select+pregrasp+descend+close timeouts',
      sk.RETRY_CYCLE_STEPS == 160 + 140 + 240 + 380)  # v24 descend mirror
check('orient horizon = clean path + one retry + margin',
      sk.SKILLS['orient']['max_steps']
      == (140 + 240 + 380 + 80 + 140 + 160) + sk.RETRY_CYCLE_STEPS + 20
      == 2080)
check('orient horizon contains a full close retry',
      sk.SKILLS['orient']['max_steps'] > 900)
check('abnormal serial worst documented over budget',
      sk.SERIAL_ABNORMAL_BOX_WORST_STEPS == 2080 + 580 + 300
      and sk.SERIAL_ABNORMAL_WORST_4BOX == 11840
      and sk.SERIAL_ABNORMAL_WORST_4BOX > sk.CHAINED_STEP_BUDGET)
check('normal serial worst still inside budget',
      sk.SERIAL_WORST_STEPS_4BOX == 6640 < sk.CHAINED_STEP_BUDGET)
sel_src = read('skill_selector.py')
check('selector fallback orient horizon in sync',
      "'orient': {'max_steps': 2080}" in sel_src)

# ------------------------------------------------------- expert reorient/side
exp_src = read('clutter_expert.py')
check('segmented reorient via midpoint',
      'self.R_mid' in exp_src and 'reorient_stage' in exp_src
      and 'reorient midpoint reached' in exp_src)
check('near-180 axis recovered from Re+I, not sin division',
      'radians(170.0)' in exp_src and 'M = Re + np.eye(3)' in exp_src)
check('large-angle reorient slower + timeout extended',
      'rot_scale = 0.35' in exp_src
      and 'self.t_phase > 160 + self.reorient_extra' in exp_src)
check('rotation pauses under high finger force',
      '0.70 * env.F_crush[kind_now]' in exp_src and 'rot_scale = 0.0' in exp_src)
check('grip cmd floor at grasp cmd unless near crush',
      'self.cmd_grasp = float(self.cmd)' in exp_src
      and 'floor = self.cmd_grasp' in exp_src)
check('side pinch raised + slower ramp + gentler descend',
      'z += 0.006' in exp_src
      and 'ramp = 0.008 if self.target_up_z < 0.30' in exp_src
      and 'ps = 0.16 if self.target_up_z < 0.30' in exp_src)
check('new expert state in snapshot keys',
      all(k in exp_src for k in ("'reorient_stage'", "'R_mid'",
                                 "'cmd_grasp'", "'target_up_z'")))

# midpoint geometry: halfway rotation of a 180 deg flip is 90 deg from both
def axis_angle(axis, ang):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


R_final = axis_angle([1, 0, 0], math.pi)
Re = R_final.copy()
M = Re + np.eye(3)
axis = M[:, int(np.argmax(np.linalg.norm(M, axis=0)))]
axis = axis / np.linalg.norm(axis)
check('180deg axis recovery yields x axis', abs(abs(axis[0]) - 1.0) < 1e-9)
R_mid = axis_angle(axis, math.pi / 2)
check('midpoint is 90deg from start and final',
      abs(np.trace(R_mid) - 1.0) < 1e-9
      and abs(np.trace(R_final @ R_mid.T) - 1.0) < 1e-9)

# ---------------------------------------------------------- phase attribution
ts_src = read('train_skills.py')
check('train stat records peak/crush phase + fmin/fmax',
      all(k in ts_src for k in ("'peak_expert_phase'", "'peak_fmin'",
                                "'peak_fmax'", "'crush_step'",
                                "'crush_phase'")))
stats = [
    {'success': False, 'preroll_ok': True, 'peak_force': 63.0,
     'fail': 'crush', 'peak_step': 210, 'peak_phase': 'skill',
     'peak_expert_phase': 'reorient', 'crush_phase': 'reorient',
     'peak_fmin': 4.0, 'peak_fmax': 63.0,
     'expert_phases': {'right': 'reorient', 'left': 'done'},
     'first_forces': [0.0]},
    {'success': False, 'preroll_ok': True, 'peak_force': 215.0,
     'fail': 'timeout', 'peak_step': 90, 'peak_phase': 'skill',
     'peak_expert_phase': 'close', 'crush_phase': 'close',
     'peak_fmin': 0.5, 'peak_fmax': 215.0,
     'expert_phases': {'right': 'close', 'left': 'select'},
     'first_forces': [0.0]},
    {'success': True, 'preroll_ok': True, 'peak_force': 9.0,
     'fail': None, 'peak_step': 120, 'peak_phase': 'skill',
     'peak_expert_phase': 'carry', 'crush_phase': None,
     'peak_fmin': 7.0, 'peak_fmax': 9.0,
     'expert_phases': {'right': 'done', 'left': 'done'},
     'first_forces': [0.0]},
]
summ = diag.summarize(stats)
check('diagnose peak phase hist',
      summ['peak_expert_phase_hist'] == {'reorient': 1, 'close': 1,
                                         'carry': 1})
check('diagnose crush phase hist excludes None',
      summ['crush_phase_hist'] == {'reorient': 1, 'close': 1})
check('diagnose fail phase hist + fmin/fmax medians',
      summ['fail_expert_phase_hist'].get('reorient') == 1
      and summ['peak_fmax_median'] == 63.0
      and summ['peak_fmin_median'] == 4.0)

print('\n%d v12-i checks passed' % passed)
