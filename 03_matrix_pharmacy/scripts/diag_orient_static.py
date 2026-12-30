# -*- coding: utf-8 -*-
"""Static diagnosis for orient 0% + grasp force spikes (no sim, no policy change).

Quantifies, from the same formulas the expert/env use:
 1. abnormal-pose geometry (world extents, up_z, psi, grasp_z) for the
    100x25x50 mm box under inverted/side/tilted rotations;
 2. the wrist rotation the expert's reorient phase demands per mode;
 3. orient horizon (450) vs expert phase-timeout sums;
 4. gate A vs gate B grasp randomization ranges vs the expert's
    +-8 deg hand-yaw clamp.
Run: python3 scripts/diag_orient_static.py
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skill_cfg import grasp_z, SKILLS  # noqa: E402

SIZE = np.array([0.100, 0.025, 0.050])   # clutter_box_* size (manifest)
HALF = 0.5 * SIZE
Z_OFF = 0.005                            # grasp_z_offset box
FLOOR = 0.0                              # heights relative to bin floor


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def wrap_half_pi(a):
    return (a + 0.5 * math.pi) % math.pi - 0.5 * math.pi


def describe(name, R):
    ext = np.abs(R) @ HALF
    center_z = FLOOR + ext[2] + 0.002
    top_z = center_z + ext[2]
    up_z = float(R[2, 2])
    front = -R[:, 1]
    psi = math.atan2(float(front[0]), -float(front[1]))
    gz = grasp_z(center_z, top_z, HALF[2], Z_OFF, up_z)
    # expert reorient: R_delta = R_obj.T applied to wrist target;
    # rotation angle of R_delta = angle of R_obj itself
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))
    print('%-9s ext_xyz=%s up_z=%+.3f psi=%+6.1fdeg wrap=%+5.1fdeg '
          'center_z=%.3f top_z=%.3f grasp_z=%.3f (rel center %+.3f) '
          'reorient_rot=%.0fdeg'
          % (name, np.round(2 * ext, 3), up_z, math.degrees(psi),
             math.degrees(wrap_half_pi(psi)), center_z, top_z, gz,
             gz - center_z, ang))


print('== abnormal geometry (yaw=0) ==')
describe('upright', np.eye(3))
describe('inverted', rot_x(math.pi))
describe('side', rot_x(math.pi / 2))
describe('tilted0.5', rot_x(0.5))
describe('tilted0.7', rot_x(0.7))

print('\n== orient horizon vs expert phase timeouts ==')
timeouts = {'select(rescan x4)': 160 * 4, 'pregrasp': 140,
            'descend': 80 + 140, 'close': 380, 'lift': 80, 'air': 140,
            'reorient': 160, 'carry': 180}
print('orient max_steps =', SKILLS['orient']['max_steps'])
print('clean-path timeout sum select..reorient =',
      160 + 140 + 220 + 380 + 80 + 140 + 160)
print('one close retry adds select+pregrasp+descend+close ~',
      160 + 140 + 220 + 380)
for k, v in timeouts.items():
    print('  %-18s %d' % (k, v))

print('\n== grasp gate A vs B randomization ==')
spec = SKILLS['grasp']
print('skill yaw_range=%.2f tilt_range=%.2f start_noise=%s'
      % (spec['yaw_range'], spec['tilt_range'], spec['start_noise']))
print('env c0 base: yaw +-0.08 rad, tilt +-0.03 rad (always on)')
print('gate A scale=0: total yaw <= %.2f rad (%.0f deg)'
      % (0.08, math.degrees(0.08)))
print('gate B scale=1: total yaw <= %.2f rad (%.0f deg), tilt <= %.2f rad, '
      'pos noise sigma %.3f m'
      % (0.08 + spec['yaw_range'], math.degrees(0.08 + spec['yaw_range']),
         0.03 + spec['tilt_range'], spec['start_noise']['pos_m']))
print('expert hand yaw clamp: +-8 deg; box 100 mm long, corner sweep at '
      'rel yaw 14 deg = %.1f mm' % (50 * math.sin(math.radians(14))))
print('close cmd ramp: +0.015/step (0->0.4 in ~27 steps); '
      'f_abort = min(0.85*18, 1.25*10) = %.2f N' % min(0.85 * 18, 1.25 * 10))
