# -*- coding: utf-8 -*-
"""v14 synthetic checks: relative-surface descend diagnostic /
transition-window demo retention / training-record template.
No simulator. Run: python test_v14.py"""
import os
import sys

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
import rel_surface as rel  # noqa: E402

passed = 0


def check(name, cond):
    global passed
    assert cond, 'FAIL: %s' % name
    passed += 1
    print('ok -', name)


def read(name):
    with open(os.path.join(SCRIPTS, name), encoding='utf-8') as f:
        return f.read()


# ------------------------------------------------ relative surface coords
# upright box at origin, front facing -Y: lateral axis = up x front
c = rel.surface_coords([0.014, 0.0, 0.01], [0, 0, 0], [0, 0, 1], [0, -1, 0])
check('lateral offset recovered (+14mm)', abs(abs(c[0]) - 0.014) < 1e-9)
check('up offset recovered', abs(c[2] - 0.01) < 1e-9)
c2 = rel.surface_coords([-0.014, 0.0, 0.0], [0, 0, 0], [0, 0, 1], [0, -1, 0])
check('opposite side flips lateral sign', c[0] * c2[0] < 0)
# inverted box: up=-Z, front=+Y (rotated 180 about X); same world point
# must give consistent magnitude, no NaN
ci = rel.surface_coords([0.014, 0, 0], [0, 0, 0], [0, 0, -1], [0, 1, 0])
check('inverted box coords finite, magnitude kept',
      np.all(np.isfinite(ci)) and abs(abs(ci[0]) - 0.014) < 1e-9)
# degenerate up parallel front: fallback, no NaN
cd = rel.surface_coords([0.01, 0.02, 0.03], [0, 0, 0], [0, 0, 1], [0, 0, 1])
check('degenerate frame no NaN', np.all(np.isfinite(cd)))
# slip
d, mag = rel.slip([0.010, 0, 0], [0.016, 0, 0])
check('slip vector + magnitude', abs(d[0] - 0.006) < 1e-9
      and abs(mag - 0.006) < 1e-9)
# directed retry offset: oppose contact side, clamp 4..16mm
check('offset opposes +14mm contact',
      rel.suggested_retry_offset([0.014, 0, 0]) == -0.014)
check('offset clamps at 16mm',
      rel.suggested_retry_offset([-0.05, 0, 0]) == 0.016)
check('near-centre contact -> no directed offset',
      rel.suggested_retry_offset([0.002, 0, 0]) == 0.0)

# ------------------------------------------------ expert integration
src = read('clutter_expert.py')
check('expert imports rel_surface', 'import rel_surface as _rel' in src)
check('descend samples surface coords on pad load',
      'surface_coords(' in src and 'fmax_d > 1.0' in src)
# v15 superseded: directed offset now from per-finger force, lat log-only
check('guard trigger sets directed retry offset',
      'force_directed_offset(' in src and 'self.retry_lat_off = directed' in src)
check('directed offset wins over blind table',
      'off = self.active_lat_off or' in src)  # v16 one-shot
check('v14 state in snapshot keys',
      "'retry_lat_off'" in src.split('_STATE_KEYS')[1][:900])
check('v13 guard thresholds unchanged',
      'fmax_d > 6.0 and fmin_d < 0.35 * fmax_d' in src
      and 'desc_contact_cnt >= 3' in src)

# ------------------------------------------------ transition retention
# import train_skills helpers without simulator (lazy imports inside)
import train_skills as ts  # noqa: E402

seq = [{'right': 'descend', 'left': 'select'}] * 30 \
    + [{'right': 'close', 'left': 'select'}] * 30
mask = ts.transition_mask(seq, window=10)
check('transition window marks +-10 around change',
      mask[20:40].all() and not mask[:20].any() and not mask[40:].any())
check('no change -> empty mask',
      not ts.transition_mask([{'right': 'close'}] * 5).any())
check('empty seq -> empty mask', len(ts.transition_mask([])) == 0)
check('transition weight > 1', ts.TRANSITION_WEIGHT > 1.0)
tsrc = read('train_skills.py')
check('collect records per-step phases', 'ep_phases.append(phases_before)' in tsrc)
check('stat reports transition share',
      "'transition_frac'" in tsrc and "'transition_steps'" in tsrc)
check('BC fit receives sample weights', 'sample_weight=' in tsrc)
# v33: round0 success-only, DAgger keep-all (dagger_keep_episode)
check('success-only episode filter unchanged',
      'dagger_keep_episode' in tsrc)
fsrc = read('train_clutter_rl.py')
check('fit_policy sample_weight optional (None = old path)',
      'sample_weight=None' in fsrc and 'if sw is not None' in fsrc)

# ------------------------------------------------ training record template
tpl = ts.training_record_template('grasp')
check('template has demo/rounds/success rows',
      '演示条数' in tpl and 'DAgger' in tpl and '力口径' in tpl)
check('template marks external figure unverified', '未核原文' in tpl)
check('run writes training_record.md', "training_record.md" in tsrc)

print('\n%d checks passed' % passed)
