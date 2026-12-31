# -*- coding: utf-8 -*-
"""v15 synthetic checks: per-finger force contact side / first-contact
pause. No simulator. Run: python test_v15.py"""
import os
import sys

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


# contact side from per-finger force
check('loaded finger 0 named', rel.contact_side(20.0, 1.0) == 0)
check('loaded finger 1 named', rel.contact_side(0.5, 18.0) == 1)
check('both loaded = pinch, no side', rel.contact_side(6.0, 5.0) is None)
check('neither loaded, no side', rel.contact_side(0.0, 0.0) is None)
check('ratio boundary 0.35', rel.contact_side(10.0, 3.4) == 0
      and rel.contact_side(10.0, 3.5) is None)

# force-directed offset: oppose loaded finger, scale by diff, clamp
check('offset opposes finger0 at +lat',
      rel.force_directed_offset(20.0, 0.0, (1.0, -1.0)) < 0)  # v16 clamp supersedes -0.016
check('offset opposes finger1 at -lat',
      rel.force_directed_offset(0.0, 20.0, (1.0, -1.0)) > 0.005)
check('small diff -> near min offset',
      0.003 <= abs(rel.force_directed_offset(7.0, 1.0, (1.0, -1.0))) < 0.008)
check('offset magnitude grows with diff',
      abs(rel.force_directed_offset(18.0, 0.0, (1.0, -1.0)))
      > abs(rel.force_directed_offset(8.0, 0.0, (1.0, -1.0))))
check('flipped geometry flips offset',
      rel.force_directed_offset(20.0, 0.0, (-1.0, 1.0)) > 0)
check('no clear side -> blind table fallback',
      rel.force_directed_offset(6.0, 5.0, (1.0, -1.0)) == 0.0)
check('offset within 3..8mm clamp (v16)',
      0.003 <= abs(rel.force_directed_offset(100.0, 0.0, (1.0, -1.0))) <= 0.008)

# first-contact pause
check('single contact pauses', rel.first_contact_pause(3.0, 0.0))
check('both contact no pause', not rel.first_contact_pause(3.0, 2.5))
check('no contact no pause', not rel.first_contact_pause(0.0, 0.0))
check('sub-threshold touch no pause', not rel.first_contact_pause(0.8, 0.0))

# expert integration
src = read('clutter_expert.py')
check('guard uses force-directed offset',
      'force_directed_offset(f0_d, f1_d, signs)' in src)
check('lat demoted to log-only',
      'lat_log=' in src and 'suggested_retry_offset(\n                        self.desc_surf_last)' not in src)
check('contact side/fdiff/sign source logged',
      'contact side=%s' in src and 'sign_src=%s' in src)
check('finger signs from geometry with fallback',
      '_finger_lat_signs' in src and "'fallback'" in src)
check('close first-contact pause capped',
      'first_contact_pause(' in src and 'close_pause_total < 10' in src)  # v16
check('v15 state in snapshot keys',
      "'contact_side_last'" in src.split('_STATE_KEYS')[1][:1100])
check('v13 guard thresholds unchanged',
      'fmax_d > 6.0 and fmin_d < 0.35 * fmax_d' in src
      and 'desc_contact_cnt >= 3' in src)
check('v12 corner backoff kept', 'self.cmd = max(0.0, self.cmd - 0.03)' in src)

print('test_v15: %d checks passed' % passed)
