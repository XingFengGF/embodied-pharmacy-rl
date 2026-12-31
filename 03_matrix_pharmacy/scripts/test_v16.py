# -*- coding: utf-8 -*-
"""v16 synthetic checks: gate-B regression fix (directed-offset overshoot/
persistence, first-contact pause default-off, close-missed churn).
No simulator. Run: python test_v16.py"""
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


# directed offset: v16 clamp 3..8mm, guard-typical diffs no longer jump 16mm
check('huge diff capped at 8mm',
      abs(rel.force_directed_offset(80.0, 0.0, (1.0, -1.0))) == 0.008)
check('guard-typical diff 20N under 8mm',
      abs(rel.force_directed_offset(22.0, 2.0, (1.0, -1.0))) < 0.008)
check('small diff near 3mm floor',
      0.003 <= abs(rel.force_directed_offset(7.0, 1.0, (1.0, -1.0))) < 0.005)
check('direction still opposes loaded finger',
      rel.force_directed_offset(20.0, 0.0, (1.0, -1.0)) < 0
      and rel.force_directed_offset(0.0, 20.0, (1.0, -1.0)) > 0)
check('no clear side still blind fallback',
      rel.force_directed_offset(6.0, 5.0, (1.0, -1.0)) == 0.0)

src = read('clutter_expert.py')
# one-shot consumption + same-sign suppression
check('offset consumed one-shot into active slot',
      'self.active_lat_off = self.retry_lat_off' in src
      and 'self.retry_lat_off = 0.0' in src)
check('refresh uses active offset, blind table otherwise',
      'off = self.active_lat_off or' in src)
check('same-sign repeat directed offset suppressed',
      'directed_tried_sign' in src
      and "math.copysign(1.0, directed) == self.directed_tried_sign" in src)
check('v16 state in snapshot keys',
      "'active_lat_off'" in src.split('_STATE_KEYS')[1][:1300]
      and "'close_pause_total'" in src.split('_STATE_KEYS')[1][:1300])
# ablation switches, pause default off
check('directed offset ablation switch default on',
      "_ablation('EPR_DIRECTED_OFFSET', True)" in src)
check('first-contact pause ablation switch default OFF',
      "_ablation('EPR_FIRST_CONTACT_PAUSE', False)" in src)
check('pause total cap 10, no flicker reset',
      'self.close_pause_total < 10' in src
      and 'self.close_pause_cnt = 0\n                    self.cmd' not in src)
# close-missed: corner contact no longer aborted at 55 steps
check('close-missed early abort only when nothing loaded',
      '(self.t_phase > 55 and fmax < 2.0)' in src
      and 'or self.t_phase > 160' in src)
check('v13 guard thresholds unchanged',
      'fmax_d > 6.0 and fmin_d < 0.35 * fmax_d' in src
      and 'desc_contact_cnt >= 3' in src)
check('v12 corner backoff kept',
      'self.cmd = max(0.0, self.cmd - 0.03)' in src)

diag = read('diagnose_skills.py')
check('diagnose ablation flags wired to env vars',
      '--no-directed-offset' in diag and '--first-contact-pause' in diag
      and "os.environ['EPR_DIRECTED_OFFSET']" in diag
      and "os.environ['EPR_FIRST_CONTACT_PAUSE']" in diag)
check('diagnose report records ablation state',
      "'ablation'" in diag and "'directed_offset'" in diag)

print('test_v16: %d checks passed' % passed)
