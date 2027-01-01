# -*- coding: utf-8 -*-
"""v27 synthetic checks (77号: default force 0.800, four seeds
unchanged; task-skip ON made 700000 success->timeout,关
task-skip 0.85; 700013/700018 still descend_contact under blind
clamp; hover-raise never triggered).
Investigation: grasp gate curriculum=0 -> one task/arm, so
attempts-exhaustion skip can never fire there; but v26 pregrasp
peer-wait skip added skipped_slots unconditionally, select then
unskipped all + reset attempts=0 -> unbounded churn to horizon.
Stage-2 contact never triggers hover-raise (stage<2 only) and
lateral retries did not converge.
Fix: skip only when another task exists + skip budget, unskip
keeps attempts, stage-2 contact raises hard floor 8->5->3mm.
Run: python test_v27.py"""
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

# skip guard: single-task skill can never skip (churn root cause)
check('single task skip denied',
      not dc.skip_allowed(['a'], [], [], 'a', 0))
check('other task skip allowed',
      dc.skip_allowed(['a', 'b'], [], [], 'a', 0))
check('skip budget exhausted denied',
      not dc.skip_allowed(['a', 'b'], [], [], 'a', dc.SKIP_BUDGET))
check('done other denied',
      not dc.skip_allowed(['a', 'b'], ['b'], [], 'a', 0))
check('skipped other denied',
      not dc.skip_allowed(['a', 'b'], [], ['b'], 'a', 0))

# stage-2 contact z-lift progression
check('contact z progression',
      [dc.contact_below_top(i) for i in range(5)] ==
      [0.008, 0.005, 0.003, 0.003, 0.003])
check('contact z negative safe', dc.contact_below_top(-1) == 0.008)
check('contact z first retry = v23 floor',
      dc.contact_below_top(0) == dc.HARD_BELOW_TOP_V23)

exp = read('clutter_expert.py')
check('peer-wait skip guarded by skip_allowed',
      'EPR_V27_SKIP_GUARD' in exp and
      exp.count('_desc.skip_allowed(') >= 2)
check('unskip keeps attempts under guard',
      "if not _ablation('EPR_V27_SKIP_GUARD', True):" in exp)
check('stage2 contact increments contact_retries',
      'self.contact_retries += 1' in exp)
check('z floor uses contact_below_top',
      '_desc.contact_below_top(' in exp and
      'EPR_V27_CONTACT_Z' in exp)
check('state keys carry v27 counters',
      "'skips_used'" in exp and "'contact_retries'" in exp)
diag = read('diagnose_skills.py')
check('diagnose v27 switches',
      all(k in diag for k in ('--no-v27-skip-guard',
          '--no-v27-contact-z', 'v27_skip_guard',
          'v27_contact_z')))
print('test_v27: %d passed' % passed)
