# -*- coding: utf-8 -*-
"""v32 synthetic checks: extended timeout levers (94号回传
timeout 11/50, close_steps 2x current). No simulator needed."""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import close_ctrl as cc
import descend_ctrl as dc

passed = 0
def check(name, cond):
    global passed
    assert cond, name
    passed += 1
    print('ok', name)

R = math.radians
# close stall abort: loaded unresolved large-rel past 240
check('stall fires large rel', cc.close_stall_abort(241, 1.5, False, R(12), v32=True))
check('stall off ablation', not cc.close_stall_abort(300, 1.5, False, R(12), v32=False))
check('stall small rel safe (current)', not cc.close_stall_abort(300, 1.5, False, R(3), v32=True))
check('stall reached safe', not cc.close_stall_abort(300, 1.5, True, R(12), v32=True))
check('stall fmin>=2.5 safe', not cc.close_stall_abort(300, 2.5, False, R(12), v32=True))
check('stall before bound safe', not cc.close_stall_abort(240, 1.5, False, R(12), v32=True))
check('stall negative rel fires', cc.close_stall_abort(241, 0.9, False, R(-14), v32=True))

# creep floor: contact, large rel, asymmetric -> floor binds
kw = dict(v19_thresh=True, v19_predict=True, v19_rate=True, cmd=0.3)
old = cc.close_ramp(7.5, 2.7, R(14), **kw)
new = cc.close_ramp(7.5, 2.7, R(14), v32_creep=True, **kw)
check('creep floor raises ramp', new['ramp'] > old['ramp'])
check('creep floor value', abs(new['ramp'] - cc.RAMP_FLOOR_V32) < 1e-9
      or new['ramp'] > cc.RAMP_FLOOR_V32)
small = cc.close_ramp(7.5, 2.7, R(3), v32_creep=True, **kw)
small_old = cc.close_ramp(7.5, 2.7, R(3), **kw)
check('creep small rel unchanged', small['ramp'] == small_old['ramp'])
hi = cc.close_ramp(9.0, 8.5, R(14), v32_creep=True, **kw)
hi_old = cc.close_ramp(9.0, 8.5, R(14), **kw)
check('creep fmax>f_hi unchanged', hi['ramp'] == hi_old['ramp'])
corner = cc.close_ramp(6.0, 0.5, R(14), v32_creep=True, **kw)
check('corner backoff untouched', corner['reason'] == 'corner'
      and corner['backoff'] > 0)

# fast retry cap 4
check('fast retry 3rd v32', dc.fast_retry_allowed(2, 3, 5, v32_on=True))
check('fast retry 4th v32', dc.fast_retry_allowed(3, 4, 5, v32_on=True))
check('fast retry cap4 stops', not dc.fast_retry_allowed(4, 5, 5, v32_on=True))
check('fast retry v29 cap2 intact', not dc.fast_retry_allowed(2, 3, 5))
check('fast retry attempts bound', not dc.fast_retry_allowed(0, 6, 5, v32_on=True))
check('fast retry v29 off', not dc.fast_retry_allowed(0, 1, 5, v29_on=False, v32_on=True))

# wiring
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, 'clutter_expert.py'), encoding='utf-8').read()
for token in ('EPR_V32_CLOSE_STALL', 'EPR_V32_CREEP_FLOOR',
              'EPR_V32_FAST_RETRY4', 'close_stall_abort'):
    check('expert wiring ' + token, token in src)
dsrc = open(os.path.join(here, 'diagnose_skills.py'), encoding='utf-8').read()
for token in ('--no-v32-close-stall', '--no-v32-creep-floor',
              '--no-v32-fast-retry4', 'v32_close_stall'):
    check('diagnose wiring ' + token, token in dsrc)
print('\n%d checks passed' % passed)
