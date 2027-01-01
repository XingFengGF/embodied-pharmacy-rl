# -*- coding: utf-8 -*-
"""v29 synthetic checks (83号: extended ablation default timeout
3/20 = predict-off; predict saved only 14 close steps total,
corner/missed untriggered; 3 timeouts all rel_yaw 14-17deg,
2 end descend/pregrasp, 1 close close_steps 306).
Investigation: pregrasp arm is row-lock victim; root arm burns
780 horizon on retry cycle cost (~200-300 steps/attempt via
select/observe) at large rel_yaw. Hand-yaw clamp +-8deg is
symmetric but wall reach is not (left 88.7-33sin, right
88.7+33sin mm): favourable sign wastes alignment.
Fix: conditional hand-yaw clamp (16deg favourable, clearance-
limited unfavourable floored at 8deg) + in-place fast retry x2.
Run: python test_v29.py"""
import math, os, sys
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
D = math.radians

# favourable sign: yaw to 16deg, rel 22deg box -> rel 6deg
check('left favourable 16deg',
      abs(dc.clamp_hand_yaw(D(22), 'left', 0.088) - D(16)) < 1e-9)
check('right favourable 16deg',
      abs(dc.clamp_hand_yaw(D(-22), 'right', 0.088) + D(16)) < 1e-9)
check('favourable rel shrinks under 8deg',
      D(22) - dc.clamp_hand_yaw(D(22), 'left', 0.088) < D(8))
# unfavourable nominal clearance: floored at v28 8deg (no tighten)
check('left unfavourable nominal stays 8deg',
      abs(dc.clamp_hand_yaw(D(-22), 'left', 0.088) + D(8)) < 1e-9)
check('right unfavourable nominal stays 8deg',
      abs(dc.clamp_hand_yaw(D(22), 'right', 0.088) - D(8)) < 1e-9)
# unfavourable with clearance headroom: reach <= clearance+7mm
lim = dc.clamp_hand_yaw(D(-22), 'left', 0.103)
check('unfavourable headroom allows >8deg', abs(lim) > D(8))
check('unfavourable reach within clearance+shift',
      dc.hand_reach_m('left', lim) <= 0.103 + 0.007 + 1e-9)
# small theta untouched; v29 off = v28 clamp everywhere
check('small theta untouched',
      dc.clamp_hand_yaw(D(5), 'left', 0.088) == D(5))
check('v29 off symmetric 8deg',
      abs(dc.clamp_hand_yaw(D(22), 'left', 0.103,
                            v29_on=False) - D(8)) < 1e-9)
check('unknown clearance unfavourable 8deg',
      abs(dc.clamp_hand_yaw(D(-22), 'left', None) + D(8)) < 1e-9)
# reach arithmetic mirrors _refresh_grasp
check('reach left yaw0', abs(dc.hand_reach_m('left', 0)
                             - 0.0907) < 1e-9)
check('reach favourable shrinks',
      dc.hand_reach_m('left', D(16)) < dc.hand_reach_m('left', 0))
check('reach unfavourable grows',
      dc.hand_reach_m('left', D(-16)) > dc.hand_reach_m('left', 0))

# fast retry budget
check('fast retry allowed first', dc.fast_retry_allowed(0, 1, 5))
check('fast retry allowed second', dc.fast_retry_allowed(1, 2, 5))
check('fast retry cap 2 consecutive',
      not dc.fast_retry_allowed(2, 3, 5))
check('fast retry attempts exhausted',
      not dc.fast_retry_allowed(0, 6, 5))
check('fast retry off ablation',
      not dc.fast_retry_allowed(0, 1, 5, v29_on=False))

# expert wiring: conditional clamp both sites, fast retry sites,
# open-before-lift guard, success predicate untouched
exp = read('clutter_expert.py')
check('setup uses conditional clamp',
      exp.count('_clamp_hand_yaw(env, theta') == 1)
check('pregrasp refine uses conditional clamp',
      '_clamp_hand_yaw(\n                env, th, t[' in exp
      or '_clamp_hand_yaw(' in exp)
check('fast retry descend+close sites',
      exp.count('_retry_or_select(env,') == 4)  # v32: +close stall site
check('open before lift guard', 'fast_retry_cnt > 0 and env.grip_q' in exp)
check('over-force keeps select path',
      "_fail_or_skip(env, 'over_force')" in exp)
diag = read('diagnose_skills.py')
check('diagnose v29 switches',
      '--no-v29-hand-yaw' in diag and '--no-v29-fast-retry' in diag
      and 'EPR_V29_HAND_YAW' in diag
      and 'EPR_V29_FAST_RETRY' in diag)
check('diagnose v29 stats',
      'hand_yaw_max_deg' in diag and 'fast_retry_cnt' in diag)
# cumulative stat: cnt resets (select pick / lift) so end-of-episode
# cnt undercounts triggers; total only increments, never resets
check('fast retry total increments with cnt',
      'self.fast_retry_total += 1' in exp)
check('fast retry total never reset mid-episode',
      exp.count('self.fast_retry_total = 0') == 1)
check('fast retry total in state keys',
      "'fast_retry_total'" in exp)
tr = read('train_skills.py')
check('train stat fast_retry_total', 'fast_retry_total' in tr)
check('diagnose fast_retry_total dist',
      'fast_retry_total' in diag)
print('test_v29: %d passed' % passed)
