# -*- coding: utf-8 -*-
"""v19 synthetic checks: close-spike prevention combo + spike trace.
Run: python test_v19.py"""
import math, os, sys
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
import close_ctrl as cc
passed = 0
def check(name, cond):
    global passed; assert cond, 'FAIL: %s' % name; passed += 1; print('ok -', name)
def read(n):
    with open(os.path.join(SCRIPTS, n), encoding='utf-8') as f: return f.read()
Y14 = math.radians(14.0)
# defaults = v17 behaviour (old tests stay valid)
check('default corner threshold still 5N', not cc.close_ramp(4.9, 0, 0.2)['corner'])
check('default free ramp yaw14 unchanged',
      abs(cc.close_ramp(0, 0, Y14)['ramp'] - 0.015 * 0.44) < 1e-9)
# thresh piece
check('v19 corner at 3.6N', cc.close_ramp(3.6, 0, 0.2, v19_thresh=True)['reason'] == 'corner')
check('v19 corner backoff 0.02',
      cc.close_ramp(3.6, 0, 0.2, v19_thresh=True)['backoff'] == 0.02)
check('v19 contact at 1.3N', cc.close_ramp(1.3, 1.2, 0, v19_thresh=True)['contact'])
check('v19 yaw contact at 0.7N',
      cc.close_ramp(0.7, 0, math.radians(12), v19_thresh=True)['contact'])
check('v19 df freeze at 1.6N/step',
      cc.close_ramp(4, 3.8, 0, prev_fmax=2.4, v19_thresh=True)['reason'] == 'df_freeze')
check('v19 creep floor lower',
      cc.close_ramp(3.4, 0, 0.6, v19_thresh=True)['ramp'] <= 0.0012)
# predict piece: pre-contact cap only when corner-first predictable
d = cc.close_ramp(0, 0, Y14, v19_predict=True)
check('predict caps free ramp at yaw14', d['ramp'] == cc.PREDICT_RAMP_CAP and d['reason'] == 'predict')
check('predict inert at yaw0', cc.close_ramp(0, 0, 0, v19_predict=True)['ramp'] == 0.015)
check('predict inert below 8deg',
      cc.close_ramp(0, 0, math.radians(7), v19_predict=True)['reason'] == 'free')
check('gate A balanced pinch unchanged with all v19 on',
      abs(cc.close_ramp(6, 6, 0, v19_thresh=True, v19_predict=True,
                        v19_rate=True)['ramp'] - 0.015) < 1e-9)
# rate piece
d = cc.close_ramp(0, 0, Y14, v19_rate=True)
check('rate cap at yaw14', d['ramp'] == cc.RATE_CAP_YAW and d['capped'])
check('rate inert at yaw0', cc.close_ramp(0, 0, 0, v19_rate=True)['ramp'] == 0.015)
check('predict+rate takes tighter cap',
      cc.close_ramp(0, 0, Y14, v19_predict=True, v19_rate=True)['ramp']
      == cc.PREDICT_RAMP_CAP)
# monotone in yaw with predict on
rs = [cc.close_ramp(0, 0, math.radians(y), v19_predict=True)['ramp']
      for y in (0, 5, 8, 14, 25)]
check('predict ramp non-increasing in yaw', all(a >= b for a, b in zip(rs, rs[1:])))
# wiring
ex, tr, dg = read('clutter_expert.py'), read('train_skills.py'), read('diagnose_skills.py')
for name in ('EPR_CLOSE_V19_THRESH', 'EPR_CLOSE_V19_PREDICT',
             'EPR_CLOSE_V19_RATE', 'EPR_DESCEND_V19_SLOW'):
    check('expert ablation ' + name, name in ex)
    check('diagnose forwards ' + name, name in dg)
check('descend final slow gain', 'ps = max(ps, 0.22)' in ex)
check('spike trace helper', '_trace_spike' in ex and 'spike_events' in ex)
check('spike state keys', "'spike_trace', 'spike_events', 'spike_pending'" in ex)
check('train spike slice', "spike_events.append(dict(ev, side=side))" in tr)
check('diagnose spike summary', 'spike_event_count' in dg and "'spike_events'" in dg)
check('diagnose v19 flags', '--no-close-v19-predict' in dg
      and '--no-descend-v19-slow' in dg)
print('test_v19: %d checks passed' % passed)
