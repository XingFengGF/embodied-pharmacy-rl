# -*- coding: utf-8 -*-
"""v28 synthetic checks (80号: current100 force0.89/placed0.90
first past 0.85; extended50 placed/force0.70, degradation
19-20pp over 15pp red line, timeout12/50, close_steps mean
105.1 vs current75.7, spike0).
Investigation: extended yaw+-0.45rad with hand clamp +-8deg
-> rel_yaw up to 17.8deg, P(rel>=8deg)=38% vs current 7%.
At rel>=8deg v19 predict cap 0.003 governs whole free close
segment (~97 steps to contact cmd) + corner backoff 0.02
oscillation + close-missed abort at 160 -> retry cycles no
longer fit 780 horizon -> timeout. Spike 0: curve over-slow.
Fix: two-segment predict, rate cap 0.005, corner backoff
budget then creep, close-missed 240 for loaded corner.
Run: python test_v28.py"""
import math, os, sys
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
import close_ctrl as cc
passed = 0
def check(name, cond):
    global passed; assert cond, 'FAIL: ' + name; passed += 1
    print('ok -', name)
def read(n):
    with open(os.path.join(SCRIPTS, n), encoding='utf-8') as f:
        return f.read()

YAW = math.radians(15.0)
KW = dict(v19_thresh=True, v19_predict=True, v19_rate=True)

# predict two-segment: far cmd keeps base ramp, near capped
far = cc.close_ramp(0.0, 0.0, YAW, cmd=0.05, v28_predict=True, **KW)
check('v28 far segment base ramp', far['ramp'] > 0.0045
      and far['reason'] == 'free')
near = cc.close_ramp(0.0, 0.0, YAW, cmd=0.20, v28_predict=True, **KW)
check('v28 near segment capped 0.0045',
      abs(near['ramp'] - 0.0045) < 1e-9
      and near['reason'] == 'predict')
old = cc.close_ramp(0.0, 0.0, YAW, cmd=0.20, **KW)
check('v19 predict cap unchanged when v28 off',
      old['ramp'] <= 0.003 + 1e-9)
# free-segment step estimate: v28 saves >25 steps to cmd 0.29
def free_steps(v28):
    cmd, n = 0.0, 0
    while cmd < 0.29 and n < 500:
        d = cc.close_ramp(0.0, 0.0, YAW, cmd=cmd,
                          v28_predict=v28, **KW)
        cmd += d['ramp']; n += 1
    return n
check('v28 free close saves steps', free_steps(True)
      < free_steps(False) - 25)
# small rel_yaw: v28 predict inert (current gate-A path)
small = cc.close_ramp(0.0, 0.0, math.radians(3.0), cmd=0.2,
                      v28_predict=True, **KW)
small_old = cc.close_ramp(0.0, 0.0, math.radians(3.0), cmd=0.2,
                          **KW)
check('small rel_yaw unchanged', small['ramp'] == small_old['ramp'])

# corner budget: full backoff early, creep after budget,
# severity tiers above f_hi/f_safe untouched
early = cc.close_ramp(4.0, 0.5, YAW, corner_cnt=2,
                      v28_corner=True, **KW)
late = cc.close_ramp(4.0, 0.5, YAW, corner_cnt=cc.CORNER_BUDGET,
                     v28_corner=True, **KW)
check('corner early full backoff', early['backoff'] == 0.02)
check('corner late creep backoff',
      late['backoff'] == cc.CORNER_BACKOFF_LATE)
hi = cc.close_ramp(9.0, 1.0, YAW, corner_cnt=99,
                   v28_corner=True, **KW)
safe = cc.close_ramp(11.0, 1.0, YAW, corner_cnt=99,
                     v28_corner=True, **KW)
check('corner hi tier kept', hi['backoff'] == cc.CORNER_BACKOFF_HI)
check('corner safe tier kept', safe['backoff'] == cc.SAFE_BACKOFF)
off = cc.close_ramp(4.0, 0.5, YAW, corner_cnt=99, **KW)
check('corner budget off = v19', off['backoff'] == 0.02)
# corner budget gated rel>=8deg: small rel_yaw corner keeps
# full v19 backoff even after budget (current path untouched)
small_corner = cc.close_ramp(4.0, 0.5, math.radians(3.0),
                             corner_cnt=99, v28_corner=True, **KW)
check('small rel_yaw corner unchanged by budget',
      small_corner['backoff'] == 0.02)
edge_corner = cc.close_ramp(4.0, 0.5, math.radians(7.9),
                            corner_cnt=99, v28_corner=True, **KW)
check('rel_yaw just under 8deg corner unchanged',
      edge_corner['backoff'] == 0.02)

# rate cap raise pre-contact only: contact keeps 0.0035
YAW8 = math.radians(8.0)
pre = cc.close_ramp(0.0, 0.0, YAW8, cmd=0.05,
                    v28_predict=True, **KW)
check('pre-contact rate cap raised 0.005',
      abs(pre['ramp'] - cc.RATE_CAP_YAW_V28) < 1e-9)
con = cc.close_ramp(2.0, 2.0, YAW8, cmd=0.20,
                    v28_predict=True, **KW)
check('contact rate cap stays 0.0035',
      con['contact'] and abs(con['ramp'] - cc.RATE_CAP_YAW) < 1e-9)

# close-missed limit
check('missed limit v28 large rel corner',
      cc.close_missed_limit(YAW, 1, v28=True) == 240)
check('missed limit small rel', cc.close_missed_limit(
    math.radians(3.0), 5, v28=True) == 160)
check('missed limit no corner',
      cc.close_missed_limit(YAW, 0, v28=True) == 160)
check('missed limit v28 off',
      cc.close_missed_limit(YAW, 5, v28=False) == 160)

exp = read('clutter_expert.py')
check('expert passes cmd/corner_cnt/v28 flags',
      'EPR_V28_PREDICT' in exp and 'EPR_V28_CORNER' in exp
      and 'corner_cnt=self.close_corner_cnt' in exp)
check('expert missed limit wired',
      'EPR_V28_MISSED' in exp
      and '_close.close_missed_limit(' in exp)
check('state keys carry v28 counters',
      "'close_corner_cnt'" in exp and "'rel_yaw_max_deg'" in exp)
diag = read('diagnose_skills.py')
check('diagnose v28 switches + ablation',
      all(s in diag for s in ('--no-v28-predict',
          '--no-v28-corner', '--no-v28-missed',
          'v28_predict', 'rel_yaw_max_deg')))
print('test_v28: %d checks passed' % passed)
