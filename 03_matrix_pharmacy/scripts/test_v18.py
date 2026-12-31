# -*- coding: utf-8 -*-
"""v18 synthetic checks: full close-reason accounting.
Run: python test_v18.py"""
import os, sys
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
import close_ctrl as cc
passed = 0
def check(name, cond):
    global passed; assert cond, 'FAIL: %s' % name; passed += 1; print('ok -', name)
def read(n):
    with open(os.path.join(SCRIPTS, n), encoding='utf-8') as f: return f.read()

# every branch reachable and named
check('free branch', cc.close_ramp(0,0,0)['reason']=='free')
check('contact branch', cc.close_ramp(4,3,0)['reason']=='contact')
check('corner branch', cc.close_ramp(6,0,0)['reason']=='corner')
check('over_safe branch (balanced >f_safe)', cc.close_ramp(11,10.5,0)['reason']=='over_safe')
check('df_freeze branch', cc.close_ramp(6,5.5,0,prev_fmax=2.0)['reason']=='df_freeze')
check('corner precedes over_safe', cc.close_ramp(12,0,0)['reason']=='corner')
# wiring: expert counts every reason + hash; train/diagnose aggregate
ex, tr, dg = read('clutter_expert.py'), read('train_skills.py'), read('diagnose_skills.py')
check('expert counts all reasons', "close_reason_counts[dec['reason']]" in ex)
check('expert cmd hash', 'close_cmd_hash' in ex and '131' in ex)
check('state keys include v18 counters', "'close_reason_counts', 'close_steps', 'close_cmd_hash'" in ex)
check('train intervention = non-free', "k != 'free'" in tr and 'close_intervention_steps' in tr)
check('train baseline diffs reasons', 'r0.get(k, 0)' in tr)
check('diagnose reason hist', 'close_reason_hist' in dg and '_reason_hist' in dg)
check('diagnose per-episode rows', 'close_episodes' in dg and 'cmd_hash' in dg)
check('diagnose intervention dist', 'close_intervention_steps' in dg)
# hash distinguishes trajectories
def h(cmds):
    x=0
    for c in cmds: x=(x*131+int(round(c*10000.0)))%2147483647
    return x
check('hash differs on creep vs full ramp', h([0.015*i for i in range(20)]) != h([0.004*i for i in range(20)]))
check('hash identical on identical cmds', h([0.1,0.2])==h([0.1,0.2]))
print('test_v18: %d checks passed' % passed)
