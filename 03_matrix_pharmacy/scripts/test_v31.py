# -*- coding: utf-8 -*-
"""v31 synthetic checks: force-caliber peak stats (91号离群大力),
demo counts, measured training record. No simulator needed."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skill_cfg as sc
import train_skills as ts

passed = 0
def check(name, cond):
    global passed
    assert cond, name
    passed += 1
    print('ok', name)

# place-like: force success but huge pre-roll peak folded into peak_force
stats = [{'preroll_ok': True, 'force_success': True, 'placed_success': True,
          'peak_force': 900.0, 'force_peak_force': 9.0,
          'skill_peak_force': 9.0, 'preroll_peak_force': 900.0,
          'reset_peak_force': 900.0} for _ in range(17)]
stats += [{'preroll_ok': True, 'force_success': False,
           'placed_success': True, 'peak_force': 30.0,
           'force_peak_force': 30.0, 'skill_peak_force': 30.0,
           'preroll_peak_force': 5.0, 'reset_peak_force': 5.0}
          for _ in range(2)]
stats += [{'preroll_ok': False, 'force_success': False,
           'placed_success': False, 'peak_force': 1200.0,
           'force_peak_force': 1200.0, 'skill_peak_force': 0.0,
           'preroll_peak_force': 1200.0, 'reset_peak_force': 1200.0}]
fp = sc.force_peak_stats(stats)
check('usable denominator excludes preroll fail', fp['usable'] == 19)
check('force p95 not poisoned by preroll', fp['force_peak']['p95'] <= 30.0)
check('overall p95 still shows outlier', fp['overall_peak']['p95'] > 100.0)
check('preroll p95 reported apart', fp['preroll_peak']['p95'] > 100.0)
check('force rate consistent 17/19',
      abs(sc.dual_rates([s for s in stats if s['preroll_ok']])
          ['force_success_rate'] - 17/19) < 1e-3)
check('empty stats safe', sc.force_peak_stats([])['force_peak']['p95'] == 0.0)
for f in ('collect_peak_force_p95', 'eval_preroll_peak_force_p95',
          'demo_kept_episodes', 'demo_kept_steps',
          'demo_force_filtered_episodes', 'transition_frac_mean'):
    check('metrics field ' + f, f in sc.METRICS_FIELDS)
row = sc.metrics_row(skill='place', demo_kept_episodes=17)
check('metrics row width', len(row) == len(sc.METRICS_FIELDS))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'train_skills.py'), encoding='utf-8').read()
check('eval peak uses force caliber', "epeak['force_peak']['p95']" in src)
check('no peak_force p95 left in train',
      "st['peak_force'] for st in ev_stats" not in src)
check('demo counts recorded', 'demo_force_filtered_episodes' in src)
dsrc = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         'diagnose_skills.py'), encoding='utf-8').read()
check('diagnose p95 force caliber',
      "force_peak_stats(stats)['force_peak']['p95']" in dsrc)
rec = ts.training_record_measured('place', [
    {'eval_mode': 'policy', 'round': 3, 'demo_kept_episodes': 40,
     'demo_kept_steps': 8000, 'demo_filtered_episodes': 8,
     'demo_force_filtered_episodes': 2, 'transition_frac_mean': 0.25,
     'eval_placed_success': 1.0, 'eval_force_success': 0.8947,
     'crush_rate': 0.0, 'eval_peak_force_p95': 12.0,
     'eval_preroll_peak_force_p95': 130.0}])
check('record measured no TODO', 'TODO' not in rec and '40 kept' in rec)
check('record force rate + preroll apart',
      '0.8947' in rec and '130.00' in rec)
print('\n%d checks passed' % passed)
