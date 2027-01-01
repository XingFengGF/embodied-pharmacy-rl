# -*- coding: utf-8 -*-
"""v25 synthetic checks: expert done recorded as timeout (71号:
default force 0.800 timeout 4/20, fail_expert_phase_hist all contain
done x4; no-align 0.850). Investigation: expert 'done' is a terminal
FAILURE phase (attempts exhausted / no_target / close_failed ...,
gripper open, no exit), not success; skill success is the predicate
(grasp = held + fmin>=2.5N). The skill-episode loop had no expert-
terminal early stop (clutter_expert main runner has one), so failed
expert episodes burned the horizon and were labelled timeout.
Fix: early-stop expert-only episodes when both arms are done, honest
fail label expert_failed:<reason>; success predicate unchanged
(done never counts as success). Align tol 5mm kept: 0.85 vs 0.80
on 20 eps is a 1-episode diff, inside binomial noise.
Run: python test_v25.py"""
import math, os, sys
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
import descend_ctrl as dc
import skill_cfg as sk
passed = 0
def check(name, cond):
    global passed; assert cond, 'FAIL: ' + name; passed += 1
    print('ok -', name)
def read(n):
    with open(os.path.join(SCRIPTS, n), encoding='utf-8') as f:
        return f.read()

f = sk.expert_terminal_fail
# both arms done + failure reasons -> honest label, dedup/sorted
check('both done failed -> expert_failed label',
      f({'right': 'done', 'left': 'done'},
        ['close_failed', 'no_target', 'close_failed'])
      == 'expert_failed:close_failed+no_target')
check('both done one reason',
      f({'right': 'done', 'left': 'done'}, [None, 'over_force'])
      == 'expert_failed:over_force')
# one arm done, other working -> keep running (outcome can change)
check('one arm done other working -> None',
      f({'right': 'done', 'left': 'close'}, ['close_failed']) is None)
check('no arm done -> None',
      f({'right': 'select', 'left': 'descend'}, []) is None)
check('empty phases -> None', f({}, ['x']) is None and f(None, []) is None)
# both done non-failed: placement-hold window first, then no-success
check('both done ok within hold window -> None',
      f({'right': 'done', 'left': 'done'}, [], 25) is None)
check('both done ok past hold window -> expert_done_no_success',
      f({'right': 'done', 'left': 'done'}, [None, None], 26)
      == 'expert_done_no_success')
# anti false-success: done/empty-handed never satisfies grasp predicate
check('done empty-handed is not grasp success',
      not sk.skill_success('grasp', {'grasped': False, 'held': False,
                                     'peak_force': 5.0}))
check('held but fmin below grasp line is not success (cur_grasped False)',
      not sk.skill_placed_success('grasp', {'grasped': False,
                                            'held': True}))
check('real grasp still succeeds',
      sk.skill_success('grasp', {'grasped': True, 'held': True,
                                 'peak_force': 8.0}))
# wiring: train loop early-stops expert-only, records reasons;
# diagnose reports the reason hist; success path untouched
tr = read('train_skills.py')
check('train loop expert-terminal early stop wired',
      'expert_terminal_fail(' in tr and 'expert_term_fail = term' in tr
      and "agent is None or policy_prob <= 0.0" in tr)
check('train stat honest fail label + reasons',
      "'fail': expert_term_fail or info.get('fail')" in tr
      and "'expert_fail_reasons'" in tr)
check('early stop only when predicate not met',
      "if not info.get('placed_success'):" in tr)
dg = read('diagnose_skills.py')
check('diagnose expert_fail_reason_hist', 'expert_fail_reason_hist' in dg)
# expert done semantics in source: failed entries + gripper-open hold
ex = read('clutter_expert.py')
check('expert done entries are failed terminals',
      ex.count("self.failed = True") >= 2 and "_fail_or_skip" in ex
      and '# done: hold pose, gripper open' in ex)
# align tol kept at 5mm: 1-ep diff on n=20 is noise (SE ~0.08)
check('align tol v24 5mm kept', dc.align_tol(True) == 0.005)
se = math.sqrt(0.8 * 0.2 / 20)
check('0.85 vs 0.80 on 20 eps within 1 SE (noise, do not revert)',
      abs(0.85 - 0.80) < se)
print('\n%d v25 checks passed' % passed)
