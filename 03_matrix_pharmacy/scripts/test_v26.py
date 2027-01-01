# -*- coding: utf-8 -*-
"""v26 synthetic checks: failure true-cause recovery (74号:
force 0.800, spikes 0; failures = descend_contact 2 eps both
arms done ~540 steps + true timeout 2 eps 780 steps
select/descend/pregrasp).
Investigation: descend_contact terminal needs 6 failures/arm;
blind retry table reached +-16mm beyond the 9mm finger slack
(v16 clamped directed only); attempts-exhausted task never
marked, arm dies while other rows graspable; descend stage0/1
and pregrasp peer-wait had no timeout exit.
Fix: blind clamp, task-skip recovery, phase timeout exits,
corridor raise after stage<2 scrape. Success predicate
unchanged. Run: python test_v26.py"""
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

# blind table clamped inside finger slack, v25 table for ablation
check('blind v26 all within 9mm slack',
      all(abs(dc.blind_lat_off(a)) <= dc.LAT_SLACK_M
          for a in range(0, 10)))
check('blind v26 progression',
      [dc.blind_lat_off(a) for a in range(6)] ==
      [0.0, 0.006, -0.006, 0.008, -0.008, -0.008])
check('blind v25 ablation keeps 16mm',
      dc.blind_lat_off(3, v26_on=False) == 0.016 and
      dc.blind_lat_off(4, v26_on=False) == -0.016)
check('blind negative attempts safe', dc.blind_lat_off(-2) == 0.0)

# descend stage0/1 timeout exit, stage2 untouched
check('stage1 align chase aborts past budget',
      dc.descend_stage_timeout(1, 241, 240))
check('stage0 within budget continues',
      not dc.descend_stage_timeout(0, 240, 240))
check('stage2 never stage-timeout (own check)',
      not dc.descend_stage_timeout(2, 999, 240))

# pregrasp peer wait: never override lock, cap -> skip
check('peer busy waits under cap',
      dc.pregrasp_wait_action(140, True, True) == 'wait')
check('peer busy past cap skips (not descend)',
      dc.pregrasp_wait_action(201, True, True) == 'skip')
check('no peer ok descends',
      dc.pregrasp_wait_action(10, False, True) == 'descend')
check('no peer phase timeout descends (v25 parity)',
      dc.pregrasp_wait_action(141, False, False) == 'descend')
check('no peer not ok waits',
      dc.pregrasp_wait_action(10, False, False) == 'wait')

# corridor raise only for stage<2 scrape, capped
check('stage0 scrape raises corridor',
      dc.hover_raise_next(0.0, 0) == 0.010)
check('stage1 scrape raises corridor',
      dc.hover_raise_next(0.010, 1) == 0.020)
check('stage2 contact no raise (lateral logic)',
      dc.hover_raise_next(0.010, 2) == 0.010)
check('raise capped',
      dc.hover_raise_next(0.025, 0) == dc.HOVER_RAISE_MAX)

# task-skip availability
check('other row available -> skip',
      dc.task_skip_available(['a', 'b', 'c'], [], [], 'a'))
check('done/skipped others -> no skip',
      not dc.task_skip_available(['a', 'b'], ['b'], [], 'a') and
      not dc.task_skip_available(['a', 'b'], [], ['b'], 'a'))
check('only current task -> no skip (terminal fail stands)',
      not dc.task_skip_available(['a'], [], [], 'a'))
check('empty tasks -> no skip',
      not dc.task_skip_available([], [], [], None))

# wiring
exp = read('clutter_expert.py')
check('expert fail-or-skip wired all exhausted branches',
      # v29: descend/close exhausted branches route through
      # _retry_or_select -> _fail_or_skip, direct count drops
      exp.count('_fail_or_skip(env,') >= 4
      and exp.count('_retry_or_select(env,') == 4)  # v32: +close stall site
check('blind clamp wired', 'blind_lat_off(' in exp and
      'EPR_V26_BLIND_CLAMP' in exp)
check('task skip ablation + select skip wired',
      'EPR_V26_TASK_SKIP' in exp and 'skipped_slots' in exp)
check('phase exits wired',
      'descend_stage_timeout(' in exp and
      'pregrasp_wait_action(' in exp and
      'EPR_V26_PHASE_EXITS' in exp)
check('hover raise wired', 'hover_raise_next(' in exp and
      'EPR_V26_HOVER_RAISE' in exp)
check('state keys carry v26 fields',
      "'skipped_slots', 'hover_raise'" in exp)
check('success predicate untouched (no done-as-success)',
      "fail_reason = 'descend_contact'" not in exp)
diag = read('diagnose_skills.py')
check('diagnose v26 ablation flags',
      all(f in diag for f in ('--no-v26-task-skip',
          '--no-v26-blind-clamp', '--no-v26-phase-exits',
          '--no-v26-hover-raise', 'v26_task_skip')))
print('test_v26: %d passed' % passed)
