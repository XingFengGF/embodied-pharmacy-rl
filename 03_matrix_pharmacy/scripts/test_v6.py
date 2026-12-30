# -*- coding: utf-8 -*-
"""v6 synthetic checks (no simulator). Run: python test_v6.py"""
import math
import os
import sys

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)

import skill_cfg as sk  # noqa: E402

passed = 0


def check(name, cond):
    global passed
    assert cond, 'FAIL: %s' % name
    passed += 1
    print('ok -', name)


def read(name):
    with open(os.path.join(SCRIPTS, name), encoding='utf-8') as f:
        return f.read()


# 1. orient root cause: normal filter rejects inverted/side, abnormal accepts
check('normal filter rejects inverted',
      not sk.expert_candidate_ok(-1.0, math.pi, 1.0, 1.0, allow_abnormal=False))
check('normal filter rejects side',
      not sk.expert_candidate_ok(0.0, math.pi / 2, 1.0, 1.0, allow_abnormal=False))
check('abnormal accepts inverted',
      sk.expert_candidate_ok(-1.0, math.pi, 1.0, 1.0, allow_abnormal=True))
check('abnormal accepts side',
      sk.expert_candidate_ok(0.0, -math.pi / 2, 1.0, 1.0, allow_abnormal=True))
check('normal accepts upright in window',
      sk.expert_candidate_ok(1.0, 0.2, 1.0, 1.0, allow_abnormal=False))
check('abnormal still needs confidence',
      not sk.expert_candidate_ok(-1.0, math.pi, 0.1, 0.0, allow_abnormal=True))

# 2. expert gate
check('gate blocks v5 grasp/orient/lift',
      not sk.gate_pass(0.312) and not sk.gate_pass(0.0) and not sk.gate_pass(0.292))
check('gate passes place-level demos', sk.gate_pass(0.938) and sk.gate_pass(0.90))

# 3. horizons cover a full expert stage sequence
check('skill horizons raised',
      sk.SKILLS['grasp']['max_steps'] >= 350 and
      sk.SKILLS['orient']['max_steps'] >= 450)
check('grasp yaw within expert design', sk.SKILLS['grasp']['yaw_range'] <= 0.30)

# 4. wiring: preroll expert identity, gate, full eval, abnormal expert
train_src = read('train_skills.py')
check('worker uses skill_env expert', 'expert = env.expert' in train_src)
check('no reset after preroll', "_PREROLL_SKILLS = ('lift_carry', 'place')" in train_src
      and 'if skill_env.skill not in _PREROLL_SKILLS' in train_src)
check('gate wired', 'expert_gate_ok(stats' in train_src
      and 'gate_by_scene(stats, s' in train_src
      and 'BLOCKED' in train_src)
check('full line evaluated', "eval_probs['full'] = 0.0" in train_src)
skill_env_src = read('skill_env.py')
check('orient expert abnormal', "allow_abnormal=(skill == 'orient')" in skill_env_src)
check('randomize clears stale map', 'env.obj_map = []' in skill_env_src)
check('rotated rest height', 'ext = np.abs(R) @ half' in skill_env_src)
expert_src = read('clutter_expert.py')
check('expert abnormal candidates', 'allow_abnormal' in expert_src
      and 'up_z < 0.80 and not self.allow_abnormal' in expert_src)

env_src = read('clutter_env.py')
check('gt pose bypasses z filter', "t.get('source') != 'gt_pose'" in env_src)
check('gt top_z/dims', "'top_z': float(p[2] + extent_z)" in env_src)

# 5. diagnose summarize: peak-step distribution + fail classes
import diagnose_skills as diag  # noqa: E402
stats = [{'success': True, 'preroll_ok': True, 'peak_force': 9.0, 'fail': None,
          'peak_step': 80, 'first_forces': [0.1]},
         {'success': False, 'preroll_ok': False, 'peak_force': 900.0,
          'fail': 'crush', 'peak_step': 0, 'first_forces': [850.0]}]
summ = diag.summarize(stats)
check('diagnose peak hist', summ['peak_step_hist']['0-2'] == 1 and
      summ['peak_step_hist']['>50'] == 1)
check('diagnose gates targets', diag.GATE_A_TARGET >= 0.98 and
      diag.GATE_B_TARGET == 0.90)
check('diagnose scenes per type',
      [s for s, _ in diag.SCENES['orient']] == ['inverted', 'side', 'tilted'])

# 6. hybrid residual: bounded, node-scoped, ablation zero, BC learns
import hybrid_residual as hy  # noqa: E402
pol = hy.ResidualPolicy(seed=0)
state = {'up_z': 0.5, 'cos_front': 0.2, 'peak_force': 5.0,
         'rel_pos': [0.05, -0.03, 0.1], 'forces': [4, 5], 'grip_frac': 0.4}
res = pol.act(state, 'pregrasp')
check('residual bounded', all(abs(res[k]) <= lim + 1e-9 for k, lim in
                              zip(hy.RESIDUAL_NAMES, hy.RESIDUAL_LIMITS)))
check('residual node scoped', res['lift_dz'] == 0.0 and res['place_dxy'] == 0.0)
pol_off = hy.ResidualPolicy(seed=0, enabled=False)
check('ablation zero residual',
      all(v == 0.0 for v in pol_off.act(state, 'pregrasp').values()))
rng = np.random.default_rng(1)
feats = rng.normal(size=(64, hy.FEAT_DIM))
targets = np.tile(np.array([0.01, -0.01, 0.05, 0.0, 0.0]), (64, 1))
losses = pol.fit_bc(feats, targets, epochs=30, lr=5e-3)
check('residual BC loss drops', losses[-1] < losses[0])
rep = hy.ablation_report([{'success': True, 'fail': None}] * 8 +
                         [{'success': False, 'fail': 'crush'}] * 2,
                         [{'success': True, 'fail': None}] * 5 +
                         [{'success': False, 'fail': None}] * 5)
check('ablation delta', rep['participation_delta'] == 0.3)

print('\n%d v6 checks passed' % passed)
