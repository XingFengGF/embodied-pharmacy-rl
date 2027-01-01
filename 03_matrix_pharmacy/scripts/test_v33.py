# -*- coding: utf-8 -*-
"""v33 synthetic checks: grasp policy collapse (92号回传: BC force
0.000 peak mean 1556N, DAgger collect force 0.979->0.02-0.10,
kept demos 47->1-5). No simulator needed."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import skill_cfg as cfg
from ppo_numpy import PPOAgent

passed = 0
def check(name, cond):
    global passed
    assert cond, name
    passed += 1
    print('ok', name)

# policy_prob schedule gentler than v32 0.4/0.6/0.8
check('prob round0 zero', cfg.policy_prob_schedule(0) == 0.0)
check('prob round1 0.2', abs(cfg.policy_prob_schedule(1) - 0.2) < 1e-9)
check('prob round2 0.35', abs(cfg.policy_prob_schedule(2) - 0.35) < 1e-9)
check('prob capped 0.5', cfg.policy_prob_schedule(9) == 0.5)
check('prob custom max', abs(cfg.policy_prob_schedule(4, 0.8) - 0.65) < 1e-9)
check('prob below v32', cfg.policy_prob_schedule(3) < 0.8)

# cap_policy_action: per-arm pos norm, rot/gripper untouched
a = np.ones(14)
c = cfg.cap_policy_action(a, 0.5)
check('cap right norm', abs(np.linalg.norm(c[0:3]) - 0.5) < 1e-9)
check('cap left norm', abs(np.linalg.norm(c[7:10]) - 0.5) < 1e-9)
# v35 supersedes: rotation norm capped 0.35 (105号 B)
check('cap rot 0.35 (v35)', abs(np.linalg.norm(c[3:6]) - 0.35) < 1e-9)
check('cap grip untouched', c[6] == 1.0 and c[13] == 1.0)
small = np.full(14, 0.1)
check('cap small unchanged', np.allclose(cfg.cap_policy_action(small), small))
# v35: pos/rot caps independent; both off = identity
check('cap off identity', np.allclose(
    cfg.cap_policy_action(a, 0, rot_cap=0), a))
check('cap 1 identity', np.allclose(
    cfg.cap_policy_action(a, 1.0, rot_cap=0), a))
neg = -np.ones(14)
check('cap negative norm',
      abs(np.linalg.norm(cfg.cap_policy_action(neg)[0:3]) - 0.5) < 1e-9)

# dagger admission
ok_stat = {'preroll_ok': True, 'success': True}
fail_stat = {'preroll_ok': True, 'success': False}
pre_stat = {'preroll_ok': False, 'success': True}
check('round0 success kept', cfg.dagger_keep_episode(ok_stat, 0))
check('round0 fail dropped', not cfg.dagger_keep_episode(fail_stat, 0))
check('dagger fail kept keep_all', cfg.dagger_keep_episode(fail_stat, 1, True))
check('dagger fail dropped v32', not cfg.dagger_keep_episode(fail_stat, 1, False))
check('preroll never kept', not cfg.dagger_keep_episode(pre_stat, 2, True))

# PPO act critic_obs guard (chained smoke crash: 254 into 288 critic)
ag = PPOAgent(obs_dim=254, act_dim=14, hidden=32, critic_obs_dim=288, seed=0)
obs = np.zeros(254)
a1, _, v1 = ag.act(obs, deterministic=True)
check('act no critic_obs no crash', a1.shape == (14,) and v1 == 0.0)
a2, _, v2 = ag.act(obs, deterministic=False, rng=np.random.default_rng(0))
check('act stochastic no critic_obs', a2.shape == (14,) and v2 == 0.0)
a3, _, v3 = ag.act(obs, deterministic=True, critic_obs=np.zeros(254))
check('act mismatched critic_obs value 0', v3 == 0.0)
a4, _, v4 = ag.act(obs, deterministic=True, critic_obs=np.zeros(288))
check('act matching critic_obs value real', isinstance(v4, float))

# wiring
here = os.path.dirname(os.path.abspath(__file__))
tsrc = open(os.path.join(here, 'train_skills.py'), encoding='utf-8').read()
for token in ('policy_prob_schedule', 'dagger_keep_episode',
              'cap_policy_action', '--policy-prob-max',
              '--dagger-keep-all', '--policy-pos-cap', '--round0-mult',
              'EPR_V33_POLICY_POS_CAP'):
    check('train wiring ' + token, token in tsrc)
# BC label capped identically to policy execution (same pos_cap var):
# expert labels reach pos norm 1, execution cap is 0.5
# v36: cap wiring gained per-skill rot_cap (same var exec+label)
check('bc label cap wiring',
      'ep_act.append(cap_policy_action(a_exp, pos_cap, rot_cap=rot_cap))'
      in tsrc
      and 'a_exec = cap_policy_action(a_pol, pos_cap, rot_cap=rot_cap)'
      in tsrc)
lab = cfg.cap_policy_action(np.ones(14), 0.5)
check('bc label norm capped',
      abs(np.linalg.norm(lab[0:3]) - 0.5) < 1e-9
      and abs(np.linalg.norm(lab[7:10]) - 0.5) < 1e-9)
ssrc = open(os.path.join(here, 'skill_selector.py'), encoding='utf-8').read()
check('selector cap wiring', 'cap_policy_action' in ssrc
      and 'EPR_V33_POLICY_POS_CAP' in ssrc)
print('test_v33 %d passed' % passed)
