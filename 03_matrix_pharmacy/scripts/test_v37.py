# -*- coding: utf-8 -*-
"""v37 synthetic checks: policy/expert dynamics split (111号).

A dynamics resolution (policy v33 default / expert v35 windup /
ablations / legacy switches), B escape decisions (policy extreme /
expert extreme / v35 / v36 / off), C obs clip, D usable caliber +
single-skill summary + EPR snapshot, E run_episode telemetry
(stub env, raw forces + preroll), F env wiring (source) + scoring
calibers unchanged, G vendored byte-identity.
No simulator: motrixsim stubbed.
"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.modules.setdefault('motrixsim', types.ModuleType('motrixsim'))

import numpy as np

import skill_cfg as cfg
from eval_single_skill import run_episode, summarize_single
from ppo_numpy import PPOAgent, obs_clip_limit

passed = 0


def check(name, cond):
    global passed
    assert cond, 'FAIL: %s' % name
    passed += 1
    print('ok -', name)


class EnvVar:
    def __init__(self, name, value):
        self.name, self.value = name, value

    def __enter__(self):
        self.old = os.environ.get(self.name)
        if self.value is None:
            os.environ.pop(self.name, None)
        else:
            os.environ[self.name] = self.value
        return self

    def __exit__(self, *exc):
        if self.old is None:
            os.environ.pop(self.name, None)
        else:
            os.environ[self.name] = self.old
        return False


# ---- A: dynamics resolution -------------------------------------------
pol = cfg.v37_dynamics(False, {})
check('policy default v33 windup off', pol['windup'] == 'off'
      and pol['policy_v33'] is True)
check('policy default escape policy_extreme',
      pol['escape'] == 'policy_extreme')
check('policy default IK gate 0.05/0.30',
      pol['ik_pe_max'] == 0.05 and pol['ik_ae_max'] == 0.30)
check('policy default q_step off', pol['q_step_rad'] == 0.0)
check('policy no expert extreme', pol['expert_extreme'] is False)

exp = cfg.v37_dynamics(True, {})
check('expert default windup v35', exp['windup'] == 'v35')
check('expert default escape v36', exp['escape'] == 'v36')
check('expert default IK gate v36',
      exp['ik_pe_max'] == cfg.V36_IK_PE_MAX
      and exp['ik_ae_max'] == cfg.V36_IK_AE_MAX)
check('expert default q_step v36',
      exp['q_step_rad'] == cfg.V36_Q_STEP_RAD)
check('expert extreme default on', exp['expert_extreme'] is True)

pol36 = cfg.v37_dynamics(False, {'EPR_V37_POLICY_V33': '0'})
check('policy_v33=0 restores v36 policy dynamics',
      pol36['windup'] == 'v36' and pol36['escape'] == 'v36'
      and pol36['ik_pe_max'] == cfg.V36_IK_PE_MAX
      and pol36['q_step_rad'] == cfg.V36_Q_STEP_RAD
      and pol36['policy_v33'] is False)
check('policy extreme escape can be disabled',
      cfg.v37_dynamics(False, {'EPR_V37_POLICY_EXTREME_ESCAPE': '0'})
      ['escape'] == 'off')
check('expert windup v36 ablation',
      cfg.v37_dynamics(True, {'EPR_V37_EXPERT_WINDUP': 'v36'})
      ['windup'] == 'v36')
check('expert windup off ablation',
      cfg.v37_dynamics(True, {'EPR_V37_EXPERT_WINDUP': 'off'})
      ['windup'] == 'off')
check('expert windup invalid falls back v35',
      cfg.v37_dynamics(True, {'EPR_V37_EXPERT_WINDUP': 'bogus'})
      ['windup'] == 'v35')
check('expert extreme can be disabled',
      cfg.v37_dynamics(True, {'EPR_V37_EXPERT_EXTREME': '0'})
      ['expert_extreme'] is False)
# full-v36 recipe (111号): all four switches together
full36_exp = cfg.v37_dynamics(True, {
    'EPR_V37_POLICY_V33': '0', 'EPR_V37_EXPERT_WINDUP': 'v36',
    'EPR_V37_EXPERT_EXTREME': '0'})
check('full v36 recipe expert side',
      full36_exp['windup'] == 'v36'
      and full36_exp['expert_extreme'] is False
      and full36_exp['escape'] == 'v36')

# legacy switches: expert steps + policy_v33=0 policy steps
check('legacy EPR_V35_ANTI_WINDUP=0 master off (expert)',
      cfg.v37_dynamics(True, {'EPR_V35_ANTI_WINDUP': '0'})
      ['windup'] == 'off')
check('legacy EPR_V36_ANTI_WINDUP=0 downgrades expert v36->v35',
      cfg.v37_dynamics(True, {'EPR_V37_EXPERT_WINDUP': 'v36',
                              'EPR_V36_ANTI_WINDUP': '0'})
      ['windup'] == 'v35')
check('legacy windup ablations on v36 policy steps',
      cfg.v37_dynamics(False, {'EPR_V37_POLICY_V33': '0',
                               'EPR_V36_ANTI_WINDUP': '0'})
      ['windup'] == 'v35'
      and cfg.v37_dynamics(False, {'EPR_V37_POLICY_V33': '0',
                                   'EPR_V35_ANTI_WINDUP': '0'})
      ['windup'] == 'off')
check('legacy escape ablations on expert steps',
      cfg.v37_dynamics(True, {'EPR_V36_SHIELD_ESCAPE': '0'})
      ['escape'] == 'v35'
      and cfg.v37_dynamics(True, {'EPR_V35_SHIELD_ESCAPE': '0'})
      ['escape'] == 'off')
check('legacy EPR_V35_SHIELD_ESCAPE=0 kills policy extreme too',
      cfg.v37_dynamics(False, {'EPR_V35_SHIELD_ESCAPE': '0'})
      ['escape'] == 'off')
check('legacy IK gate / q_step on expert steps',
      cfg.v37_dynamics(True, {'EPR_V36_IK_GATE': '0'})
      ['ik_pe_max'] == 0.05
      and cfg.v37_dynamics(True, {'EPR_V36_Q_STEP_RAD': '0'})
      ['q_step_rad'] == 0.0
      and cfg.v37_dynamics(True, {'EPR_V36_Q_STEP_RAD': '0.2'})
      ['q_step_rad'] == 0.2)
check('legacy dynamics switches ignored on v33 policy steps',
      cfg.v37_dynamics(False, {'EPR_V36_IK_GATE': '1',
                               'EPR_V36_Q_STEP_RAD': '0.2'})
      ['q_step_rad'] == 0.0)

# ---- B: escape decisions ----------------------------------------------
FC = 18.0  # box F_crush
check('policy extreme predicate 10x',
      cfg.v37_policy_extreme_escape(180.0, FC)
      and not cfg.v37_policy_extreme_escape(179.9, FC))
check('expert extreme predicate 2x / df25 / none-prev',
      cfg.v37_expert_extreme_escape(36.0, 0.0, FC)
      and cfg.v37_expert_extreme_escape(30.0, 5.0, FC)
      and not cfg.v37_expert_extreme_escape(30.0, 6.0, FC)
      and not cfg.v37_expert_extreme_escape(30.0, None, FC)
      and not cfg.v37_expert_extreme_escape(35.9, 35.0, FC))

dec = cfg.v37_escape_decision
check('policy step: crush level alone never latches',
      dec(pol, 2, 100.0, 0.0, FC, 9) == ('none', 'none'))
check('policy step: >=10x latches policy_extreme',
      dec(pol, 2, 180.0, 0.0, FC, 0) == ('escape', 'policy_extreme'))
check('policy step: extreme latch ignores shield level',
      dec(pol, 0, 500.0, 0.0, FC, 0) == ('escape', 'policy_extreme'))
pol_off = cfg.v37_dynamics(False, {'EPR_V37_POLICY_EXTREME_ESCAPE': '0'})
check('policy step: extreme disabled never latches',
      dec(pol_off, 2, 10000.0, 0.0, FC, 9) == ('none', 'none'))
check('expert step: df>=25 latches expert_extreme pre-spike',
      dec(exp, 0, 30.0, 5.0, FC, 0) == ('escape', 'expert_extreme'))
check('expert step: fmax>=2x latches expert_extreme',
      dec(exp, 2, 36.0, 35.0, FC, 0) == ('escape', 'expert_extreme'))
check('expert step: sustained crush still v36 decision',
      dec(exp, 2, 16.0, 15.0, FC, 3) == ('escape', 'v36'))
check('expert step: brief crush holds, no extreme',
      dec(exp, 2, 16.0, 15.0, FC, 1) == ('hold', 'none'))
exp_noext = cfg.v37_dynamics(True, {'EPR_V37_EXPERT_EXTREME': '0'})
check('expert extreme off: 2x brief crush only holds',
      dec(exp_noext, 2, 36.0, 35.0, FC, 1) == ('hold', 'none'))
exp_v35esc = cfg.v37_dynamics(True, {'EPR_V36_SHIELD_ESCAPE': '0'})
check('expert v35 escape: immediate latch, reason v35',
      dec(exp_v35esc, 2, 20.0, 19.0, FC, 0) == ('escape', 'v35'))
exp_off = cfg.v37_dynamics(True, {'EPR_V35_SHIELD_ESCAPE': '0'})
check('expert escape off: extreme layer still latches',
      dec(exp_off, 2, 40.0, 39.0, FC, 0)
      == ('escape', 'expert_extreme')
      and dec(exp_off, 2, 20.0, 19.0, FC, 0) == ('none', 'none'))
check('v36 policy step: sustained crush escape, brief hold',
      dec(pol36, 2, 16.0, 15.0, FC, 3) == ('escape', 'v36')
      and dec(pol36, 2, 16.0, 15.0, FC, 1) == ('hold', 'none'))

# ---- C: obs clip -------------------------------------------------------
check('obs clip default 0 (no clip)', obs_clip_limit({}) == 0.0)
check('obs clip positive honoured',
      obs_clip_limit({'EPR_V37_OBS_CLIP': '8'}) == 8.0
      and obs_clip_limit({'EPR_V37_OBS_CLIP': '3.5'}) == 3.5)
check('obs clip negative/bogus = no clip',
      obs_clip_limit({'EPR_V37_OBS_CLIP': '-2'}) == 0.0
      and obs_clip_limit({'EPR_V37_OBS_CLIP': 'bogus'}) == 0.0)
ag = PPOAgent(obs_dim=4, act_dim=2, hidden=8, critic_obs_dim=4, seed=0)
ag.obs_mean = np.zeros(4)
ag.obs_std = np.full(4, 1e-3)
ag.cobs_mean = np.zeros(4)
ag.cobs_std = np.full(4, 1e-3)
with EnvVar('EPR_V37_OBS_CLIP', None):
    check('norm actor unclipped by default (training distribution)',
          np.allclose(ag._norm_actor(np.full(4, 0.5)), 500.0))
    check('norm critic unclipped by default',
          np.allclose(ag._norm_critic(np.full(4, -0.5)), -500.0))
with EnvVar('EPR_V37_OBS_CLIP', '8'):
    check('norm clip=8 restores v34 behaviour',
          np.allclose(ag._norm_actor(np.full(4, 0.5)), 8.0)
          and np.allclose(ag._norm_critic(np.full(4, -0.5)), -8.0))
with EnvVar('EPR_V37_OBS_CLIP', '2'):
    check('norm clip=2 honoured',
          np.allclose(ag._norm_actor(np.full(4, 0.5)), 2.0))

# ---- D: usable caliber + summary + EPR snapshot -----------------------
rows = [
    {'skill': 'grasp', 'steps': 0, 'placed_success': False,
     'force_success': False, 'peak_force': 0.0, 'held_ever': False,
     'raw_fmin_max': 0.0, 'raw_fmax_max': 0.0,
     'guard_triggers': {}},
    {'skill': 'grasp', 'steps': 100, 'placed_success': True,
     'force_success': True, 'peak_force': 10.0, 'held_ever': True,
     'raw_fmin_max': 6.0, 'raw_fmax_max': 10.0,
     'guard_triggers': {'v37_policy_extreme_triggers':
                        {'right': 1, 'left': 0}}},
    {'skill': 'grasp', 'steps': 100, 'placed_success': True,
     'force_success': False, 'peak_force': 50.0, 'held_ever': False,
     'raw_fmin_max': 3.0, 'raw_fmax_max': 50.0,
     'guard_triggers': {}},
    {'skill': 'grasp', 'steps': 100, 'placed_success': False,
     'force_success': False, 'peak_force': 5.0, 'held_ever': False,
     'raw_fmin_max': 1.0, 'raw_fmax_max': 5.0,
     'guard_triggers': {}},
]
u = cfg.usable_rates(rows)
check('usable counts: steps=0 is preroll fail',
      u['usable_episodes'] == 3 and u['preroll_fail_count'] == 1)
check('usable rates exclude preroll fail',
      abs(u['usable_placed_rate'] - 2.0 / 3.0) < 1e-4
      and abs(u['usable_force_rate'] - 1.0 / 3.0) < 1e-4)
u0 = cfg.usable_rates([dict(rows[0])])
check('usable rates None when none usable (not fake 0)',
      u0['usable_placed_rate'] is None
      and u0['usable_force_rate'] is None
      and u0['preroll_fail_count'] == 1)
check('usable rates empty rows',
      cfg.usable_rates([])['usable_episodes'] == 0)
ss = summarize_single(rows)
check('summary dual caliber unchanged (all episodes)',
      ss['placed_success_rate'] == 0.5
      and ss['force_success_rate'] == 0.25)
check('summary usable caliber fields',
      ss['usable_episodes'] == 3 and ss['preroll_fail_count'] == 1
      and abs(ss['usable_placed_rate'] - 2.0 / 3.0) < 1e-4)
check('summary held/raw aggregates',
      ss['held_ever_count'] == 1 and ss['raw_fmin_max'] == 6.0
      and ss['raw_fmax_max'] == 50.0)
check('summary v37 guard totals',
      ss['guard_triggers_total']['v37_policy_extreme_triggers']
      ['right'] == 1
      and ss['guard_triggers_total']['v37_expert_extreme_triggers']
      ['left'] == 0)
check('epr snapshot keeps only EPR_*, sorted',
      cfg.epr_env_snapshot({'EPR_B': '2', 'PATH': 'x',
                            'EPR_A': '1'})
      == {'EPR_A': '1', 'EPR_B': '2'})

# ---- E: run_episode telemetry (stub env) ------------------------------
class StubAgent:
    def act(self, obs, deterministic=True, rng=None):
        return np.zeros(14), 0.0, 0.0


class StubSkillEnv:
    """grasp episode: pinch force without ever held, done at 3."""

    def __init__(self, preroll_ok=True):
        self.preroll_ok = preroll_ok
        self.done = False
        self.n = 0
        self.env = types.SimpleNamespace(forces={
            'right': np.array([4.0, 7.0]),
            'left': np.array([0.0, 1.0])})

    def reset(self, seed=None):
        self.n = 0
        self.done = not self.preroll_ok
        info = {'preroll_ok': self.preroll_ok,
                'preroll_peak_force': 12.5,
                'preroll_fail_reason': (None if self.preroll_ok
                                        else 'empty_handed_at_lift')}
        return np.zeros(254), info

    def step(self, action):
        self.n += 1
        self.env.forces['right'] = np.array(
            [4.0 + self.n, 7.0 + 2 * self.n])
        self.done = self.n >= 3
        return np.zeros(254), 0.0, self.done, {
            'placed_success': False, 'force_success': False,
            'peak_force': 13.0, 'fail': 'timeout'}

    def _state(self):
        return {'held': False, 'cur_fmin': 0.0, 'held_name': None,
                'target_name': 'box_a', 'latched_held_name': None,
                'guard_triggers': {}}


row = run_episode(StubSkillEnv(), StubAgent(), 'grasp', 950000)
check('run_episode usable + preroll fields',
      row['steps'] == 3 and row['usable'] is True
      and row['preroll_ok'] is True
      and row['preroll_peak_force'] == 12.5)
check('run_episode raw forces recorded without held',
      row['held_ever'] is False and row['fmin_max'] == 0.0
      and row['raw_fmin_max'] == 7.0 and row['raw_fmax_max'] == 13.0)
row_pf = run_episode(StubSkillEnv(preroll_ok=False), StubAgent(),
                     'lift_carry', 950001)
check('run_episode preroll fail: steps=0, not usable, reason kept',
      row_pf['steps'] == 0 and row_pf['usable'] is False
      and row_pf['preroll_ok'] is False
      and row_pf['preroll_fail_reason'] == 'empty_handed_at_lift')

# ---- F: env wiring (source) + scoring calibers ------------------------
here = os.path.dirname(os.path.abspath(__file__))
env_src = open(os.path.join(here, 'clutter_env.py'),
               encoding='utf-8').read()
for token in ('EPR_V37_POLICY_V33', 'EPR_V37_EXPERT_WINDUP',
              'EPR_V37_EXPERT_EXTREME', '_v37_dynamics',
              '_v37_escape_decision', '_v37_prev_fmax',
              'v37_expert_extreme_triggers',
              'v37_policy_extreme_triggers',
              'EPR_V35_ANTI_WINDUP', 'EPR_V36_ANTI_WINDUP',
              'EPR_V35_SHIELD_ESCAPE', 'EPR_V36_SHIELD_ESCAPE',
              'EPR_V36_IK_GATE', 'EPR_V36_Q_STEP_RAD'):
    check('env wiring %s' % token, token in env_src)
ppo_src = open(os.path.join(here, 'ppo_numpy.py'),
               encoding='utf-8').read()
check('ppo wiring EPR_V37_OBS_CLIP', 'EPR_V37_OBS_CLIP' in ppo_src)
eval_src = open(os.path.join(here, 'eval_single_skill.py'),
                encoding='utf-8').read()
for token in ('epr_env', 'usable_placed_rate', 'preroll_fail_count',
              'raw_fmin_max', 'raw_fmax_max', 'v37_dynamics'):
    check('eval_single wiring %s' % token, token in eval_src)
check('force limit unchanged', cfg.FORCE_LIMIT_N == 18.0)
check('placed predicate unchanged',
      cfg.skill_placed_success('grasp',
                               {'grasped': True, 'held': True})
      and not cfg.skill_placed_success('grasp',
                                       {'grasped': True,
                                        'held': False}))
check('dual rates unchanged',
      cfg.dual_rates(rows)['placed_success_rate'] == 0.5)

# ---- G: vendored byte-identity ----------------------------------------
root = os.path.dirname(os.path.dirname(here))
for name in ('skill_cfg.py', 'skill_selector.py'):
    dev = open(os.path.join(here, name), encoding='utf-8').read()
    vend = open(os.path.join(root, 'competition_submission', 'src',
                             name), encoding='utf-8').read()
    check('vendored %s v37' % name,
          vend.split('\n', 4)[4] == dev)

print('\n%d v37 checks passed' % passed)
