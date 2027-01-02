# -*- coding: utf-8 -*-
"""v34 synthetic checks: chained-integration fixes (102号).

A grasp obs mask, B selector expert exits/cap/mask wiring, C obs-norm
std floor + clip, D adopt residual-counter clearing, E eval_chained
summary fields. No simulator: motrixsim stubbed for clutter_expert.
"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.modules.setdefault('motrixsim', types.ModuleType('motrixsim'))

import numpy as np

import skill_cfg as cfg
from skill_selector import SkillSelector
from ppo_numpy import PPOAgent
from eval_chained import summarize_chained

passed = 0


def check(name, cond):
    global passed
    assert cond, 'FAIL: %s' % name
    passed += 1
    print('ok -', name)


class EnvVar:
    """Set/unset one env var for a block, restoring the old value."""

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


# ---- A: GRASP_OBS_MASK / mask_grasp_obs ---------------------------------
check('mask zero dims right candidate',
      cfg.GRASP_OBS_MASK['zero_dims'][:10] == tuple(range(216, 226)))
check('mask zero dims left candidate',
      cfg.GRASP_OBS_MASK['zero_dims'][10:] == tuple(range(244, 254)))
check('mask set dims wrist count',
      cfg.GRASP_OBS_MASK['set_dims'] == {54: 0.25, 56: 0.25})
obs = np.ones(254)
masked = cfg.mask_grasp_obs(obs)
check('candidate dims zeroed',
      masked[216:226].sum() == 0.0 and masked[244:254].sum() == 0.0)
check('wrist count dims 0.25', masked[54] == 0.25 and masked[56] == 0.25)
check('wrist dmin dims untouched', masked[55] == 1.0 and masked[57] == 1.0)
check('other dims untouched', masked[0] == 1.0 and masked[100] == 1.0
      and masked[215] == 1.0 and masked[243] == 1.0)
check('input not mutated', obs[216] == 1.0 and obs[54] == 1.0)
batch = cfg.mask_grasp_obs(np.ones((3, 254)))
check('batch mask', batch.shape == (3, 254)
      and batch[:, 216:226].sum() == 0.0 and (batch[:, 54] == 0.25).all())
check('short obs no crash', cfg.mask_grasp_obs(np.ones(10)).shape == (10,))


# ---- B: selector wiring ---------------------------------------------------
class FakeAgent:
    def __init__(self):
        self.obs_seen = []

    def act(self, obs, deterministic=True, rng=None):
        self.obs_seen.append(np.asarray(obs, dtype=float).copy())
        return np.zeros(14), 0.0, 0.0


def make_agents():
    return {s: FakeAgent() for s in ('grasp', 'lift_carry', 'place')}


def base_state(**kw):
    st = {'up_z': 1.0, 'cos_front': 1.0, 'sin_front': 0.0, 'psi': 0.0,
          'held': False, 'held_side': None, 'held_name': None,
          'cur_grasped': False, 'cur_lifted': False, 'cur_dropped': False,
          'cur_force': 0.0, 'cur_f_crush': 60.0, 'placed_count': 0,
          'peak_force': 0.0, 'carry_ready': False}
    st.update(kw)
    return st


# grasp obs masked by default
agents = make_agents()
sel = SkillSelector(agents, expert_action=lambda o: np.ones(14),
                    n_boxes=4, seed=0)
with EnvVar('EPR_V34_GRASP_OBS_MASK', None):
    sel.step(np.ones(254), base_state())
seen = agents['grasp'].obs_seen[-1]
check('selector grasp obs candidate zeroed',
      seen[216:226].sum() == 0.0 and seen[244:254].sum() == 0.0)
check('selector grasp obs wrist count 0.25',
      seen[54] == 0.25 and seen[56] == 0.25)

# mask off via env
agents = make_agents()
sel = SkillSelector(agents, expert_action=lambda o: np.ones(14),
                    n_boxes=4, seed=0)
with EnvVar('EPR_V34_GRASP_OBS_MASK', '0'):
    sel.step(np.ones(254), base_state())
seen = agents['grasp'].obs_seen[-1]
check('mask env=0 preserves candidate/wrist',
      seen[216] == 1.0 and seen[54] == 1.0)

# lift_carry obs NOT masked (its pre-roll already sees 2 boxes/arm)
agents = make_agents()
sel = SkillSelector(agents, expert_action=lambda o: np.ones(14),
                    n_boxes=4, seed=0)
sel._enter('lift_carry', 'test', base_state())
with EnvVar('EPR_V34_GRASP_OBS_MASK', None):
    sel.step(np.ones(254), base_state(held=True, cur_grasped=True))
seen = agents['lift_carry'].obs_seen[-1]
check('lift_carry obs unmasked', seen[216] == 1.0 and seen[54] == 1.0)

# expert horizon: 3 steps of expert action, 4th aborts the box
calls = {'n': 0}


def expert_ones(o):
    calls['n'] += 1
    return np.ones(14)


sel = SkillSelector(make_agents(), expert_action=expert_ones, n_boxes=4,
                    expert_max_steps=3, seed=0)
sel._enter('expert', 'test', base_state())
events = []
for _ in range(4):
    _a, info = sel.step(np.zeros(254), base_state())
    events.append(info.get('event'))
check('expert horizon calls capped', calls['n'] == 3)
check('expert horizon aborts box', sel.box == 1 and sel.boxes_aborted == 1
      and events[-1] == 'expert_timeout')
check('expert default horizon 2500',
      SkillSelector(make_agents(), seed=0).expert_max_steps == 2500)

# expert_status both done -> abort without calling expert action
calls['n'] = 0
sel = SkillSelector(
    make_agents(), expert_action=expert_ones, n_boxes=4, seed=0,
    expert_status=lambda: {'right': ('done', None), 'left': ('done', None)})
sel._enter('expert', 'test', base_state())
_a, info = sel.step(np.zeros(254), base_state())
check('expert both-done aborts', sel.box == 1 and sel.boxes_aborted == 1
      and info.get('event') == 'expert_done_abort' and calls['n'] == 0)

# expert_status both failed -> abort
sel = SkillSelector(
    make_agents(), expert_action=expert_ones, n_boxes=4, seed=0,
    expert_status=lambda: {'right': ('select', 'no_target'),
                           'left': ('done', None)})
sel._enter('expert', 'test', base_state())
sel.step(np.zeros(254), base_state())
check('expert failed+done aborts', sel.box == 1 and sel.boxes_aborted == 1)

# expert_status one arm still working -> expert keeps acting
calls['n'] = 0
sel = SkillSelector(
    make_agents(), expert_action=expert_ones, n_boxes=4, seed=0,
    expert_status=lambda: {'right': ('done', None), 'left': ('carry', None)})
sel._enter('expert', 'test', base_state())
sel.step(np.zeros(254), base_state())
check('expert one arm working continues',
      sel.box == 0 and sel.skill == 'expert' and calls['n'] == 1)

# expert placed still credits expert (placed check beats status exit)
sel = SkillSelector(
    make_agents(), expert_action=expert_ones, n_boxes=4, seed=0,
    expert_status=lambda: {'right': ('done', None), 'left': ('done', None)})
sel.step(np.zeros(254), base_state())          # capture baselines (grasp)
sel._enter('expert', 'test', base_state())
_a, info = sel.step(np.zeros(254), base_state(placed_count=1))
check('expert placed credits expert',
      sel.boxes_expert == 1 and sel.boxes_aborted == 0
      and info.get('event') == 'expert_placed')

# per-box budget binds expert (was exempt: stuck fallback ate reserve)
sel = SkillSelector(make_agents(), expert_action=expert_ones, n_boxes=2,
                    total_step_budget=9000, min_steps_per_box=600, seed=0)
sel._enter('expert', 'test', base_state())
sel.total_steps = 8400   # reserve for box 2 is 600; next step overruns
_a, info = sel.step(np.zeros(254), base_state())
check('box budget aborts expert', sel.box == 1 and sel.boxes_aborted == 1
      and info.get('event') == 'box_budget_exhausted')

# v35 supersedes the v34 expert-cap default: pos cap OFF by default
# (anti-windup + rot cap bound the expert; cap 0.5 starved phase
# timeouts, 105号 C), rotation norm capped 0.35, EPR_V34/V35 env
# still sets an explicit pos cap.
sel = SkillSelector(make_agents(), expert_action=lambda o: np.ones(14),
                    n_boxes=4, seed=0)
sel._enter('expert', 'test', base_state())
with EnvVar('EPR_V34_EXPERT_CAP', None), EnvVar('EPR_V35_EXPERT_CAP', None):
    act, _info = sel.step(np.zeros(254), base_state())
check('expert pos cap off default (v35)',
      abs(np.linalg.norm(act[0:3]) - np.sqrt(3.0)) < 1e-9)
check('expert rot cap 0.35 default (v35)',
      abs(np.linalg.norm(act[3:6]) - 0.35) < 1e-9)
check('expert cap gripper untouched', act[6] == 1.0 and act[13] == 1.0)
with EnvVar('EPR_V34_EXPERT_CAP', '0.5'):
    act, _info = sel.step(np.zeros(254), base_state())
check('expert cap env=0.5 honoured',
      abs(np.linalg.norm(act[0:3]) - 0.5) < 1e-9)


# ---- C: obs-norm std floor + clip -----------------------------------------
ag = PPOAgent(obs_dim=4, act_dim=2, hidden=8, critic_obs_dim=4, seed=0)
with EnvVar('EPR_V34_OBS_STD_FLOOR', None):
    ag.set_obs_norm(np.ones((10, 4)), cobs=np.ones((10, 4)))
check('std floor 0.05 actor', np.allclose(ag.obs_std, 0.05))
check('std floor 0.05 critic', np.allclose(ag.cobs_std, 0.05))
with EnvVar('EPR_V34_OBS_STD_FLOOR', '0.2'):
    ag.set_obs_norm(np.ones((10, 4)))
check('std floor env override', np.allclose(ag.obs_std, 0.2))
with EnvVar('EPR_V34_OBS_STD_FLOOR', '0'):
    ag.set_obs_norm(np.ones((10, 4)))
check('std floor env=0 restores 1e-3', np.allclose(ag.obs_std, 1e-3))
# varying dims keep their real std above the floor
with EnvVar('EPR_V34_OBS_STD_FLOOR', None):
    ag.set_obs_norm(np.array([[0.0, 1.0, 2.0, 3.0], [2.0, 1.0, 2.0, 3.0]]))
check('real std preserved', abs(ag.obs_std[0] - 1.0) < 1e-9
      and ag.obs_std[1] == 0.05)
# clip: legacy ckpt std 1e-3, OOD value 0.5 -> 500 sigma unclipped
ag.obs_mean = np.zeros(4)
ag.obs_std = np.full(4, 1e-3)
ag.cobs_mean = np.zeros(4)
ag.cobs_std = np.full(4, 1e-3)
# v37: clip is opt-in (EPR_V37_OBS_CLIP=8 restores v34 +-8 sigma;
# default 0 = no clip, see test_v37)
with EnvVar('EPR_V37_OBS_CLIP', '8'):
    check('norm actor clip +8',
          np.allclose(ag._norm_actor(np.full(4, 0.5)), 8.0))
    check('norm actor clip -8',
          np.allclose(ag._norm_actor(np.full(4, -0.5)), -8.0))
    check('norm critic clip +-8',
          np.allclose(ag._norm_critic(np.array([0.5, -0.5, 0.0, 0.0])),
                      [8.0, -8.0, 0.0, 0.0]))
check('norm in-range unchanged',
      abs(ag._norm_actor(np.array([0.002, 0, 0, 0]))[0] - 2.0) < 1e-9)


# ---- D: adopt clears residual counters, sets cmd_grasp --------------------
from clutter_expert import ClutterExpert, _ArmExpert


class FakeEnv:
    def __init__(self, held_by):
        self.held_by = held_by
        self.placed = {'box_done'}
        self.slot_of = {
            'box_held': {'name': 'pad_r0', 'xy': np.array([1.0, 2.6]),
                         'z': 0.8, 'r': 0.045, 'arm': 'right'},
            'box_done': {'name': 'pad_l0', 'xy': np.array([0.8, 2.6]),
                         'z': 0.8, 'r': 0.045, 'arm': 'left'},
        }
        self.kind = {'box_held': 'box', 'box_done': 'box'}
        self.gt = {'box_held': (np.array([1.1, 2.7, 0.9]), np.eye(3))}
        self.obj_map = []
        self.tcp = {'right': np.array([1.1, 2.7, 0.95]),
                    'left': np.array([0.8, 2.5, 0.95])}
        self.tgt_R = {'right': np.eye(3), 'left': np.eye(3)}
        self.grip_q = {'right': 0.85, 'left': 0.0}
        self.bin_center = np.array([1.0, 2.7])
        self.floor_top = 0.75
        self.curriculum = 1
        self.pads_by_arm = {'right': [self.slot_of['box_held']],
                            'left': [self.slot_of['box_done']]}
        self.ix0, self.ix1, self.iy0, self.iy1 = 0.9, 1.1, 2.55, 2.85
        self.obj_half_h = {'box': 0.03}
        self.grasp_z_off = {'box': 0.005}
        self.pinch_ahead = 0.02
        self.ik = types.SimpleNamespace(
            arm={s: {'B_l': np.eye(3)} for s in ('right', 'left')})


env = FakeEnv({'right': {'box_held'}, 'left': set()})
expert = ClutterExpert.__new__(ClutterExpert)
expert.arms = {s: _ArmExpert.__new__(_ArmExpert) for s in ('right', 'left')}
for s, arm in expert.arms.items():
    arm.env, arm.side, arm.allow_abnormal = env, s, True
    arm.reset()
expert.arms['right'].peer = expert.arms['left']
expert.arms['left'].peer = expert.arms['right']
# poison residual counters as a previous box/episode would leave them
for arm in expert.arms.values():
    arm.skipped_slots = {'pad_r0', 'pad_l0'}
    arm.rescan_cycles = 3
    arm.fast_retry_cnt = 5
    arm.contact_retries = 2
    arm.place_retries = 2
    arm.skips_used = 4
    arm.cmd_grasp = 0.99
phases = expert.adopt(env, {'held_name': 'box_held', 'held_side': 'right',
                            'skill': 'lift_carry'})
for s, arm in expert.arms.items():
    check('adopt clears residual counters %s' % s,
          arm.skipped_slots == set() and arm.rescan_cycles == 0
          and arm.fast_retry_cnt == 0 and arm.contact_retries == 0
          and arm.place_retries == 0 and arm.skips_used == 0)
rarm = expert.arms['right']
check('adopt held cmd_grasp == cmd',
      rarm.cmd > 0.4 and rarm.cmd_grasp == rarm.cmd)
check('adopt empty cmd_grasp 0', expert.arms['left'].cmd_grasp == 0.0)
check('adopt held still lift', phases['right'] == 'lift')


# ---- E: eval_chained summary fields ---------------------------------------
def row(**kw):
    r = {'eval_mode': 'selector_chained', 'placed_success': 0,
         'force_success': 0, 'model_only_force_success': 0,
         'placed_count': 1, 'active_count': 4, 'peak_force': 10.0,
         'peak_step': 5, 'first_frame_force': 0.0, 'boxes_by_model': 1,
         'boxes_by_expert': 1, 'boxes_aborted': 1, 'boxes_force_failed': 2,
         'expert_fallbacks': 1, 'steps': 9000, 'fail': 'timeout'}
    r.update(kw)
    return r


summ = summarize_chained([row(), row(boxes_by_model=4, boxes_by_expert=0,
                                     boxes_aborted=0, placed_count=4,
                                     boxes_force_failed=0)])
check('summary boxes_force_failed_total',
      summ['boxes_force_failed_total'] == 2)
check('summary unresolved_boxes', summ['unresolved_boxes'] == 1)
check('summary boxes_by_model_total kept',
      summ['boxes_by_model_total'] == 5)
here = os.path.dirname(os.path.abspath(__file__))
esrc = open(os.path.join(here, 'eval_chained.py'), encoding='utf-8').read()
for token in ('expert_status', 'fallback_status', 'policy_pos_cap',
              'expert_cap', 'shield', 'clamp', 'agents_loaded',
              'boxes_force_failed_total', 'unresolved_boxes',
              'EPR_V34_EXPERT_CAP', 'EPR_V34_GRASP_OBS_MASK'):
    check('eval_chained wiring ' + token, token in esrc)

# vendored copies carry the v34 code too
root = os.path.dirname(os.path.dirname(here))
for f, token in (('skill_cfg.py', 'mask_grasp_obs'),
                 ('skill_selector.py', 'expert_max_steps')):
    vsrc = open(os.path.join(root, 'competition_submission', 'src', f),
                encoding='utf-8').read()
    check('vendored %s v34' % f, token in vsrc)

print('test_v34 %d passed' % passed)
