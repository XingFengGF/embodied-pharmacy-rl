# -*- coding: utf-8 -*-
"""v36 synthetic checks: dynamics-drift + chained breakpoints (108号).

A lead limits / contact tiers, B escape decision + retreat step,
C per-skill rot cap, D q step limit / IK gate / lead gate / stall /
arrival, E selector placed confirm + force accounting, F prev_action
reset + seam cap/disable/stall, G target latch telemetry (selector)
+ skill_env latch (stub env), H expert servo lead/stall/arrival,
I eval aggregates, J env wiring (source), K vendored byte-identity.
No simulator: motrixsim stubbed.
"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.modules.setdefault('motrixsim', types.ModuleType('motrixsim'))

import numpy as np

import skill_cfg as cfg
from skill_selector import SkillSelector
from eval_chained import summarize_chained
from eval_single_skill import summarize_single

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


# ---- A: contact-graded lead limits ---------------------------------------
check('tier free/light/firm/over',
      [cfg.contact_tier(f) for f in (0.5, 5, 12, 20)] == [0, 1, 2, 3])
check('tier crush frac', cfg.contact_tier(15, f_crush=18) == 3
      and cfg.contact_tier(15, f_crush=30) == 2)
check('model free lead >= v35 effective 27.5mm',
      cfg.lead_limits(0)[0] >= 0.0275)
check('model contact lead squeezed',
      cfg.lead_limits(5)[0] == 0.016
      and cfg.lead_limits(12)[0] == 0.010
      and cfg.lead_limits(30)[0] == 0.005)
check('expert lead tighter every tier',
      all(cfg.lead_limits(f, expert=True)[0]
          < cfg.lead_limits(f)[0] for f in (0, 5, 12, 30)))
check('lead scale sweep', cfg.lead_limits(5, scale=0.5)[0] == 0.008)
# post-integration clamp bounds the lead itself, not lead+increment
pos, R, clamped = cfg.clamp_target_pose(
    [0.10, 0, 0], [0, 0, 0], np.eye(3), np.eye(3),
    pos_lim=cfg.lead_limits(30)[0], rot_lim=cfg.lead_limits(30)[1])
check('over-force lead clamped to 5mm',
      clamped and abs(np.linalg.norm(pos) - 0.005) < 1e-12)

# ---- B: escape decision + retreat -----------------------------------------
check('escape none below crush level',
      cfg.escape_decision(1, 50, 18, 9) == 'none')
check('escape hold predictive pinch rise',
      cfg.escape_decision(2, 10, 18, 1) == 'hold')
check('escape hold brief crush',
      cfg.escape_decision(2, 16, 18, 2) == 'hold')
check('escape sustained crush',
      cfg.escape_decision(2, 16, 18, 3) == 'escape')
check('escape extreme immediate',
      cfg.escape_decision(2, 46, 18, 1) == 'escape')
pos, R, moved = cfg.shield_escape_step_v36(
    [0.020, 0, 0], [0, 0, 0], np.eye(3), np.eye(3))
check('escape retreat capped 3mm/step',
      abs(moved - 0.003) < 1e-12 and abs(pos[0] - 0.017) < 1e-12)
pos, R, moved = cfg.shield_escape_step_v36(
    [0.003, 0, 0], [0, 0, 0], np.eye(3), np.eye(3))
check('escape lead floor: pinch force not wrist',
      moved == 0.0 and pos[0] == 0.003)
pos, R, moved = cfg.shield_escape_step_v36(
    [0.0, 0.020, 0], [0, 0, 0], np.eye(3), np.eye(3))
check('escape retreats along -lead', pos[1] < 0.020 and pos[0] == 0.0)

# ---- C: per-skill rot cap --------------------------------------------------
check('rot cap defaults grasp off/lift 0.6/place+expert 0.35',
      [cfg.rot_cap_for_skill(s, {}) for s in
       ('grasp', 'lift_carry', 'place', 'expert')]
      == [0.0, 0.60, 0.35, 0.35])
check('rot cap v35 explicit overrides all',
      cfg.rot_cap_for_skill('grasp', {'EPR_V35_ROT_CAP': '0.35'}) == 0.35)
check('rot cap v36 per-skill wins',
      cfg.rot_cap_for_skill('grasp', {'EPR_V35_ROT_CAP': '0.35',
                                      'EPR_V36_ROT_CAP_GRASP': '0.2'})
      == 0.2)
a = cfg.cap_policy_action(np.ones(14), 0.5,
                          rot_cap=cfg.rot_cap_for_skill('grasp', {}))
check('grasp rot uncapped, pos still capped',
      abs(np.linalg.norm(a[3:6]) - np.sqrt(3)) < 1e-9
      and abs(np.linalg.norm(a[0:3]) - 0.5) < 1e-9)

# ---- D: q limit / IK gate / lead gate / stall / arrival -------------------
q, lim, mx = cfg.q_step_limit([1.0, 0.01, -0.5], [0, 0, 0])
check('q step limit clips flip', lim and mx == 1.0
      and np.allclose(q, [0.1, 0.01, -0.1]))
q, lim, mx = cfg.q_step_limit([0.05], [0.0])
check('q step normal untouched', not lim and q[0] == 0.05)
q, lim, mx = cfg.q_step_limit([1.0], [0.0], max_step=0)
check('q step ablation off', not lim and q[0] == 1.0)
check('ik gate tightened', cfg.ik_accept(0.01, 0.10)
      and not cfg.ik_accept(0.03, 0.10)
      and not cfg.ik_accept(0.01, 0.20))
check('lead gate removes pushing component',
      np.allclose(cfg.lead_gate_action([1, 0.5, 0], [0.02, 0, 0], 0.01),
                  [0, 0.5, 0]))
check('lead gate tangential untouched',
      np.allclose(cfg.lead_gate_action([0, 1, 0], [0.02, 0, 0], 0.01),
                  [0, 1, 0]))
check('lead gate inside limit untouched',
      np.allclose(cfg.lead_gate_action([1, 0, 0], [0.005, 0, 0], 0.01),
                  [1, 0, 0]))
s = 0
for _ in range(15):
    s = cfg.servo_stall_update(0.020, 0.020, True, s)
check('stall streak builds', s == 15)
check('stall resets on progress',
      cfg.servo_stall_update(0.015, 0.020, True, 10) == 0)
check('stall resets when not pushing',
      cfg.servo_stall_update(0.020, 0.020, False, 10) == 0)
check('arrival tgt fake blocked',
      cfg.arrival_err(0.005, 0.040) > 0.012)
check('arrival clean path near-unchanged',
      cfg.arrival_err(0.005, 0.015) == 0.005)

# ---- E/F/G: selector --------------------------------------------------------
class FakeAgent:
    def __init__(self, act=None):
        self.obs_seen = []
        self.act_vec = np.zeros(14) if act is None else act

    def act(self, obs, deterministic=True, rng=None):
        self.obs_seen.append(np.asarray(obs, dtype=float).copy())
        return self.act_vec.copy(), 0.0, 0.0


def make_agents(act=None):
    return {s: FakeAgent(act) for s in ('grasp', 'lift_carry', 'place')}


def base_state(**kw):
    st = {'up_z': 1.0, 'cos_front': 1.0, 'sin_front': 0.0, 'psi': 0.0,
          'held': False, 'held_side': None, 'held_name': None,
          'target_name': 'clutter_box_03',
          'cur_grasped': False, 'cur_lifted': False,
          'cur_dropped': False, 'cur_force': 0.0, 'cur_fmin': 0.0,
          'cur_f_crush': 18.0, 'placed_count': 0,
          'peak_force': 0.0, 'carry_ready': False,
          'prev_action': [0.0] * 14}
    st.update(kw)
    return st


# placed confirm: cur_force 45N at confirm instant no longer blocks
sel = SkillSelector(make_agents(), n_boxes=1, seed=0)
sel.step(np.zeros(254), base_state())
held45 = base_state(held=True, held_side='right',
                    held_name='clutter_box_03', cur_grasped=True,
                    cur_fmin=3.0, cur_force=45.0, peak_force=45.0)
sel.step(np.zeros(254), held45)
sel.step(np.zeros(254), held45)
check('grasp confirms on placed caliber despite 45N',
      sel.skill == 'lift_carry')
check('force failure still recorded separately',
      sel.force_failed and sel.box_force_failed)
check('force-confirm-blocked steps counted',
      sel.force_confirm_blocked_steps >= 1)
check('grasped identity latched',
      sel._grasped_box_name == 'clutter_box_03')
# target switch telemetry during lift
sel.step(np.zeros(254), base_state(
    held=True, held_name='clutter_box_03',
    target_name='clutter_box_01', cur_grasped=True, cur_fmin=3.0))
check('target switch 03->01 logged+counted', sel.target_switches == 1)
sel.step(np.zeros(254), base_state(
    held=True, held_name='clutter_box_03',
    target_name='clutter_box_01', cur_grasped=True, cur_fmin=3.0))
check('target switch once per skill entry', sel.target_switches == 1)
summ = sel.summary()
check('summary v36 telemetry',
      summ['skill_successes'].get('grasp') == 1
      and summ['target_switches'] == 1
      and summ['confirm_max'] >= 2)
# ablation: placed confirm off restores force-gated confirm
with EnvVar('EPR_V36_PLACED_CONFIRM', '0'):
    sel = SkillSelector(make_agents(), n_boxes=1, seed=0)
    sel.step(np.zeros(254), base_state())
    for _ in range(3):
        sel.step(np.zeros(254), held45)
    check('placed-confirm ablation: 45N blocks grasp',
          sel.skill == 'grasp')

# prev_action reset on grasp entry
agents = make_agents()
sel = SkillSelector(agents, n_boxes=1, seed=0)
obs = np.zeros(254)
obs[71:85] = [0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, -1]
sel.step(obs, base_state())
seen = agents['grasp'].obs_seen[-1]
check('grasp entry prev_action masked to 0',
      np.allclose(seen[71:85], 0.0) and sel.prev_act_resets == 1)
sel.step(obs, base_state())
seen = agents['grasp'].obs_seen[-1]
check('prev_action mask first step only',
      abs(seen[77] + 1.0) < 1e-9 and sel.prev_act_resets == 1)

# reset_observe: cap 150, timeout disables seam for box, gripper cmd 0
def seam_state(at=False, oa=None):
    return base_state(at_observe={'right': at, 'left': at},
                      observe_action=([0.4] * 14 if oa is None else oa),
                      observe_err_m={'right': 0.2, 'left': 0.2})


sel = SkillSelector(make_agents(), n_boxes=2, seed=0)
act, info = sel.step(np.zeros(254), seam_state())
check('seam entered', sel.skill == 'reset_observe')
for _ in range(160):
    act, info = sel.step(np.zeros(254), seam_state())
    if info['event'] == 'reset_observe_done':
        break
check('seam capped ~150 not 301', sel.reset_seam_steps <= 152
      and sel.reset_seam_timeouts == 1)
check('seam end gripper action 0', act[6] == 0.0 and act[13] == 0.0)
# next decide must NOT re-enter seam on same box
sel.step(np.zeros(254), seam_state())
check('seam disabled for box after timeout', sel.skill == 'grasp')
# stall exit: servo cmd decayed but at_observe false
sel = SkillSelector(make_agents(), n_boxes=1, seed=0)
sel.step(np.zeros(254), seam_state(oa=[0.4] * 14))
for _ in range(30):
    act, info = sel.step(np.zeros(254), seam_state(oa=[0.0] * 14))
    if info['event'] == 'reset_observe_done':
        break
check('seam stall exit', sel.reset_seam_timeouts == 1
      and sel.reset_seam_steps < 30)
# reached seam
sel = SkillSelector(make_agents(), n_boxes=1, seed=0)
sel.step(np.zeros(254), seam_state())
act, info = sel.step(np.zeros(254), seam_state(at=True))
check('seam reached counted', sel.reset_seam_reached == 1
      and info['event'] == 'reset_observe_done')

# ---- G2: skill_env latch with stub env --------------------------------------
import skill_env as se_mod


class StubEnv:
    pass


def stub_skill_env():
    obj = object.__new__(se_mod.SkillEnv)
    env = StubEnv()
    env.active = ['clutter_box_03', 'clutter_box_01']
    env.held = {'clutter_box_03'}
    env.held_by = {'right': {'clutter_box_03'},
                   'left': {'clutter_box_01'}}
    env.forces = {'right': np.array([6.0, 4.0]),
                  'left': np.array([30.0, 1.0])}
    env.kind = {n: 'box' for n in env.active}
    env.F_crush = {'box': 18.0}
    env.gt = {n: (np.array([1.0, 2.6, 0.8]), np.eye(3))
              for n in env.active}
    env.focus = {'right': 'clutter_box_01', 'left': 'clutter_box_01'}
    env.placed = set()
    env.ever_grasped = set()
    env.ever_lifted = set()
    env.z0 = {n: 0.8 for n in env.active}
    env.slot_of = {}
    env.half_h = {}
    env.obj_half_h = {'box': 0.025}
    env.tcp = {s: np.zeros(3) for s in ('right', 'left')}
    env.Rtcp = {s: np.eye(3) for s in ('right', 'left')}
    env.tgt_pos = {s: np.zeros(3) for s in ('right', 'left')}
    env.tgt_R = {s: np.eye(3) for s in ('right', 'left')}
    env.tcp_obs = {s: np.zeros(3) for s in ('right', 'left')}
    env.R_obs = {s: np.eye(3) for s in ('right', 'left')}
    env.prev_action = np.zeros(14)
    env.ik = types.SimpleNamespace(arm={
        s: {'B_l': np.eye(3)} for s in ('right', 'left')})
    env.ok_count = {}
    obj.env = env
    obj._baseline_grasped = set()
    obj._baseline_lifted = set()
    obj._baseline_placed = set()
    obj.peak_force = 0.0
    obj.dropped = False
    obj.scene_type = 'normal'
    obj._clear_cur_tracking()
    return obj


se = stub_skill_env()
st = se._state()
check('latch picks grasped 03 (fmin 4) not peer force',
      st['held_name'] == 'clutter_box_03'
      and st['target_name'] == 'clutter_box_03'
      and st['cur_fmin'] == 4.0)
# peer now also held with huge force: latch holds identity
se.env.held = {'clutter_box_03', 'clutter_box_01'}
st = se._state()
check('latch survives peer pinch force steal',
      st['held_name'] == 'clutter_box_03')
# momentary unheld dip: target stays latched, not focus 01
se.env.held = set()
se.env.held_by = {'right': set(), 'left': set()}
st = se._state()
check('target stays latched on fmin dip',
      st['target_name'] == 'clutter_box_03' and not st['held'])
# placed clears latch
se.env.placed = {'clutter_box_03'}
st = se._state()
check('latch clears on placed',
      st['latched_held_name'] is None)
check('state guard triggers present', 'guard_triggers' in st
      and 'observe_err_m' in st)
# at_observe judges actual tcp: tgt far, tcp at observe -> True
se2 = stub_skill_env()
se2.env.tgt_pos = {s: np.array([0.2, 0, 0]) for s in ('right', 'left')}
st = se2._state()
check('at_observe on actual tcp', all(st['at_observe'].values()))
with EnvVar('EPR_V36_OBSERVE_TCP', '0'):
    st = se2._state()
    check('at_observe ablation tgt-based',
          not any(st['at_observe'].values()))

# ---- H: expert servo ---------------------------------------------------------
import clutter_expert as ce_mod


class FakeExpertEnv:
    def __init__(self):
        self.tgt_pos = {'right': np.array([0.02, 0, 0]),
                        'left': np.zeros(3)}
        self.tgt_R = {s: np.eye(3) for s in ('right', 'left')}
        self.tcp = {s: np.zeros(3) for s in ('right', 'left')}
        self.Rtcp = {s: np.eye(3) for s in ('right', 'left')}
        self.forces = {s: np.array([12.0, 12.0])
                       for s in ('right', 'left')}
        self.focus = {'right': 'b', 'left': None}
        self.kind = {'b': 'box'}
        self.F_crush = {'box': 18.0}
        self.ik = types.SimpleNamespace(arm={
            s: {'B_l': np.eye(3)} for s in ('right', 'left')})


arm = object.__new__(ce_mod._ArmExpert)
arm.side = 'right'
arm.phase = 'descend'
arm.servo_stall_streak = 0
arm.servo_stall_events = 0
arm.servo_prev_lead = None
arm.log = []
fenv = FakeExpertEnv()
# lead 20mm at firm force, expert limit 7mm: pushing component gated
a = arm._servo(fenv, np.array([0.05, 0, 0]), np.eye(3), 0.0)
check('expert lead gate stops pushing into penetration',
      abs(a[0]) < 1e-9)
# stall: lead persists, servo keeps trying (pos_des beyond), backoff
arm.servo_stall_streak = 14
arm.servo_prev_lead = 0.020
with EnvVar('EPR_V36_EXPERT_LEAD', '0'):
    a = arm._servo(fenv, np.array([0.05, 0, 0]), np.eye(3), 0.0)
check('servo stall backoff', arm.servo_stall_events == 1 and a[0] < 0)
check('expert arrival tcp-aware',
      arm._pos_err(fenv, np.array([0.02, 0, 0])) > 0.005)
with EnvVar('EPR_V36_SERVO_TCP_ERR', '0'):
    check('expert arrival ablation tgt-only',
          arm._pos_err(fenv, np.array([0.02, 0, 0])) == 0.0)

# ---- I: eval aggregates -------------------------------------------------------
row = {'eval_mode': 'selector_chained', 'placed_success': 0,
       'force_success': 0, 'model_only_force_success': 0,
       'placed_count': 1, 'active_count': 4, 'peak_force': 100.0,
       'steps': 100,
       'peak_step': 3, 'first_frame_force': 0.0, 'boxes_by_model': 1,
       'boxes_by_expert': 0, 'boxes_aborted': 0,
       'boxes_force_failed': 1, 'expert_fallbacks': 0, 'fail': 'x',
       'model_steps': 10, 'expert_steps': 0, 'reset_seam_steps': 5,
       'skill_successes': {'grasp': 2, 'lift_carry': 1},
       'skill_entries': {'grasp': 3},
       'force_confirm_blocked_steps': 4, 'target_switches': 1,
       'reset_seam_reached': 2, 'reset_seam_timeouts': 1,
       'guard_triggers': {'anti_windup_triggers': {'right': 7,
                                                   'left': 1}}}
summ = summarize_chained([row, dict(row)])
check('chained v36 aggregates',
      summ['skill_successes_total']['grasp'] == 4
      and summ['target_switches_total'] == 2
      and summ['guard_triggers_total']['anti_windup_triggers']
      ['right'] == 14)
srow = {'skill': 'grasp', 'placed_success': True,
        'force_success': False, 'peak_force': 50.0, 'steps': 100,
        'guard_triggers': {'shield_escape_triggers': {'right': 1,
                                                      'left': 0}}}
ss = summarize_single([srow, dict(srow, placed_success=False,
                                 peak_force=10.0)])
check('single summary dual caliber',
      ss['placed_success_rate'] == 0.5
      and ss['force_success_rate'] == 0.0
      and ss['guard_triggers_total']['shield_escape_triggers']
      ['right'] == 2)

# ---- J: env wiring (source) ---------------------------------------------------
here = os.path.dirname(os.path.abspath(__file__))
env_src = open(os.path.join(here, 'clutter_env.py'),
               encoding='utf-8').read()
for token in ('EPR_V36_ANTI_WINDUP', 'EPR_V36_SHIELD_ESCAPE',
              'EPR_V36_IK_GATE', 'EPR_V36_Q_STEP_RAD',
              'EPR_V36_TARGET_LATCH', '_lead_limits',
              '_escape_decision', '_shield_escape_step_v36',
              'escape_hold_steps', 'ik_reject_triggers',
              'q_step_limit_triggers'):
    check('env wiring %s' % token, token in env_src)
exp_src = open(os.path.join(here, 'clutter_expert.py'),
               encoding='utf-8').read()
for token in ('EPR_V36_EXPERT_LEAD', 'EPR_V36_SERVO_STALL',
              'EPR_V36_SERVO_TCP_ERR', '_v36_expert_lead'):
    check('expert wiring %s' % token, token in exp_src)
# scoring calibers untouched: 18N line + placed predicates intact
check('force limit unchanged', cfg.FORCE_LIMIT_N == 18.0)
check('placed predicate unchanged',
      cfg.skill_placed_success('grasp',
                               {'grasped': True, 'held': True})
      and not cfg.skill_placed_success('grasp',
                                       {'grasped': True,
                                        'held': False}))

# ---- K: vendored byte-identity -------------------------------------------------
root = os.path.dirname(os.path.dirname(here))
for name in ('skill_cfg.py', 'skill_selector.py'):
    dev = open(os.path.join(here, name), encoding='utf-8').read()
    vend = open(os.path.join(root, 'competition_submission', 'src',
                             name), encoding='utf-8').read()
    check('vendored %s v36' % name,
          vend.split('\n', 4)[4] == dev)

print('\n%d v36 checks passed' % passed)
