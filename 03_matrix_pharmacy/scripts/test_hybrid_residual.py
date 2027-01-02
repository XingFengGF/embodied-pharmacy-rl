# -*- coding: utf-8 -*-
"""Hybrid residual synthetic checks (no simulator). Run: python test_hybrid_residual.py

Covers the v7-iv fixes: target-offset servo semantics (sustained same-sign
residual cannot push total displacement past the physical cap), place_dxy
actually reaching the action, decision-node scoping (air = lift only),
hold/reset phase transitions, per-arm independence, wrapper wiring, and
enabled=False ablation returning the expert action bit-for-bit.
"""
import os
import sys

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)

import hybrid_residual as hy  # noqa: E402

passed = 0


def check(name, cond):
    global passed
    assert cond, 'FAIL: %s' % name
    passed += 1
    print('ok -', name)


class StubPolicy(hy.ResidualPolicy):
    """ResidualPolicy with a fixed desired residual (all channels set;
    node scoping must come from act()/servo, not from the stub)."""

    def __init__(self, desired, **kw):
        kw.setdefault('active_nodes', ('grasp', 'lift', 'place'))
        super().__init__(**kw)
        self.desired = dict(desired)

    def act(self, state, phase, arm='right'):
        if not self.enabled:
            return {k: 0.0 for k in hy.RESIDUAL_NAMES}
        live = self._live_indices(phase)
        return {k: (float(self.desired.get(k, 0.0)) if i in live else 0.0)
                for i, k in enumerate(hy.RESIDUAL_NAMES)}


FULL = {k: float(hy.RESIDUAL_LIMITS[i])
        for i, k in enumerate(hy.RESIDUAL_NAMES)}
STATE = {'up_z': 0.5, 'cos_front': 0.2, 'peak_force': 5.0,
         'rel_pos': [0.05, -0.03, 0.1], 'forces': [4, 5], 'grip_frac': 0.4}


def expert_pos_action(des, tgt, servo_step):
    """Mirror clutter_expert._servo pos dims: dp=(des-tgt)/ps, norm-clipped."""
    dp = (np.asarray(des, float) - np.asarray(tgt, float)) / max(servo_step, hy.ACT_POS)
    n = float(np.linalg.norm(dp))
    if n > 1.0:
        dp = dp / n
    return np.clip(dp, -1.0, 1.0)


def closed_loop(pol, phase, servo_step, steps=300, des=np.zeros(3)):
    """Expert servo + residual, env tgt integration tgt += a*ACT_POS.
    Returns (max |tgt-des| per axis, final tgt-des)."""
    tgt = np.array(des, dtype=float)
    peak = np.zeros(3)
    for _ in range(steps):
        a = np.zeros(7)
        a[0:3] = expert_pos_action(des, tgt, servo_step)
        a, _res = pol.apply_to_action(a, STATE, phase, servo_step=servo_step)
        tgt = tgt + a[0:3] * hy.ACT_POS
        peak = np.maximum(peak, np.abs(tgt - des))
    return peak, tgt - des


# ---------------------------------------------------------- 1. node scoping
pol = hy.ResidualPolicy(seed=0, active_nodes=('grasp', 'lift', 'place'))
pol.W2[:] = 0.0
pol.b2[:] = 5.0            # raw() ~ +1 on every channel
live_of = {}
for phase in list(hy.PHASES) + ['select', 'release', 'retreat', 'hold', 'done']:
    res = pol.act(STATE, phase)
    live_of[phase] = tuple(k for k in hy.RESIDUAL_NAMES if res[k] != 0.0)
check('node pregrasp/descend = grasp trio',
      live_of['pregrasp'] == live_of['descend'] ==
      ('grasp_dx', 'grasp_dy', 'grasp_dyaw'))
check('node lift/air = lift_dz only (air has no place_dxy)',
      live_of['lift'] == live_of['air'] == ('lift_dz',))
check('node carry/lower = place_dxy only',
      live_of['carry'] == live_of['lower'] == ('place_dxy',))
check('close/reorient/release/select/... decide nothing',
      all(live_of[p] == () for p in
          ('close', 'reorient', 'release', 'select', 'retreat', 'hold', 'done')))
check('desired residual bounded by limits',
      all(abs(v) <= lim + 1e-9 for v, lim in
          zip(pol.act(STATE, 'descend').values(), hy.RESIDUAL_LIMITS)))

# ------------------------------------- 2. sustained residual: total bounded
# descend, low-gain servo (pos_step=0.10): the old off/ACT_POS formula had
# equilibrium 6.7x the cap here; target-offset servo must land on the cap.
peak, final = closed_loop(StubPolicy({'grasp_dx': 0.02}), 'descend', 0.10)
check('sustained grasp_dx descend: peak <= 2cm', peak[0] <= 0.02 + 1e-9)
check('sustained grasp_dx descend: reaches ~2cm (not nullified)',
      final[0] >= 0.019)
peak, final = closed_loop(StubPolicy({'grasp_dx': -0.02, 'grasp_dy': 0.02}),
                          'descend', 0.10)
check('sustained grasp dxy descend: per-axis peak <= 2cm',
      peak[0] <= 0.02 + 1e-9 and peak[1] <= 0.02 + 1e-9)
check('sustained grasp dxy descend: both axes reach cap',
      final[0] <= -0.019 and final[1] >= 0.019)
# pregrasp, deadbeat servo: reachable offset saturates near ACT_POS, never cap+
peak, final = closed_loop(StubPolicy({'grasp_dx': 0.02}), 'pregrasp', hy.ACT_POS)
check('sustained grasp_dx pregrasp: peak <= 2cm', peak[0] <= 0.02 + 1e-9)
check('sustained grasp_dx pregrasp: settles at saturation ~1.5cm',
      0.014 <= final[0] <= 0.02)
# lift_dz 2cm cap in deadbeat air phase: bounded, settles ~ACT_POS
peak, final = closed_loop(StubPolicy({'lift_dz': 0.02}), 'air', hy.ACT_POS)
check('sustained lift_dz air: peak <= 2cm cap', peak[2] <= 0.02 + 1e-9)
check('sustained lift_dz air: settles ~1.5cm, xy untouched',
      0.014 <= final[2] <= 0.02 and abs(final[0]) < 1e-12
      and abs(final[1]) < 1e-12)
# dyaw: expert rot servo a5=clip(-theta/ACT_ROT); offset must stay <= 0.15
pol_yaw = StubPolicy({'grasp_dyaw': 0.15})
theta, peak_yaw = 0.0, 0.0
for _ in range(300):
    a = np.zeros(7)
    a[5] = float(np.clip(-theta / hy.ACT_ROT, -1.0, 1.0))
    a, _ = pol_yaw.apply_to_action(a, STATE, 'descend', servo_step=0.10)
    theta += a[5] * hy.ACT_ROT
    peak_yaw = max(peak_yaw, abs(theta))
check('sustained grasp_dyaw: peak <= 0.15 rad', peak_yaw <= 0.15 + 1e-9)
check('sustained grasp_dyaw: settles at saturation ~0.06 rad',
      0.05 <= theta <= 0.15)
# expert far from target (saturated servo) + full residual: tgt may approach
# from far away but must never overshoot des by more than the cap per axis
pol_sat = StubPolicy(FULL)
des_sat = np.zeros(3)
tgt_sat = np.array([-0.30, -0.25, -0.20])  # expert servo saturated, below des
overshoot = np.zeros(3)
for _ in range(600):
    a = np.zeros(7)
    a[0:3] = expert_pos_action(des_sat, tgt_sat, 0.10)
    a, _ = pol_sat.apply_to_action(a, STATE, 'descend', servo_step=0.10)
    tgt_sat = tgt_sat + a[0:3] * hy.ACT_POS
    overshoot = np.maximum(overshoot, tgt_sat - des_sat)
check('saturated expert + full residual: overshoot past des <= cap',
      overshoot[0] <= 0.02 + 1e-9 and overshoot[1] <= 0.02 + 1e-9
      and overshoot[2] <= 0.02 + 1e-9)
check('saturated expert + full residual: settles at shifted target',
      abs(tgt_sat[0] - 0.02) < 0.002 and abs(tgt_sat[1] - 0.02) < 0.002)

# ------------------------------------------ 3. place_dxy reaches the action
pol_place = StubPolicy({'place_dxy': 0.02})
a0 = np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -1.0])
a1, res = pol_place.apply_to_action(a0, STATE, 'carry')
check('place_dxy reported in residual', res['place_dxy'] == 0.02)
check('place_dxy moves action x and y', a1[0] > a0[0] and a1[1] > a0[1])
check('place_dxy leaves z/roll/pitch/yaw/gripper untouched',
      a1[2] == a0[2] and a1[3] == a0[3] and a1[4] == a0[4]
      and a1[5] == a0[5] and a1[6] == a0[6])
peak, final = closed_loop(StubPolicy({'place_dxy': 0.02}), 'lower', 0.06)
check('sustained place_dxy lower: per-axis peak <= 2cm',
      peak[0] <= 0.02 + 1e-9 and peak[1] <= 0.02 + 1e-9)
check('sustained place_dxy lower: both axes reach ~2cm',
      final[0] >= 0.019 and final[1] >= 0.019 and abs(final[2]) < 1e-12)
peak, final = closed_loop(StubPolicy({'place_dxy': -0.02}), 'carry', hy.ACT_POS)
check('sustained place_dxy carry: bounded diagonal saturation',
      peak[0] <= 0.02 + 1e-9 and peak[1] <= 0.02 + 1e-9
      and -0.02 <= final[0] <= -0.009 and -0.02 <= final[1] <= -0.009)

# --------------------------------- 4. per-step increment + applied bounds
pol_flip = StubPolicy(FULL)
bounded = True
for t in range(200):
    sign = 1.0 if (t // 3) % 2 == 0 else -1.0
    pol_flip.desired = {k: sign * v for k, v in FULL.items()}
    phase = ('descend', 'air', 'lower')[t % 3]
    pol_flip.apply_to_action(np.zeros(7), STATE, phase)
    applied = np.array([pol_flip.applied_offset()[k]
                        for k in hy.RESIDUAL_NAMES])
    bounded &= bool(np.all(np.abs(applied) <= hy.RESIDUAL_LIMITS + 1e-12))
check('applied offset always within limits under flipping residual', bounded)
pol_ramp = StubPolicy({'grasp_dx': 0.02})
prev_x, max_delta = 0.0, 0.0
for _ in range(50):
    pol_ramp.apply_to_action(np.zeros(7), STATE, 'descend', servo_step=0.10)
    x = pol_ramp.applied_offset()['grasp_dx']
    max_delta = max(max_delta, abs(x - prev_x))
    prev_x = x
check('applied ramp per-step increment bounded by MAX_OFFSET_STEP',
      max_delta <= hy.MAX_OFFSET_STEP[0] + 1e-12 and prev_x == 0.02)

# --------------------------------------- 5. phase transitions hold / reset
pol_seq = StubPolicy(FULL)
for _ in range(30):
    pol_seq.apply_to_action(np.zeros(7), STATE, 'pregrasp')
applied_pre = pol_seq.applied_offset()
check('pregrasp applied reaches grasp caps',
      applied_pre['grasp_dx'] == 0.02 and applied_pre['grasp_dyaw'] == 0.15
      and applied_pre['lift_dz'] == 0.0 and applied_pre['place_dxy'] == 0.0)
a_close, _ = pol_seq.apply_to_action(np.zeros(7), STATE, 'descend',
                                     servo_step=0.10)
check('pregrasp->descend same node: no reset',
      pol_seq.applied_offset() == applied_pre)
a_close, res_close = pol_seq.apply_to_action(np.zeros(7), STATE, 'close')
check('close holds grasp offset (decision zero, applied frozen, action shifted)',
      all(v == 0.0 for v in res_close.values())
      and pol_seq.applied_offset() == applied_pre and a_close[0] > 0.0)
a_lift, _ = pol_seq.apply_to_action(np.zeros(7), STATE, 'lift')
applied_lift = pol_seq.applied_offset()
check('close->lift: grasp reset, lift_dz ramps from one bounded step',
      applied_lift['grasp_dx'] == 0.0 and applied_lift['grasp_dyaw'] == 0.0
      and applied_lift['lift_dz'] == hy.MAX_OFFSET_STEP[3])
for _ in range(30):
    pol_seq.apply_to_action(np.zeros(7), STATE, 'air')
check('lift->air same node: lift_dz continues to cap',
      pol_seq.applied_offset()['lift_dz'] == 0.02
      and pol_seq.applied_offset()['place_dxy'] == 0.0)
a_re, _ = pol_seq.apply_to_action(np.zeros(7), STATE, 'reorient')
check('reorient holds lift_dz',
      pol_seq.applied_offset()['lift_dz'] == 0.02 and a_re[2] > 0.0)
a_carry, _ = pol_seq.apply_to_action(np.zeros(7), STATE, 'carry')
applied_carry = pol_seq.applied_offset()
check('reorient->carry: lift reset, place_dxy ramps from one bounded step',
      applied_carry['lift_dz'] == 0.0
      and applied_carry['place_dxy'] == hy.MAX_OFFSET_STEP[4]
      and a_carry[0] > 0.0 and a_carry[1] > 0.0)
for _ in range(30):
    pol_seq.apply_to_action(np.zeros(7), STATE, 'lower', servo_step=0.06)
check('carry->lower same node: place_dxy continues to cap',
      pol_seq.applied_offset()['place_dxy'] == 0.02)
a_rel, _ = pol_seq.apply_to_action(np.zeros(7), STATE, 'release')
check('release holds place_dxy',
      pol_seq.applied_offset()['place_dxy'] == 0.02 and a_rel[0] > 0.0)
a_ret, _ = pol_seq.apply_to_action(np.zeros(7), STATE, 'retreat')
check('release->retreat: applied reset, action untouched (no unwind)',
      all(v == 0.0 for v in pol_seq.applied_offset().values())
      and bool(np.all(a_ret == 0.0)))
pol_jump = StubPolicy(FULL)
for _ in range(30):
    pol_jump.apply_to_action(np.zeros(7), STATE, 'descend', servo_step=0.10)
pol_jump.apply_to_action(np.zeros(7), STATE, 'carry')   # abort-style jump
check('node jump descend->carry: grasp cleared, place starts clean',
      pol_jump.applied_offset()['grasp_dx'] == 0.0
      and pol_jump.applied_offset()['place_dxy'] == hy.MAX_OFFSET_STEP[4])
pol_jump.apply_to_action(np.zeros(7), STATE, 'select')
check('jump to select resets all applied',
      all(v == 0.0 for v in pol_jump.applied_offset().values()))

# ------------------------------------------------- 6. ablation: pure expert
pol_off = hy.ResidualPolicy(seed=0, enabled=False)
check('ablation act zero in every phase',
      all(all(v == 0.0 for v in pol_off.act(STATE, p).values())
          for p in list(hy.PHASES) + ['select', 'release']))
a_exp = np.linspace(-1.0, 1.0, 14)
a_out, res_off = pol_off.apply_to_action(a_exp, STATE, 'descend',
                                         arm='left', offset=7)
check('ablation apply returns expert action bit-for-bit',
      bool(np.array_equal(a_out, a_exp))
      and all(v == 0.0 for v in res_off.values()))
pol_toggle = StubPolicy(FULL)
for _ in range(30):
    pol_toggle.apply_to_action(np.zeros(7), STATE, 'descend', servo_step=0.10)
pol_toggle.set_enabled(False)
a_out, _ = pol_toggle.apply_to_action(a_exp, STATE, 'descend', offset=0)
check('toggling off mid-episode: applied cleared, action pure expert',
      bool(np.array_equal(a_out, a_exp))
      and all(v == 0.0 for v in pol_toggle.applied_offset().values()))

# ------------------------------------------- 7. per-arm independence / offset
pol_arms = StubPolicy({'grasp_dx': 0.02})
for _ in range(30):
    pol_arms.apply_to_action(np.zeros(14), STATE, 'descend',
                             arm='right', offset=0, servo_step=0.10)
pol_arms.desired = {'grasp_dx': -0.02}
a14, _ = pol_arms.apply_to_action(np.zeros(14), STATE, 'descend',
                                  arm='left', offset=7, servo_step=0.10)
check('per-arm applied offsets independent',
      pol_arms.applied_offset('right')['grasp_dx'] == 0.02
      and pol_arms.applied_offset('left')['grasp_dx'] == -hy.MAX_OFFSET_STEP[0])
check('offset=7 touches only the left block',
      bool(np.all(a14[:7] == 0.0)) and a14[7] < 0.0
      and bool(np.all(a14[8:] == 0.0)))
try:
    pol_arms.apply_to_action(np.zeros(7), STATE, 'descend', offset=7)
    short_ok = False
except ValueError:
    short_ok = True
check('short action for offset raises', short_ok)

# ------------------------------------------------------ 8. wrapper wiring
class FakeArm:
    def __init__(self, side, phase):
        self.side = side
        self.phase = phase
        self.desc_stage = 1
        self.target = {'center': np.array([0.1, 0.2, 0.05]),
                       'up': np.array([0.0, 0.0, 1.0]),
                       'front': np.array([0.0, -1.0, 0.0])}
        self.slot = {'xy': (0.3, -0.1), 'z': 0.02}


class FakeExpert:
    def __init__(self):
        self.arms = {'right': FakeArm('right', 'pregrasp'),
                     'left': FakeArm('left', 'carry')}
        self.reset_calls = 0
        self.base_action = np.linspace(-0.5, 0.5, 14)

    @property
    def phase(self):
        return self.arms['right'].phase

    def reset(self):
        self.reset_calls += 1

    def act(self, env, advance=True):
        if advance:
            # expert _goto during the step: wrapper must use pre-step phase
            self.arms['right'].phase = 'descend'
        return self.base_action.copy()

    def snapshot(self):
        return {'phase': self.arms['right'].phase}

    def restore(self, snap):
        self.arms['right'].phase = snap['phase']


class FakeEnv:
    tcp = {'right': np.zeros(3), 'left': np.zeros(3)}
    forces = {'right': np.array([4.0, 5.0]), 'left': np.array([6.0, 6.0])}
    grip_q = {'right': 0.05, 'left': 0.5}
    held_est = {'right': {'active': False}, 'left': {'active': False}}


expert = FakeExpert()
hybrid = hy.HybridExpert(expert, StubPolicy(FULL))
hybrid.reset()
check('wrapper reset delegates + clears servos',
      expert.reset_calls == 1
      and all(v == 0.0 for v in hybrid.policy.applied_offset('right').values()))
a_hybrid = hybrid.act(FakeEnv())
check('wrapper folds right grasp + left place into correct blocks',
      a_hybrid[0] > expert.base_action[0] and a_hybrid[1] > expert.base_action[1]
      and a_hybrid[7] > expert.base_action[7]
      and a_hybrid[8] > expert.base_action[8])
check('wrapper leaves gripper dims untouched',
      a_hybrid[6] == expert.base_action[6]
      and a_hybrid[13] == expert.base_action[13])
check('wrapper records last residuals/applied per side',
      hybrid.last_residuals['right']['grasp_dx'] == 0.02
      and hybrid.last_residuals['left']['place_dxy'] == 0.02
      and hybrid.last_applied['left']['place_dxy'] == hy.MAX_OFFSET_STEP[4])
check('wrapper delegates unknown attrs to expert', hybrid.phase == 'descend')
applied_before = hybrid.policy.applied_offset('right')
a_label = hybrid.act(FakeEnv(), advance=False)
check('advance=False: pure expert label, servo not advanced',
      bool(np.array_equal(a_label, expert.base_action))
      and hybrid.policy.applied_offset('right') == applied_before)
snap = hybrid.snapshot()
hybrid.policy.reset()
hybrid.restore(snap)
check('wrapper snapshot/restore round-trips servo state',
      hybrid.policy.applied_offset('right') == applied_before)
hybrid.set_enabled(False)
a_abl = hybrid.act(FakeEnv())
check('wrapper ablation returns expert action bit-for-bit',
      bool(np.array_equal(a_abl, expert.base_action)) and not hybrid.enabled)
state_r = hy.expert_arm_state(FakeEnv(), FakeArm('right', 'pregrasp'))
check('expert_arm_state: rel/up/front/forces/grip from sensor-side fields',
      bool(np.allclose(state_r['rel_pos'], [0.1, 0.2, 0.05]))
      and state_r['up_z'] == 1.0 and state_r['cos_front'] == 1.0
      and state_r['peak_force'] == 5.0 and state_r['grip_frac'] == 0.0)

# --------------------------------- 9. v38: scope, guards, ablation A-F
check('default active nodes grasp+lift only (place off)',
      hy.ResidualPolicy(seed=0).act(STATE, 'carry')['place_dxy'] == 0.0
      and hy.DEFAULT_ACTIVE_NODES == ('grasp', 'lift'))
check('all position limits <= 2cm',
      bool(np.all(hy.RESIDUAL_LIMITS[[0, 1, 3, 4]] <= 0.02)))
f_pos = hy.featurize(dict(STATE, target_yaw=0.4), 'descend')
f_neg = hy.featurize(dict(STATE, target_yaw=-0.4), 'descend')
check('signed yaw feature distinguishes +yaw/-yaw (cos_front cannot)',
      f_pos[6] > 0.3 and f_neg[6] < -0.3 and abs(f_pos[7] - f_neg[7]) < 1e-9
      and len(f_pos) == hy.FEAT_DIM)
arm_yaw = FakeArm('right', 'pregrasp')
arm_yaw.target['front'] = np.array([np.sin(0.4), -np.cos(0.4), 0.0])
check('expert_arm_state recovers signed target_yaw from front',
      abs(hy.expert_arm_state(FakeEnv(), arm_yaw)['target_yaw'] - 0.4) < 1e-9)

pol_guard = StubPolicy({'grasp_dx': 0.02})
for _ in range(30):
    pol_guard.apply_to_action(np.zeros(7), STATE, 'descend', servo_step=0.10)
check('force guard precondition: offset applied',
      pol_guard.applied_offset()['grasp_dx'] == 0.02)
hot = dict(STATE, peak_force=hy.FORCE_GUARD_N + 3.0)
for _ in range(30):
    pol_guard.apply_to_action(np.zeros(7), hot, 'descend', servo_step=0.10)
check('force guard decays applied offset back to expert target',
      pol_guard.applied_offset()['grasp_dx'] == 0.0)
pol_nan = hy.ResidualPolicy(seed=0)
check('non-finite features zero the residual',
      all(v == 0.0 for v in pol_nan.act(
          dict(STATE, rel_pos=[np.nan, 0, 0]), 'descend').values()))

import tempfile
tmp = tempfile.mkdtemp()
wpath = os.path.join(tmp, 'residual.npz')
rng = np.random.default_rng(7)
feats, targets = [], []
for _ in range(400):
    yaw = rng.uniform(-0.45, 0.45)
    st = {'rel_pos': [rng.uniform(-0.05, 0.05), 0.0, 0.1], 'up_z': 1.0,
          'cos_front': float(np.cos(yaw)), 'target_yaw': yaw,
          'peak_force': 1.0, 'forces': [1, 1], 'grip_frac': 0.0}
    feats.append(hy.featurize(st, 'descend'))
    targets.append([np.clip(-st['rel_pos'][0] * 0.3, -0.02, 0.02), 0.0,
                    np.clip(-0.5 * yaw, -0.15, 0.15), 0.0, 0.0])
pol_bc = hy.ResidualPolicy(seed=0)
losses = pol_bc.fit_bc(np.array(feats), np.array(targets), epochs=120,
                       weights=np.linspace(0.5, 2.0, len(feats)))
check('fit_bc (weighted, val split) learns synthetic mapping',
      losses[-1] < losses[0] * 0.3 and pol_bc.fit_history['n_val'] == 80
      and pol_bc.fit_history['val'][-1] < pol_bc.fit_history['val'][0])
pol_bc.save(wpath)
pol_loaded = hy.ResidualPolicy(seed=99).load(wpath)
check('save/load round-trips weights + active_nodes',
      bool(np.allclose(pol_loaded.W1, pol_bc.W1))
      and pol_loaded.active_nodes == ('grasp', 'lift'))

a_exp14 = np.linspace(-1.0, 1.0, 14)
pol_a = hy.make_ablation_policy('A', weights=wpath)
check('ablation A: expert bit-for-bit',
      bool(np.array_equal(
          pol_a.apply_to_action(a_exp14, STATE, 'descend')[0], a_exp14)))
pol_b = hy.make_ablation_policy('B', weights=wpath)
pol_c = hy.make_ablation_policy('C', weights=wpath)
check('ablation C: zero despite weights present',
      all(v == 0.0 for v in pol_c.act(STATE, 'descend').values())
      and bool(np.array_equal(
          pol_c.apply_to_action(a_exp14, STATE, 'descend')[0], a_exp14)))
pol_d = hy.make_ablation_policy('D', weights=wpath)
check('ablation D: untrained init, ignores weights, bounded',
      bool(np.allclose(pol_d.W1, hy.ResidualPolicy(seed=0).W1))
      and not np.allclose(pol_d.W1, pol_b.W1)
      and all(abs(v) <= lim + 1e-9 for v, lim in
              zip(pol_d.act(STATE, 'descend').values(), hy.RESIDUAL_LIMITS)))
pol_e = hy.make_ablation_policy('E')
check('ablation E: fixed constant, node-scoped, state-independent',
      pol_e.act(STATE, 'descend')['grasp_dx'] == 0.01
      and pol_e.act(dict(STATE, target_yaw=-0.4), 'descend')
      == pol_e.act(STATE, 'descend')
      and pol_e.act(STATE, 'air')['lift_dz'] == 0.01
      and pol_e.act(STATE, 'carry')['place_dxy'] == 0.0)
pol_e_arm = hy.ResidualPolicy(mode='fixed', fixed_residual={
    'right': {'grasp_dx': 0.02}, 'left': {'grasp_dx': -0.02}})
check('fixed residual supports per-arm vectors (candidate search)',
      pol_e_arm.act(STATE, 'descend', arm='right')['grasp_dx'] == 0.02
      and pol_e_arm.act(STATE, 'descend', arm='left')['grasp_dx'] == -0.02)
pol_f = hy.make_ablation_policy('F', weights=wpath)
st_yaw = dict(STATE, target_yaw=0.4)
check('ablation F: same weights, shuffled obs changes decision, bounded',
      pol_f.act(st_yaw, 'descend') != pol_b.act(st_yaw, 'descend')
      and all(abs(v) <= lim + 1e-9 for v, lim in
              zip(pol_f.act(st_yaw, 'descend').values(), hy.RESIDUAL_LIMITS)))
try:
    hy.make_ablation_policy('B')
    b_needs_weights = False
except ValueError:
    b_needs_weights = True
check('ablation B without weights raises', b_needs_weights)

print('\n%d hybrid residual checks passed' % passed)
