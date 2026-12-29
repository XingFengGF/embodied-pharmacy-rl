# -*- coding: utf-8 -*-
"""Anti-collapse configuration shared by env / PPO / training / eval / self-test.

Pure NumPy (no motrixsim import) so `test_anti_collapse.py` can run without the simulator.
Implements the expert "anti-collapse" patch spec (2026-12-28):
- exploration noise std 0.04-0.20 (arm), lower for gripper dims (0.02-0.06)
- weighted Huber BC (pos 3, rot 1, gripper 2; round 3: gripper weight 4 encouraged saturation)
- reward scale: K_PHI 20->5, place 120->10, R_NO_GRASP 0.20->0.03
- PPO KL gate 0.02 / rollback 0.08, smaller entropy coef and KL anchor
- round 2 (T-22): force shield + log over-force penalty; PPO lr/KL tightened;
  PPO model selection on 20 fixed-seed episodes (was 3)
- DAgger 8 iters x 12 episodes, policy_prob 0.2->0.8, 20 fixed eval episodes for selection
- defaults: curriculum 0 / max_steps 400 / BC 100 episodes / PPO 60 updates
- skip PPO when BC/DAgger closed-loop grasp rate < 20%
"""
from __future__ import annotations

import numpy as np

ACT_DIM = 14
GRIPPER_DIMS = (6, 13)

# ---- exploration noise (std) ----
LOG_STD_INIT = float(np.log(0.10))
ARM_LOG_STD_RANGE = (float(np.log(0.04)), float(np.log(0.20)))
GRIP_LOG_STD_RANGE = (float(np.log(0.02)), float(np.log(0.06)))

# ---- PPO stabilisation ----
ENT_COEF = 0.001
KL_REF_BETA = 0.5  # round 2: 0.1 let kl_ref drift 0.02 -> 1.41 in T-22
KL_GATE = 0.02
KL_ROLLBACK = 0.08

# ---- reward scale ----
K_PHI = 5.0
R_PLACE = 10.0
R_NO_GRASP = 0.03

# ---- BC loss ----
BC_WEIGHTS = np.array([3, 3, 3, 1, 1, 1, 2, 3, 3, 3, 1, 1, 1, 2], dtype=float)
HUBER_DELTA = 1.0

# ---- DAgger ----
DAGGER_ITERS = 6  # v4: 10 rounds burned 7h49m and data degraded after round 6 (v3)
DAGGER_EPISODES = 12
DAGGER_EVAL_EPISODES = 12  # v4: selection eval cost dominated; 12 fixed seeds still rank lift/place
DAGGER_POLICY_PROB_START = 0.2
DAGGER_POLICY_PROB_END = 0.8

# ---- round 2: PPO tightening + selection (T-22: 33/60 rollbacks, 3-episode best) ----
PPO_LR = 4e-5
PPO_EVAL_EPISODES = 12  # v4 cost cut, same fixed seeds
PPO_EVAL_EVERY = 5
PPO_EVAL_SEED0 = 70000  # same fixed seeds as DAgger selection

# ---- round 2: force shield (T-22: grasp 76%, crush 35%, peak force mean 276 N) ----
FORCE_SHIELD = True
SHIELD_SAFE_FRAC = 1.2    # f > 1.2*F_safe: no further closing (expert peak ~11 N stays untouched)
SHIELD_CRUSH_FRAC = 0.8   # f > 0.8*F_crush: micro-release + freeze arm delta
SHIELD_RELEASE_STEP = 0.05  # gripper command fraction released per step at crush level
SHIELD_POS_DAMP_SAFE = 0.5
R_OVER_FORCE = 0.2
R_OVER_FORCE_CAP = 1.0
# v4 predictive shield: v3 crush stayed 24% because the shield only reacted AFTER force
# crossed the threshold; single-step spikes (408-1371 N max) were already done. Project
# the force a few steps ahead from its rise rate and intervene before the crossing.
SHIELD_PREDICT_HORIZON = 3      # steps of force rise projected forward
SHIELD_DF_MIN_FRAC = 0.08       # rise faster than 8% of F_safe/step counts as a slam
SHIELD_PREDICT_CAP_STEP = 0.005  # closing allowance (cmd fraction) when a crossing is predicted
SHIELD_SATURATION_GAP = 0.30    # cmd far ahead of actual closure = policy saturating into contact
SHIELD_CONTACT_FRAC = 0.35      # contact onset: saturated closing is slowed from here
SHIELD_CONTACT_CAP_STEP = 0.01

# ---- training defaults / gate ----
TRAIN_CURRICULUM = 0
TRAIN_MAX_STEPS = 400  # v4: back to 400; 600 lengthened failure trajectories and hurt DAgger data (v3)
TRAIN_BC_EPISODES = 150
TRAIN_UPDATES = 60  # v4 cost cut; PPO anchored to weak reference gains little past this
TRAIN_EPISODES_PER_UPDATE = 16
TRAIN_HIDDEN = 256
TRAIN_BC_EPOCHS = 120
PPO_PATIENCE_EVALS = 3  # restore best + stop after this many non-improving evals
PPO_MIN_GRASP_RATE = 0.20


def log_std_bounds(act_dim=ACT_DIM):
    """Per-dim (lo, hi) bounds for log_std: arm std in [0.04, 0.20], gripper std lower."""
    lo = np.full(int(act_dim), ARM_LOG_STD_RANGE[0], dtype=float)
    hi = np.full(int(act_dim), ARM_LOG_STD_RANGE[1], dtype=float)
    for i in GRIPPER_DIMS:
        if i < int(act_dim):
            lo[i], hi[i] = GRIP_LOG_STD_RANGE
    return lo, hi


def init_log_std(act_dim=ACT_DIM):
    """Initial log_std: arm dims at LOG_STD_INIT (0.10), gripper dims clamped to their lower range."""
    lo, hi = log_std_bounds(act_dim)
    return np.clip(np.full(int(act_dim), LOG_STD_INIT, dtype=float), lo, hi)


def dagger_policy_prob(it, iters=DAGGER_ITERS):
    """Policy mixing ratio for DAgger round `it` (0-based): 0.2 -> 0.8 linearly."""
    if iters <= 1:
        return DAGGER_POLICY_PROB_END
    f = max(0.0, min(1.0, float(it) / float(iters - 1)))
    return DAGGER_POLICY_PROB_START + (DAGGER_POLICY_PROB_END - DAGGER_POLICY_PROB_START) * f


def dagger_score_key(sr, placed_mean, grasp_rate, phi_mean, return_mean, lift_rate=0.0,
                     orient_rate=0.0):
    """v4 selection key: placed -> success -> LIFT -> ORIENT -> grasp -> phi -> return.

    v3 bottleneck was lift->place conversion, not grasping; ranking grasp above lift kept
    selecting policies that grab and then hold until timeout (timeout_grasp_no_lift 52%)."""
    return (round(float(placed_mean), 4), round(float(sr), 4), round(float(lift_rate), 4),
            round(float(orient_rate), 4), round(float(grasp_rate), 4),
            round(float(phi_mean), 4), round(float(return_mean), 4))


def dagger_quality_gate(collect_success_rate, collect_grasp_rate, policy_prob, bad_rounds=0):
    """v4 DAgger data-quality gate. Returns (keep_data, next_policy_prob, bad_rounds, stop).

    v3: from round 2 collection success was 0 and grasp collapsed as policy_prob rose to
    0.8; those rounds added failure-state data and the policy got worse. When collection
    is that bad, drop the round's data, cut the mixing ratio, and stop after 2 bad rounds
    instead of burning hours on degrading data."""
    bad = float(collect_success_rate) <= 0.0 and float(collect_grasp_rate) < 0.25
    if not bad:
        return True, float(policy_prob), 0, False
    bad_rounds = int(bad_rounds) + 1
    keep = float(collect_grasp_rate) >= 0.15
    next_p = max(DAGGER_POLICY_PROB_START, float(policy_prob) * 0.6)
    return keep, next_p, bad_rounds, bad_rounds >= 2


def over_force_penalty(fmax, f_safe):
    """v5 uncapped over-force penalty (was log-scale capped at 1/step: 18 N and
    1000 N cost almost the same, so the policy had no gradient to grip gently).
    Quadratic in overshoot ratio; see skill_cfg.over_force_penalty_v5."""
    from skill_cfg import over_force_penalty_v5
    return over_force_penalty_v5(fmax, f_safe)


def force_shield_action(action, forces, grip_q, f_safe, f_crush, gripper_cmd_max=1.703,
                        prev_forces=None):
    """Controller-layer force shield, pure NumPy so it is unit-testable without the sim.

    action: 14-dim [right(7), left(7)]; forces/grip_q/f_safe/f_crush: per-side sequences
    in SIDES order (right, left). prev_forces: previous step's per-side forces (same shape)
    enabling the v4 predictive layer. Returns (shielded_action, triggers) where triggers
    is a per-side level: 0 none, 1 safe/predictive/contact-slowdown, 2 crush-level.

    Expert peak force is ~11 N with a slow cmd ramp, so the shield must not trigger for
    the expert: predictive/contact layers only fire on fast force rise or a gripper
    command saturated far ahead of the actual closure (the learned-policy failure mode).
    """
    a = np.clip(np.asarray(action, dtype=float).reshape(-1).copy(), -1.0, 1.0)
    triggers = []
    for i in range(2):
        idx = i * 7
        f = float(np.max(np.asarray(forces[i], dtype=float))) if np.size(forces[i]) else 0.0
        pf = f
        if prev_forces is not None and np.size(prev_forces[i]):
            pf = float(np.max(np.asarray(prev_forces[i], dtype=float)))
        df = max(0.0, f - pf)
        fs, fc = float(f_safe[i]), float(f_crush[i])
        f_pred = f + df * SHIELD_PREDICT_HORIZON
        fast_rise = df > SHIELD_DF_MIN_FRAC * max(fs, 1e-6)
        closure_frac = float(np.clip(float(grip_q[i]) / max(float(gripper_cmd_max), 1e-6), 0.0, 1.0))
        cmd = 0.5 * (a[idx + 6] + 1.0)
        if f > SHIELD_CRUSH_FRAC * fc or (fast_rise and f > 0.8 * fs
                                          and f_pred > SHIELD_CRUSH_FRAC * fc):
            # crush now, or predicted within the horizon: micro-release + freeze arm
            cmd = min(cmd, max(0.0, closure_frac - SHIELD_RELEASE_STEP))
            a[idx:idx + 6] = 0.0
            triggers.append(2)
        elif f > SHIELD_SAFE_FRAC * fs or (fast_rise and f_pred > SHIELD_SAFE_FRAC * fs):
            # safe level crossed or predicted: almost no further closing, damp approach
            cap = 0.02 if f > SHIELD_SAFE_FRAC * fs else SHIELD_PREDICT_CAP_STEP
            cmd = min(cmd, closure_frac + cap)
            a[idx:idx + 3] *= SHIELD_POS_DAMP_SAFE
            triggers.append(1)
        elif f > SHIELD_CONTACT_FRAC * fs and cmd > closure_frac + SHIELD_SATURATION_GAP:
            # contact made while the policy command is saturated far ahead of the fingers:
            # slow the closing to a creep so force builds gradually and stays observable
            cmd = min(cmd, closure_frac + SHIELD_CONTACT_CAP_STEP)
            triggers.append(1)
        else:
            triggers.append(0)
        a[idx + 6] = 2.0 * float(np.clip(cmd, 0.0, 1.0)) - 1.0
    return a, triggers


# ---- round 3: action rate limiting (controller layer, always on with the shield) ----
GRIPPER_RATE_STEP = 0.06  # v4: max CLOSING action change/step (cmd 0.03/step @50 Hz); v3 0.2 let force spike
GRIPPER_OPEN_RATE_STEP = 0.3  # opening stays fast: release/retreat must not drag the object
POS_RATE_STEP = 0.6       # max position-delta action change per step


def rate_limit_action(action, prev_action):
    """Limit per-step action jumps so the gripper cannot slam shut in one step."""
    a = np.clip(np.asarray(action, dtype=float).reshape(-1).copy(), -1.0, 1.0)
    prev = np.clip(np.asarray(prev_action, dtype=float).reshape(-1), -1.0, 1.0)
    if prev.shape != a.shape:
        return a
    for i in range(2):
        idx = i * 7
        a[idx:idx + 3] = prev[idx:idx + 3] + np.clip(a[idx:idx + 3] - prev[idx:idx + 3],
                                                     -POS_RATE_STEP, POS_RATE_STEP)
        d_grip = a[idx + 6] - prev[idx + 6]  # action up = closing
        a[idx + 6] = prev[idx + 6] + float(np.clip(d_grip, -GRIPPER_OPEN_RATE_STEP,
                                                    GRIPPER_RATE_STEP))
    return np.clip(a, -1.0, 1.0)


def should_run_ppo(grasp_rate, min_grasp=PPO_MIN_GRASP_RATE):
    return float(grasp_rate) >= float(min_grasp)


def weighted_huber_loss_and_grad(mean, target, weights=BC_WEIGHTS, delta=HUBER_DELTA):
    """Weighted Huber loss (mean over batch, sum over action dims) and its gradient wrt mean."""
    err = np.asarray(mean, dtype=float) - np.asarray(target, dtype=float)
    w = np.asarray(weights, dtype=float)
    a = np.abs(err)
    quad = a <= delta
    loss = np.where(quad, 0.5 * err * err, delta * (a - 0.5 * delta)) * w
    grad = np.where(quad, err, delta * np.sign(err)) * w
    n = max(1, len(err))
    return float(np.mean(np.sum(loss, axis=1))), grad / float(n)


# ---- v4: geometry-driven classification (competition medicines may all be unseen) ----
def classify_geometry(extent_x, extent_y, extent_z):
    """Classify an object from measured extents (metres) only: returns (kind, confidence).

    kind is 'box' (wide/flat cuboid), 'bottle' (compact footprint, taller than wide) or
    'unknown' (mapped downstream to the nearer grasp model). No YOLO class is consulted,
    so unseen medicines still get a grasp model; confidence reflects how unambiguous the
    proportions are and gates the expert's feasibility check when no front marker exists.
    """
    ex, ey, ez = (max(float(v), 1e-4) for v in (extent_x, extent_y, extent_z))
    foot_max, foot_min = max(ex, ey), min(ex, ey)
    aspect = foot_max / foot_min
    if foot_max >= 0.060 or aspect >= 1.8:
        conf = 0.9 if foot_max >= 0.075 and aspect >= 1.6 else 0.65
        return 'box', conf
    if foot_max <= 0.055 and ez >= 0.8 * foot_max:
        conf = 0.9 if ez >= 1.4 * foot_max else 0.65
        return 'bottle', conf
    # ambiguous proportions: pick the nearer model, low confidence -> expert rescans
    return ('box' if foot_max > 0.055 else 'bottle'), 0.4


def grasp_force_limits(kind, dims, f_safe_table, f_crush_table):
    """Force limits scaled by measured size instead of a pure per-class lookup.

    A medicine twice as wide as the reference model tolerates proportionally more pinch
    force before crushing; a small one less. Scale is clamped so a bad size estimate
    cannot produce dangerous limits. dims: measured (x, y, z) extents or None.
    """
    fs = float(f_safe_table.get(kind, f_safe_table.get('box', 10.0)))
    fc = float(f_crush_table.get(kind, f_crush_table.get('box', 18.0)))
    if dims is not None and len(dims) >= 2:
        ref = 0.025 if kind == 'box' else 0.040   # reference pinch thickness / diameter
        pinch = min(float(dims[0]), float(dims[1])) if kind == 'box' else \
            max(float(dims[0]), float(dims[1]))
        scale = float(np.clip(pinch / ref, 0.7, 1.5)) if pinch > 0 else 1.0
        fs, fc = fs * scale, fc * scale
    return fs, fc
