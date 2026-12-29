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
DAGGER_ITERS = 10
DAGGER_EPISODES = 16
DAGGER_EVAL_EPISODES = 20
DAGGER_POLICY_PROB_START = 0.2
DAGGER_POLICY_PROB_END = 0.8

# ---- round 2: PPO tightening + selection (T-22: 33/60 rollbacks, 3-episode best) ----
PPO_LR = 4e-5
PPO_EVAL_EPISODES = 20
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

# ---- training defaults / gate ----
TRAIN_CURRICULUM = 0
TRAIN_MAX_STEPS = 600  # round 3: expert needs ~201 steps, policy was timing out at 400
TRAIN_BC_EPISODES = 150
TRAIN_UPDATES = 80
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


def dagger_score_key(sr, placed_mean, grasp_rate, phi_mean, return_mean):
    """Selection key: placed count -> success rate -> grasp rate -> phi -> return."""
    return (round(float(placed_mean), 4), round(float(sr), 4), round(float(grasp_rate), 4),
            round(float(phi_mean), 4), round(float(return_mean), 4))


def over_force_penalty(fmax, f_safe):
    """Log-scale over-force penalty: 20 N and 276 N must not cost the same (T-22)."""
    if fmax <= f_safe:
        return 0.0
    return float(min(R_OVER_FORCE_CAP,
                     R_OVER_FORCE * np.log1p((float(fmax) - float(f_safe)) / max(float(f_safe), 1e-6))))


def force_shield_action(action, forces, grip_q, f_safe, f_crush, gripper_cmd_max=1.703):
    """Controller-layer force shield, pure NumPy so it is unit-testable without the sim.

    action: 14-dim [right(7), left(7)]; forces/grip_q/f_safe/f_crush: per-side sequences
    in SIDES order (right, left). Returns (shielded_action, triggers) where triggers is a
    per-side level: 0 none, 1 safe-level, 2 crush-level.

    Expert peak force is ~11 N, so the shield should never trigger for the expert;
    it only stops a learned policy from saturating the gripper into the object.
    """
    a = np.clip(np.asarray(action, dtype=float).reshape(-1).copy(), -1.0, 1.0)
    triggers = []
    for i in range(2):
        idx = i * 7
        f = float(np.max(np.asarray(forces[i], dtype=float))) if np.size(forces[i]) else 0.0
        fs, fc = float(f_safe[i]), float(f_crush[i])
        closure_frac = float(np.clip(float(grip_q[i]) / max(float(gripper_cmd_max), 1e-6), 0.0, 1.0))
        cmd = 0.5 * (a[idx + 6] + 1.0)
        if f > SHIELD_CRUSH_FRAC * fc:
            cmd = min(cmd, max(0.0, closure_frac - SHIELD_RELEASE_STEP))
            a[idx:idx + 6] = 0.0
            triggers.append(2)
        elif f > SHIELD_SAFE_FRAC * fs:
            cmd = min(cmd, closure_frac + 0.02)
            a[idx:idx + 3] *= SHIELD_POS_DAMP_SAFE
            triggers.append(1)
        else:
            triggers.append(0)
        a[idx + 6] = 2.0 * float(np.clip(cmd, 0.0, 1.0)) - 1.0
    return a, triggers


# ---- round 3: action rate limiting (controller layer, always on with the shield) ----
GRIPPER_RATE_STEP = 0.2   # max gripper action change per step (cmd fraction 0.1/step @50 Hz)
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
        a[idx + 6] = prev[idx + 6] + float(np.clip(a[idx + 6] - prev[idx + 6],
                                                    -GRIPPER_RATE_STEP, GRIPPER_RATE_STEP))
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
