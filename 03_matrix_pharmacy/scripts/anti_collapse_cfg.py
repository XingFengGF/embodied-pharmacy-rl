# -*- coding: utf-8 -*-
"""Anti-collapse configuration shared by env / PPO / training / eval / self-test.

Pure NumPy (no motrixsim import) so `test_anti_collapse.py` can run without the simulator.
Implements the expert "anti-collapse" patch spec (2026-12-28):
- exploration noise std 0.04-0.20 (arm), lower for gripper dims (0.02-0.06)
- weighted Huber BC (pos 2, rot 1, gripper 4)
- reward scale: K_PHI 20->5, place 120->10, R_NO_GRASP 0.20->0.03
- PPO KL gate 0.02 / rollback 0.08, smaller entropy coef and KL anchor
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
KL_REF_BETA = 0.1
KL_GATE = 0.02
KL_ROLLBACK = 0.08

# ---- reward scale ----
K_PHI = 5.0
R_PLACE = 10.0
R_NO_GRASP = 0.03

# ---- BC loss ----
BC_WEIGHTS = np.array([2, 2, 2, 1, 1, 1, 4, 2, 2, 2, 1, 1, 1, 4], dtype=float)
HUBER_DELTA = 1.0

# ---- DAgger ----
DAGGER_ITERS = 8
DAGGER_EPISODES = 12
DAGGER_EVAL_EPISODES = 20
DAGGER_POLICY_PROB_START = 0.2
DAGGER_POLICY_PROB_END = 0.8

# ---- training defaults / gate ----
TRAIN_CURRICULUM = 0
TRAIN_MAX_STEPS = 400
TRAIN_BC_EPISODES = 100
TRAIN_UPDATES = 60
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
