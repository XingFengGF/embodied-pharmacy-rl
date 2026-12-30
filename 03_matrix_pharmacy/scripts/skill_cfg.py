# -*- coding: utf-8 -*-
"""v5 multi-line skill training configuration (pure NumPy, no simulator import).

Why skills: the whole-task policy failed at 0% success while the expert reached 90%.
The failure chain was BC distribution shift -> DAgger data degradation -> gripper
force-control failure (box crush threshold 18 N, expert holds 5-8 N, the policy's
saturated command crosses the threshold within tens of steps) -> PPO locked by the
KL anchor near a weak reference. Splitting the task into short skills gives each
line a dense success signal and lets lines run in parallel on separate workers.

Skill lines (each: start-state distribution + noise coverage so the end-state
distribution of one skill is covered by the start distribution of the next):
  grasp      random box pose, approach + pinch with force control only
  orient     inverted / side / tilted box, reorient to upright front-facing
  lift_carry starts already grasped (expert pre-roll), lift + transport, no drop
  place      starts in carry (expert pre-roll), align + release + retreat
  full       whole-task chained evaluation (the only line scored like the contest)
"""
from __future__ import annotations

import os

import numpy as np

# ---- worker allocation: the training machine (16 cores) never exceeded ~50% CPU
# with 5 workers; YOLO is one serial GPU worker and the GUI dragged eval 3-5x.
# Default to 11 env processes and leave headroom for the OS + YOLO + main process.
DEFAULT_WORKERS = 11
MAX_WORKERS = 12
CPU_HEADROOM_CORES = 4


def default_workers(cpu_count=None):
    """Worker count leaving CPU_HEADROOM_CORES free, clamped to [2, MAX_WORKERS]."""
    n = int(cpu_count or os.cpu_count() or 8)
    return int(max(2, min(MAX_WORKERS, n - CPU_HEADROOM_CORES)))


# name -> spec. max_steps: short episodes are the point (dense signal, more episodes).
# start_noise: extra randomization of the start state beyond the previous skill's
# end-state spread (interface alignment). target: acceptance success rate.
SKILLS = {
    'grasp': {
        'max_steps': 350, 'curriculum': 0, 'target': 0.95,
        'start': 'random_pose', 'yaw_range': 0.30, 'tilt_range': 0.10,
        'start_noise': {'yaw': 0.10, 'pos_m': 0.01},
        'success': 'grasped_and_force_ok',
        'desc': 'approach + pinch with force control, random pose',
    },
    'orient': {
        'max_steps': 450, 'curriculum': 0, 'target': 0.90,
        'start': 'abnormal_pose', 'yaw_range': 0.30, 'tilt_range': 0.10,
        'abnormal': ('inverted', 'side', 'tilted'),
        'start_noise': {'yaw': 0.10, 'pos_m': 0.01},
        'success': 'upright_front',
        'desc': 'inverted/side/tilted box -> upright, front facing -Y',
    },
    'lift_carry': {
        'max_steps': 300, 'curriculum': 1, 'target': 0.95,
        'start': 'expert_preroll:lift', 'yaw_range': 0.20, 'tilt_range': 0.05,
        'start_noise': {'yaw': 0.06, 'pos_m': 0.008},
        'success': 'lifted_no_drop',
        'desc': 'starts grasped, lift + transport without dropping',
    },
    'place': {
        'max_steps': 300, 'curriculum': 1, 'target': 0.95,
        'start': 'expert_preroll:carry', 'yaw_range': 0.20, 'tilt_range': 0.05,
        'start_noise': {'yaw': 0.06, 'pos_m': 0.008},
        'success': 'placed',
        'desc': 'starts in carry, align + release + retreat on the slot',
    },
    'full': {
        'max_steps': 900, 'curriculum': 1, 'target': 0.80,
        'start': 'episode_reset', 'yaw_range': 0.20, 'tilt_range': 0.05,
        'start_noise': {'yaw': 0.0, 'pos_m': 0.0},
        'success': 'all_placed',
        'desc': 'whole-task chained evaluation (contest-like scoring)',
    },
}
SKILL_ORDER = ('grasp', 'orient', 'lift_carry', 'place', 'full')
# relative worker share per line when allocating a pool
SKILL_WORKER_SHARE = {'grasp': 3, 'orient': 2, 'lift_carry': 2, 'place': 2, 'full': 2}


def allocate_workers(total, skills=SKILL_ORDER):
    """Split `total` env processes across skill lines by share, >=1 each if possible."""
    total = int(total)
    skills = [s for s in skills if s in SKILLS]
    if total <= 0 or not skills:
        return {s: 0 for s in skills}
    if total < len(skills):
        return {s: (1 if i < total else 0) for i, s in enumerate(skills)}
    share = np.array([SKILL_WORKER_SHARE[s] for s in skills], dtype=float)
    raw = share / share.sum() * total
    alloc = np.maximum(1, np.floor(raw).astype(int))
    while alloc.sum() > total:  # trim from the largest allocation above 1
        i = int(np.argmax(np.where(alloc > 1, alloc, 0)))
        alloc[i] -= 1
    while alloc.sum() < total:  # give to the line furthest below its share
        i = int(np.argmax(raw - alloc))
        alloc[i] += 1
    return {s: int(a) for s, a in zip(skills, alloc)}


# ---- v5 reward redesign -------------------------------------------------
# Old design faults: crush -20 with termination made crushing a cheap exit;
# over-force penalty capped at 1/step gave no gradient between 18 N and 1000 N;
# lift/orient/place milestones were unreachable so only grasp+phi shaped behaviour.
R_CRUSH_V5 = 60.0            # was 20: crushing must never pay
R_FELL_V5 = 40.0
CRUSH_REMAINING_TIME_FRAC = 1.0  # terminal crush/fell also pays the remaining
#                                  per-step time+no-grasp cost, so ending the
#                                  episode early saves nothing
R_OVER_FORCE_V5 = 0.35       # uncapped: grows with overshoot ratio (see below)
LIFT_SHAPE_K = 30.0          # reward per metre of held-object height gain
LIFT_SHAPE_MAX_Z = 0.15      # shaping saturates 15 cm above grasp height
GRASP_NO_LIFT_GRACE = 40     # steps held without lift before the ramp starts
R_GRASP_NO_LIFT = 0.02       # per-step base, grows linearly with overstay
R_GRASP_NO_LIFT_CAP = 0.50


def over_force_penalty_v5(fmax, f_safe):
    """Uncapped over-force penalty: 20 N, 200 N and 2000 N must cost very differently.

    Quadratic in the overshoot ratio so the gradient steepens as force grows;
    at f_safe=10: 18 N -> 0.22, 50 N -> 5.6, 200 N -> 126 per step."""
    fmax, f_safe = float(fmax), max(float(f_safe), 1e-6)
    if fmax <= f_safe:
        return 0.0
    ratio = (fmax - f_safe) / f_safe
    return float(R_OVER_FORCE_V5 * ratio * ratio + 0.05 * ratio)


def terminal_penalty(fail, steps, max_steps, r_time=0.01, r_no_grasp=0.03):
    """Crush/fell penalty including the remaining episode's unavoidable step costs,
    so terminating early is never cheaper than continuing carefully."""
    base = R_CRUSH_V5 if fail == 'crush' else R_FELL_V5
    remaining = max(0, int(max_steps) - int(steps))
    return float(base + CRUSH_REMAINING_TIME_FRAC * remaining * (r_time + r_no_grasp))


def lift_shaping(prev_z_rel, z_rel):
    """Continuous lift shaping: reward held-object height gain, saturating at
    LIFT_SHAPE_MAX_Z. Only positive gains pay (max-progress is tracked by caller
    via prev_z_rel = best height so far), so bobbing cannot farm reward."""
    prev = min(max(float(prev_z_rel), 0.0), LIFT_SHAPE_MAX_Z)
    now = min(max(float(z_rel), 0.0), LIFT_SHAPE_MAX_Z)
    return float(LIFT_SHAPE_K * max(0.0, now - prev))


def grasp_no_lift_penalty(held_steps):
    """Escalating per-step penalty for holding without lifting (timeout_grasp_no_lift
    was 52% of failures): 0 during grace, then linear ramp to the cap."""
    over = int(held_steps) - GRASP_NO_LIFT_GRACE
    if over <= 0:
        return 0.0
    return float(min(R_GRASP_NO_LIFT_CAP, R_GRASP_NO_LIFT * (1.0 + over / 25.0)))


# ---- gripper hard clamp (command layer, stacks with the predictive shield) ----
HARD_CLAMP = True
HARD_CLAMP_SAFE_FRAC = 1.0    # measured force >= F_safe: closing command frozen
HARD_CLAMP_ESTOP_FRAC = 0.75  # force >= 0.75*F_crush: contact e-stop, micro-release
HARD_CLAMP_RELEASE_STEP = 0.15


def hard_clamp_action(action, forces, grip_q, f_safe, f_crush, gripper_cmd_max=1.703):
    """Hard command-layer clamp from MEASURED force (not prediction).

    The predictive shield slows closing before contact; this layer is the last
    line: once measured force reaches F_safe the closing command may not exceed
    the current closure, and at 0.75*F_crush it micro-releases. v6: the arm
    delta is NOT frozen at e-stop -- freezing it (v5) also froze the retreat
    that un-jams a wedged finger, so force stayed high while the expert/policy
    kept commanding into the clamp (ablation: clamp ON had higher peak force
    than OFF, albeit on non-identical weights). Expert holds 5-8 N against
    F_safe=10 N, so it never fires for the expert. Returns (action, levels)."""
    a = np.clip(np.asarray(action, dtype=float).reshape(-1).copy(), -1.0, 1.0)
    levels = []
    for i in range(2):
        idx = i * 7
        f = float(np.max(np.asarray(forces[i], dtype=float))) if np.size(forces[i]) else 0.0
        fs, fc = float(f_safe[i]), float(f_crush[i])
        closure = float(np.clip(float(grip_q[i]) / max(float(gripper_cmd_max), 1e-6), 0.0, 1.0))
        cmd = 0.5 * (a[idx + 6] + 1.0)
        if f >= HARD_CLAMP_ESTOP_FRAC * fc:
            cmd = min(cmd, max(0.0, closure - HARD_CLAMP_RELEASE_STEP))
            levels.append(2)
        elif f >= HARD_CLAMP_SAFE_FRAC * fs:
            cmd = min(cmd, closure)
            levels.append(1)
        else:
            levels.append(0)
        a[idx + 6] = 2.0 * float(np.clip(cmd, 0.0, 1.0)) - 1.0
    return a, levels


# ---- skill success criteria (pure, on an env-state dict) -----------------
def skill_success(skill, state):
    """state keys: grasped, lifted, oriented, placed, all_placed, dropped,
    peak_force, f_crush, held, up_z, cos_front. Missing keys count as False/0."""
    if state.get('peak_force', 0.0) > state.get('f_crush', float('inf')):
        return False
    if skill == 'grasp':
        return bool(state.get('grasped')) and bool(state.get('held'))
    if skill == 'orient':
        return bool(state.get('held')) and float(state.get('up_z', 0.0)) > 0.97 \
            and float(state.get('cos_front', 0.0)) > 0.94
    if skill == 'lift_carry':
        return bool(state.get('lifted')) and not state.get('dropped')
    if skill == 'place':
        return bool(state.get('placed'))
    if skill == 'full':
        return bool(state.get('all_placed'))
    raise ValueError('unknown skill %r' % (skill,))


def chained_success_estimate(per_skill_rates):
    """Product of skill rates: the interface-alignment reality check
    (0.95^3 = 0.86). Missing skills count as 0."""
    p = 1.0
    for s in ('grasp', 'lift_carry', 'place'):
        p *= float(per_skill_rates.get(s, 0.0))
    return p


# ---- v6: expert-demo gate + abnormal-pose candidate rule ------------------
# v5 round-0 (pure expert) collect_success was grasp 0.31 / orient 0.00 /
# lift_carry 0.29 while the whole-task expert scored 20/20: the skill envs,
# not the learner, were broken, yet BC trained on the bad demos anyway.
# A line whose expert demos fall below this gate must not train.
EXPERT_GATE = 0.90


def expert_candidate_ok(up_z, psi_rad, front_conf, geom_conf=0.0,
                        allow_abnormal=False):
    """Pure form of the expert's candidate filter (clutter_expert._candidates).

    Normal mode rejects up_z < 0.80 (inverted/side boxes are never selected --
    this, not random-pose range, is why orient collect_success was exactly 0)
    and requires the front azimuth psi in [-55, 32] deg with a confident front.
    Abnormal mode (orient skill demos) accepts any up_z and any psi: an
    inverted box has psi ~= 180 deg by construction, a side box psi ~= +-90.
    """
    import math
    if not allow_abnormal and float(up_z) < 0.80:
        return False
    conf_ok = float(front_conf) >= 0.35 or float(geom_conf) >= 0.6
    if allow_abnormal:
        return conf_ok
    return conf_ok and -math.radians(55.0) <= float(psi_rad) <= math.radians(32.0)


def gate_pass(collect_success, gate=EXPERT_GATE):
    return float(collect_success) >= float(gate)
