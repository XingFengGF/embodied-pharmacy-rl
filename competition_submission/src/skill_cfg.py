# VENDORED COPY of 03_matrix_pharmacy/scripts/skill_cfg.py -- do not edit here.
# v10: submission and dev side share ONE selector implementation;
# sync by copying the dev file over this one (test_v10_iii
# asserts byte-identity below this header in the merged tree).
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

import math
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


# ---- v9: seed blocks must not overlap (selection != decision) -------------
# v8 review: train_skills selection eval, eval_chained and the expert eval in
# doc 21 all used seed base 950000, so the 2027-01-08 decision would be made
# on the very seeds checkpoints were selected on (seed overfitting). Blocks:
#   selection  950000..950999  train_skills per-round eval / checkpoint pick
#   decision   970000..970999  2027-01-08 gate + eval_chained default
# Training/collect seeds stay < 100000 (args.seed + round*10000). Any run
# whose seed base falls in the selection block is NOT a decision measurement.
SELECTION_SEED_BASE = 950000
SELECTION_SEED_END = 950999
DECISION_SEED_BASE = 970000
DECISION_SEED_END = 970999


def seed_block_name(seed_base):
    """Label a seed base: 'selection' / 'decision' / 'other' (v9)."""
    s = int(seed_base)
    if SELECTION_SEED_BASE <= s <= SELECTION_SEED_END:
        return 'selection'
    if DECISION_SEED_BASE <= s <= DECISION_SEED_END:
        return 'decision'
    return 'other'


# ---- v7: expert phase timeouts are the horizon yardstick ------------------
# Mirror of the t_phase bounds in clutter_expert._ArmExpert.act (a synthetic
# check parses those literals and asserts they still match this table, so the
# two cannot drift silently). A skill horizon shorter than the timeout sum of
# the expert phases on its success path truncates slow-but-valid demos and
# turns them into false collect failures: v6 grasp 350 < close alone (380),
# lift_carry 300 < lift+air+reorient+carry (80+140+160+180=560).
EXPERT_PHASE_TIMEOUTS = {
    # v24 (68号 timeout bottleneck): descend 140 -> 240. The expert
    # descend timeout went to 240 in v20 (descend_ctrl.
    # descend_timeout, slow staged approach) but this mirror stayed
    # 140 -- the synthetic mirror check parses `t_phase > N`
    # literals and descend's bound is a function call, so the drift
    # was invisible. Grasp horizon was 680 < clean-path timeout sum
    # 140+240+380=760: slow-but-valid attempts + one retry could
    # not fit by construction. Corrected mirror: grasp 780.
    'select': 160, 'pregrasp': 140, 'descend': 240, 'close': 380,
    'lift': 80, 'air': 140, 'reorient': 160, 'carry': 180,
    'lower': 45, 'retreat': 60, 'hold': 15,
}
# Success path per skill (select excluded for grasp: at the observe pose the
# pick is immediate or it is a perception/rescan failure, not grasp skill;
# rescan cycles and grasp retries are recovery, not the clean path).
SKILL_PHASE_PATHS = {
    'grasp': ('pregrasp', 'descend', 'close'),
    'lift_carry': ('lift', 'air', 'reorient', 'carry'),
    # v12: orient clean path (select excluded, as for grasp). The old flat
    # 450 horizon was shorter than this path's timeout sum (1040), so any
    # close retry (~900 steps observed) timed out by construction -- the
    # gate measured the horizon, not expert capability (29 diagnosis).
    'orient': ('pregrasp', 'descend', 'close', 'lift', 'air', 'reorient'),
}
# One full close-retry cycle: failed close -> select (retreat + observe)
# -> pregrasp -> descend -> close again. Orient's horizon must contain
# the clean path PLUS one such cycle, or a single jammed pinch (side
# boxes, 25 mm tall) is an automatic timeout.
RETRY_CYCLE_PHASES = ('select', 'pregrasp', 'descend', 'close')


def _phase_timeout(phase):
    # v24 ablation: EPR_HORIZON_V23=1 restores the pre-v24 mirror
    # (descend counted 140) so diagnose can attribute timeout
    # recovery to horizon vs approach speed. Default: true 240.
    if phase == 'descend' and os.environ.get('EPR_HORIZON_V23') == '1':
        return 140
    return EXPERT_PHASE_TIMEOUTS[phase]


RETRY_CYCLE_STEPS = int(sum(_phase_timeout(p)
                            for p in RETRY_CYCLE_PHASES))       # 920
# Selector confirm window (5) + handover jitter (<=3) + slack: a success that
# lands exactly on the timeout sum must still be confirmable in-chain.
SKILL_HORIZON_MARGIN = 20


def skill_horizon(skill):
    """max_steps for a skill = expert phase-timeout sum + handover margin.

    Orient additionally carries one full close-retry cycle (v12): its
    start poses jam the pinch far more often than upright grasp, and a
    horizon with no retry budget converts recoverable jams into timeouts.
    """
    steps = sum(_phase_timeout(p) for p in SKILL_PHASE_PATHS[skill])
    if skill == 'orient':
        steps += RETRY_CYCLE_STEPS
    return int(steps + SKILL_HORIZON_MARGIN)


# Pre-roll (expert drives to the skill start phase) gets its OWN step budget,
# independent of the skill horizon: v6 ran it inside env.max_steps=300, so a
# place pre-roll (select..reorient clean-path sum 1200) was truncated by the
# very horizon it was supposed to precede.
# v12: budget = clean path + one close-retry cycle. Place gate-A pre-roll
# failed 3% with no reason recorded; a single jammed close retry (~820
# timeout-sum steps) inside a 1200 budget truncates a recovering expert
# exactly like the old orient horizon did. Failures are now also reasoned
# (skill_env.preroll_fail_reason) so the next 3% is attributable.
PREROLL_PHASE_PATH = ('select', 'pregrasp', 'descend', 'close',
                      'lift', 'air', 'reorient')
PREROLL_MAX_STEPS = int(sum(_phase_timeout(p)
                            for p in PREROLL_PHASE_PATH)
                        + RETRY_CYCLE_STEPS)

# ---- v7: lift_carry success = arrival in the carry distribution ----------
# v6 success was ever_lifted (+5 cm over z0): the skill ended just above the
# bin, while place training starts in the carry phase (post-reorient, en
# route to / above the pad) -- chained, place saw a start distribution it was
# never trained on. Success now requires the held box near ITS arm's assigned
# pad at carry height, a state place demos pass through on every carry.
#   dist: pad radius is 0.045 m; expert carry ends with TCP within 0.014 m of
#         place_high (object centre ~over the pad), so 0.05 m is reachable
#         with margin yet still "above the pad", not merely "left the bin".
#   clearance: object-centre height above its resting centre on the pad
#         (slot_z + half_h). Expert place_high clearance is 0.085 m; the band
#         [0.035, 0.13] excludes dragging/placed-height pass-bys and the air
#         point (~0.18 m clearance), which place demos never visit over a pad.
CARRY_READY_MAX_DIST_XY_M = 0.05
CARRY_READY_MIN_CLEARANCE_M = 0.035
CARRY_READY_MAX_CLEARANCE_M = 0.13


def carry_ready(dist_xy_m, clearance_m):
    """Pure carry-distribution arrival test (see constants above)."""
    try:
        d, c = float(dist_xy_m), float(clearance_m)
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(d) and np.isfinite(c)):
        return False
    return bool(d <= CARRY_READY_MAX_DIST_XY_M
                and CARRY_READY_MIN_CLEARANCE_M <= c
                <= CARRY_READY_MAX_CLEARANCE_M)


# name -> spec. max_steps: short episodes are the point (dense signal, more episodes),
# but never shorter than the expert phase-timeout sum on the success path.
# start_noise: extra randomization of the start state beyond the previous skill's
# end-state spread (interface alignment). target: acceptance success rate.
SKILLS = {
    'grasp': {
        'max_steps': skill_horizon('grasp'), 'curriculum': 0, 'target': 0.95,
        'start': 'random_pose', 'yaw_range': 0.30, 'tilt_range': 0.10,
        'start_noise': {'yaw': 0.10, 'pos_m': 0.01},
        'success': 'grasped_and_force_ok',
        'desc': 'approach + pinch with force control, random pose',
    },
    'orient': {
        # v12: clean path + one retry cycle + 20 margin; v24 descend
        # mirror 240 -> 1140 + 920 + 20 = 2080 (was 1880)
        # (was flat 450: no retry budget, side timeout 97% by construction)
        'max_steps': skill_horizon('orient'), 'curriculum': 0, 'target': 0.90,
        'start': 'abnormal_pose', 'yaw_range': 0.30, 'tilt_range': 0.10,
        'abnormal': ('inverted', 'side', 'tilted'),
        'start_noise': {'yaw': 0.10, 'pos_m': 0.01},
        'success': 'upright_front',
        # v13 (user decision 2026-12-30, plan 2): orient deferred until
        # 2027-01-01 confirms whether official placement checks
        # orientation. Deferred lines do not block grasp/lift/place
        # training and need no checkpoint; abnormal boxes route to the
        # expert fallback in the selector.
        'deferred': True,
        'desc': 'inverted/side/tilted box -> upright, front facing -Y',
    },
    'lift_carry': {
        'max_steps': skill_horizon('lift_carry'), 'curriculum': 1, 'target': 0.95,
        'start': 'expert_preroll:lift', 'yaw_range': 0.20, 'tilt_range': 0.05,
        'start_noise': {'yaw': 0.06, 'pos_m': 0.008},
        'success': 'carry_ready_no_drop',
        'desc': 'starts grasped, lift + reorient + carry to above own pad',
    },
    'place': {
        'max_steps': 300, 'curriculum': 1, 'target': 0.95,
        'start': 'expert_preroll:carry', 'yaw_range': 0.20, 'tilt_range': 0.05,
        'start_noise': {'yaw': 0.06, 'pos_m': 0.008},
        'success': 'placed',
        'desc': 'starts in carry, align + release + retreat on the slot',
    },
    'full': {
        # v10: contest clock 50 Hz x 180 s (CHAINED_STEP_BUDGET below).
        # 900 was the parallel expert's horizon; the serial selector needs
        # up to 6640 clean-path steps for 4 boxes and timed out at 900.
        'max_steps': 9000, 'curriculum': 1, 'target': 0.80,
        'start': 'episode_reset', 'yaw_range': 0.20, 'tilt_range': 0.05,
        'start_noise': {'yaw': 0.0, 'pos_m': 0.0},
        'success': 'all_placed',
        'desc': 'whole-task chained evaluation (contest-like scoring)',
    },
}
SKILL_ORDER = ('grasp', 'orient', 'lift_carry', 'place', 'full')
DEFERRED_SKILLS = tuple(s for s in SKILL_ORDER
                        if SKILLS[s].get('deferred'))
ACTIVE_SKILL_ORDER = tuple(s for s in SKILL_ORDER
                           if s not in DEFERRED_SKILLS)

# ---- v17: scene generalization tiers -------------------------------------
# Gate B measures ONE randomization cell (grasp yaw +-0.30 rad, tilt
# +-0.10 rad); the finals scene/medicines may differ entirely, so a
# policy/expert tuned to that cell has unknown margin outside it.
# Tiers widen the cell in steps so degradation is measured, not
# discovered: current = gate B as-is, extended = plausible finals
# drift, stress = beyond-spec probe (failure here is information,
# not a gate). pos_xy_m is an ADDITIONAL uniform xy perturbation
# (metres, +-) on top of start_noise['pos_m'] gaussian jitter,
# applied in skill_env._randomize_poses and clipped to the bin.
SCENE_TIERS = {
    'current':  {'yaw_range': 0.30, 'tilt_range': 0.10, 'pos_xy_m': 0.0},
    'extended': {'yaw_range': 0.45, 'tilt_range': 0.15, 'pos_xy_m': 0.015},
    'stress':   {'yaw_range': 0.60, 'tilt_range': 0.20, 'pos_xy_m': 0.030},
}
SCENE_TIER_ORDER = ('current', 'extended', 'stress')


def apply_scene_tier(spec, tier):
    """Skill spec copy under a scene tier. 'current' returns the spec
    unchanged (pos_xy_m=0): gate-B behaviour and RNG draw sequence
    are bit-identical, and lift_carry/place keep their narrower
    0.20/0.05 baseline -- the tier table is written against the
    grasp cell. extended/stress override yaw/tilt/pos_xy for any
    skill (for pre-roll skills this widens the pre-roll grasp too,
    which is the point: the handover distribution widens with it)."""
    if tier not in SCENE_TIERS:
        raise ValueError('unknown scene tier %r (want %s)'
                         % (tier, '/'.join(SCENE_TIER_ORDER)))
    out = dict(spec)
    if tier == 'current':
        out['pos_xy_m'] = 0.0
        return out
    out.update(SCENE_TIERS[tier])
    return out
# relative worker share per line when allocating a pool
SKILL_WORKER_SHARE = {'grasp': 3, 'orient': 2, 'lift_carry': 2, 'place': 2, 'full': 2}

# ---- v10: chained (selector) step budget = contest clock ------------------
# The selector is SERIAL per box: one slow clean path is grasp 780 +
# lift_carry 580 + place 300 = 1660 steps, four boxes 6640 worst case
# (v24: grasp 680 -> 780, descend-timeout mirror correction).
# v12: orient (2080, incl. one retry cycle) substitutes for grasp on
# abnormal boxes, so an abnormal box's worst case is 2080+580+300=2960
# and four abnormal boxes (11840) EXCEED the 9000 contest budget: the
# chained selector's global budget + per-box reserve truncates retries
# on later boxes. That is the contest clock speaking, not a bug -- a
# clean orient pass is ~200-400 steps; 2080 is the timeout-sum ceiling
# the gate needs to measure capability instead of the horizon.
# v7-v9 chained eval defaulted to 3600 and SkillEnv.reset() then overwrote
# it back to full's 900 anyway, so the selector timed out at 18 s while the
# parallel expert (~409 steps) looked fine -- a pure budget artefact.
# The contest budget is 180 s; at the 50 Hz control rate that is 9000
# steps, which covers the 6640 clean-path worst case plus retries, and is
# the ONLY budget either chained mode (selector or expert) may use, so the
# two are measured on the same clock. Re-derive on 2027-01-01 if the
# official control frequency differs from 50 Hz.
CONTROL_HZ = 50
CONTEST_TIME_LIMIT_S = 180
CHAINED_STEP_BUDGET = CONTROL_HZ * CONTEST_TIME_LIMIT_S          # 9000
SERIAL_BOX_WORST_STEPS = (SKILLS['grasp']['max_steps']
                          + SKILLS['lift_carry']['max_steps']
                          + SKILLS['place']['max_steps'])        # 1660
SERIAL_WORST_STEPS_4BOX = 4 * SERIAL_BOX_WORST_STEPS             # 6640
# abnormal box: orient replaces grasp in the serial chain (v12 horizon)
SERIAL_ABNORMAL_BOX_WORST_STEPS = (SKILLS['orient']['max_steps']
                                   + SKILLS['lift_carry']['max_steps']
                                   + SKILLS['place']['max_steps'])  # 2960
SERIAL_ABNORMAL_WORST_4BOX = 4 * SERIAL_ABNORMAL_BOX_WORST_STEPS  # 11840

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
# v7 dual caliber. The 2027-01-08 switch line counts ANY episode whose peak
# force exceeds 18 N as failed, whole-episode. v6 skill_success only compared
# peak against f_crush (box 18 N but bottle 30 N, and scaled by the robot
# profile's force_scale), and eval_clutter scored placed-only, so a 25 N
# "success" passed both. Every evaluator now reports BOTH:
#   placed_success  task predicate only (did the box end up placed/held/...)
#   force_success   placed_success AND peak_force <= FORCE_LIMIT_N
#                   (and <= f_crush when the scene declares a stricter one)
# skill_success keeps its old name/role (selector transitions, BC data gate)
# and is the force caliber. Exactly 18.0 N passes; > 18.0 fails.
FORCE_LIMIT_N = 18.0


def force_ok(state, limit=FORCE_LIMIT_N):
    peak = float(state.get('peak_force', 0.0) or 0.0)
    cap = min(float(limit), float(state.get('f_crush', float('inf'))))
    return peak <= cap


def skill_placed_success(skill, state):
    """Task predicate only, force ignored. state keys: grasped, lifted,
    placed, all_placed, dropped, held, up_z, cos_front, and for
    lift_carry either carry_ready or (carry_dist_xy, carry_clearance_m)
    -- a legacy {'lifted': True} state no longer passes lift_carry:
    +5 cm over the bin is not the carry distribution."""
    if skill == 'grasp':
        return bool(state.get('grasped')) and bool(state.get('held'))
    if skill == 'orient':
        return bool(state.get('held')) and float(state.get('up_z', 0.0)) > 0.97 \
            and float(state.get('cos_front', 0.0)) > 0.94
    if skill == 'lift_carry':
        if not state.get('held') or state.get('dropped'):
            return False
        if 'carry_ready' in state:
            return bool(state.get('carry_ready'))
        return carry_ready(state.get('carry_dist_xy'),
                           state.get('carry_clearance_m'))
    if skill == 'place':
        return bool(state.get('placed'))
    if skill == 'full':
        return bool(state.get('all_placed'))
    raise ValueError('unknown skill %r' % (skill,))


def skill_success(skill, state):
    """Force caliber: placed predicate AND peak force within the 18 N line."""
    return skill_placed_success(skill, state) and force_ok(state)


def dual_success(skill, state):
    placed = skill_placed_success(skill, state)
    ok = force_ok(state)
    return {'placed_success': bool(placed),
            'force_success': bool(placed and ok),
            'force_ok': bool(ok),
            'peak_force': float(state.get('peak_force', 0.0) or 0.0),
            'force_limit_n': FORCE_LIMIT_N}


def expert_terminal_fail(phases, fail_reasons, t_phase_max=0):
    """v25 (71号: done记timeout): expert 'done' is a TERMINAL phase,
    not success. Per-arm done is entered with failed=True on attempts
    exhausted / no_target / close_failed / over_force /
    descend_contact / place_blocked, or non-failed when all its tasks
    are placed; the arm then holds pose with gripper open and never
    leaves done. Skill success stays the predicate above (grasp =
    currently held AND fmin >= 2.5N, force caliber on top) -- done
    must never count as success (a failed arm is done empty-handed).
    But an expert-only episode whose BOTH arms are done can never
    change outcome, yet the env only terminates on all-placed /
    crush / fell / horizon, so it burned the full horizon and was
    recorded 'timeout'. Return the honest fail label for early
    termination, or None to keep running: one arm done + other
    working keeps running; both done non-failed waits 25 steps for
    the placement-hold window (mirrors clutter_expert main runner),
    then 'expert_done_no_success' (predicate never fired)."""
    vals = list((phases or {}).values())
    if not vals or any(p != 'done' for p in vals):
        return None
    reasons = sorted({str(r) for r in (fail_reasons or []) if r})
    if reasons:
        return 'expert_failed:' + '+'.join(reasons)
    if int(t_phase_max or 0) > 25:
        return 'expert_done_no_success'
    return None


def dual_rates(stats):
    """Aggregate per-episode stat dicts into both calibers.

    Each stat needs peak_force and either placed_success/force_success or a
    legacy 'success' (treated as placed; force caliber then derived from
    peak_force). Returns rates plus the placed-but-over-force count, which
    is exactly the gap the two calibers exist to expose."""
    stats = list(stats)
    n = len(stats)
    if not n:
        return {'episodes': 0, 'placed_success_rate': 0.0,
                'force_success_rate': 0.0, 'placed_but_force_fail': 0,
                'force_over_limit_rate': 0.0}
    placed = force = over = 0
    for st in stats:
        p = bool(st.get('placed_success', st.get('success', False)))
        peak = float(st.get('force_peak_force',
                            st.get('peak_force', 0.0)) or 0.0)
        f = bool(st['force_success']) if 'force_success' in st \
            else bool(p and peak <= FORCE_LIMIT_N)
        placed += p
        force += f
        over += peak > FORCE_LIMIT_N
    return {'episodes': n,
            'placed_success_rate': round(placed / n, 4),
            'force_success_rate': round(force / n, 4),
            'placed_but_force_fail': int(placed - force),
            'force_over_limit_rate': round(over / n, 4)}


def peak_step_hist(stats):
    """Frame distribution of the force peak (reset spike vs contact spike)."""
    steps = [int(st.get('peak_step', -1)) for st in stats]
    return {'0-2': int(sum(1 for x in steps if 0 <= x <= 2)),
            '3-10': int(sum(1 for x in steps if 3 <= x <= 10)),
            '11-50': int(sum(1 for x in steps if 11 <= x <= 50)),
            '>50': int(sum(1 for x in steps if x > 50)),
            'unknown': int(sum(1 for x in steps if x < 0))}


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


# ---- v7: tilted-box grasp height, continuous in up_z ---------------------
# Upright estimate z = top_z - half_h + z_off trusts the perceived top face
# (robust to centre-z bias) but assumes extent_z == half_h. Tilted, the true
# extent |R|*half exceeds half_h, so the upright formula pinches above centre
# (up_z=0.88 tilted about the long axis: ~2 cm high, near the top edge).
# v6 switched to centre height only below up_z=0.80, leaving the whole
# 0.80..1.0 band on the upright formula with a step at 0.80. Blend the two
# estimators with a smoothstep in up_z: full top-trust at/above the orient
# upright threshold 0.97, full centre-trust at/below the abnormal threshold
# 0.80, continuous (value and slope) in between.
GRASP_Z_CENTER_UP_Z = 0.80
GRASP_Z_UPRIGHT_UP_Z = 0.97


def grasp_z(center_z, top_z, half_h, z_off, up_z):
    """TCP grasp height for a box at centre height center_z (see above)."""
    z_center = float(center_z) + float(z_off)
    if top_z is None:
        return z_center
    z_upright = float(top_z) - float(half_h) + float(z_off)
    t = (float(up_z) - GRASP_Z_CENTER_UP_Z) / \
        (GRASP_Z_UPRIGHT_UP_Z - GRASP_Z_CENTER_UP_Z)
    t = min(1.0, max(0.0, t))
    w = t * t * (3.0 - 2.0 * t)          # smoothstep
    return float(w * z_upright + (1.0 - w) * z_center)


# ---- v7: collect accounting with pre-roll failures separated --------------
def collect_stats(stats):
    """Success accounting for skill episodes.

    A pre-roll failure means the expert never reached the skill start phase:
    the episode is not a skill demo and not a skill failure. It must not
    enter BC (train_skills already filtered that) and must not dilute the
    collect_success denominator (v6 did, so a broken pre-roll read as a bad
    skill and could BLOCK a line for the wrong reason). It is reported on
    its own as preroll_fail_rate, which the expert gate checks separately.
    collect_success is 0.0 when no usable episode exists (gate then fails).
    """
    stats = list(stats)
    usable = [st for st in stats if st.get('preroll_ok', True)]
    return {
        'episodes': len(stats),
        'usable': len(usable),
        'preroll_fail_rate': (float(np.mean(
            [not st.get('preroll_ok', True) for st in stats])) if stats else 0.0),
        'collect_success': (float(np.mean(
            [bool(st['force_success']) if 'force_success' in st else
             bool(st.get('success')) and float(
                 st.get('force_peak_force', st.get('peak_force', 0.0))
                 or 0.0) <= FORCE_LIMIT_N for st in usable]))
            if usable else 0.0),
    }


def expert_gate_ok(stats, gate=EXPERT_GATE):
    """Round-0 gate: usable-demo success AND pre-roll reliability both pass.
    Excluding pre-roll failures from the denominator must not let a line
    whose expert usually cannot even reach the start phase train on the
    biased survivors."""
    cs = collect_stats(stats)
    return bool(cs['usable'] > 0
                and gate_pass(cs['collect_success'], gate)
                and cs['preroll_fail_rate'] <= 1.0 - float(gate) + 1e-9)


# ---- v7: force-spike attribution over reset + skill -----------------------
def summarize_reset_trace(trace):
    """Peak of the pre-handover force trace [(phase, force), ...].

    Step numbering: skill steps are 0,1,2,...; reset/pre-roll samples are
    negative, counting back from handover (last reset sample = -1), and each
    sample carries a phase tag ('env_reset_hold', 'randomize_hold',
    'preroll', 'jitter', 'restore_hold'). A peak at a negative step is a
    reset penetration / teleport / pre-roll spike, not grasp contact --
    v6 only sampled skill steps, so those spikes were invisible in the
    peak_step histogram (or surfaced unexplained at step 0)."""
    trace = list(trace)
    if not trace:
        return {'peak_force': 0.0, 'peak_step': None, 'peak_phase': None,
                'first_forces': []}
    idx = int(np.argmax([float(f) for _ph, f in trace]))
    return {
        'peak_force': float(trace[idx][1]),
        'peak_step': int(idx - len(trace)),   # last reset sample = -1
        'peak_phase': str(trace[idx][0]),
        'first_forces': [round(float(f), 2) for _ph, f in trace[:10]],
    }


def merge_peak(reset_summary, skill_peak_force, skill_peak_step):
    """Overall episode peak from reset trace + skill steps (see above for the
    signed step convention; skill peak_step is -1 when no skill step ran)."""
    r_peak = float(reset_summary.get('peak_force', 0.0))
    if r_peak > float(skill_peak_force):
        return {'peak_force': r_peak,
                'peak_step': reset_summary.get('peak_step'),
                'peak_phase': reset_summary.get('peak_phase')}
    return {'peak_force': float(skill_peak_force),
            'peak_step': int(skill_peak_step), 'peak_phase': 'skill'}

# ---- v7: per-scene-type gate ---------------------------------------------
# v6 diagnose already split orient into inverted/side/tilted, but the
# train_skills round-0 gate judged the pooled average: orient could pass at
# 0.90 with side=0.70 hidden by inverted=1.00, and BC then trained on the
# poisoned slice. The gate is now per scene type, judged on the force
# caliber, and a scene type with zero episodes fails (unverified != passed).
def expected_scenes(skill):
    spec = SKILLS[skill]
    return tuple(spec['abnormal']) if spec.get('abnormal') else ('normal',)


def gate_by_scene(stats, skill, gate=EXPERT_GATE):
    """stats: per-episode dicts with scene_type + dual fields.
    Returns {scene: {episodes, placed/force rates, pass}} plus '_pass'."""
    out = {}
    all_pass = True
    for scene in expected_scenes(skill):
        cell = [st for st in stats if st.get('scene_type', 'normal') == scene]
        usable = [st for st in cell if st.get('preroll_ok', True)]
        rates = dual_rates(usable)
        preroll_fail = (1.0 - len(usable) / len(cell)) if cell else 1.0
        ok = bool(usable) and rates['force_success_rate'] >= float(gate) \
            and preroll_fail <= 1.0 - float(gate) + 1e-9
        out[scene] = dict(rates, episodes=len(cell), usable=len(usable),
                          preroll_fail_rate=round(preroll_fail, 4), pass_=ok)
        all_pass = all_pass and ok
    # unexpected scene labels are reported, never silently pooled away
    for scene in sorted({st.get('scene_type', 'normal') for st in stats}
                        - set(expected_scenes(skill))):
        out[scene] = dict(dual_rates(
            [st for st in stats if st.get('scene_type', 'normal') == scene]),
            pass_=False)
        all_pass = False
    out['_pass'] = bool(all_pass)
    out['_gate'] = float(gate)
    return out


def scene_breakdown_str(gate_report):
    """Compact 'inverted:0.92/16;side:...' cell for metrics.csv (force rate)."""
    parts = []
    for scene, cell in gate_report.items():
        if scene.startswith('_'):
            continue
        parts.append('%s:%.3f/%d' % (scene, cell['force_success_rate'],
                                     cell['episodes']))
    return ';'.join(parts)


def resolve_policy_prob(policy_prob, skill=None):
    """policy_prob may be a scalar or {skill: prob}. v6 dispatch() indexed a
    dict with an undefined name and crashed; resolve explicitly instead."""
    if isinstance(policy_prob, dict):
        if skill is not None:
            if skill not in policy_prob:
                raise KeyError('policy_prob has no entry for skill %r (keys: %s)'
                               % (skill, sorted(policy_prob)))
            return float(policy_prob[skill])
        if len(policy_prob) == 1:
            return float(next(iter(policy_prob.values())))
        raise ValueError('policy_prob is a dict %s but no skill was given; '
                         'pass skill= or a scalar' % sorted(policy_prob))
    return float(policy_prob)


# ---- v7: metrics.csv schema ----------------------------------------------
# v6 header had 13 columns but the passing-line row wrote 10, shifting every
# later column for any CSV reader. Rows are now built from dicts against
# this field list, so a row can never be short. First 13 keep v6 order;
# collect_success/eval_success are the FORCE caliber (gate caliber), the
# placed caliber sits beside them. eval_mode distinguishes expert_chained
# (train_skills full line) from selector_chained (eval_chained.py) -- the
# two must never be compared as if they were the same measurement.
METRICS_FIELDS = [
    'skill', 'round', 'episodes', 'collect_success', 'eval_success',
    'eval_peak_force_mean', 'eval_peak_force_p95', 'crush_rate',
    'policy_prob', 'time_s', 'gate_pass', 'preroll_fail_rate',
    'peak_step_median',
    'collect_placed_success', 'eval_placed_success',
    'collect_force_success', 'eval_force_success',
    'eval_mode', 'scene_breakdown', 'placed_count_mean',
    # v31: peak stats on the force caliber (force_peak_force, usable
    # episodes only); pre-roll peak reported apart, never folded in.
    'collect_peak_force_mean', 'collect_peak_force_p95',
    'eval_preroll_peak_force_p95',
    'demo_kept_episodes', 'demo_kept_steps', 'demo_filtered_episodes',
    'demo_force_filtered_episodes', 'transition_frac_mean',
]


def force_peak_stats(stats):
    """Peak-force stats split by caliber (v31, 91号离群大力).

    stat['peak_force'] merges the whole reset trace INCLUDING the
    expert pre-roll (merge_peak), so for lift_carry/place its p95 is
    dominated by pre-roll grasp/contact spikes the force caliber
    explicitly excludes -- place eval force 0.8947 with peak p95
    130N, collect p95 644/1143N, crush 0. The judged caliber is
    force_peak_force (skill steps + reset/jitter, pre-roll excluded)
    on usable (pre-roll-ok) episodes, same denominator as dual_rates.
    Pre-roll/reset/skill peaks are reported apart for attribution."""
    stats = list(stats)
    usable = [st for st in stats if st.get('preroll_ok', True)]
    def agg(rows, key):
        vals = [float(st.get(key, 0.0) or 0.0) for st in rows]
        if not vals:
            return {'mean': 0.0, 'p95': 0.0, 'max': 0.0}
        return {'mean': round(float(np.mean(vals)), 2),
                'p95': round(float(np.percentile(vals, 95)), 2),
                'max': round(float(max(vals)), 2)}
    return {'usable': len(usable),
            'force_peak': agg(usable, 'force_peak_force'),
            'skill_peak': agg(usable, 'skill_peak_force'),
            'preroll_peak': agg(stats, 'preroll_peak_force'),
            'reset_peak': agg(stats, 'reset_peak_force'),
            'overall_peak': agg(stats, 'peak_force')}


def metrics_row(**kw):
    unknown = set(kw) - set(METRICS_FIELDS)
    if unknown:
        raise KeyError('unknown metrics field(s): %s' % sorted(unknown))
    return [kw.get(f, '') for f in METRICS_FIELDS]

# ---- v8 reward redesign: align with v7 dual caliber ----------------------
# Audit (doc 22): v5 over-force penalty keyed on f_safe only -- at f_safe=10
# it charged 0.22/step at the 18 N hard line and 5.6/step at 50 N, with no
# special cost for crossing 18 N even though v7 counts ANY peak >18 N as
# whole-episode failure. Skill completion was a flat +10 with no shaping
# toward each skill's own predicate (carry distribution, expert window).
# Expert p95 peak is 45.2 N (mean 17.67 N): peaks are contact transients,
# not sustained squeeze (expert holds 5-8 N). So v8 separates:
#   * one-time crossing charge (aligns reward with whole-episode failure)
#   * transient discount (streak<=2 steps = <=40 ms at 50 Hz): do not teach
#     fear of unavoidable contact onset
#   * sustained escalation: holding over-force gets rapidly worse
REWARD_V8 = True
FORCE_SOFT_N = 8.0        # expert hold band top; below: free
FORCE_CROSS_PENALTY = 15.0  # one-time, first step peak crosses the 18 N line
FORCE_TRANSIENT_STEPS = 2
FORCE_TRANSIENT_FRAC = 0.25
# v9 anti-gaming: the transient discount is a per-episode BUDGET, not a
# per-streak entitlement. v8 reset the streak whenever force fell to
# <=f_safe for one step, so over-2-steps / dip-1-step cycles harvested the
# 0.25 discount forever. Now only the first FORCE_TRANSIENT_BUDGET
# over-limit steps of the episode (per arm) may be discounted; after that
# every over-limit step pays full price however the streak is shaped.
FORCE_TRANSIENT_BUDGET = 2
# v9: after the first 18 N crossing the marginal charge must not collapse
# to zero (force caliber already dead -> no incentive to cap later peaks).
# Each NEW record peak above the limit pays per-newton on the excess.
FORCE_RECORD_PENALTY_PER_N = 0.3


def force_penalty_v8(fmax, f_safe=10.0, limit=FORCE_LIMIT_N, streak=1,
                     cum_over_steps=None):
    """Segmented per-step over-force penalty, 18 N as hard boundary.

    f<=8: 0 | 8-10: <=0.01 | 10-14: 0.05..0.35 | 14-18: 0.35..2.0 |
    >18: 2.0 + quadratic (45 N sustained ~20.8/step before streak factor).
    streak = consecutive steps above f_safe. Transient (streak<=2) over-limit
    part discounted ONLY while cum_over_steps (cumulative over-limit steps
    this episode, this arm, including this step) is within
    FORCE_TRANSIENT_BUDGET; cum_over_steps=None keeps the v8 streak-only
    behaviour for old callers/tests. Sustained streak>3 escalates up to 3x.
    Monotone in fmax for fixed streak/cum. Crossing charge is separate
    (force_cross_penalty)."""
    f = float(fmax); fs = max(float(f_safe), 1e-6); lim = float(limit)
    if f <= FORCE_SOFT_N:
        return 0.0
    if f <= fs:
        return float(0.01 * ((f - FORCE_SOFT_N) / max(fs - FORCE_SOFT_N, 1e-6)) ** 2)
    mid = fs + 0.5 * (lim - fs)  # 14 N for box
    if f <= mid:
        return float(0.05 + 0.30 * ((f - fs) / max(mid - fs, 1e-6)) ** 2)
    if f <= lim:
        return float(0.35 + 1.65 * ((f - mid) / max(lim - mid, 1e-6)) ** 2)
    over = (f - lim) / lim
    base = 2.0 + 8.0 * over * over + 0.5 * over
    if int(streak) <= FORCE_TRANSIENT_STEPS and (
            cum_over_steps is None
            or int(cum_over_steps) <= FORCE_TRANSIENT_BUDGET):
        return float(2.0 + (base - 2.0) * FORCE_TRANSIENT_FRAC)
    esc = min(3.0, 1.0 + 0.2 * (int(streak) - 3)) if int(streak) > 3 else 1.0
    return float(base * esc)


def force_cross_penalty(prev_peak, new_peak, limit=FORCE_LIMIT_N):
    """Charge when the episode peak crosses / extends beyond the 18 N line.

    First crossing: FORCE_CROSS_PENALTY (aligns reward with whole-episode
    force failure). v9: every later NEW record peak above the limit also
    pays FORCE_RECORD_PENALTY_PER_N per newton of new excess, so the
    marginal cost of pushing the peak higher never drops to zero after
    the caliber is already dead. Non-record steps pay 0 here (the
    per-step force_penalty_v8 still applies)."""
    prev, new, lim = float(prev_peak), float(new_peak), float(limit)
    if new <= lim or new <= prev:
        return 0.0
    charge = FORCE_RECORD_PENALTY_PER_N * (new - max(prev, lim))
    if prev <= lim:
        charge += FORCE_CROSS_PENALTY
    return float(charge)


# Per-skill reward table: completion (force caliber only) + potential shaping
# toward that skill's own predicate. Shaping is potential-difference (no
# farming by oscillation), K=5 so full shaping = half the completion bonus.
SKILL_REWARD = {
    'grasp':      {'complete': 10.0, 'shape_k': 5.0, 'fail': 20.0},
    'orient':     {'complete': 10.0, 'shape_k': 5.0, 'fail': 20.0},
    'lift_carry': {'complete': 10.0, 'shape_k': 5.0, 'fail': 20.0},
    'place':      {'complete': 12.0, 'shape_k': 5.0, 'fail': 20.0},
    'full':       {'complete': 20.0, 'shape_k': 5.0, 'fail': 60.0},
}


def _clip01(x):
    return float(min(1.0, max(0.0, float(x))))


def skill_potential(skill, state):
    """[0,1] progress toward the skill's v7 predicate, from _state() keys."""
    if skill == 'grasp':
        return 1.0 if (state.get('cur_grasped') or state.get('grasped')) and state.get('held') else (
            0.5 if state.get('held') else 0.0)
    if skill == 'orient':
        up = _clip01((float(state.get('up_z', 0.0)) - 0.0) / 0.97)
        cf = _clip01((float(state.get('cos_front', 0.0)) + 1.0) / 1.94)
        return float(0.6 * up + 0.4 * cf) if state.get('held') else 0.0
    if skill == 'lift_carry':
        if not state.get('held') or state.get('dropped'):
            return 0.0
        d = state.get('carry_dist_xy'); c = state.get('carry_clearance_m')
        if d is None or c is None:
            return 0.3
        dxy = _clip01(1.0 - float(d) / 0.30)
        clr = _clip01(1.0 - abs(float(c) - 0.08) / 0.10)
        return float(0.7 * dxy + 0.3 * clr)
    if skill == 'place':
        if state.get('placed'):
            return 1.0
        d = state.get('carry_dist_xy')
        return _clip01(1.0 - float(d) / 0.15) if d is not None else 0.0
    return 0.0


def skill_shaping(skill, prev_state, state):
    """Potential-difference shaping reward for one step."""
    k = SKILL_REWARD.get(skill, {}).get('shape_k', 5.0)
    return float(k * (skill_potential(skill, state) - skill_potential(skill, prev_state)))


# PPO verdict (doc 22): downgrade to optional fine-tune. History: PPO never
# produced a successful policy in any round (KL-anchored to a grasp-only
# reference, sparse milestones); BC/DAgger carry the model line. PPO may run
# only as fine-tune once a skill already works, where reward is dense.
PPO_MIN_SKILL_RATE = 0.50
PPO_MAX_CRUSH_RATE = 0.05


def ppo_allowed(skill_success_rate, crush_rate):
    return bool(float(skill_success_rate) >= PPO_MIN_SKILL_RATE
                and float(crush_rate) <= PPO_MAX_CRUSH_RATE)


def ppo_gate_report(skill_success_rate, crush_rate):
    """(allowed, message) for the PPO fine-tune gate (doc 22 / v9 wiring).

    Training entry points must call this (or require_ppo_allowed) before
    starting PPO; v8 shipped the predicate with no caller, so the doc
    promise "PPO default off" was unenforced."""
    sr, cr = float(skill_success_rate), float(crush_rate)
    ok = ppo_allowed(sr, cr)
    msg = ('ppo_allowed: skill_success=%.3f (need >= %.2f), crush=%.3f '
           '(need <= %.2f) -> %s' % (sr, PPO_MIN_SKILL_RATE, cr,
                                     PPO_MAX_CRUSH_RATE,
                                     'ALLOWED' if ok else 'REFUSED'))
    return ok, msg


def require_ppo_allowed(skill_success_rate, crush_rate):
    """Raise RuntimeError with the gate numbers when PPO must not start."""
    ok, msg = ppo_gate_report(skill_success_rate, crush_rate)
    if not ok:
        raise RuntimeError(
            msg + '; PPO is optional fine-tune only (doc 22). Improve the '
            'BC/DAgger skill first, or pass the explicit override flag of '
            'the training entry point if you really mean to bypass.')
    return msg


def checkpoint_key(eval_force_success, eval_placed_success=0.0, crush_rate=0.0):
    """Best-checkpoint ranking key (v9): force caliber first (the 18 N
    decision caliber), then placed caliber, then lower crush. Tuples
    compare lexicographically; larger is better."""
    return (float(eval_force_success), float(eval_placed_success),
            -float(crush_rate))

# obs time-feature index in the 254-dim actor obs (clutter_env._build_obs:
# 24 per-arm + 30 primary + 4 wrist + 12 static + 1 bin + 14 prev action).
# Training writes steps/skill_horizon there; chained rewriting (v10) writes
# skill_steps/skill_horizon so the policy sees the same distribution.
TIME_OBS_INDEX = 85


def time_feature(step, horizon):
    """Skill-relative time feature, identical in training and chaining."""
    return float(min(1.0, max(0.0, float(step) / max(1.0, float(horizon)))))


# ---- v33 grasp policy collapse (92号回传) -------------------------------
# Round0 BC eval force 0.000 / peak mean 1556N; DAgger rounds collect
# force 0.979 -> 0.02-0.10, kept demos 47 -> 1-5 eps/round. Causes:
# (a) success-only filter discards exactly the corrective DAgger data
# (policy-visited states with expert labels) when the policy is weak;
# (b) policy_prob 0.4/0.6/0.8 per-step mixing against a STATEFUL expert
# FSM whose phase/cmd do not advance on policy steps (advance=False),
# so labels go stale and collect collapses; (c) no MAGNITUDE cap on
# policy arm speed (env POS_RATE_STEP=0.6 limits per-dim action
# CHANGE rate only, sustained saturation still reaches full speed):
# saturated pos action = 15mm/step into rigid contact, the
# reactive shield only fires AFTER force appears, single-step peaks
# reach 10^4 N. Expert approach actions also reach norm 1, but the
# expert servo decays gain near target; the policy does not.
def policy_prob_schedule(rnd, prob_max=0.5):
    """DAgger mixing prob by round: 0, then 0.2/0.35/0.5 capped.
    v32 schedule was min(0.8, 0.2+0.2*rnd) = 0.4/0.6/0.8."""
    if int(rnd) <= 0:
        return 0.0
    return float(min(float(prob_max), 0.2 + 0.15 * (int(rnd) - 1)))


def cap_policy_action(action, pos_cap=0.5, rot_cap=0.35):
    """Cap per-arm position-action norm (dims 0:3, 7:10) at pos_cap and
    rotation-action norm (dims 3:6, 10:13) at rot_cap (v35).

    v33 capped position only: a saturated rotation vector is
    sqrt(3)*0.06 rad/step of wrist rotation, ~14.6 mm/step at the
    fingertips, into rigid contact with no magnitude limit at all --
    one of the 10^4-10^5 N spike paths (105号 B). rot_cap=0.35 keeps
    the expert's reorient rot_scale (0.35/0.55, mostly single-axis)
    essentially untouched while bounding the policy's worst case.
    Policy and expert fallback share this cap (same caliber).
    pos_cap<=0 or >=1 disables the position cap only; rot_cap<=0 or
    >=sqrt(3) disables the rotation cap only (independent ablations:
    EPR_V33_POLICY_POS_CAP / EPR_V35_ROT_CAP in the selector).
    Gripper untouched (closing already rate-limited in env)."""
    a = np.clip(np.asarray(action, dtype=float).reshape(-1).copy(),
                -1.0, 1.0)
    cap = float(pos_cap)
    if 0.0 < cap < 1.0:
        for idx in (0, 7):
            if idx + 3 <= a.size:
                n = float(np.linalg.norm(a[idx:idx + 3]))
                if n > cap:
                    a[idx:idx + 3] *= cap / n
    rcap = float(rot_cap)
    if 0.0 < rcap < 1.7320508075688772:
        for idx in (3, 10):
            if idx + 3 <= a.size:
                n = float(np.linalg.norm(a[idx:idx + 3]))
                if n > rcap:
                    a[idx:idx + 3] *= rcap / n
    return a


# ---- v35 force-spike root fixes (105号) --------------------------------
# B: the env integrates the TARGET pose open-loop (tgt += a*ACT_POS)
# with no anti-windup: against a wall/box the actual TCP stops but
# tgt keeps walking centimetres into the obstacle, so the position
# controller's penetration (and contact force) grows unboundedly
# until something slips -- 10^4-10^5 N. The reactive shield only
# froze further increments; it never unwound the accumulated target.
# Fix, all pure NumPy so it is unit-testable without the sim:
#   clamp_target_pose -- tgt_pos within pos_lim of the ACTUAL tcp,
#     tgt_R within rot_lim rad of the actual Rtcp (anti-windup).
#     Clean expert path: tgt leads tcp by <=1 step (15 mm / 0.06 rad
#     at full speed, less capped), inside the 20 mm / 0.1 rad limits,
#     so the expert's clean trajectory is unchanged.
#   shield_escape_step -- crush-level active unwind: pull tgt halfway
#     back to the actual pose each step (penetration halves per step)
#     instead of holding the wound-up target against the contact.
#   wrist_dmin -- dmin over the PRIMARY object only (105号 A: the
#     middle-row / already-placed boxes polluted the dim chained).
V35_TGT_POS_LIM_M = 0.020
V35_TGT_ROT_LIM_RAD = 0.10
V35_ROT_CAP = 0.35


def _rotvec_of(R):
    """Rotation vector (axis*angle) of a 3x3 rotation matrix."""
    R = np.asarray(R, dtype=float)
    cos_a = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    ang = math.acos(cos_a)
    if ang < 1e-9:
        return np.zeros(3), 0.0
    if ang > math.pi - 1e-6:
        # axis from R+I largest column, sign from the skew part
        M = R + np.eye(3)
        axis = M[:, int(np.argmax(np.linalg.norm(M, axis=0)))]
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        skew = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0],
                         R[1, 0] - R[0, 1]])
        if float(axis @ skew) < 0:
            axis = -axis
        return axis * ang, ang
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0],
                     R[1, 0] - R[0, 1]]) / (2.0 * math.sin(ang))
    return axis * ang, ang


def _rot_from_rotvec(v):
    v = np.asarray(v, dtype=float)
    ang = float(np.linalg.norm(v))
    if ang < 1e-12:
        return np.eye(3)
    k = v / ang
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]],
                  [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def clamp_target_pose(tgt_pos, tcp, tgt_R, Rtcp,
                      pos_lim=V35_TGT_POS_LIM_M,
                      rot_lim=V35_TGT_ROT_LIM_RAD):
    """Anti-windup clamp of the integrated target pose to the actual
    TCP pose. Returns (pos, R, clamped_bool). pos_lim<=0 / rot_lim<=0
    disables that half (ablation)."""
    pos = np.asarray(tgt_pos, dtype=float).copy()
    tcp = np.asarray(tcp, dtype=float)
    R = np.asarray(tgt_R, dtype=float).copy()
    Rtcp = np.asarray(Rtcp, dtype=float)
    clamped = False
    if pos_lim and float(pos_lim) > 0.0:
        d = pos - tcp
        n = float(np.linalg.norm(d))
        if n > float(pos_lim):
            pos = tcp + d * (float(pos_lim) / n)
            clamped = True
    if rot_lim and float(rot_lim) > 0.0:
        rv, ang = _rotvec_of(R @ Rtcp.T)
        if ang > float(rot_lim):
            R = _rot_from_rotvec(rv * (float(rot_lim) / ang)) @ Rtcp
            clamped = True
    return pos, R, clamped


def shield_escape_step(tgt_pos, tcp, tgt_R, Rtcp, frac=0.5):
    """One crush-escape unwind step: move the target pose `frac` of
    the way back to the actual TCP pose. Penetration (tgt-actual)
    shrinks geometrically; the arm is never commanded deeper and the
    gripper micro-release (shield/clamp) keeps its hysteresis in env.
    Returns (pos, R)."""
    tcp = np.asarray(tcp, dtype=float)
    pos = tcp + (1.0 - float(frac)) * (
        np.asarray(tgt_pos, dtype=float) - tcp)
    Rtcp = np.asarray(Rtcp, dtype=float)
    rv, _ang = _rotvec_of(np.asarray(tgt_R, dtype=float) @ Rtcp.T)
    R = _rot_from_rotvec(rv * (1.0 - float(frac))) @ Rtcp
    return pos, R


def wrist_dmin(prim_center, tcp, a_w, live_centers=(), prim_only=True):
    """Wrist dmin obs dim: nearest object distance along the approach
    axis. v35 prim_only (default): the arm's PRIMARY object only --
    chained, the middle-row and already-placed boxes sat closer along
    a_w than the target and shifted this dim off its training
    distribution (105号 A). prim_only=False = v34 all-live-tracks."""
    tcp = np.asarray(tcp, dtype=float)
    a_w = np.asarray(a_w, dtype=float)
    if prim_only:
        if prim_center is None:
            return 1.0
        along = float((np.asarray(prim_center, dtype=float) - tcp) @ a_w)
        return min(1.0, along) if along > 0.0 else 1.0
    dmin = 1.0
    for c in live_centers:
        along = float((np.asarray(c, dtype=float) - tcp) @ a_w)
        if along > 0.0:
            dmin = min(dmin, along)
    return dmin


def dagger_keep_episode(stat, rnd, keep_all=True):
    """BC data admission. Round0: success-only (clean expert demos,
    peak<=18 filter). DAgger rounds: keep ALL usable episodes when
    keep_all (corrective labels at policy-visited states; success-
    only starved round1-3 to 1-5 eps). keep_all=False = v32 behavior."""
    if not stat.get('preroll_ok', True):
        return False
    if int(rnd) > 0 and keep_all:
        return True
    return bool(stat.get('success'))


# ---- v34 chained-integration obs distribution fix (102号) ---------------
# Grasp trains at curriculum 0 (1 box/arm); chained eval runs curriculum 1
# (2 boxes/arm). Two obs blocks therefore leave the training distribution:
#   * candidate dims (right 216-225, left 244-253; clutter_env._build_obs
#     target-feature block, last 10 dims/arm = two next-best candidates):
#     identically 0 in training (no second box on the arm), nonzero chained.
#   * wrist count dims (54 right, 56 left; min(1, live_tracks/4)): pinned
#     at 0.25 in training (1 live track), 0.5 chained (2 tracks).
# Frozen obs norm fitted on demos has std at the old 1e-3 floor on those
# dims, so chained values normalize to 250-1000 sigma, tanh saturates and
# the grasp policy outputs a constant saturated action -> every box times
# out. Masking restores the exact training values before the policy sees
# the obs; no retraining needed. Lift_carry/place are NOT masked: their
# training pre-roll already runs in the 2-box/arm scene.
GRASP_OBS_MASK = {
    'zero_dims': tuple(range(216, 226)) + tuple(range(244, 254)),
    'set_dims': {54: 0.25, 56: 0.25},
}


def mask_grasp_obs(obs):
    """Copy of `obs` with GRASP_OBS_MASK applied (training-distribution
    values on candidate/wrist-count dims). Works on the last axis, so a
    single 254-dim obs or an (N, 254) batch both mask; dims past the obs
    size are skipped (short synthetic obs must not crash)."""
    o = np.asarray(obs, dtype=float).copy()
    if o.ndim == 0:
        return o
    for d in GRASP_OBS_MASK['zero_dims']:
        if d < o.shape[-1]:
            o[..., d] = 0.0
    for d, v in GRASP_OBS_MASK['set_dims'].items():
        if d < o.shape[-1]:
            o[..., d] = v
    return o


# ---- v36 dynamics-drift / chained-breakpoint fixes (108号) -------------
# v35 return (107号) + follow-up attribution: the 0.60 grasp placed rate
# was measured under v33 dynamics (pos cap only); chained v35 dynamics
# gave grasp 2/20, anti-windup OFF 7/20, confirm1 1/20. Drift ranking:
# anti-windup > rot cap ~= shield escape. Root defects in the v35 guards:
# they bounded the INCREMENT, not the LEAD (tgt-tcp): pre-integration
# clamp 20 mm + one increment = 27.5 mm (model) / 35 mm (expert) of
# penetration, IK had no q step limit, shield escape reacted AFTER the
# spike and yanked the wrist back to tcp during pinch rise, and the
# expert servo judged arrival on tgt, not tcp. v36 bounds the lead
# itself, graded by measured contact force: free motion keeps (or
# exceeds) the v35 effective lead so grasp approach dynamics are
# preserved, contact tiers squeeze the lead to a few mm so penetration
# force cannot build to 10^3-10^4 N. Success/scoring calibers are
# unchanged everywhere; every fix has an EPR_V36_* ablation switch.
V36_LEAD_MODEL = (   # (pos_lim_m, rot_lim_rad) by contact tier
    (0.028, 0.14),   # free:  fmax < 1 N
    (0.016, 0.09),   # light: 1 <= fmax < 8 N (pinch building)
    (0.010, 0.06),   # firm:  8 <= fmax < 18 N
    (0.005, 0.03),   # over:  fmax >= 18 N or >= 0.8*F_crush
)
V36_LEAD_EXPERT = (  # expert servo decays gain near target; tighter
    (0.016, 0.09),
    (0.010, 0.06),
    (0.007, 0.04),
    (0.004, 0.025),
)
# Per-skill rotation cap: ckpt_merged_v33 trained with NO rot cap
# (v33 pos cap only), so grasp keeps the training distribution (0 =
# off; lead clamp bounds penetration instead). lift_carry needs wrist
# rotation to carry orientation: 0.60. place/orient/expert keep 0.35.
V36_ROT_CAP_BY_SKILL = {'grasp': 0.0, 'orient': 0.35,
                        'lift_carry': 0.60, 'place': 0.35,
                        'expert': 0.35}
# prev_action obs block (clutter_env._build_obs: dims 71:85, time at 85)
PREV_ACTION_OBS_SLICE = (71, 85)
V36_Q_STEP_RAD = 0.10        # per-joint q_cmd step limit (IK flip guard)
V36_IK_PE_MAX = 0.02         # IK accept gate (v35: 0.05)
V36_IK_AE_MAX = 0.15         # IK accept gate (v35: 0.30)
V36_ESCAPE_SUSTAIN_STEPS = 3     # crush-level steps before escape latch
V36_ESCAPE_EXTREME_FRAC = 2.5    # fmax >= 2.5*F_crush: escape at once
V36_RESET_MAX_STEPS = 150        # reset_observe seam cap (v35: 300)


def contact_tier(fmax, f_crush=FORCE_LIMIT_N):
    """0 free / 1 light / 2 firm / 3 over, from measured finger force."""
    f = float(fmax or 0.0)
    if f >= FORCE_LIMIT_N or f >= 0.8 * float(f_crush or FORCE_LIMIT_N):
        return 3
    if f >= 8.0:
        return 2
    if f >= 1.0:
        return 1
    return 0


def lead_limits(fmax, f_crush=FORCE_LIMIT_N, expert=False, scale=1.0):
    """(pos_lim_m, rot_lim_rad) for the tgt lead over actual tcp/Rtcp,
    graded by contact tier. scale = EPR_V36_LEAD_SCALE sweep knob."""
    table = V36_LEAD_EXPERT if expert else V36_LEAD_MODEL
    pos_lim, rot_lim = table[contact_tier(fmax, f_crush)]
    s = float(scale) if scale else 1.0
    return pos_lim * s, rot_lim * s


def rot_cap_for_skill(skill, environ=None):
    """Rotation-action norm cap for a skill/expert. Precedence:
    EPR_V36_ROT_CAP_<SKILL> > EPR_V35_ROT_CAP (explicit, all skills,
    v35 ablation compat) > V36_ROT_CAP_BY_SKILL default."""
    env = os.environ if environ is None else environ
    key = 'EPR_V36_ROT_CAP_%s' % str(skill).upper()
    if env.get(key) is not None:
        return float(env[key])
    if env.get('EPR_V35_ROT_CAP') is not None:
        return float(env['EPR_V35_ROT_CAP'])
    return float(V36_ROT_CAP_BY_SKILL.get(str(skill), 0.35))


def escape_decision(level, fmax, f_crush, crush_streak):
    """Shield-escape latch decision: 'none' | 'hold' | 'escape'.

    v35 latched on the FIRST crush-level step, including predictive
    level-2 (fast rise, force still below 0.8*F_crush) during normal
    pinch rise, and yanked tgt halfway to tcp -- dropping boxes the
    pinch was about to hold. v36: predictive-only or brief crush =
    'hold' (shield/clamp already freeze increments + micro-release;
    no wrist motion); escape only on SUSTAINED crush
    (>= V36_ESCAPE_SUSTAIN_STEPS at fmax >= 0.8*F_crush) or extreme
    force (>= V36_ESCAPE_EXTREME_FRAC*F_crush, already force-failed,
    spike prevention wins over placed credit)."""
    if int(level or 0) < 2:
        return 'none'
    f = float(fmax or 0.0)
    fc = float(f_crush or FORCE_LIMIT_N)
    if f >= V36_ESCAPE_EXTREME_FRAC * fc:
        return 'escape'
    if f >= 0.8 * fc and int(crush_streak or 0) >= \
            V36_ESCAPE_SUSTAIN_STEPS:
        return 'escape'
    return 'hold'


def shield_escape_step_v36(tgt_pos, tcp, tgt_R, Rtcp, max_step=0.003,
                           lead_floor=0.004, rot_frac=0.25):
    """One escape step: retreat tgt along -(tgt-tcp) -- the penetration
    direction, i.e. against the contact force -- by at most max_step,
    and never closer than lead_floor to tcp (below that the force is
    gripper pinch, not wrist penetration; micro-release handles it).
    Rotation lead unwinds by rot_frac. v35 halved the whole lead in
    one step (up to ~14 mm wrist yank). Returns (pos, R, moved_m)."""
    tcp = np.asarray(tcp, dtype=float)
    pos = np.asarray(tgt_pos, dtype=float).copy()
    lead = pos - tcp
    n = float(np.linalg.norm(lead))
    moved = 0.0
    if n > float(lead_floor) and n > 1e-12:
        moved = min(float(max_step), n - float(lead_floor))
        pos = pos - lead * (moved / n)
    Rtcp = np.asarray(Rtcp, dtype=float)
    rv, _ang = _rotvec_of(np.asarray(tgt_R, dtype=float) @ Rtcp.T)
    R = _rot_from_rotvec(rv * (1.0 - float(rot_frac))) @ Rtcp
    return pos, R, moved


def q_step_limit(q_sol, q_cur, max_step=V36_Q_STEP_RAD):
    """Per-joint q_cmd step limit: an IK branch flip can command a
    joint jump of ~1 rad in one 20 ms step (unbounded fingertip
    velocity into contact). Normal servo steps are << 0.1 rad.
    Returns (q, limited_bool, max_abs_delta). max_step<=0 = off."""
    q = np.asarray(q_sol, dtype=float).copy()
    cur = np.asarray(q_cur, dtype=float)
    if q.shape != cur.shape or not max_step or float(max_step) <= 0:
        return q, False, 0.0
    d = q - cur
    mx = float(np.max(np.abs(d))) if d.size else 0.0
    if mx <= float(max_step):
        return q, False, mx
    return cur + np.clip(d, -float(max_step), float(max_step)), True, mx


def ik_accept(pe, ae, pe_max=V36_IK_PE_MAX, ae_max=V36_IK_AE_MAX):
    """IK solution accept gate. v35 accepted pe<=0.05 m / ae<=0.30 rad
    and still moved tgt to the desired pose, so tgt claimed a pose
    the joints never reached (lead the anti-windup then had to eat).
    Reject = hold previous tgt + joints (env behaviour)."""
    return float(pe) <= float(pe_max) and float(ae) <= float(ae_max)


def lead_gate_action(dp, lead_vec, lead_lim):
    """Expert servo lead gate: if tgt already leads tcp by more than
    lead_lim, remove the component of the servo action dp that would
    increase the lead (tangential motion still allowed). dp is in
    action units; lead_vec = tgt_pos - tcp (m). Returns gated dp."""
    dp = np.asarray(dp, dtype=float).copy()
    lead = np.asarray(lead_vec, dtype=float)
    n = float(np.linalg.norm(lead))
    if n <= float(lead_lim) or n < 1e-12:
        return dp
    u = lead / n
    par = float(dp @ u)
    if par > 0.0:
        dp = dp - par * u
    return dp


def servo_stall_update(lead_norm, prev_lead_norm, pushing, streak,
                       lead_min=0.012, progress_eps=0.0002):
    """Expert servo stall: tgt-tcp separation stays > lead_min, is not
    shrinking (tcp not catching up), and the servo keeps pushing into
    it. Returns the new streak; caller backs off at >= 15 (0.3 s)."""
    if pushing and float(lead_norm) > float(lead_min) and \
            prev_lead_norm is not None and \
            float(lead_norm) > float(prev_lead_norm) - float(progress_eps):
        return int(streak or 0) + 1
    return 0


def arrival_err(tgt_err, tcp_err, lead_allow=0.012):
    """Phase-arrival error that cannot be faked by tgt alone: tgt must
    be at the goal AND tcp within lead_allow of it. Clean path (tcp
    lag <= ~1 step) is near-unchanged; a tcp stuck 35 mm behind tgt
    no longer reads as arrived."""
    return max(float(tgt_err), float(tcp_err) - float(lead_allow))


# ---- v37 policy/expert dynamics split (111号) -------------------------
# Investigation (111号): the v33 grasp 0.60 single-skill placed rate
# fell to 0.15 under v36, 16/20 episodes never held. On the
# single-skill path the only dynamics added since v33 were the graded
# anti-windup (left arm triggered 805 times), the tightened IK gate,
# the q_step limit, shield escape, plus obs clip +-8 sigma / grasp
# obs mask / wrist dmin. Rot cap is off for grasp; confirm / seam /
# prev_action live in the selector only. The v35-windup chained arm
# (3a) had the lowest force and the most expert rescues.
# v37 therefore splits dynamics by WHO drives the step:
#   policy step (no expert-lead flag): v33 dynamics restored --
#     anti-windup off, shield escape off except an extreme latch at
#     fmax >= 10*F_crush (fell/spike prevention only), IK gate back
#     to 0.05/0.30, q_step off. EPR_V37_POLICY_V33=0 restores the
#     v36 policy-step defaults (legacy EPR_V35/V36 switches apply).
#   expert step: v35 anti-windup by default (pre-integration clamp
#     20 mm / 0.1 rad, the 3a evidence), EPR_V37_EXPERT_WINDUP=
#     v36|off to ablate; IK gate / q_step / escape keep v36, plus an
#     extreme-force layer (EPR_V37_EXPERT_EXTREME, default on):
#     pre-step fmax >= 2*F_crush or one-step rise df >= 25 N latches
#     escape retreat before the spike can grow.
# Success/scoring calibers are unchanged; every piece is a switch.
# Full v36 behaviour = EPR_V37_POLICY_V33=0 +
# EPR_V37_EXPERT_WINDUP=v36 + EPR_V37_EXPERT_EXTREME=0 +
# EPR_V37_OBS_CLIP=8 (ppo_numpy). Legacy EPR_V35_ANTI_WINDUP=0 /
# EPR_V35_SHIELD_ESCAPE=0 remain master-off for their layer on
# expert steps (and for the policy extreme latch); the other legacy
# EPR_V36_* dynamics switches apply on expert steps and on policy
# steps only when EPR_V37_POLICY_V33=0.
V37_POLICY_IK_PE_MAX = 0.05   # v33/v35 IK accept gate
V37_POLICY_IK_AE_MAX = 0.30
V37_POLICY_EXTREME_FRAC = 10.0    # fmax >= 10*F_crush: policy latch
V37_EXPERT_EXTREME_FRAC = 2.0     # fmax >= 2*F_crush: expert latch
V37_EXPERT_EXTREME_DF_N = 25.0    # one-step fmax rise: expert latch


def _env_float(env, key, default):
    try:
        return float(env.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def v37_dynamics(expert_lead, environ=None):
    """Resolved per-step dynamics for one env step (pure).

    expert_lead is the ClutterExpert.act(advance=True) flag consumed
    by clutter_env.step. Returns a dict: expert_lead, policy_v33,
    windup ('off'|'v35'|'v36'), escape
    ('off'|'v35'|'v36'|'policy_extreme'), ik_pe_max, ik_ae_max,
    q_step_rad (<=0 = off), expert_extreme (bool)."""
    env = os.environ if environ is None else environ
    policy_v33 = env.get('EPR_V37_POLICY_V33', '1') != '0'
    # legacy v35/v36 resolution (expert steps; policy steps when
    # EPR_V37_POLICY_V33=0)
    if env.get('EPR_V35_ANTI_WINDUP', '1') == '0':
        legacy_windup = 'off'
    elif env.get('EPR_V36_ANTI_WINDUP', '1') == '0':
        legacy_windup = 'v35'
    else:
        legacy_windup = 'v36'
    if env.get('EPR_V35_SHIELD_ESCAPE', '1') == '0':
        legacy_escape = 'off'
    elif env.get('EPR_V36_SHIELD_ESCAPE', '1') == '0':
        legacy_escape = 'v35'
    else:
        legacy_escape = 'v36'
    if env.get('EPR_V36_IK_GATE', '1') == '0':
        legacy_ik = (V37_POLICY_IK_PE_MAX, V37_POLICY_IK_AE_MAX)
    else:
        legacy_ik = (V36_IK_PE_MAX, V36_IK_AE_MAX)
    legacy_q = _env_float(env, 'EPR_V36_Q_STEP_RAD', V36_Q_STEP_RAD)
    if expert_lead:
        windup = str(env.get('EPR_V37_EXPERT_WINDUP', 'v35')
                     ).strip().lower()
        if windup not in ('v35', 'v36', 'off'):
            windup = 'v35'
        if legacy_windup == 'off':
            windup = 'off'          # EPR_V35_ANTI_WINDUP=0 master off
        elif windup == 'v36' and legacy_windup == 'v35':
            windup = 'v35'          # EPR_V36_ANTI_WINDUP=0 ablation
        return {'expert_lead': True, 'policy_v33': policy_v33,
                'windup': windup, 'escape': legacy_escape,
                'ik_pe_max': legacy_ik[0], 'ik_ae_max': legacy_ik[1],
                'q_step_rad': legacy_q,
                'expert_extreme': env.get(
                    'EPR_V37_EXPERT_EXTREME', '1') != '0'}
    if policy_v33:
        extreme_on = env.get('EPR_V37_POLICY_EXTREME_ESCAPE',
                             '1') != '0' and legacy_escape != 'off'
        return {'expert_lead': False, 'policy_v33': True,
                'windup': 'off',
                'escape': 'policy_extreme' if extreme_on else 'off',
                'ik_pe_max': V37_POLICY_IK_PE_MAX,
                'ik_ae_max': V37_POLICY_IK_AE_MAX,
                'q_step_rad': 0.0, 'expert_extreme': False}
    return {'expert_lead': False, 'policy_v33': False,
            'windup': legacy_windup, 'escape': legacy_escape,
            'ik_pe_max': legacy_ik[0], 'ik_ae_max': legacy_ik[1],
            'q_step_rad': legacy_q, 'expert_extreme': False}


def v37_policy_extreme_escape(fmax, f_crush):
    """Policy-step extreme latch predicate: fmax >= 10*F_crush."""
    return float(fmax or 0.0) >= V37_POLICY_EXTREME_FRAC * float(
        f_crush or FORCE_LIMIT_N)


def v37_expert_extreme_escape(fmax, prev_fmax, f_crush):
    """Expert-step extreme latch predicate: pre-step fmax >=
    2*F_crush, or a one-step rise df >= 25 N (prev_fmax is the
    previous step's pre-step fmax on the same arm; None = no rise
    term, e.g. first step after reset)."""
    f = float(fmax or 0.0)
    if f >= V37_EXPERT_EXTREME_FRAC * float(f_crush or FORCE_LIMIT_N):
        return True
    return prev_fmax is not None and \
        f - float(prev_fmax) >= V37_EXPERT_EXTREME_DF_N


def v37_escape_decision(dyn, level, fmax, prev_fmax, f_crush,
                        crush_streak):
    """Escape latch decision for one arm/step: (decision, reason),
    decision in 'none'|'hold'|'escape', reason in
    'none'|'v35'|'v36'|'policy_extreme'|'expert_extreme'.

    Policy-extreme mode ignores the shield level entirely (normal
    pinch/crush levels never latch; only >=10*F_crush does). The
    expert extreme layer stacks on top of the v35/v36 decision and
    is governed only by EPR_V37_EXPERT_EXTREME (dyn flag), so it
    still latches when the legacy escape is switched off."""
    mode = dyn.get('escape', 'v36')
    if mode == 'policy_extreme':
        if v37_policy_extreme_escape(fmax, f_crush):
            return 'escape', 'policy_extreme'
        return 'none', 'none'
    if mode == 'off':
        dec, reason = 'none', 'none'
    elif mode == 'v35':
        dec, reason = (('escape', 'v35') if int(level or 0) >= 2
                       else ('none', 'none'))
    else:
        dec = escape_decision(level, fmax, f_crush, crush_streak)
        reason = 'v36' if dec == 'escape' else 'none'
    if dec != 'escape' and dyn.get('expert_lead') and \
            dyn.get('expert_extreme') and \
            v37_expert_extreme_escape(fmax, prev_fmax, f_crush):
        return 'escape', 'expert_extreme'
    return dec, reason


def usable_rates(rows):
    """Single-skill usable-episode caliber (111号 telemetry).

    An episode is usable iff the policy actually stepped
    (steps > 0); steps == 0 means the expert pre-roll failed before
    the policy ever acted, so it is a preroll failure, not a policy
    failure. Returns counts plus placed/force rates over usable
    episodes only (None when no usable episode -- undefined, not 0).
    The all-episode dual caliber is unchanged (dual_rates)."""
    rows = list(rows)
    usable = [r for r in rows if int(r.get('steps', 0) or 0) > 0]
    out = {'episodes': len(rows),
           'usable_episodes': len(usable),
           'preroll_fail_count': len(rows) - len(usable),
           'usable_placed_rate': None,
           'usable_force_rate': None}
    if usable:
        dual = dual_rates(usable)
        out['usable_placed_rate'] = dual['placed_success_rate']
        out['usable_force_rate'] = dual['force_success_rate']
    return out


def epr_env_snapshot(environ=None):
    """Every EPR_* variable actually set, sorted -- recorded in eval
    summaries so a return is reconstructable (111号)."""
    env = os.environ if environ is None else environ
    return {k: env[k] for k in sorted(env) if k.startswith('EPR_')}
