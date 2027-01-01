# -*- coding: utf-8 -*-
"""v20 descend contact-spike prevention (pure functions).

55号回传: 11 spike events ALL in descend, single-step 0 -> 57 N,
cmd=0 (gripper not closing). The spike is the ARM pressing a finger
into the box top / rigid contact during descend, not the pinch.
Close-side curves (v17-v19) structurally cannot touch it.

Three levers, each independently ablatable in the expert:
  speed   -- staged hard cap on TCP step magnitude (m/step). v19
             final gain still allowed ~3.3 mm/step and one step
             jumped 50 N+; the final 10 mm now caps at 0.4 mm/step
             (an order of magnitude down), so one-step penetration
             -- and with linear contact stiffness the force jump --
             shrinks proportionally.
  contact -- immediate stop/retreat at fmax > 1.5 N (any pad load
             with the gripper open is a collision), instead of the
             v13 guard's 3 sustained steps above 6/12 N, by which
             time the peak is already recorded and repeat spikes
             (4 events in one episode, 55号) have fired.
  height  -- grasp-z floor from the top-face estimate: the TCP
             target never sits more than 3 mm below the upright
             top-derived pinch height, so a biased-low centre
             estimate cannot drive the finger that much deeper
             into the box top. Raise is capped at +8 mm so the
             pinch stays on the side face.
"""

# staged TCP step caps by distance to the grasp point (m -> m/step)
CAP_BANDS = ((0.040, 0.0075), (0.025, 0.003), (0.010, 0.001),
             (0.0, 0.0004))
HOVER_CAP = 0.003          # stage-0 transit cap (m/step)
CONTACT_STOP_N = 1.5       # immediate stop threshold (N)
HEIGHT_TOL = 0.003         # allowed below top-derived pinch z (m)
HEIGHT_MAX_RAISE = 0.008   # cap on the floor correction (m)
DESCEND_TIMEOUT_V20 = 240  # was 140; slow final approach budget
DESCEND_TIMEOUT_V19 = 140


def step_cap(err_m):
    """Hard cap on TCP step magnitude for stage-2 final descent."""
    err = abs(float(err_m))
    for lo, cap in CAP_BANDS:
        if err > lo:
            return cap
    return CAP_BANDS[-1][1]


def contact_stop(fmax, thresh=CONTACT_STOP_N):
    """True -> stop descend now (retreat + directed-offset retry)."""
    return float(fmax) > float(thresh)


def grasp_z_floor(z, top_z, half_h, z_off, up_z):
    """Floor the grasp TCP z at the top-derived pinch height.

    Only for reasonably upright boxes (up_z >= 0.30; side-lying has
    its own +6 mm rule in the expert). top_z None -> unchanged."""
    z = float(z)
    if top_z is None or float(up_z) < 0.30:
        return z
    floor = float(top_z) - float(half_h) + float(z_off) - HEIGHT_TOL
    if z >= floor:
        return z
    return min(floor, z + HEIGHT_MAX_RAISE)


def descend_timeout(speed_on):
    return DESCEND_TIMEOUT_V20 if speed_on else DESCEND_TIMEOUT_V19


def approach_steps_estimate(dist_m=0.070):
    """Rough stage-2 step count from hover distance under the caps
    (cap-limited, ignoring gain decay): budget sanity for docs."""
    steps, d = 0, float(dist_m)
    bands = [(0.040, 0.0075), (0.025, 0.003), (0.010, 0.001),
             (0.005, 0.0004)]
    for lo, cap in bands:
        if d > lo:
            steps += (d - lo) / cap
            d = lo
    return steps

# ---- v21: force-limited soft approach (58号: PD stiffness dominates;
# 0.4 mm/step still jumps 30-49 N in one step, contact-stop only adds
# retries). The sim actuator kp (5000/3400/1400) lives in the scene
# MJCF and cannot be lowered from the expert / submission side, so
# "降刚度" here is expert-side: (a) segmented approach -- lift to
# hover z first, translate xy at hover height, then PURE VERTICAL
# descent with xy frozen, so a finger never sweeps horizontally at
# box-top height into the top/corner (stage-0 timeout bypass in v20
# could start descent with xy still >8 mm off); (b) admittance
# target lift -- any pad load in descend raises the z target instead
# of pressing on, decaying when the load clears, WITHOUT the full
# select-retry churn of contact-stop; (c) soft gain -- pos_step
# (inverse gain) grows as height above the grasp point shrinks.
ADMIT_F_N = 0.8            # pad load that starts admittance lift (N)
ADMIT_CLEAR_N = 0.3        # below this the lift decays away
ADMIT_MAX_LIFT = 0.006     # cap on admittance z lift (m)
ADMIT_STEP = 0.002         # lift added per loaded step (m)
XY_ALIGN_TOL = 0.003       # xy error allowed before vertical descent
HOVER_Z_TOL = 0.005        # z error allowed before xy translation


def admittance_lift(fmax, prev_lift):
    """Next admittance z-lift (m) added to the descend target.

    Loaded step: lift grows (force-proportional, capped) so the PD
    target retreats above the contact instead of pressing deeper.
    Clear step: lift decays geometrically back to the grasp height.
    Inert at zero load with zero lift (gate A unchanged)."""
    f = float(fmax)
    lift = float(prev_lift)
    if f > ADMIT_F_N:
        return min(ADMIT_MAX_LIFT, lift + ADMIT_STEP + 0.0002 * f)
    if f < ADMIT_CLEAR_N:
        return lift * 0.7 if lift > 0.0002 else 0.0
    return lift


def soft_pos_step(base_ps, height_above_grasp_m):
    """Expert-side stiffness scaling: inverse gain (pos_step) grows
    near the grasp point. >30 mm: base; 15-30 mm: x1.5; <15 mm:
    x2.5, capped at 0.40 (gain ACT_POS/0.40)."""
    h = float(height_above_grasp_m)
    if h > 0.030:
        scale = 1.0
    elif h > 0.015:
        scale = 1.5
    else:
        scale = 2.5
    return min(0.40, float(base_ps) * scale)


def descend_segment(stage, xy_err_m, hover_z_err_m, xy_tol=None):
    """Segmented approach state machine (pure):
    0 lift to hover z (xy held), 1 translate xy at hover height,
    2 pure vertical descent (xy frozen). No timeout bypass: xy must
    align within xy_tol (default XY_ALIGN_TOL; v24 passes 5 mm)
    before any descent below hover."""
    if stage == 0:
        return 1 if abs(float(hover_z_err_m)) < HOVER_Z_TOL else 0
    if stage == 1:
        tol = XY_ALIGN_TOL if xy_tol is None else float(xy_tol)
        return 2 if float(xy_err_m) < tol else 1
    return 2

# ---- v22: hard z floor + stronger admittance (61号: force 0.75,
# 26 spike events unchanged, amplitude 18-35 N; segment/admit/soft
# did not reduce events). Investigation: the descend TARGET sits
# 20 mm below the box top (grasp z = centre+5 mm, half_h 25 mm),
# so when a finger bottom lands on the top face the kp-5000 PD
# presses toward a target 20 mm inside the box -- penetration and
# the one-step force jump are set by that target depth, not by
# approach speed (v20) or post-contact lift (v21, one sample late).
# Lever: raise the pinch target itself. Literal top+margin is NOT
# usable: finger bottoms sit ~5 mm below TCP (side-lying pinch
# centre+6 mm works ~15 mm off the floor; bottle pinch +32 mm
# leaves bottoms ~20 mm over the 0.804 wall top after ~4 mm sag),
# so TCP at top+2 mm leaves ~3 mm of pad overlap on the side face
# -- a tip pinch that cannot be trusted to hold. Hard floor is
# therefore top-12 mm upright/inverted/tilted (TCP 8 mm above the
# v21 pinch height, pad bottom ~top-17 mm, ~17 mm of the 50 mm
# side face engaged, pinch in the upper third) and top-6 mm
# side-lying (|up_z|<0.30; current side pinch is already
# top-6.5 mm, so side behaviour is essentially unchanged and the
# floor-jam clearance is kept). PD target depth below the contact
# surface drops 20 -> 12 mm.
HARD_BELOW_TOP = 0.012       # upright/tilted/inverted floor (m)
HARD_BELOW_TOP_SIDE = 0.006  # side-lying floor (m)
# v22 stronger admittance parameter set (61号: 6 mm lift too
# little/too late; events unchanged). Earlier trigger, faster and
# higher lift; still inert unloaded (gate A unchanged).
ADMIT2_F_N = 0.5
ADMIT2_CLEAR_N = 0.2
ADMIT2_MAX_LIFT = 0.012
ADMIT2_STEP = 0.003
ADMIT2_PROP = 0.0004


def hard_floor_z(top_z, half_h, up_z, below_top=None):
    """Hard descend-target z floor from the top-face estimate.
    None when top_z unknown (no floor, v21 behaviour)."""
    if top_z is None:
        return None
    if abs(float(up_z)) < 0.30:
        below = HARD_BELOW_TOP_SIDE
    else:
        below = min(HARD_BELOW_TOP if below_top is None
                    else float(below_top), float(half_h))
    return float(top_z) - below


def hard_z_floor(z, top_z, half_h, up_z, below_top=None):
    """Raise grasp/descend target z to the hard floor (never lower)."""
    z = float(z)
    floor = hard_floor_z(top_z, half_h, up_z, below_top)
    return z if floor is None else max(z, floor)


def admittance_lift2(fmax, prev_lift, strong=True):
    """v22 admittance: strong=True uses the enlarged parameter set;
    strong=False is exactly the v21 curve (ablation)."""
    if not strong:
        return admittance_lift(fmax, prev_lift)
    f = float(fmax)
    lift = float(prev_lift)
    if f > ADMIT2_F_N:
        return min(ADMIT2_MAX_LIFT,
                   lift + ADMIT2_STEP + ADMIT2_PROP * f)
    if f < ADMIT2_CLEAR_N:
        return lift * 0.7 if lift > 0.0002 else 0.0
    return lift

# ---- v23: stage-0 collision + stage-2 floor raise (64号: spikes
# 26->13, p95 33.2->24.7, force still 0.75. Cluster A 9/13:
# desc_stage=0, t=3, xy_err=90.0 mm, peak 22-26 N. Cluster B
# 4/13: stage2, xy_err 0.3 mm, aligned descent 18-25 N).
# Investigation (static geometry):
# - xy_err 90 mm is EXACTLY the pregrasp offset (pregrasp =
#   grasp - 0.09*a_w + 35 mm z, a_w=[0,1,0] into the bin), so
#   cluster A fires on the first stage-0 lift steps from the
#   normal pregrasp pose, not deep in the bin. t=3 with force
#   sampled at act() start means steps 1-2 of the lift caused it.
# - Pregrasp TCP z = grasp(top-12) + 35 = top+23 mm; finger
#   bottoms ~TCP-5 = top+18 mm nominal. Rows are 62 mm apart
#   (inner_y 2.508-2.692, rows iy0+30/centre/iy1-30); for a
#   back-row target the pregrasp TCP sits between front/mid rows
#   and the open fingers (forward reach past pinch_ahead=20 mm,
#   closing-axis envelope 89 mm) overlap the mid-row box
#   footprint. Tilt randomization 0.10 rad raises a 100 mm box
#   edge ~5 mm, PD sag ~4 mm (bottle note), perception/top_z
#   error a few mm: the 18 mm nominal clearance is mostly eaten
#   before the lift even starts, and stage-0 lift at cap
#   3 mm/step with pos_step 0.020 (gain 0.75) plus simultaneous
#   rotation servo scrapes the neighbour top/corner or bin wall.
# - Hover hz = top+40 mm is also only ~35 mm of finger-bottom
#   clearance for the stage-1 90 mm xy translation over rows.
# Fix: raise the whole approach corridor (pregrasp +55 mm,
# hover top+60 mm), halve stage-0/1 step cap, soften stage-0/1
# gain; cluster B: hard floor top-12 -> top-8 mm (pad bottom
# ~top-13, ~13 mm side contact band, PD depth 12 -> 8 mm).
HARD_BELOW_TOP_V23 = 0.008   # upright floor v23 (m below top)
PREGRASP_Z_OFF_V22 = 0.035
PREGRASP_Z_OFF_V23 = 0.055
HOVER_ABOVE_GRASP_V22 = 0.030
HOVER_ABOVE_GRASP_V23 = 0.050
HOVER_ABOVE_TOP_V22 = 0.040
HOVER_ABOVE_TOP_V23 = 0.060
STAGE01_CAP_V23 = 0.0015     # stage-0/1 TCP cap (m/step)
STAGE01_POS_STEP_V22 = 0.020
STAGE01_POS_STEP_V23 = 0.040


def pregrasp_z_off(v23_on):
    return PREGRASP_Z_OFF_V23 if v23_on else PREGRASP_Z_OFF_V22


def hover_z(grasp_z, top_z, v23_on):
    hz = float(grasp_z) + (HOVER_ABOVE_GRASP_V23 if v23_on
                           else HOVER_ABOVE_GRASP_V22)
    if top_z is not None:
        hz = max(hz, float(top_z) + (HOVER_ABOVE_TOP_V23 if v23_on
                                     else HOVER_ABOVE_TOP_V22))
    return hz


def stage01_cap(v23_on, speed_on=True):
    if not speed_on:
        return None
    return STAGE01_CAP_V23 if v23_on else HOVER_CAP


def stage01_pos_step(v23_on):
    return STAGE01_POS_STEP_V23 if v23_on else STAGE01_POS_STEP_V22

# ---- v24: timeout bottleneck (68号: force spikes solved,
# force_over 24%->4%, p95 59->9.9 N, placed_but_force_fail 0;
# bottleneck is now timeout: current 16/100, extended 17/50
# = -20pp degradation over the 15pp red line; fail phases
# pregrasp 14 / descend 11 / close 6 / select 5 in extended;
# force = placed = 0.84, every failure is a timeout).
# Time-budget investigation (analytic, servo step =
# min(err*ACT_POS/pos_step, ACT_POS, cap), ACT_POS=15 mm):
# - Stage 1 xy translation is 90 mm (pregrasp offset) at the
#   v23 cap 1.5 mm/step + pos_step 0.040: >=58 steps/attempt,
#   vs 29 at the v22 cap 3 mm/step. That cap was cluster-A
#   insurance for the stage-0 LIFT scrape at pregrasp height
#   (finger bottom ~top+18 mm nominal, eaten by tilt/sag);
#   stage 1 runs at hover top+60 mm, finger bottom ~top+55 mm,
#   >40 mm clear of a tilt-raised neighbour edge (~+5 mm) --
#   the slow cap buys no safety there, it only eats horizon.
# - Stage 0 lift (13 mm, cap 1.5) ~9 steps: KEEP slow, that
#   is the cluster-A zone. Stage 2 (68 mm) ~48 steps, final
#   10 mm gain-limited (soft ps 0.40): KEEP, danger zone.
# - Horizon drift: descend timeout went 140 -> 240 in v20
#   (descend_timeout) but skill_cfg.EXPERT_PHASE_TIMEOUTS
#   still mirrors 140, so grasp horizon 680 < clean-path
#   timeout sum 140+240+380=760. v24 corrects the mirror
#   (skill_cfg), grasp horizon 680 -> 780.
# Fix: stage-1-only fast transit (cap 4.5 mm/step, v22 gain)
# gated on the v23 hover corridor being up; align tol
# 3 -> 5 mm (pad slack >30 mm on a 25 mm box, directed
# offsets already shift the pinch up to 8 mm; 5 mm commanded
# offset stays inside the straddle). Stage1 58 -> ~19 steps.
STAGE1_CAP_V24 = 0.0045      # stage-1 hover transit cap (m/step)
STAGE1_POS_STEP_V24 = 0.020  # stage-1 gain back to v22
XY_ALIGN_TOL_V24 = 0.005     # xy align tol before stage 2 (m)


def stage1_cap(v24_on, hover_on, stage0_on=True, speed_on=True):
    """Stage-1 cap: fast only with v24 on AND the v23 hover
    corridor up (top+60); otherwise the v23 stage0/1 cap."""
    if not speed_on:
        return None
    if v24_on and hover_on:
        return STAGE1_CAP_V24
    return stage01_cap(stage0_on, speed_on=speed_on)


def stage1_pos_step(v24_on, hover_on, stage0_on=True):
    if v24_on and hover_on:
        return STAGE1_POS_STEP_V24
    return stage01_pos_step(stage0_on)


def align_tol(v24_on):
    return XY_ALIGN_TOL_V24 if v24_on else XY_ALIGN_TOL


def stage1_steps_estimate(cap, pos_step, dist_m=0.090, tol_m=0.003,
                          act_pos=0.015):
    """Analytic stage-1 step count (cap/gain-limited decay):
    budget sanity for docs/tests, mirrors _servo arithmetic."""
    err, n = float(dist_m), 0
    while err >= float(tol_m) and n < 10000:
        step = min(err * act_pos / float(pos_step), act_pos,
                   float(cap) if cap is not None else act_pos)
        err -= step
        n += 1
    return n

# ---- v26: failure true-cause recovery (74号: force 0.80, spikes 0;
# failures = descend_contact 2 eps both arms done ~540 steps +
# true timeout 2 eps 780 steps select/descend/pregrasp).
# Investigation:
# - descend_contact terminal needs attempts > max_attempts (5):
#   SIX guard/mixed failures per arm. Retry diversification was
#   lateral offset only, and the BLIND table still reached
#   +-16 mm (attempts 3/4, repeated at 5/6) -- beyond the ~9 mm
#   open-finger lateral slack _refresh_grasp itself documents
#   ("a larger offset jammed a box end with >100 N"). v16 clamped
#   the DIRECTED offset to 8 mm but never the blind table, so
#   late retries were guaranteed scrapes. Both arms share the
#   same randomized geometry, so both burn the same budget.
# - attempts is arm-global (reset only on retreat success), the
#   exhausted task is never marked, and select re-picks tasks in
#   row order: one hard box kills the arm while other rows sit
#   graspable. Grasp-skill success is ANY held box; whole-task
#   scoring is per box. Skipping to the next task dominates
#   dying in done in both.
# - True timeout has no-exit loops: descend stage 0/1 return
#   before the stage-2 t_phase timeout check (align chase on a
#   perception-refreshed grasp_pos can run to horizon), and
#   pregrasp peer_busy (row lock) overrides the 140-step phase
#   timeout unconditionally. Select rescan (4 x 160) is bounded
#   but slow; left alone this round.
BLIND_LAT_OFFS_V25 = (0.0, 0.008, -0.008, 0.016, -0.016)
BLIND_LAT_OFFS_V26 = (0.0, 0.006, -0.006, 0.008, -0.008)
LAT_SLACK_M = 0.009          # open-finger lateral slack (expert note)
PREGRASP_WAIT_CAP = 200      # peer_busy steps before skip-to-select
HOVER_RAISE_STEP = 0.010     # corridor raise per stage<2 scrape
HOVER_RAISE_MAX = 0.030


def blind_lat_off(attempts, v26_on=True):
    """Blind lateral-search offset for a retry. v26 clamps the
    table inside the 9 mm finger slack; v25 table kept for
    ablation (EPR_V26_BLIND_CLAMP=0)."""
    table = BLIND_LAT_OFFS_V26 if v26_on else BLIND_LAT_OFFS_V25
    return table[min(max(int(attempts), 0), len(table) - 1)]


def descend_stage_timeout(stage, t_phase, timeout):
    """True when stage 0/1 has burned the whole descend budget
    without aligning: abort to a retry instead of chasing the
    refreshed grasp point to the skill horizon (no-exit loop)."""
    return int(stage) < 2 and int(t_phase) > int(timeout)


def pregrasp_wait_action(t_phase, peer_busy, ok):
    """'descend' / 'wait' / 'skip': row lock is collision safety
    and is never overridden into descend, but waiting past the
    cap returns to select to work another row instead of
    holding the horizon hostage to the peer's retry loop."""
    if not peer_busy:
        return 'descend' if (ok or int(t_phase) > 140) else 'wait'
    return 'skip' if int(t_phase) > PREGRASP_WAIT_CAP else 'wait'


def hover_raise_next(prev_raise, desc_stage):
    """Stage<2 guard trigger = corridor scrape (neighbour/wall),
    not pinch-line error: raise the approach corridor for the
    retry instead of only shifting laterally. Stage-2 contact
    keeps the directed/blind lateral logic, raise unchanged."""
    prev = float(prev_raise)
    if int(desc_stage) >= 2:
        return prev
    return min(HOVER_RAISE_MAX, prev + HOVER_RAISE_STEP)


# v27 (77号: default force 0.800, four seeds unchanged, task-skip
# ON made 700000 success->timeout; hover-raise never triggered).
# Root causes: grasp gate curriculum=0 gives ONE task/arm, so
# task_skip_available is False at attempts exhaustion -- skip
# cannot save descend_contact there. But the v26 pregrasp
# peer-wait 'skip' added skipped_slots unconditionally (only
# gated by PHASE_EXITS): select then finds no pick (only task
# skipped), unskips all AND resets attempts=0 -> unbounded
# skip/unskip churn to the horizon. Fix: skip only when another
# task really exists, cap total skips/arm, never reset attempts
# on unskip. Stage-2 descend_contact never triggers hover-raise
# (stage<2 only) and lateral retries did not converge under the
# blind clamp either: add a z dimension -- each stage-2 contact
# raises the hard floor (below_top 8->5->3mm) so the finger
# bottom presses less deep into the top face on retry.
SKIP_BUDGET = 2            # max task skips per arm per episode
CONTACT_Z_BELOW_TOP = (0.008, 0.005, 0.003)


def skip_allowed(task_slots, done_slots, skipped_slots,
                 current_slot, skips_used):
    """True only when skipping can actually switch work: another
    undone/unskipped task exists AND the per-arm skip budget is
    not exhausted. Single-task skills (grasp gate) -> False."""
    return int(skips_used) < SKIP_BUDGET and task_skip_available(
        task_slots, done_slots, skipped_slots, current_slot)


def contact_below_top(contact_retries):
    """Hard-floor depth below box top after N stage-2 contacts."""
    i = min(max(int(contact_retries), 0),
            len(CONTACT_Z_BELOW_TOP) - 1)
    return CONTACT_Z_BELOW_TOP[i]


def task_skip_available(task_slots, done_slots, skipped_slots,
                        current_slot):
    """True when another task exists that is neither done nor
    already skipped: attempts-exhausted should switch to it
    (fresh attempts) rather than terminal-fail the arm."""
    done = set(done_slots or ())
    skipped = set(skipped_slots or ())
    for name in (task_slots or ()):
        if name == current_slot or name in done or name in skipped:
            continue
        return True
    return False

# ---- v29: extended large-rel_yaw descend/pregrasp timeout (83号:
# default timeout 3/20 = predict-off group; predict two-segment
# saved only 14 close steps total, corner/missed never triggered
# in the 20-ep sample. The 3 timeouts are all rel_yaw 14-17deg;
# 2 end descend/pregrasp, 1 close with close_steps 306.)
# Investigation:
# - The pregrasp arm is the row-lock VICTIM, not the cause:
#   single-task grasp gate + v27 skip guard = peer waits in
#   pregrasp while the root arm cycles descend/close retries.
#   Each failed attempt pays select (observe-pose return) +
#   pregrasp transit + descend (<=240) + close (<=240/380):
#   ~200-300 steps/attempt, so the 780 horizon fits ~3 attempts
#   and the attempts budget (6) is unreachable -- failures read
#   timeout, never expert_failed. Large rel_yaw makes every
#   phase slower (stage-2 soft gain, guard contact, close creep
#   scaled by rel_yaw), so extended burns the horizon on retry
#   CYCLE COST, not on any single phase cap v28 tuned.
# - Root geometry: the +-8deg hand-yaw clamp is symmetric but
#   wall reach is not. _refresh_grasp: reach_left =
#   88.7-33*sin(th) mm, reach_right = 88.7+33*sin(th) mm.
#   Yawing AWAY from the own wall (left th>0, right th<0)
#   SHRINKS reach -- the clamp wastes alignment there for no
#   clearance. Yawing toward the wall grows reach; columns sit
#   88 mm from the wall (+-15 mm extended pos jitter), and the
#   existing design already tolerates ~7 mm pinch shift from
#   the grasp_pos wall clamp (reach 95.3 mm at 8deg vs 88 mm
#   nominal clearance). So: favourable sign may yaw to 16deg
#   (rel 14-17 -> ~0-9, out of predict/corner/creep zone);
#   unfavourable sign limited by reach <= clearance+7 mm,
#   floored at the v28 8deg so current-tier behaviour never
#   tightens. Centre-side knuckle reach stays < column gap
#   (148 mm cols, envelope ~89 mm + box half-proj ~26 mm).
# - Retry cycle cost: descend-contact / close-missed retries
#   return to select + observe pose only to re-pick the same
#   task. Fast retry re-setups the same target and re-enters
#   descend stage 0 (lift xy-held -> hover translate -> vertical,
#   the segmented safe path), keeping the row lock. Capped at
#   2 consecutive: after that the box may have moved and select
#   rescan (fresh perception/task choice) is worth its cost.
#   Over-force / moved-abort keep the select path (box state
#   uncertain).
import math as _math

HAND_YAW_BASE_RAD = _math.radians(8.0)    # v28 clamp
HAND_YAW_MAX_RAD = _math.radians(16.0)    # v29 favourable cap
HAND_YAW_CAP12_RAD = _math.radians(12.0)  # v30 compromise cap (86号)
HAND_REACH0_M = 0.0887                    # envelope at yaw 0
HAND_REACH_SLOPE_M = 0.033                # reach growth / sin(yaw)
HAND_REACH_MARGIN_M = 0.002               # control margin
PINCH_SHIFT_ALLOW_M = 0.007               # tolerated wall-clamp shift
FAST_RETRY_MAX = 2                        # consecutive in-place retries
FAST_RETRY_MAX_V32 = 4                    # v32: extended timeout 11/50;
# select rescan cycle (observe return + pregrasp) is the expensive
# part and _refresh_target runs every descend/close tick, so the
# stale-target risk the cap-2 guarded is already mitigated


def hand_yaw_favourable(side, theta):
    """True when yawing by theta rotates the knuckle AWAY from
    this arm's bin wall (reach shrinks, see header)."""
    return (side == 'left' and float(theta) > 0.0) or \
        (side == 'right' and float(theta) < 0.0)


def hand_yaw_limit(side, theta, clearance_m=None, v29_on=True,
                   v30_cap12=False):
    """Allowed |hand yaw| (rad) for a box grasp. v29 off or
    unknown clearance on the unfavourable side = v28 8deg."""
    if not v29_on:
        return HAND_YAW_BASE_RAD
    cap = HAND_YAW_CAP12_RAD if v30_cap12 else HAND_YAW_MAX_RAD
    if hand_yaw_favourable(side, theta):
        return cap
    if clearance_m is None:
        return HAND_YAW_BASE_RAD
    sin_lim = (float(clearance_m) + PINCH_SHIFT_ALLOW_M
               - HAND_REACH0_M - HAND_REACH_MARGIN_M) \
        / HAND_REACH_SLOPE_M
    lim = _math.asin(max(-1.0, min(1.0, sin_lim)))
    return max(HAND_YAW_BASE_RAD, min(cap, lim))


def clamp_hand_yaw(theta, side, clearance_m=None, v29_on=True,
                   v30_cap12=False):
    lim = hand_yaw_limit(side, theta, clearance_m, v29_on,
                         v30_cap12=v30_cap12)
    return max(-lim, min(lim, float(theta)))


def hand_yaw_stage2_ps(ps, grasp_yaw, v30_on=True):
    """v30 (86号): hand yaw >8deg keeps v19 final-segment slow
    gain (pos_step>=0.22) through all of stage 2. v29 yaw16
    shrank rel_yaw under the v19 rel>=8 slow trigger, so the
    rotated fingers descended at full gain and spiked 28-30N
    single-step on neighbour contact (700012/700015, rel
    3.1/7.5deg, xy aligned)."""
    if v30_on and abs(float(grasp_yaw)) > HAND_YAW_BASE_RAD:
        return max(float(ps), 0.22)
    return float(ps)


def hand_reach_m(side, theta):
    """Own-wall envelope reach incl margin (mirrors
    _refresh_grasp arithmetic)."""
    s = _math.sin(float(theta))
    base = HAND_REACH0_M - HAND_REACH_SLOPE_M * s \
        if side == 'left' else HAND_REACH0_M + HAND_REACH_SLOPE_M * s
    return base + HAND_REACH_MARGIN_M


def fast_retry_allowed(consecutive, attempts, max_attempts,
                       v29_on=True, v32_on=False):
    """In-place retry (skip select/observe round trip) while
    attempts remain and the consecutive cap is not hit."""
    cap = FAST_RETRY_MAX_V32 if v32_on else FAST_RETRY_MAX
    return bool(v29_on) and int(consecutive) < cap \
        and int(attempts) <= int(max_attempts)
