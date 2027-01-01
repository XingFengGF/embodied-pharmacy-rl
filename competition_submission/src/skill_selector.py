# VENDORED COPY of 03_matrix_pharmacy/scripts/skill_selector.py -- do not edit here.
# v10: submission and dev side share ONE selector implementation;
# sync by copying the dev file over this one (test_v10_iii
# asserts byte-identity below this header in the merged tree).
# -*- coding: utf-8 -*-
"""v6 skill selector: chain the v5 skill policies into the whole contest task.

Why this exists: v5 trains grasp / orient / lift_carry / place as separate
lines, but nothing switches between their weights at run time -- the `full`
line was only an evaluation placeholder. This module is that switch. It is
pure NumPy and imports no simulator, so it can be unit-tested anywhere and
dropped into run_model.py unchanged once the 2027-01-01 scene lands; only
the state extraction (env -> state dict) is scene-specific.

Per-box flow (one box at a time, 4 boxes, 180 s contest budget):

    decide --abnormal pose--> orient ----+
       |                                 v
       +--normal pose-----> grasp -> lift_carry -> place -> next box
                              ^          |  drop        |
                              +----------+   place fail-+
                              (re-decide)   (retry place once)

Design choices, each tied to a measured v3/v4 failure:
  * Transition guards reuse skill_cfg.skill_success, plus a confirm
    window: the success predicate must hold for `confirm_steps`
    consecutive steps before switching. Single-frame flicker (held flag
    toggling during pinch) must not hand a half-grasped box to lift_carry,
    whose start distribution assumes a stable grasp. The predicate is fed
    a CURRENT-BOX scoped state, never the episode-cumulative flags:
    SkillEnv._state's grasped/lifted/placed/dropped/peak_force only grow
    over a whole episode, so feeding them verbatim made box 2 "succeed"
    in confirm_steps on box 1's milestones, made a once-dropped box
    un-liftable forever, and re-aborted every later box on a historic
    peak_force. Scoping (see _scoped_state): place/expert finish =
    placed_count increased since this box started; lift = cur_lifted
    (current target box held above its start height); grasp = cur_grasped
    + held; dropped = cur_dropped (unrecovered drop of the current box,
    cleared by re-grasp); crush = cur_force (current force on the
    currently held object) vs cur_f_crush. Legacy cumulative-only states
    still work for one box via observed transitions / baselines captured
    at box start, and fail safe (no fake success) on later boxes.
  * Seam steps hold pose + gripper instead of returning zeros: the arm
    channels are deltas (zero = hold pose) but the gripper channel is an
    absolute closure command, so a zero action is a half-open gripper
    (cmd 0.5) that loosens the box at every skill switch. Seam actions
    therefore zero the arm deltas and repeat the last gripper command.
    The crush seam is the exception: it releases the crushing gripper
    (cmd 0, like the expert's over-force release) to stop squeezing.
  * Per-skill step budget = SKILLS[skill]['max_steps']. A skill that
    overruns its training horizon is out of distribution; retrying from a
    fresh decide beats letting it wander (v4: timeout_no_grasp / crush
    spikes came from policies running far past their competence).
  * Drop during lift_carry/place routes back to decide, not to grasp
    blindly: a dropped box may land inverted, so pose is re-read.
  * Retries are capped per box. After the cap, control for that box falls
    back to the expert (if provided): the contest pays 10 pts/box for
    motion control and 15 pts/box for model participation, so an expert
    finish banks the 10 instead of risking a crush that also ends the
    episode. Every fallback is logged -- MODEL.md must declare it.
  * Force caliber (v10): a held frame over min(18 N, cur_f_crush) records
    a force-caliber failure for the box/episode (event force_over_18) but
    does NOT abort the box or open the gripper. v7-v9 aborted + released
    on one spike frame; expert successful episodes peak at p95 45.2 N, so
    the selector destroyed expert-grade trajectories and made
    placed_count >= n_boxes unreachable (abort eats a box slot). Placed
    credit and force caliber are separate: the box can still be placed,
    force_success/model_only_force_success already fail via peak.
    Transition confirmation likewise uses CURRENT force, never the
    segment historic peak (cur_peak_force), which blocked switching
    forever after one spike. Sustained over-force is the hard clamp /
    expert close-abort's job, not a one-frame selector abort.
  * Abnormal-pose routing matches the expert's candidate window
    (clutter_expert._candidates / skill_cfg.expert_candidate_ok):
    up_z >= 0.80 and front azimuth psi in [-55, 32] deg is graspable --
    a -40 deg box goes to grasp, not orient. cos_front alone cannot
    express that asymmetric window (cos(-40) == cos(+40)), so the state
    must carry 'psi' (or 'sin_front' alongside 'cos_front'); inverted
    (up_z ~ -1, psi ~ 180) and side (up_z ~ 0, psi ~ +-90) boxes route
    to orient. A cos-only legacy state falls back to the sign-blind
    conservative bound |psi| <= 32 deg.
  * Global step budget with per-box reserve: later boxes keep a minimum
    slice so box 1 retries cannot starve boxes 2-4.
  * v34 chained integration: grasp obs masked back to its curriculum-0
    training distribution (skill_cfg.GRASP_OBS_MASK); expert fallback
    has a per-box horizon (expert_max_steps, default 2500), a
    both-arms-done/failed exit via expert_status, the per-box budget
    binds it too, and its arm speed is capped (EPR_V34_EXPERT_CAP,
    default 0.5) like the policy's.
  * v35 chained breakpoints (105号): confirm window defaults to 2 and
    HOLDS pose+gripper while confirming (the policy no longer moves
    during confirmation, so cur_force>18 cannot zero a grasp that the
    single-skill instant-success caliber already counted); grasp
    retry / next box first servos the EMPTY arms back to the observe
    pose ('reset_observe' seam -- scripted repositioning only, never
    a grasp; declared in summary reset_seam_steps, model_only caliber
    unchanged: boxes are still credited to whoever ran the skills);
    rotation action norm capped 0.35 for policy AND expert
    (EPR_V35_ROT_CAP); expert fallback, once entered, finishes ALL
    remaining boxes (EPR_V35_EXPERT_FINISH_ALL) instead of being cut
    mid-carry at the first placed_count tick -- model participation
    is reported as model/expert/reset step counts in summary(); the
    model gets a per-box burn cap (EPR_V35_MODEL_BOX_CAP) so the
    expert rescue keeps a real budget reserve; expert pos cap
    defaults OFF (EPR_V35_EXPERT_CAP, anti-windup + rot cap now bound
    it; cap 0.5 starved expert phase timeouts). Success predicates
    and scoring calibers are unchanged.
  * v36 (108号, v35 return attribution): skill confirmation uses the
    PLACED predicate (grasp = held + fmin>=2.5 via cur_grasped), the
    same caliber single-skill eval terminates on; current force >18 N
    at the confirm instant no longer blocks skill advance -- it is
    recorded separately (force_over_18 / boxes_force_failed / eval
    peak) and still fails the force caliber. Rotation cap is
    per-skill (grasp uncapped = v33 training distribution,
    lift_carry 0.60, place/expert 0.35). Grasp (re-)entry masks the
    obs prev_action block to the training value 0 (seam gripper -1/-1
    gave norm 1.41) and the seam ends with gripper action 0.
    reset_observe is capped (150 steps, stall exit, per-box seam
    budget, disabled for the box after a reached=False timeout) so
    it cannot burn 301 steps per retry. The grasped box identity is
    latched at grasp success; lift/place target switches away from
    it are logged/counted (03->01 switch telemetry).

Agent contract (same as train_skills): agent.act(obs, deterministic=True,
rng=rng) -> (action, ...). Expert contract: expert_action(obs) -> action.
State dict contract: SkillEnv._state() -- current-box keys cur_grasped /
cur_lifted / cur_dropped / cur_force / cur_f_crush / held / held_name /
held_side, 'up_z'/'cos_front'/'sin_front'/'psi' of the target box, and
'placed_count'. Episode-cumulative grasped/lifted/placed/dropped/
peak_force may be present for reporting; the selector only uses them
through box-start baselines when the cur_* keys are absent.
'lift_carry' success additionally needs 'carry_ready' (or
carry_dist_xy + carry_clearance_m) from SkillEnv._state -- a state
builder that only supplies 'lifted' will never switch lift_carry
-> place (carry-distribution arrival, not merely +5 cm lifted).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from skill_cfg import (FORCE_LIMIT_N, PREV_ACTION_OBS_SLICE, SKILLS,
                       TIME_OBS_INDEX, V36_RESET_MAX_STEPS,
                       cap_policy_action, force_ok, mask_grasp_obs,
                       rot_cap_for_skill, skill_placed_success,
                       skill_success, time_feature)
except ImportError:  # standalone use before the file lands in scripts/
    SKILLS = {
        'grasp': {'max_steps': 780}, 'orient': {'max_steps': 2080},
        'lift_carry': {'max_steps': 580}, 'place': {'max_steps': 300},
    }

    FORCE_LIMIT_N = 18.0
    TIME_OBS_INDEX = 85

    def cap_policy_action(action, pos_cap=0.5, rot_cap=0.35):
        # DEGRADED fallback (skill_cfg import failed): identity clip
        # only -- NO pos/rot norm cap here. The real cap lives in
        # skill_cfg.cap_policy_action; this path must not be used for
        # chained eval or submission (arm-speed protection absent).
        return np.clip(np.asarray(action, dtype=float), -1.0, 1.0)

    def mask_grasp_obs(obs):
        # DEGRADED fallback: same dims as skill_cfg.GRASP_OBS_MASK
        # (candidate 216-225/244-253 zero, wrist count 54/56 = 0.25).
        o = np.asarray(obs, dtype=float).copy()
        for d in list(range(216, 226)) + list(range(244, 254)):
            if d < o.shape[-1]:
                o[..., d] = 0.0
        for d in (54, 56):
            if d < o.shape[-1]:
                o[..., d] = 0.25
        return o

    def time_feature(step, horizon):
        return float(min(1.0, max(0.0, float(step) / max(1.0, float(horizon)))))

    PREV_ACTION_OBS_SLICE = (71, 85)
    V36_RESET_MAX_STEPS = 150

    def rot_cap_for_skill(skill, environ=None):
        # DEGRADED fallback defaults (skill_cfg.V36_ROT_CAP_BY_SKILL)
        return {'grasp': 0.0, 'lift_carry': 0.60}.get(str(skill), 0.35)

    def skill_placed_success(skill, state):
        if skill == 'grasp':
            return bool(state.get('grasped')) and bool(state.get('held'))
        if skill == 'lift_carry':
            if not state.get('held') or state.get('dropped'):
                return False
            if 'carry_ready' in state:
                return bool(state.get('carry_ready'))
            d, c = state.get('carry_dist_xy'), state.get('carry_clearance_m')
            return bool(d is not None and c is not None
                        and float(d) <= 0.05 and 0.035 <= float(c) <= 0.13)
        if skill == 'place':
            return bool(state.get('placed'))
        if skill == 'orient':
            return bool(state.get('held')) and \
                float(state.get('up_z', 0.0)) > 0.97 and \
                float(state.get('cos_front', 0.0)) > 0.94
        raise ValueError('unknown skill %r' % (skill,))

    def force_ok(state):
        peak = float(state.get('peak_force', 0.0) or 0.0)
        return peak <= min(FORCE_LIMIT_N,
                           float(state.get('f_crush', float('inf'))))

    def skill_success(skill, state):
        if not force_ok(state):
            return False
        if skill == 'grasp':
            return bool(state.get('grasped')) and bool(state.get('held'))
        if skill == 'orient':
            return bool(state.get('held')) and float(state.get('up_z', 0.0)) > 0.97 \
                and float(state.get('cos_front', 0.0)) > 0.94
        if skill == 'lift_carry':
            # v7: carry-distribution arrival, not merely +5 cm lifted
            if not state.get('held') or state.get('dropped'):
                return False
            if 'carry_ready' in state:
                return bool(state.get('carry_ready'))
            d, c = state.get('carry_dist_xy'), state.get('carry_clearance_m')
            return bool(d is not None and c is not None
                        and float(d) <= 0.05 and 0.035 <= float(c) <= 0.13)
        if skill == 'place':
            return bool(state.get('placed'))
        raise ValueError('unknown skill %r' % (skill,))


CHAIN = ('grasp', 'lift_carry', 'place')   # orient substitutes for grasp
# Abnormal routing = outside the expert's normal candidate window
# (clutter_expert._candidates, skill_cfg.expert_candidate_ok): the expert
# grasps up_z >= 0.80 with front azimuth psi in [-55, 32] deg, so the
# selector must not send a -40 deg box to orient. The old cos_front < 0.85
# rule (~|psi| > 32 deg, sign-blind) did exactly that.
EXPERT_UP_Z_MIN = 0.80
EXPERT_PSI_MIN_RAD = -math.radians(55.0)
EXPERT_PSI_MAX_RAD = math.radians(32.0)
ABNORMAL_UP_Z = EXPERT_UP_Z_MIN
# sign-blind fallback for cos-only legacy states: |psi| <= 32 deg is the
# largest azimuth range cos_front alone can prove inside the window
ABNORMAL_COS_FRONT = math.cos(EXPERT_PSI_MAX_RAD)
GRIP_DIMS = (6, 13)   # gripper_cmd dims (right, left); absolute closure


class SkillSelector:
    """State machine switching between per-skill policy weights."""

    def __init__(self, agents, expert_action=None, n_boxes=4,
                 total_step_budget=9000, confirm_steps=2,
                 max_retries_per_box=2, place_retries=1,
                 min_steps_per_box=600, seed=0, expert_takeover=None,
                 expert_max_steps=2500, expert_status=None):
        # v13: orient deferred (awaiting 2027-01-01 orientation ruling);
        # its agent is optional -- abnormal boxes then go straight to
        # the expert fallback instead of a missing/stale orient policy.
        missing = [s for s in ('grasp', 'lift_carry', 'place')
                   if s not in agents]
        if missing:
            raise ValueError('missing skill agents: %s' % missing)
        self.agents = agents
        self.expert_action = expert_action
        # v10: called once with the selector state when fallback starts,
        # so the expert adopts the current box/phase/gripper instead of
        # restarting in select with cmd 0 and throwing the held box away
        self.expert_takeover = expert_takeover
        # v34: expert fallback gets a horizon + a status exit. Before,
        # a finished/failed expert (both arms done) was re-entered every
        # step until the 9000-step budget died -- one dead box ate the
        # whole episode (0-box amplifier). expert_status() optionally
        # returns {side: (phase, fail_reason)}; both arms terminal
        # (phase 'done' or a fail_reason) aborts the box immediately.
        # expert_max_steps<=0 disables the horizon (ablation only).
        self.expert_max_steps = int(expert_max_steps)
        self.expert_status = expert_status
        self.n_boxes = int(n_boxes)
        self.total_step_budget = int(total_step_budget)
        self.confirm_steps = int(confirm_steps)
        self.max_retries_per_box = int(max_retries_per_box)
        self.place_retries = int(place_retries)
        self.min_steps_per_box = int(min_steps_per_box)
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.box = 0                 # current box index
        self.skill = None            # current skill or 'expert'/'done'
        self.skill_steps = 0
        self.total_steps = 0
        self.confirm = 0             # consecutive success-predicate steps
        self.retries = 0             # failed attempts on current box
        self.place_tries = 0
        self.events = []             # (total_step, box, event, detail)
        self.boxes_done = 0
        self.boxes_expert = 0
        self.boxes_aborted = 0
        self.force_failed = False        # any box crossed the 18N line
        self.box_force_failed = False    # current box crossed it
        self.boxes_force_failed = 0
        self._peak_increased = False
        self._last_action = np.zeros(14)
        # current-box baselines: cumulative counters only count as this
        # box's progress when they move past the value at box start
        self._box_started = False    # baselines captured for current box
        self._placed_baseline = None         # placed_count at box start
        self._placed_bool_baseline = False   # legacy 'placed' at box start
        self._peak_baseline = 0.0            # legacy peak_force at box start
        self._lifted_at_entry = False        # legacy 'lifted' at lift entry
        self._seen_placed_count = None
        self._seen_placed_bool = False
        self._seen_peak_force = 0.0
        # v35 accounting / seams
        self.model_steps = 0         # policy skill steps
        self.expert_steps = 0        # expert fallback steps
        self.reset_seam_steps = 0    # observe-reset seam steps (scripted)
        self.confirm_hold_steps = 0
        self.expert_takeovers = 0
        self.attempts_per_box = {}   # box -> failed attempts + 1 at close
        self._box_start_step = 0
        self._reset_steps = 0        # current reset_observe seam length
        self._expert_finish_all = False  # latched at takeover (v35)
        self._expert_steps_total = 0
        # v36 accounting / latches (108号)
        self.skill_entries = {}      # skill -> entries
        self.skill_successes = {}    # skill -> confirmed successes
        self.confirm_max = 0         # longest confirm streak seen
        self.force_confirm_blocked_steps = 0  # placed-true but cur_force
        # >18 steps (v35 would have zeroed the confirm on these)
        self.prev_act_resets = 0     # grasp entries with prev_action masked
        self.target_switches = 0     # lift/place target != grasped box
        self.reset_seam_reached = 0
        self.reset_seam_timeouts = 0
        self._grasped_box_name = None   # latched at grasp success
        self._grasped_side = None
        self._target_switch_logged = False
        self._mask_prev_on_grasp = False
        self._seams_this_box = 0
        self._seam_disabled_box = -1    # box idx where seam timed out
        self._seam_stall_steps = 0
        return self

    def _log(self, event, detail=''):
        self.events.append((self.total_steps, self.box, event, detail))

    @property
    def done(self):
        return self.box >= self.n_boxes or \
            self.total_steps >= self.total_step_budget

    @staticmethod
    def _switch(name, default=True):
        v = os.environ.get(name)
        if v is None:
            return bool(default)
        return v.strip().lower() not in ('0', 'false', 'no', 'off', '')

    def _takeover(self, state, skill_hint):
        """Expert takeover with the gripper truth attached (v35).

        adopt() used to infer closure from grip_q alone and could
        loosen a box the policy was commanding shut; pass the last
        executed action so cmd = max(closure, last gripper cmd).
        The hint vocabulary is the selector's skill names; adopt maps
        them (grasp/orient/lift_carry/place) to expert phases."""
        self.expert_takeovers += 1
        self._expert_finish_all = self._switch(
            'EPR_V35_EXPERT_FINISH_ALL', True)
        self._expert_horizon_boxes = max(1, self.n_boxes - self.box)
        if self.expert_takeover is not None:
            self.expert_takeover(dict(
                state, skill=skill_hint, box=self.box,
                last_action=[float(v) for v in self._last_action],
                finish_all=bool(self._expert_finish_all)))

    def _enter(self, skill, why, state=None):
        self.skill = skill
        self.skill_steps = 0
        self.confirm = 0
        self.skill_entries[skill] = self.skill_entries.get(skill, 0) + 1
        if skill == 'grasp':
            # v36: first grasp policy step sees prev_action = 0 (the
            # training value), not the seam's gripper -1/-1 (norm 1.41)
            self._mask_prev_on_grasp = True
        if skill in ('lift_carry', 'place'):
            self._target_switch_logged = False
        if skill == 'place':
            self.place_tries += 1
        if skill == 'lift_carry':
            # legacy cumulative 'lifted' already true at entry is a previous
            # box/attempt's milestone, not this lift (see _scoped_state)
            self._lifted_at_entry = bool(state.get('lifted')) if state else False
        # v35 entry diagnostics: which box/attempt, what the entry
        # state looked like (target, held, prev_action norm -- the
        # grasp-entry OOD fields of 105号 A), so a chained return can
        # attribute a failure to entry distribution vs policy.
        diag = ''
        if state:
            pa = state.get('prev_action')
            pa_norm = ('%.2f' % float(np.linalg.norm(
                np.asarray(pa, dtype=float)))) if pa is not None else '?'
            diag = (' [box=%d attempt=%d target=%s held=%s '
                    'placed=%s prev_act_norm=%s at_observe=%s]'
                    % (self.box, self.retries + 1,
                       state.get('target_name'), bool(state.get('held')),
                       state.get('placed_count'), pa_norm,
                       state.get('at_observe')))
        self._log('enter', '%s (%s)%s' % (skill, why, diag))

    @staticmethod
    def _psi(state):
        """Front azimuth psi (rad, [-pi, pi]) or None if unknowable.

        psi = atan2(front_x, -front_y), the expert's convention. Prefer an
        explicit 'psi'; 'sin_front' (= front_x) + 'cos_front' (= -front_y)
        is equivalent. cos_front alone has no sign, hence None."""
        if state.get('psi') is not None:
            psi = float(state['psi'])
        elif state.get('sin_front') is not None:
            psi = math.atan2(float(state['sin_front']),
                             float(state.get('cos_front', 1.0)))
        else:
            return None
        return (psi + math.pi) % (2.0 * math.pi) - math.pi

    def _decide(self, state):
        """Pick grasp vs orient: orient iff outside the expert window."""
        up_z = float(state.get('up_z', 1.0))
        cos_front = float(state.get('cos_front', 1.0))
        psi = self._psi(state)
        if psi is not None:
            abnormal = up_z < EXPERT_UP_Z_MIN or \
                not (EXPERT_PSI_MIN_RAD <= psi <= EXPERT_PSI_MAX_RAD)
            detail = 'up_z=%.2f psi=%.0fdeg' % (up_z, math.degrees(psi))
        else:   # cos-only legacy state: sign-blind conservative bound
            abnormal = up_z < EXPERT_UP_Z_MIN or cos_front < ABNORMAL_COS_FRONT
            detail = 'up_z=%.2f cos=%.2f (no psi)' % (up_z, cos_front)
        if abnormal and 'orient' not in self.agents:
            if self.expert_action is not None:
                self._takeover(state, 'orient')
                self._enter('expert', 'abnormal, orient deferred: '
                            + detail, state)
            else:
                self._enter('grasp', 'abnormal, no orient/expert: '
                            + detail, state)
        elif abnormal:
            self._enter('orient', 'abnormal ' + detail, state)
        else:
            self._enter('grasp', 'normal pose ' + detail, state)

    # ------------------------------------------------------- current-box scope
    def _capture_box_baselines(self, state):
        """First state of a box: cumulative counters become baselines."""
        if self._box_started:
            return
        self._box_started = True
        pc = state.get('placed_count')
        self._placed_baseline = int(pc) if pc is not None else None
        self._placed_bool_baseline = bool(state.get('placed'))
        # _peak_baseline is set at reset/_next_box from the last seen peak,
        # so a first-step legacy peak above crush still aborts box 1 while
        # the same historic peak cannot chain-abort box 2

    def _placed_increased(self, state):
        """This box placed: placed_count moved past the box-start value."""
        pc = state.get('placed_count')
        if pc is not None and self._placed_baseline is not None:
            return int(pc) > self._placed_baseline
        return bool(state.get('placed')) and not self._placed_bool_baseline

    def _crush_now(self, state):
        """(is_over, force, limit): CURRENT held-object force over the line.

        v10: this only RECORDS a force-caliber failure; it never aborts
        the box or releases the gripper (see module docstring). Legacy
        peak_force fallback: only a NEW peak past the box-start baseline
        counts as this box crossing."""
        limit = min(FORCE_LIMIT_N,
                    float(state.get('cur_f_crush',
                                    state.get('f_crush', np.inf))))
        if state.get('cur_force') is not None:
            force = float(state['cur_force'])
            return force > limit, force, limit
        force = float(state.get('peak_force', 0.0))
        return force > limit and force > self._peak_baseline, force, limit

    def _scoped_state(self, state):
        """Current-box view of `state` for skill_success.

        Every cumulative episode flag is replaced by its current-box
        counterpart or by a transition past a box/attempt baseline, so a
        previous box's milestones can never confirm this box's skills."""
        held = bool(state.get('held'))
        if 'cur_lifted' in state:
            lifted = bool(state['cur_lifted']) and held
        else:   # legacy: only a lifted transition during this lift counts
            lifted = bool(state.get('lifted')) and held and \
                not self._lifted_at_entry
        dropped = bool(state['cur_dropped']) if 'cur_dropped' in state \
            else bool(state.get('dropped'))
        # v10: confirmation force = CURRENT force. cur_peak_force / episode
        # peak are historic: one spike frame must not block switching for
        # the rest of the segment (force caliber is recorded separately).
        if state.get('cur_force') is not None:
            peak = float(state['cur_force'])
        elif self._peak_increased:
            peak = float(state.get('peak_force', 0.0))
        else:
            peak = 0.0
        return {
            'grasped': bool(state['cur_grasped']) if 'cur_grasped' in state
                       else bool(state.get('grasped')),
            'lifted': lifted,
            'held': held,
            'placed': self._placed_increased(state),
            'all_placed': bool(state.get('all_placed')),
            # a drop that has been re-grasped (held again) is recovered;
            # it must not block lift_carry forever
            'dropped': dropped and not held,
            'peak_force': peak,
            'f_crush': float(state.get('cur_f_crush',
                                       state.get('f_crush', np.inf))),
            'up_z': float(state.get('up_z', 0.0)),
            'cos_front': float(state.get('cos_front', 0.0)),
            'sin_front': float(state.get('sin_front', 0.0)),
            'psi': state.get('psi'),
            # carry-distribution arrival (b): without these the scoped
            # state can never pass lift_carry skill_success
            **({k: state[k] for k in
                ('carry_ready', 'carry_dist_xy', 'carry_clearance_m')
                if k in state}),
        }

    def _hold_action(self):
        """Seam action: hold pose (zero arm deltas), keep gripper command.

        A plain zero action would command gripper closure 0.5 (half open)
        and loosen a held box at every skill switch."""
        action = np.zeros(14)
        for d in GRIP_DIMS:
            action[d] = self._last_action[d]
        return action

    def _release_action(self, state):
        """Crush seam: hold pose, open the crushing gripper (cmd 0)."""
        action = self._hold_action()
        side = state.get('held_side')
        dims = {'right': (6,), 'left': (13,)}.get(side, GRIP_DIMS)
        for d in dims:
            action[d] = -1.0
        return action

    def _next_box(self, how):
        if how == 'placed':
            self.boxes_done += 1
        elif how == 'expert':
            self.boxes_expert += 1
        else:
            self.boxes_aborted += 1
        if self.box_force_failed:
            self.boxes_force_failed += 1
        self.box_force_failed = False
        self.attempts_per_box[int(self.box)] = self.retries + 1
        self._log('box_done', '%s [box=%d attempts=%d box_steps=%d]'
                  % (how, self.box, self.retries + 1,
                     self.total_steps - self._box_start_step))
        self.box += 1
        self._box_start_step = self.total_steps
        self._grasped_box_name = None
        self._grasped_side = None
        self._seams_this_box = 0
        self.skill = None
        self.retries = 0
        self.place_tries = 0
        self.confirm = 0
        self._lifted_at_entry = False
        # next box's baselines are the cumulative counters as last seen:
        # everything up to here belongs to previous boxes
        self._box_started = True
        self._placed_baseline = self._seen_placed_count
        self._placed_bool_baseline = self._seen_placed_bool
        self._peak_baseline = self._seen_peak_force

    def _fail_attempt(self, state, why):
        """Current skill failed: retry, expert-fallback, or abort the box."""
        self.retries += 1
        self._log('fail', '%s: %s (retry %d)' % (self.skill, why, self.retries))
        if self.retries <= self.max_retries_per_box:
            self.skill = None      # re-decide next step (pose may have changed)
            return
        if self.expert_action is not None:
            self._takeover(state, self.skill)
            self._enter('expert', 'retries exhausted', state)
        else:
            self._next_box('aborted')

    def _budget_left_for_box(self):
        remaining_boxes = self.n_boxes - self.box
        reserve = self.min_steps_per_box * max(0, remaining_boxes - 1)
        return self.total_step_budget - self.total_steps - reserve

    def _model_box_cap(self):
        """Per-box model burn cap (v35): steps the model may spend on
        one box before the expert rescue takes over, so fallback keeps
        a real reserve instead of a few hundred steps (105号 C).
        EPR_V35_MODEL_BOX_CAP: 0 = off, >0 = explicit cap. Default:
        fair share minus a 600-step expert reserve, floored at 900.
        Only binds when an expert fallback exists (pure-model
        measurement must not abort boxes early)."""
        if self.expert_action is None:
            return 0
        v = os.environ.get('EPR_V35_MODEL_BOX_CAP')
        if v is not None:
            return int(float(v))
        fair = self.total_step_budget // max(1, self.n_boxes)
        return max(900, fair - 600)

    def _need_observe_reset(self, state):
        """Empty-handed grasp entry must start at the observe pose
        (105号 A: retry/next-box grasp entered with the arm parked by
        the pad, prev_action nonzero, time reset -- all OOD). The seam
        needs the state builder's observe_action/at_observe fields;
        without them (legacy adapter) it is skipped, never faked."""
        if not self._switch('EPR_V35_OBSERVE_RESET', True):
            return False
        # v36: a seam that timed out reached=False on this box, or the
        # per-box seam budget, disables further seams for the box --
        # v35 burned 301 steps x 37 retries re-entering a seam whose
        # at_observe predicate could not become true (108号).
        if self._switch('EPR_V36_RESET_CAP', True) and (
                self._seam_disabled_box == self.box
                or self._seams_this_box >= 3):
            return False
        if state.get('held'):
            return False
        if state.get('observe_action') is None:
            return False
        at = state.get('at_observe')
        if at is None:
            return False
        if isinstance(at, dict):
            return not all(bool(v) for v in at.values())
        return not bool(at)

    # ------------------------------------------------------------------- step
    def step(self, obs, state):
        """One control step. Returns (action, info)."""
        info = {'box': self.box, 'skill': self.skill, 'event': None}
        if self.done:
            info.update(skill='done', event='done')
            return self._hold_action(), info
        self.total_steps += 1   # every call is one sim step, seams included
        self._capture_box_baselines(state)
        # last-seen cumulative counters, for the next box's baselines
        pc = state.get('placed_count')
        self._seen_placed_count = int(pc) if pc is not None else None
        self._seen_placed_bool = bool(state.get('placed'))
        # v34 per-box budget; v35: an expert that owns ALL remaining
        # boxes is bound only by the total budget (the per-box reserve
        # exists to protect later boxes FROM the current one -- the
        # expert IS the later boxes' controller now).
        expert_owns_rest = self.skill == 'expert' and \
            getattr(self, '_expert_finish_all', False)
        if not expert_owns_rest and self._budget_left_for_box() <= 0:
            if self.skill == 'expert' and self._placed_increased(state):
                self._next_box('expert')
                info.update(event='expert_placed')
            else:
                self._log('fail', 'box budget exhausted')
                self._next_box('aborted')
                info.update(event='box_budget_exhausted')
            return self._hold_action(), info

        # v10 force caliber: record, never abort/release on one frame.
        self._peak_increased = float(state.get('peak_force', 0.0)) > \
            self._seen_peak_force
        over, force, limit = self._crush_now(state)
        if over and not self.box_force_failed:
            self.box_force_failed = True
            self.force_failed = True
            self._log('force_over_18', 'cur_force=%.1fN limit=%.1fN '
                      '(recorded, box continues)' % (force, limit))
            info['event'] = 'force_over_18'
        self._seen_peak_force = max(self._seen_peak_force,
                                    float(state.get('peak_force', 0.0)))
        info['force_failed'] = bool(self.force_failed)
        info['box_force_failed'] = bool(self.box_force_failed)

        # v35 observe-reset seam: empty arms servo back to observe
        # before a grasp (re-)entry. Scripted repositioning only --
        # no grasping, gripper open; counted in reset_seam_steps and
        # declared as seam, not expert, in summary (105号 A).
        if self.skill == 'reset_observe':
            self._reset_steps += 1
            self.reset_seam_steps += 1
            at = state.get('at_observe')
            done_reset = bool(at) and (all(bool(v) for v in at.values())
                                       if isinstance(at, dict)
                                       else bool(at))
            # v36 seam exits (108号): cap 150 (was 300), stall exit when
            # the servo command has decayed but at_observe (actual tcp)
            # never fires, and a reached=False timeout disables the
            # seam for the rest of this box instead of re-burning it
            # every retry. EPR_V36_RESET_CAP=0 restores v35 (300, retry).
            cap_on = self._switch('EPR_V36_RESET_CAP', True)
            max_reset = int(float(os.environ.get(
                'EPR_V36_RESET_MAX_STEPS', V36_RESET_MAX_STEPS))) \
                if cap_on else 300
            oa = state.get('observe_action')
            if cap_on and oa is not None and not done_reset and \
                    float(np.linalg.norm(np.asarray(
                        oa, dtype=float)[:14])) < 0.05:
                self._seam_stall_steps += 1
            else:
                self._seam_stall_steps = 0
            stalled = cap_on and self._seam_stall_steps >= 10
            if done_reset or self._reset_steps > max_reset or stalled or \
                    oa is None:
                if done_reset:
                    self.reset_seam_reached += 1
                else:
                    self.reset_seam_timeouts += 1
                    if cap_on:
                        self._seam_disabled_box = self.box
                self._log('reset_observe_done',
                          'steps=%d reached=%s stalled=%s observe_err=%s'
                          % (self._reset_steps, done_reset, stalled,
                             state.get('observe_err_m')))
                self.skill = None
                self._reset_steps = 0
                self._seam_stall_steps = 0
                info.update(event='reset_observe_done', skill=None)
                # v36 seam end: gripper action 0 (prev_action training
                # value), not hold -1/-1. The env gripper rate limiter
                # clips the closing jump to +0.06, so fingers stay
                # open; the grasp-entry obs mask zeroes the rest.
                if not state.get('held') and self._switch(
                        'EPR_V36_PREV_ACT_RESET', True):
                    self._last_action = np.zeros(14)
                    return np.zeros(14), info
                return self._hold_action(), info
            action = np.clip(np.asarray(state['observe_action'],
                                        dtype=float).reshape(-1)[:14],
                             -1.0, 1.0)
            if action.size < 14:
                action = np.pad(action, (0, 14 - action.size))
            self._last_action = action.copy()
            info.update(skill='reset_observe', event='reset_observe')
            return action, info

        if self.skill is None:
            if self._need_observe_reset(state):
                self._reset_steps = 0
                self._seam_stall_steps = 0
                self._seams_this_box += 1
                self._enter('reset_observe',
                            'empty-handed grasp entry off observe pose',
                            state)
                info['skill'] = self.skill
                return self._reset_action(state, info)
            self._decide(state)
            info['skill'] = self.skill

        # v35 model burn cap: hand the box (and, finish-all, the rest)
        # to the expert while a rescue budget still exists.
        cap = self._model_box_cap()
        if cap > 0 and self.skill not in ('expert', 'reset_observe') \
                and self.total_steps - self._box_start_step > cap:
            self._log('fail', 'model box cap %d steps burned '
                      '(box_steps=%d) -> expert rescue'
                      % (cap, self.total_steps - self._box_start_step))
            self._takeover(state, self.skill)
            self._enter('expert', 'model box cap', state)
            info.update(event='model_box_cap', skill='expert')
            return self._hold_action(), info

        # drop detection mid-carry: re-decide from the new pose.
        dropped_now = bool(state['cur_dropped']) if 'cur_dropped' in state \
            else bool(state.get('dropped'))
        if self.skill in ('lift_carry', 'place') and dropped_now \
                and not state.get('held') and not state.get('cur_on_pad') \
                and not (self.skill == 'place'
                         and self._placed_increased(state)):
            self._fail_attempt(state, 'dropped')
            info.update(event='dropped', skill=self.skill)
            return self._hold_action(), info

        # v36 target-identity telemetry: lift/place must work the box
        # grasp latched; a target_name switch (03->01 in the v35
        # return, correlated with lift 0/15) is logged once per skill
        # entry and counted, never silently followed.
        if self.skill in ('lift_carry', 'place') and \
                self._grasped_box_name is not None and \
                state.get('target_name') is not None and \
                state.get('target_name') != self._grasped_box_name and \
                not self._target_switch_logged:
            self._target_switch_logged = True
            self.target_switches += 1
            self._log('target_switch',
                      '%s grasped=%s target=%s held=%s held_name=%s'
                      % (self.skill, self._grasped_box_name,
                         state.get('target_name'),
                         bool(state.get('held')),
                         state.get('held_name')))
        # transition guard with confirm window, on the current-box scope.
        # v36 placed caliber (108号): confirmation is the placed
        # predicate (grasp = held + fmin>=2.5), exactly what
        # single-skill eval terminates on. v35 also required
        # cur_force<=18 at the confirm instant, so a pinch-force
        # transient zeroed confirms the single-skill 0.60 already
        # counted. Force failure is still recorded separately
        # (_crush_now / boxes_force_failed / evaluator peak) and
        # still fails force_success/model_only -- it just no longer
        # blocks skill advance. EPR_V36_PLACED_CONFIRM=0 restores
        # the v35 force-gated confirmation.
        _scoped = self._scoped_state(state)
        if self.skill != 'expert' and self._switch(
                'EPR_V36_PLACED_CONFIRM', True):
            _pred = skill_placed_success(self.skill, _scoped)
            if _pred and not skill_success(self.skill, _scoped):
                self.force_confirm_blocked_steps += 1
        elif self.skill != 'expert':
            _pred = skill_success(self.skill, _scoped)
        else:
            _pred = False
        if self.skill != 'expert' and _pred:
            self.confirm += 1
            self.confirm_max = max(self.confirm_max, self.confirm)
            if self.confirm >= self.confirm_steps:
                nxt = {'grasp': 'lift_carry', 'orient': 'lift_carry',
                       'lift_carry': 'place', 'place': None}[self.skill]
                self.skill_successes[self.skill] = \
                    self.skill_successes.get(self.skill, 0) + 1
                if self.skill in ('grasp', 'orient'):
                    # latch the held box identity for lift/place
                    self._grasped_box_name = state.get('held_name') or \
                        state.get('target_name')
                    self._grasped_side = state.get('held_side')
                self._log('success',
                          '%s [box=%d attempt=%d skill_steps=%d '
                          'held=%s fmin=%s cur_force=%s confirm=%d]'
                          % (self.skill, self.box, self.retries + 1,
                             self.skill_steps, state.get('held_name'),
                             state.get('cur_fmin'),
                             state.get('cur_force'), self.confirm))
                info['event'] = 'skill_success:%s' % self.skill
                if nxt is None:
                    self._next_box('placed')
                else:
                    self._enter(nxt, 'prev success', state)
                info['skill'] = self.skill
                return self._hold_action(), info
            # v35 confirm-hold: predicate true but unconfirmed -- hold
            # pose+gripper instead of letting the policy keep moving
            # (it squeezed cur_force>18 and zeroed the confirm, a
            # caliber the single-skill instant success never had).
            if self._switch('EPR_V35_CONFIRM_HOLD', True):
                self.skill_steps += 1
                self.confirm_hold_steps += 1
                # v36: do not overwrite a same-step force_over_18
                # event (placed confirm now runs on over-force
                # frames; the force record is the headline event)
                if not info.get('event'):
                    info['event'] = 'confirm_hold:%s' % self.skill
                info['skill'] = self.skill
                return self._hold_action(), info
        else:
            self.confirm = 0

        # per-skill horizon: out-of-distribution wandering is how v4 crushed
        if self.skill != 'expert' and \
                self.skill_steps >= SKILLS[self.skill]['max_steps']:
            if self.skill == 'place' and \
                    self.place_tries <= self.place_retries and state.get('held'):
                self._log('fail', 'place timeout, retry place')
                self._enter('place', 'place retry', state)
                info.update(event='place_retry', skill='place')
            else:
                self._fail_attempt(state, 'skill timeout')
                info.update(event='skill_timeout', skill=self.skill)
            return self._hold_action(), info

        if self.skill == 'expert':
            ev = self._expert_exit_check(state, info)
            if ev is not None:
                return ev
        self.skill_steps += 1
        # v36 per-skill rot cap (grasp uncapped = training dist);
        # EPR_V35_ROT_CAP explicit still overrides all (ablation)
        rot_cap = rot_cap_for_skill(
            'expert' if self.skill == 'expert' else self.skill)
        if self.skill == 'expert':
            self.expert_steps += 1
            self._expert_steps_total += 1
            # v35: expert pos cap defaults OFF (EPR_V35_EXPERT_CAP;
            # EPR_V34_EXPERT_CAP still honoured when explicitly set).
            # Anti-windup + rot cap bound the expert now; cap 0.5
            # slowed its servo into unscaled phase timeouts (105号 C).
            cap_env = os.environ.get('EPR_V35_EXPERT_CAP',
                                     os.environ.get('EPR_V34_EXPERT_CAP',
                                                    '0'))
            action = cap_policy_action(
                np.asarray(self.expert_action(obs), dtype=float),
                float(cap_env), rot_cap=rot_cap)
        else:
            self.model_steps += 1
            obs = np.asarray(obs, dtype=float).copy()
            if obs.size > TIME_OBS_INDEX:
                obs[TIME_OBS_INDEX] = time_feature(
                    max(0, self.skill_steps - 1),
                    SKILLS[self.skill]['max_steps'])
            if self.skill == 'grasp' and os.environ.get(
                    'EPR_V34_GRASP_OBS_MASK', '1') != '0':
                obs = mask_grasp_obs(obs)
            if self.skill == 'grasp' and self._mask_prev_on_grasp:
                self._mask_prev_on_grasp = False
                if self._switch('EPR_V36_PREV_ACT_RESET', True):
                    lo, hi = PREV_ACTION_OBS_SLICE
                    if obs.size >= hi:
                        obs[lo:hi] = 0.0
                        self.prev_act_resets += 1
            action = cap_policy_action(
                np.asarray(self.agents[self.skill].act(
                    obs, deterministic=True, rng=self.rng)[0],
                    dtype=float),
                float(os.environ.get('EPR_V33_POLICY_POS_CAP', '0.5')),
                rot_cap=rot_cap)
        action = np.clip(action, -1.0, 1.0)
        self._last_action = action.copy()
        info['skill'] = self.skill
        return action, info

    def _reset_action(self, state, info):
        self._reset_steps += 1
        self.reset_seam_steps += 1
        action = np.clip(np.asarray(state['observe_action'],
                                    dtype=float).reshape(-1)[:14],
                         -1.0, 1.0)
        if action.size < 14:
            action = np.pad(action, (0, 14 - action.size))
        self._last_action = action.copy()
        info.update(skill='reset_observe', event='reset_observe')
        return action, info

    def _expert_exit_check(self, state, info):
        """Expert-mode exits. Returns (action, info) or None to act.

        v35 finish-all (default): the expert keeps BOTH arms until
        every remaining box is placed -- the v34 per-box exit cut the
        peer arm mid-carry at the first placed_count tick and handed
        a held box back to a selector that assumed empty hands
        (105号 C). Each placed_count increment credits one expert box
        (delta may be 2 when both arms land together); baselines move
        with it. Terminal expert / horizon aborts ALL remaining boxes
        (they are the expert's now), never silently re-decides.
        EPR_V35_EXPERT_FINISH_ALL=0 restores the v34 per-box exit."""
        finish_all = getattr(self, '_expert_finish_all', False)
        if self._placed_increased(state):
            pc = state.get('placed_count')
            if finish_all and pc is not None and \
                    self._placed_baseline is not None:
                delta = int(pc) - int(self._placed_baseline)
                for _ in range(max(1, delta)):
                    if self.box >= self.n_boxes:
                        break
                    self._next_box('expert')
                if self.box >= self.n_boxes:
                    self.skill = 'done'
                    info.update(event='expert_placed_all', skill='done')
                    return self._hold_action(), info
                # stay in expert for the remaining boxes; refresh the
                # baseline to the count just credited
                self._placed_baseline = int(pc)
                self.skill = 'expert'
                info.update(event='expert_placed', skill='expert')
                return self._hold_action(), info
            self._next_box('expert')
            info.update(event='expert_placed', skill=self.skill)
            return self._hold_action(), info
        # expert itself finished/failed on both arms
        if self.expert_status is not None:
            status = self.expert_status() or {}
            vals = list(status.values())
            if vals and all((v[0] == 'done' or v[1]) for v in vals):
                self._log('fail', 'expert done/failed: %r' % (status,))
                self._abort_remaining('expert_done_abort', finish_all)
                info.update(event='expert_done_abort', skill=self.skill)
                return self._hold_action(), info
        # expert horizon: per remaining box when finishing all
        horizon = self.expert_max_steps
        if finish_all and horizon > 0:
            horizon = horizon * max(1, getattr(
                self, '_expert_horizon_boxes', self.n_boxes - self.box))
        if horizon > 0 and self.skill_steps >= horizon:
            self._log('fail', 'expert horizon %d steps' % horizon)
            self._abort_remaining('expert_timeout', finish_all)
            info.update(event='expert_timeout', skill=self.skill)
            return self._hold_action(), info
        return None

    def _abort_remaining(self, why, finish_all):
        if finish_all:
            while self.box < self.n_boxes:
                self._next_box('aborted')
            self.skill = 'done'
        else:
            self._next_box('aborted')


    # ----------------------------------------------------------------- report
    def summary(self):
        # v35: events split by box + attempt counts + participation
        # accounting. Model participation declaration: model_steps are
        # policy skill steps; reset_seam_steps are scripted observe
        # repositioning (no grasp, gripper open -- seam, not expert);
        # expert_steps are fallback. model_only caliber unchanged:
        # any expert-finished box already fails it in the evaluator.
        events_by_box = {}
        for e in self.events:
            events_by_box.setdefault(int(e[1]), []).append(list(e))
        denom = max(1, self.model_steps + self.expert_steps
                    + self.reset_seam_steps)
        return {
            'boxes_placed_by_model': self.boxes_done,
            'boxes_finished_by_expert': self.boxes_expert,
            'boxes_aborted': self.boxes_aborted,
            'force_failed': bool(self.force_failed),
            'boxes_force_failed': self.boxes_force_failed,
            'total_steps': self.total_steps,
            'confirm_steps': int(self.confirm_steps),
            'model_steps': int(self.model_steps),
            'expert_steps': int(self.expert_steps),
            'reset_seam_steps': int(self.reset_seam_steps),
            'confirm_hold_steps': int(self.confirm_hold_steps),
            'expert_takeovers': int(self.expert_takeovers),
            'model_participation': {
                'model_step_frac': round(self.model_steps / denom, 4),
                'expert_step_frac': round(self.expert_steps / denom, 4),
                'reset_seam_step_frac': round(
                    self.reset_seam_steps / denom, 4),
                'boxes_by_model': int(self.boxes_done),
                'boxes_by_expert': int(self.boxes_expert),
            },
            'attempts_per_box': {int(k): int(v) for k, v in
                                 self.attempts_per_box.items()},
            # v36 telemetry (108号): per-skill entries/successes,
            # confirm + force-blocked steps, seam outcomes, target
            # identity switches, prev_action resets
            'skill_entries': dict(self.skill_entries),
            'skill_successes': dict(self.skill_successes),
            'confirm_max': int(self.confirm_max),
            'force_confirm_blocked_steps': int(
                self.force_confirm_blocked_steps),
            'prev_act_resets': int(self.prev_act_resets),
            'target_switches': int(self.target_switches),
            'reset_seam_reached': int(self.reset_seam_reached),
            'reset_seam_timeouts': int(self.reset_seam_timeouts),
            'grasped_box_name': self._grasped_box_name,
            'events': list(self.events),
            'events_by_box': events_by_box,
        }


def skill_agent_paths(ckpt_dir, prefer_best=True):
    """{skill: path} train_skills checkpoints, best first (v10).

    train_skills overwrites ckpt_skill_<s>.npz every round and keeps the
    force-caliber best in ckpt_skill_<s>_best.npz; v7-v9 chained eval
    loaded the overwritten last round (v5 lift_carry's good weights were
    clobbered exactly this way). Default is best, plain as fallback."""
    paths = {}
    for name in ('grasp', 'orient', 'lift_carry', 'place'):
        cands = []
        if prefer_best:
            cands.append(os.path.join(ckpt_dir,
                                      'ckpt_skill_%s_best.npz' % name))
        cands.append(os.path.join(ckpt_dir, 'ckpt_skill_%s.npz' % name))
        paths[name] = next((c for c in cands if os.path.exists(c)), cands[0])
    return paths


def load_skill_agents(ckpt_dir, agent_factory, prefer_best=True):
    """Load skill checkpoints written by train_skills.py (best by default).

    agent_factory() must return a fresh agent with .load(path) (PPOAgent).
    Raises with the missing names instead of silently chaining a stale or
    partial set -- a missing orient weight must be a loud error on
    2027-01-01, not a zero on the model item."""
    agents, missing = {}, []
    for name, path in skill_agent_paths(ckpt_dir, prefer_best).items():
        if not os.path.exists(path):
            if name == 'orient':
                continue  # v13 deferred: optional checkpoint
            missing.append(path)
            continue
        agent = agent_factory()
        agent.load(path)
        agents[name] = agent
    if missing:
        raise FileNotFoundError('missing skill checkpoints: %s' % missing)
    return agents
