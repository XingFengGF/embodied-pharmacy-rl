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
    from skill_cfg import (FORCE_LIMIT_N, SKILLS, TIME_OBS_INDEX,
                       cap_policy_action, force_ok, mask_grasp_obs,
                       skill_success, time_feature)
except ImportError:  # standalone use before the file lands in scripts/
    SKILLS = {
        'grasp': {'max_steps': 780}, 'orient': {'max_steps': 2080},
        'lift_carry': {'max_steps': 580}, 'place': {'max_steps': 300},
    }

    FORCE_LIMIT_N = 18.0
    TIME_OBS_INDEX = 85

    def cap_policy_action(action, pos_cap=0.5):
        # DEGRADED fallback (skill_cfg import failed): identity clip
        # only -- NO 0.5 per-arm norm cap here. The real cap lives in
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
                 total_step_budget=9000, confirm_steps=5,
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
        return self

    def _log(self, event, detail=''):
        self.events.append((self.total_steps, self.box, event, detail))

    @property
    def done(self):
        return self.box >= self.n_boxes or \
            self.total_steps >= self.total_step_budget

    def _enter(self, skill, why, state=None):
        self.skill = skill
        self.skill_steps = 0
        self.confirm = 0
        if skill == 'place':
            self.place_tries += 1
        if skill == 'lift_carry':
            # legacy cumulative 'lifted' already true at entry is a previous
            # box/attempt's milestone, not this lift (see _scoped_state)
            self._lifted_at_entry = bool(state.get('lifted')) if state else False
        self._log('enter', '%s (%s)' % (skill, why))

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
                if self.expert_takeover is not None:
                    self.expert_takeover(dict(state, skill='orient',
                                              box=self.box))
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
        self._log('box_done', how)
        self.box += 1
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
            if self.expert_takeover is not None:
                self.expert_takeover(dict(state, skill=self.skill,
                                          box=self.box))
            self._enter('expert', 'retries exhausted', state)
        else:
            self._next_box('aborted')

    def _budget_left_for_box(self):
        remaining_boxes = self.n_boxes - self.box
        reserve = self.min_steps_per_box * max(0, remaining_boxes - 1)
        return self.total_step_budget - self.total_steps - reserve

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
        # v34: the per-box budget binds the expert too (it was exempt,
        # so a stuck fallback consumed later boxes' reserve). A box the
        # expert just placed still credits as expert, not aborted.
        if self._budget_left_for_box() <= 0:
            if self.skill == 'expert' and self._placed_increased(state):
                self._next_box('expert')
                info.update(event='expert_placed')
            else:
                self._log('fail', 'box budget exhausted')
                self._next_box('aborted')
                info.update(event='box_budget_exhausted')
            return self._hold_action(), info

        # v10 force caliber: record, never abort/release on one frame.
        # Placed credit stays reachable; force_success already fails via
        # the evaluator's episode peak. Event fires once per box.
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

        if self.skill is None:
            self._decide(state)
            info['skill'] = self.skill

        # drop detection mid-carry: re-decide from the new pose. A release
        # resting on the pad (cur_on_pad / placed_count already moved) is a
        # placement in progress, not a drop.
        dropped_now = bool(state['cur_dropped']) if 'cur_dropped' in state \
            else bool(state.get('dropped'))
        if self.skill in ('lift_carry', 'place') and dropped_now \
                and not state.get('held') and not state.get('cur_on_pad') \
                and not (self.skill == 'place'
                         and self._placed_increased(state)):
            self._fail_attempt(state, 'dropped')
            info.update(event='dropped', skill=self.skill)
            return self._hold_action(), info

        # transition guard with confirm window, on the current-box scope
        if self.skill != 'expert' and \
                skill_success(self.skill, self._scoped_state(state)):
            self.confirm += 1
            if self.confirm >= self.confirm_steps:
                nxt = {'grasp': 'lift_carry', 'orient': 'lift_carry',
                       'lift_carry': 'place', 'place': None}[self.skill]
                self._log('success', self.skill)
                info['event'] = 'skill_success:%s' % self.skill
                if nxt is None:
                    self._next_box('placed')
                else:
                    self._enter(nxt, 'prev success', state)
                info['skill'] = self.skill
                # one settle step at the seam, gripper command held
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
            # expert finishes the box when THIS box's placed count moves;
            # a previous box's placed flag/count must not end it in 1 step
            if self._placed_increased(state):
                self._next_box('expert')
                info.update(event='expert_placed', skill=self.skill)
                return self._hold_action(), info
            # v34 exit 1: expert itself is finished/failed on both arms
            # (adopted empty arm 'done' + working arm done/failed, etc.)
            # -- abort this box and move on instead of idling to 9000.
            if self.expert_status is not None:
                status = self.expert_status() or {}
                vals = list(status.values())
                if vals and all(
                        (v[0] == 'done' or v[1]) for v in vals):
                    self._log('fail', 'expert done/failed: %r' % (status,))
                    self._next_box('aborted')
                    info.update(event='expert_done_abort',
                                skill=self.skill)
                    return self._hold_action(), info
            # v34 exit 2: per-box expert horizon (skill_steps counts
            # expert steps since _enter('expert')).
            if self.expert_max_steps > 0 and \
                    self.skill_steps >= self.expert_max_steps:
                self._log('fail', 'expert horizon %d steps'
                          % self.expert_max_steps)
                self._next_box('aborted')
                info.update(event='expert_timeout', skill=self.skill)
                return self._hold_action(), info
        self.skill_steps += 1
        if self.skill == 'expert':
            # v34: cap expert arm speed like the policy (select/lift/
            # carry servo at full 15mm/step swept boxes into 10^4 N
            # peaks; the reactive shield cannot stop the first step).
            # EPR_V34_EXPERT_CAP=0 disables (ablation).
            action = cap_policy_action(
                np.asarray(self.expert_action(obs), dtype=float),
                float(os.environ.get('EPR_V34_EXPERT_CAP', '0.5')))
        else:
            # v10: obs time feature must match training distribution:
            # skill-relative steps / skill horizon (training resets steps
            # per skill), not chained cumulative steps / episode budget
            obs = np.asarray(obs, dtype=float).copy()
            if obs.size > TIME_OBS_INDEX:
                obs[TIME_OBS_INDEX] = time_feature(
                    max(0, self.skill_steps - 1),
                    SKILLS[self.skill]['max_steps'])
            # v34: grasp trained curriculum 0 (1 box/arm), chained is
            # curriculum 1 (2 boxes/arm): candidate/wrist-count dims
            # leave the training distribution and saturate the policy
            # via tiny obs-norm std (see skill_cfg.GRASP_OBS_MASK).
            # Restore training values; EPR_V34_GRASP_OBS_MASK=0 = off.
            if self.skill == 'grasp' and os.environ.get(
                    'EPR_V34_GRASP_OBS_MASK', '1') != '0':
                obs = mask_grasp_obs(obs)
            action = cap_policy_action(
                np.asarray(self.agents[self.skill].act(
                    obs, deterministic=True, rng=self.rng)[0],
                    dtype=float),
                float(os.environ.get('EPR_V33_POLICY_POS_CAP', '0.5')))
        action = np.clip(action, -1.0, 1.0)
        self._last_action = action.copy()
        info['skill'] = self.skill
        return action, info

    # ----------------------------------------------------------------- report
    def summary(self):
        return {
            'boxes_placed_by_model': self.boxes_done,
            'boxes_finished_by_expert': self.boxes_expert,
            'boxes_aborted': self.boxes_aborted,
            'force_failed': bool(self.force_failed),
            'boxes_force_failed': self.boxes_force_failed,
            'total_steps': self.total_steps,
            'events': list(self.events),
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
