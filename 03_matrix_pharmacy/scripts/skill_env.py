# -*- coding: utf-8 -*-
"""v5 skill wrapper around ClutterEnv: one short skill per episode.

Each skill line trains/evaluates a single stage with a dense success signal:
  grasp      random pose (extra yaw/tilt), success = grasped + held + force ok
  orient     abnormal pose (inverted/side/tilted), success = upright front-facing
  lift_carry expert pre-roll to the lift phase, then the policy takes over
  place      expert pre-roll to the carry phase, then the policy takes over
  full       plain whole-task episode (chained evaluation)

Start-state noise (skill_cfg.SKILLS[...]['start_noise']) widens each skill's
start distribution beyond the previous skill's end-state spread, so chained
skills do not fall off a distribution cliff at the interface.

Object re-posing here is training-scene setup only (like _place_objects);
it is never used in a competition run, where only reading poses is allowed.
"""
from __future__ import annotations

import copy
import math
import os
import sys

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)

from clutter_env import ClutterEnv, SIDES, rot_to_quat_xyzw  # noqa: E402
try:  # stubbed clutter_env in synthetic tests may lack the constants
    from clutter_env import ACT_POS, ACT_ROT  # noqa: E402
except ImportError:
    ACT_POS, ACT_ROT = 0.015, 0.06
from clutter_expert import ClutterExpert  # noqa: E402
from g1_dual_arm_ik import axis_angle, rot_z  # noqa: E402
try:
    from g1_dual_arm_ik import rot_err  # noqa: E402
except ImportError:  # stubbed IK in synthetic tests
    def rot_err(R_des, R_cur):
        from skill_cfg import _rotvec_of
        return _rotvec_of(np.asarray(R_des, dtype=float)
                          @ np.asarray(R_cur, dtype=float).T)[0]
from skill_cfg import (PREROLL_MAX_STEPS, SKILLS, apply_scene_tier,  # noqa: E402
                       carry_ready, dual_success, skill_success,
                       SKILL_REWARD, skill_shaping, summarize_reset_trace)

# v6: stop AT the entry phase only. Stopping at air/lower meant the skill
# success predicate (ever_lifted / placed progress) was already partly true
# at handover and the demo distribution skipped the stage being trained.
_PREROLL_PHASE = {'lift_carry': ('lift',), 'place': ('carry',)}
# v7: pre-roll runs on PREROLL_MAX_STEPS (skill_cfg: expert phase-timeout sum
# select..reorient), NOT inside the skill horizon -- see _preroll.
# current-box thresholds, mirroring clutter_env's milestone criteria:
# ever_grasped needs finger force min >= 2.5 N while held; ever_lifted
# needs centre height > z0 + 0.05 m while held. The cur_* state fields
# apply the same tests to the CURRENT box/attempt instead of latching.
_CUR_GRASP_FORCE_MIN = 2.5
_CUR_LIFT_HEIGHT_M = 0.05


class SkillEnv:
    """ClutterEnv restricted to one skill; same obs/action/info contract."""

    def __init__(self, skill, seed=0, use_perception=False, perception_every=6,
                 force_shield=True, hard_clamp=True, randomize_scale=1.0,
                 abnormal_mode=None, curriculum=None, max_steps=None,
                 crush_terminates=None, scene_tier='current'):
        if skill not in SKILLS:
            raise ValueError('unknown skill %r' % (skill,))
        self.skill = skill
        # v17 scene tier: 'current' = gate-B cell, spec unchanged;
        # extended/stress widen yaw/tilt/xy (skill_cfg.SCENE_TIERS)
        self.scene_tier = scene_tier
        self.spec = apply_scene_tier(SKILLS[skill], scene_tier)
        # curriculum override: chained eval runs the 2-box cell (curriculum 0)
        # before the 4-box cell (1) without editing the skill spec
        self.curriculum = self.spec['curriculum'] if curriculum is None \
            else int(curriculum)
        # v10: episode budget is explicit and sticky. Chained eval passes
        # the contest budget (9000); reset/preroll/restore must restore
        # THIS value, never spec['max_steps'] (v7-v9 reset() finally wrote
        # full's 900 back over eval_chained's --max-steps, so the serial
        # selector timed out at 18 s). Default: the skill spec horizon.
        self.episode_max_steps = int(self.spec['max_steps']
                                     if max_steps is None else max_steps)
        # v10: chained/full episodes do not terminate on a force spike:
        # >18 N fails the force caliber for the whole episode (evaluator
        # peak), but the box must still be placeable for placed credit.
        # Skill training keeps crush termination (reward economics).
        if crush_terminates is None:
            crush_terminates = skill != 'full'
        self.crush_terminates = bool(crush_terminates)
        self.env = ClutterEnv(seed=seed, curriculum=self.curriculum,
                              use_perception=use_perception,
                              perception_every=perception_every,
                              max_steps=self.episode_max_steps,
                              crush_terminates=self.crush_terminates,
                              render_gui=False, force_shield=force_shield,
                              hard_clamp=hard_clamp)
        # orient demos need an expert that will grasp abnormal boxes (v6);
        # every other line keeps the whole-task candidate filter
        self.expert = ClutterExpert(self.env, allow_abnormal=(skill == 'orient'))
        self.randomize_scale = float(randomize_scale)   # 0 = no randomization (diagnosis)
        self.abnormal_mode = abnormal_mode              # force one abnormal mode
        self.rng = np.random.default_rng(seed + 4242)
        self.peak_force = 0.0     # skill-step episode peak (force caliber)
        self.preroll_peak_force = 0.0  # expert pre-roll only, reported apart
        self.reset_force_peak = 0.0    # reset/jitter peak excl. pre-roll
        self.scene_type = abnormal_mode or 'normal'
        self._episode_seed = seed
        self.dropped = False      # unrecovered drop exists (clears on re-grasp)
        self._was_held = False
        self._clear_cur_tracking()
        self._placed_baseline = 0

        self._held_names_prev = set()
        self.preroll_ok = True
        self.preroll_fail_reason = None   # v12: attributable pre-roll fails
        # v7: milestone baselines at handover. Skill success must be earned
        # inside the skill, but clearing env.ever_*/placed (v6) also erased
        # env-internal state (placed-box disturb detection, phi, all-placed
        # termination) and, for place, placed was NOT cleared at all -- a
        # box placed during pre-roll made skill_success('place') true at
        # step 0. Baselines keep env truth intact and subtract inheritance.
        self._baseline_grasped = set()
        self._baseline_lifted = set()
        self._baseline_placed = set()
        # v7: pre-handover force trace [(phase, force)] covering env.reset
        # hold steps, randomize settle holds, pre-roll and jitter, so force
        # spikes are attributable (negative peak_step = before handover).
        self._reset_trace = []
        self._force_phase = 'env_reset_hold'
        self.reset_peak_force = 0.0
        self.reset_peak_step = None
        self.reset_peak_phase = None
        self.reset_first_forces = []

    def _clear_cur_tracking(self):
        """Per-object current-attempt tracking for the cur_* state fields."""
        self._prev_held_names = set()
        self._dropped_names = set()      # dropped and not yet re-grasped
        self._cur_peak_by_name = {}      # attempt peak force, held names only
        # v36 held-identity latch (108号): the box first satisfying
        # held+fmin>=2.5 stays THE target through lift/place. Before,
        # held_name was re-picked every step by max force ratio across
        # arms (peer pinch steals it) and target fell back to
        # focus[right] on a momentary fmin dip -- the 03->01 switch
        # correlated with lift 0/15 in the v35 return.
        self._latched_held_name = None
        self._latched_held_side = None

    # passthroughs used by training/eval code
    @property
    def obs(self):
        return self.env.obs

    @property
    def critic_obs(self):
        return self.env.critic_obs

    @property
    def done(self):
        return self.env.done

    @property
    def forces(self):
        return self.env.forces

    def close(self):
        self.env.close()

    def snapshot_state(self):
        return snapshot_state(self.env, self.expert)

    def restore_state(self, snap):
        return restore_state(self, snap)

    # ------------------------------------------------------- force tracing
    def _record_force(self, phase=None):
        f = float(max(self.env.forces[s].max() for s in SIDES))
        self._reset_trace.append((phase or self._force_phase, f))
        return f

    def _tracked_hold(self, n, orig_hold):
        """env._hold_step replacement during reset: step physics one tick at
        a time and sample finger forces after each, so settle/teleport spikes
        inside _hold_step(45/30/8) enter the trace instead of vanishing.
        _update_proprio only reads FK/forces; it does not move physics."""
        for _ in range(int(n)):
            orig_hold(1)
            self.env._update_proprio()
            self._record_force()

    def _finish_reset_trace(self):
        summ = summarize_reset_trace(self._reset_trace)
        self.reset_peak_force = summ['peak_force']
        self.reset_peak_step = summ['peak_step']
        self.reset_peak_phase = summ['peak_phase']
        self.reset_first_forces = summ['first_forces']
        # force caliber counts reset/randomize/jitter spikes (whole-episode
        # 18N line) but not the expert's pre-roll, reported separately
        self.reset_force_peak = max(
            [float(f) for ph, f in self._reset_trace if ph != 'preroll']
            or [0.0])
        return summ

    def _reset_info_fields(self):
        return {'reset_peak_force': round(self.reset_peak_force, 2),
                'reset_peak_step': self.reset_peak_step,
                'reset_peak_phase': self.reset_peak_phase,
                'first_forces_reset': list(self.reset_first_forces)}

    # ------------------------------------------------------------------ setup
    def _randomize_poses(self, abnormal=False):
        """Extra yaw/tilt (and abnormal orientations) on the active boxes."""
        env, rng = self.env, self.rng
        noise = self.spec.get('start_noise') or {}
        scale = self.randomize_scale
        for n in env.active:
            p, _R = env._obj_pose(n)
            yaw = float(rng.uniform(-self.spec['yaw_range'], self.spec['yaw_range'])) * scale
            R = rot_z(yaw)
            if abnormal:
                # v7: ONE scene type per episode (v6 drew per box, so an
                # episode had no single scene_type to gate on), rotated by
                # seed so round-0 collect covers inverted/side/tilted evenly
                # instead of leaving a cell empty by chance.
                modes = self.spec.get('abnormal', ('tilted',))
                mode = self.abnormal_mode or modes[
                    int(self._episode_seed or 0) % len(modes)]
                self.scene_type = mode
                if mode == 'inverted':
                    R = axis_angle([1, 0, 0], np.pi) @ R
                elif mode == 'side':
                    R = axis_angle([1, 0, 0], np.pi / 2) @ R
                else:  # tilted
                    ang = float(rng.uniform(0.3, 0.7)) if scale > 0 else 0.5  # gate-A fixed tilt
                    R = axis_angle([1, 0, 0], ang) @ R
            else:
                tilt = self.spec.get('tilt_range', 0.0) * scale
                R = axis_angle([1, 0, 0], float(rng.uniform(-tilt, tilt))) @ \
                    axis_angle([0, 1, 0], float(rng.uniform(-tilt, tilt))) @ R
            pos = np.asarray(p, dtype=float).copy()
            pos[0] += float(rng.normal(0.0, noise.get('pos_m', 0.0) * scale))
            pos[1] += float(rng.normal(0.0, noise.get('pos_m', 0.0) * scale))
            # v17 tier xy perturbation (uniform +-pos_xy_m). Drawn ONLY
            # when pos_xy_m > 0 so the current tier keeps the exact
            # pre-v17 RNG sequence; bin clipping below bounds it.
            pos_xy = float(self.spec.get('pos_xy_m', 0.0)) * scale
            if pos_xy > 0.0:
                pos[0] += float(rng.uniform(-pos_xy, pos_xy))
                pos[1] += float(rng.uniform(-pos_xy, pos_xy))
            # v6: rest height from the ROTATED half-extent. The old
            # floor+half_h+0.002 penetrated the floor for tilted boxes (pop-out
            # force spike) and floor+half_h+0.03 dropped abnormal boxes 3-4 cm
            # (bounce/tip before the episode even started).
            size = np.asarray(env.obj_by_name[n]['size'], dtype=float)
            half = 0.5 * size
            ext = np.abs(R) @ half
            pos[0] = float(np.clip(pos[0], env.ix0 + ext[0] + 0.002,
                                   env.ix1 - ext[0] - 0.002))
            pos[1] = float(np.clip(pos[1], env.iy0 + ext[1] + 0.002,
                                   env.iy1 - ext[1] - 0.002))
            pos[2] = env.floor_top + float(ext[2]) + 0.002
            b = env.obj_fb[n]
            b.set_translation(env.data, pos)
            b.set_rotation(env.data, rot_to_quat_xyzw(R))
            b.set_global_linear_velocity(env.data, np.zeros(3))
            b.set_global_angular_velocity(env.data, np.zeros(3))
        # force trace: settle holds are sampled per tick via the reset-time
        # _hold_step wrapper (see reset); label them as randomize, not env reset
        self._force_phase = 'randomize_hold'
        env._hold_step(30)  # settle
        env._reset_robot()
        env._hold_step(8)
        self._force_phase = 'env_reset_hold'
        # v6: resync every cached quantity the teleport/settle invalidated.
        # Stale obj_map entries from env.reset() merged with the randomized
        # pose (median-of-samples centre biased toward the pre-randomization
        # position); stale tgt/forces made step 1 act on a phantom state.
        env._update_proprio()
        env.tgt_pos = {s_: env.tcp[s_].copy() for s_ in SIDES}
        env.tgt_R = {s_: env.Rtcp[s_].copy() for s_ in SIDES}
        env.q_cmd = {s_: env._q_arm(s_) for s_ in SIDES}
        env.prev_action = np.zeros(14)
        env.obj_map = []
        env.perc_objects_by_side = {s_: [] for s_ in SIDES}
        env.ever_grasped, env.ever_lifted, env.placed = set(), set(), set()
        env.held, env.held_by = set(), {s_: set() for s_ in SIDES}
        env.gt = {n: env._obj_pose(n) for n in env.active}
        env.z0 = {n: float(env.gt[n][0][2]) for n in env.active}
        env._assign_slots()
        if env.use_perception:
            env._perceive()
        else:
            env._perceive_gt()
        env._update_focus()
        env.prev_phi = float(sum(env._phi_obj(n) for n in env.active))
        env.phi = env.prev_phi
        env._build_obs()

    def _preroll(self):
        """Drive the expert until the skill's start phase; policy takes over there.
        Returns False if the expert failed before reaching it (episode unusable).

        v7: pre-roll has its own step budget. env.max_steps is raised to
        PREROLL_MAX_STEPS for the duration and restored after; v6 left it at
        the skill horizon (300), so env.done truncated the pre-roll of any
        slow expert pass and the handover state was whatever phase the
        truncation happened to catch."""
        phases = _PREROLL_PHASE[self.skill]
        self.expert.reset()
        self.preroll_fail_reason = None
        self._force_phase = 'preroll'
        self.env.max_steps = PREROLL_MAX_STEPS
        try:
            for _ in range(PREROLL_MAX_STEPS):
                if self.env.done or self.expert.phase == 'done' \
                        or self.expert.failed:
                    # v12: name the failure (place gate-A 3% was anonymous)
                    self.preroll_fail_reason = (
                        'env_%s' % (self.env.info.get('fail') or 'done')
                        if self.env.done else
                        'expert_%s' % (getattr(self.expert,
                                               'fail_reason', None)
                                       or self.expert.phase))
                    return False
                if self.expert.phase in phases:
                    # start distribution assumes a held box; reaching the
                    # phase empty-handed (drop not yet detected by the
                    # expert) is a failed pre-roll, not a valid start
                    if not self.env.held:
                        self.preroll_fail_reason = 'empty_handed_at_%s' \
                            % self.expert.phase
                    return bool(self.env.held)
                self.env.step(np.clip(self.expert.act(self.env), -1.0, 1.0))
                self._record_force()
                # pre-roll force is the expert's, not the skill policy's:
                # record separately; it neither poisons nor hides in
                # the skill peak (chained/full have no pre-roll, so
                # their peak covers the episode as the 18N line wants)
                self.preroll_peak_force = max(
                    self.preroll_peak_force,
                    float(max(self.env.forces[s].max() for s in SIDES)))
            ok = bool(self.expert.phase in phases and self.env.held
                      and not self.env.done)
            if not ok:
                self.preroll_fail_reason = 'budget_exhausted_at_%s' \
                    % self.expert.phase
            return ok
        finally:
            self.env.max_steps = int(self.episode_max_steps)
            self._force_phase = 'env_reset_hold'

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(int(seed) + 4242)
        self._episode_seed = seed
        self.scene_type = self.abnormal_mode or 'normal'
        self.peak_force = 0.0
        self._prev_reward_state = None
        self.preroll_peak_force = 0.0
        self.reset_force_peak = 0.0
        self.dropped = False
        self._was_held = False
        self._clear_cur_tracking()
        self._held_names_prev = set()
        self.preroll_ok = True
        self._reset_trace = []
        self._force_phase = 'env_reset_hold'
        # sample forces inside env.reset/_randomize_poses hold steps: the
        # wrapper steps physics 1 tick at a time + proprio read per tick.
        # Restored in finally so no other caller sees the wrapper.
        orig_hold = self.env._hold_step
        self.env._hold_step = lambda n=1: self._tracked_hold(n, orig_hold)
        try:
            obs, info = self.env.reset(seed=seed,
                                       curriculum=self.curriculum)
            if self.skill == 'grasp':
                self._randomize_poses(abnormal=False)
            elif self.skill == 'orient':
                self._randomize_poses(abnormal=True)
            elif self.skill in _PREROLL_PHASE:
                self.preroll_ok = self._preroll()
                if self.preroll_ok:
                    # interface noise: small random action jitter steps so the
                    # policy does not only ever see the expert's exact
                    # handover state; jitter that drops the box or ends the
                    # episode invalidates the start, it is not a skill failure.
                    # Skill clock starts at handover: without clearing steps,
                    # a pre-roll longer than the skill horizon makes the first
                    # jitter step trip env.done on the restored max_steps.
                    self.env.steps = 0
                    self.env.done = False
                    self._force_phase = 'jitter'
                    for _ in range(int(self.rng.integers(0, 4))):
                        if self.env.done:
                            break
                        self.env.step(self.rng.normal(0.0, 0.05, 14))
                        self._record_force()
                    self._force_phase = 'env_reset_hold'
                    if self.env.done or not self.env.held:
                        self.preroll_ok = False
                        self.preroll_fail_reason = 'jitter_drop'
        finally:
            self.env._hold_step = orig_hold
            # v10: restore the EPISODE budget, not the spec horizon --
            # this line used to clobber chained eval's 3600/9000 to 900
            self.env.max_steps = int(self.episode_max_steps)
        self._finish_reset_trace()
        # skill success must be earned inside the skill, not inherited from
        # pre-roll milestones: baseline them (env sets stay intact, see
        # __init__) instead of clearing ever_*/placed
        self._baseline_grasped = set(self.env.ever_grasped)
        self._baseline_lifted = set(self.env.ever_lifted)
        self._baseline_placed = set(self.env.placed)
        self._was_held = bool(self.env.held)
        # current-box tracking starts at handover: a pre-roll-held box that
        # drops on step 1 is a drop; boxes already placed by pre-roll are
        # the baseline, not this skill's success
        self._prev_held_names = set(self.env.held)
        self._placed_baseline = len(self.env.placed)
        self._held_names_prev = set(self.env.held)
        self.env.steps = 0
        # a failed pre-roll is a terminated, unusable episode: leaving
        # done=False (v6) ran the full skill from the wrong distribution and
        # diluted collect_success with non-demos
        self.env.done = not self.preroll_ok
        info = dict(self.env.info)
        info['skill'] = self.skill
        info['preroll_ok'] = self.preroll_ok
        if not self.preroll_ok:
            info['fail'] = 'preroll_failed'
            info['success'] = False
        info.update(self._reset_info_fields())
        info['scene_type'] = self.scene_type
        info['placed_count'] = len(self.env.placed)
        info['active_count'] = len(self.env.active)
        info['preroll_peak_force'] = round(self.preroll_peak_force, 2)
        info['preroll_fail_reason'] = self.preroll_fail_reason
        return self.env.obs.copy(), info

    # ------------------------------------------------------------------ state
    def _held_force(self, name):
        """(fmax, fmin, side) of the arm holding `name`, else (0, 0, None).

        Mirrors clutter_env's crush definition: a held object squeezed by
        the arm holding it. Forces on a non-holding arm (bin bumps) are
        not this object's crush force."""
        env = self.env
        best = (0.0, 0.0, None)
        for s in SIDES:
            if name in getattr(env, 'held_by', {}).get(s, ()):
                f = np.asarray(env.forces[s], dtype=float)
                cand = (float(f.max()), float(f.min()), s)
                if cand[0] > best[0]:
                    best = cand
        return best

    def _on_pad(self, name):
        """Released and resting on its slot (placement registering)."""
        env = self.env
        if name is None or name in env.held or name in env.placed:
            return False
        if int(getattr(env, 'ok_count', {}).get(name, 0)) > 0:
            return True
        check = getattr(env, '_check_placed', None)
        return bool(check(name)) if check is not None else False

    def _state(self):
        """Skill-earned flags PLUS current-box (cur_*) fields.

        grasped/lifted/placed subtract the handover baselines (milestones
        inherited from pre-roll/restore do not count); peak_force is the
        skill-step peak. They must still never be read as "the current
        box did this" in a chained run (box 2 inherits box 1's).
        The selector and skill success use the cur_* scope instead:
        cur_grasped/cur_lifted test the currently held box right now,
        cur_dropped is an unrecovered drop of the target box (cleared by
        re-grasp), cur_force/cur_f_crush are the current force on the
        currently held object vs its own crush limit, and placement is
        placed_count increasing past a baseline. psi/sin_front carry the
        front-azimuth sign cos_front cannot (expert window [-55, 32] deg
        is asymmetric; psi = atan2(front_x, -front_y), front = -R[:, 1]).
        """
        env = self.env
        held_names = [n for n in env.active if n in env.held]
        # current held object: the one closest to its crush limit if both
        # arms hold something, else the held box; pose/target falls back to
        # the focus box (selector decide needs the target pose BEFORE
        # grasping; v5 returned up/front 0/0, maximally abnormal)
        held_name, held_side = None, None
        cur_force, cur_fmin, cur_f_crush = 0.0, 0.0, None
        for n in held_names:
            fmax, fmin, side = self._held_force(n)
            limit = float(env.F_crush[env.kind[n]])
            if held_name is None or fmax / max(limit, 1e-9) > \
                    cur_force / max(cur_f_crush, 1e-9):
                held_name, held_side = n, side
                cur_force, cur_fmin, cur_f_crush = fmax, fmin, limit
        # v36 identity latch (EPR_V36_TARGET_LATCH=0 restores the
        # per-step force-ratio pick + focus fallback): latch on the
        # first held+fmin>=2.5 box; while it stays held it IS
        # held_name/target regardless of peer-arm force; on a
        # momentary unheld dip target stays the latched box (not
        # focus[right]); latch clears when the box is placed or
        # confirmed dropped, so the next grasp relatches.
        latch_on = os.environ.get('EPR_V36_TARGET_LATCH', '1') != '0'
        if latch_on:
            latched = getattr(self, '_latched_held_name', None)
            if latched is not None and latched not in held_names and (
                    latched in set(env.placed)
                    or latched in self._dropped_names):
                self._latched_held_name = None
                self._latched_held_side = None
                latched = None
            if latched is None and held_name is not None and \
                    cur_fmin >= _CUR_GRASP_FORCE_MIN:
                self._latched_held_name = held_name
                self._latched_held_side = held_side
                latched = held_name
            if latched is not None and latched in held_names:
                fmax, fmin, side = self._held_force(latched)
                held_name, held_side = latched, side
                cur_force, cur_fmin = fmax, fmin
                cur_f_crush = float(env.F_crush[env.kind[latched]])
        name = held_name if held_name is not None else (
            getattr(self, '_latched_held_name', None)
            if latch_on and getattr(self, '_latched_held_name', None)
            in env.gt else next(
                (env.focus[s] for s in SIDES
                 if env.focus.get(s) in env.gt),
                env.active[0] if env.active else None))
        if cur_f_crush is None:
            cur_f_crush = float(env.F_crush[env.kind[name]]) if name in \
                getattr(env, 'kind', {}) else 18.0
        up_z, cos_front, sin_front, psi = 1.0, 1.0, 0.0, 0.0
        cur_lifted = False
        if name is not None and name in env.gt:
            p, R = env.gt[name]
            up_z = float(R[2, 2])
            cos_front = float(R[1, 1])        # -front_y
            sin_front = float(-R[0, 1])       # front_x
            psi = math.atan2(sin_front, cos_front)
            z0 = getattr(env, 'z0', {}).get(name)
            cur_lifted = held_name is not None and z0 is not None and \
                float(p[2]) - float(z0) > _CUR_LIFT_HEIGHT_M
        cur_on_pad = self._on_pad(name)
        cur_dropped = name is not None and held_name is None and \
            name in self._dropped_names and \
            name not in (set(env.placed) - self._baseline_placed) and \
            not cur_on_pad
        # v7 carry-distribution geometry for lift_carry success: for each
        # held box, distance to ITS arm's assigned pad and centre clearance
        # above its resting centre there (skill_cfg.carry_ready). A box held
        # by the wrong arm over the other arm's pad does not count.
        carry = {'carry_ready': False, 'carry_dist_xy': float('inf'),
                 'carry_clearance_m': None, 'carry_box': None}
        # v36: carry arrival is judged on the latched grasped box
        # only; another held box over its pad must not confirm lift
        _carry_names = held_names
        if latch_on and getattr(self, '_latched_held_name', None) \
                in held_names:
            _carry_names = [self._latched_held_name]
        for n in _carry_names:
            side = next((s for s in SIDES if n in env.held_by.get(s, ())),
                        None)
            slot = getattr(env, 'slot_of', {}).get(n)
            if side is None or slot is None or slot.get('arm') != side:
                continue
            p = np.asarray(env.gt[n][0], dtype=float)
            dist = float(np.hypot(p[0] - float(slot['xy'][0]),
                                  p[1] - float(slot['xy'][1])))
            half_h = float(getattr(env, 'half_h', {}).get(
                n, getattr(env, 'obj_half_h', {}).get(env.kind[n], 0.0)))
            clearance = float(p[2] - (float(slot['z']) + half_h))
            if dist < carry['carry_dist_xy']:
                carry.update({'carry_dist_xy': dist,
                              'carry_clearance_m': clearance,
                              'carry_box': n})
            if carry_ready(dist, clearance):
                carry['carry_ready'] = True
                carry['carry_box'] = n
        # v35 observe-reset seam fields (105号 A): per-arm servo action
        # back to the observe pose for EMPTY arms (held arm: hold pose
        # + keep gripper cmd), at_observe flags, prev_action for entry
        # diagnostics. Selector consumes these; no GT beyond tcp_obs
        # (scene geometry) and proprioception.
        observe_action = np.zeros(14)
        at_observe = {}
        observe_err = {}
        _tcp = getattr(env, 'tcp', {}) or {}
        _Rtcp = getattr(env, 'Rtcp', {}) or {}
        _tgt_pos = getattr(env, 'tgt_pos', {}) or {}
        _tgt_R = getattr(env, 'tgt_R', {}) or {}
        _prev_a = np.asarray(getattr(env, 'prev_action', np.zeros(14)),
                             dtype=float)
        if _prev_a.size < 14:
            _prev_a = np.pad(_prev_a, (0, 14 - _prev_a.size))
        for i, s in enumerate(SIDES):
            idx = i * 7
            tcp_s = np.asarray(_tcp.get(s, np.zeros(3)), dtype=float)
            Rtcp_s = np.asarray(_Rtcp.get(s, np.eye(3)), dtype=float)
            tgt_p = np.asarray(_tgt_pos.get(s, tcp_s), dtype=float)
            tgt_Rs = np.asarray(_tgt_R.get(s, Rtcp_s), dtype=float)
            obs_p = getattr(env, 'tcp_obs', {}).get(s, tcp_s)
            obs_R = getattr(env, 'R_obs', {}).get(s, Rtcp_s)
            # v36: at_observe judges the ACTUAL tcp/Rtcp (108号: tgt
            # reached observe while tcp was stuck, reached=False
            # seams burned 301 steps; or tgt never arrived because
            # the lead clamp held it to a blocked tcp). The servo
            # action below still drives tgt (deadbeat), only the
            # arrival predicate moved to tcp, tol 40 mm / 0.20 rad.
            # EPR_V36_OBSERVE_TCP=0 restores tgt 30 mm / 0.15.
            if os.environ.get('EPR_V36_OBSERVE_TCP', '1') != '0':
                pos_err = float(np.linalg.norm(
                    tcp_s - np.asarray(obs_p, dtype=float)))
                rot_e = float(np.linalg.norm(rot_err(
                    np.asarray(obs_R, dtype=float), Rtcp_s)))
                at_observe[s] = bool(pos_err < 0.040 and rot_e < 0.20)
            else:
                pos_err = float(np.linalg.norm(
                    tgt_p - np.asarray(obs_p, dtype=float)))
                rot_e = float(np.linalg.norm(rot_err(
                    np.asarray(obs_R, dtype=float), tgt_Rs)))
                at_observe[s] = bool(pos_err < 0.030 and rot_e < 0.15)
            observe_err[s] = round(pos_err, 4)
            if getattr(env, 'held_by', {}).get(s):
                observe_action[idx + 6] = float(_prev_a[idx + 6])
                continue
            dp = (np.asarray(obs_p, dtype=float) - tgt_p) / ACT_POS
            n = float(np.linalg.norm(dp))
            if n > 0.5:
                dp = dp * (0.5 / n)
            observe_action[idx:idx + 3] = np.clip(dp, -1.0, 1.0)
            er = rot_err(np.asarray(obs_R, dtype=float), tgt_Rs)
            _ik_arm = getattr(getattr(env, 'ik', None), 'arm', {}) or {}
            B_l = _ik_arm.get(s, {}).get('B_l', np.eye(3))
            a_w = tgt_Rs @ B_l[:, 0]
            c_w = tgt_Rs @ B_l[:, 1]
            d = np.array([float(er @ a_w), float(er @ c_w),
                          float(er[2])]) / ACT_ROT
            dn = float(np.linalg.norm(d))
            if dn > 0.35:
                d = d * (0.35 / dn)
            observe_action[idx + 3:idx + 6] = np.clip(d, -1.0, 1.0)
            observe_action[idx + 6] = -1.0   # empty hand: open
        state = {
            # earned inside this skill (handover baselines subtracted)
            'grasped': len(env.ever_grasped - self._baseline_grasped) > 0,
            'lifted': len(env.ever_lifted - self._baseline_lifted) > 0,
            'held': len(held_names) > 0,
            'placed': len(env.placed - self._baseline_placed) > 0,
            'all_placed': len(env.placed) >= len(env.active) and len(env.active) > 0,
            'dropped': self.dropped,
            'peak_force': self.peak_force,
            'f_crush': min(env.F_crush[env.kind[n]] for n in env.active) if env.active else 18.0,
            'placed_count': len(env.placed),
            'placed_new_count': len(env.placed - self._baseline_placed),
            'active_count': len(env.active),
            'held_name': held_name, 'held_side': held_side,
            'target_name': name,
            'cur_grasped': held_name is not None and
                           cur_fmin >= _CUR_GRASP_FORCE_MIN,
            'cur_lifted': bool(cur_lifted),
            'cur_dropped': bool(cur_dropped),
            'cur_on_pad': bool(cur_on_pad),
            'cur_force': float(cur_force),
            'cur_fmin': float(cur_fmin),
            'latched_held_name': getattr(
                self, '_latched_held_name', None),
            'observe_err_m': dict(observe_err),
            # v36 guard telemetry: env trigger counters, so a return
            # shows which guard fired how often (108号 logging)
            'guard_triggers': {
                k: dict(getattr(env, k, {}) or {}) for k in (
                    'shield_triggers', 'shield_crush_triggers',
                    'hard_clamp_triggers', 'anti_windup_triggers',
                    'shield_escape_triggers', 'escape_hold_steps',
                    'ik_reject_triggers', 'q_step_limit_triggers',
                    'v37_expert_extreme_triggers',
                    'v37_policy_extreme_triggers')},
            'cur_peak_force': float(max(
                self._cur_peak_by_name.get(held_name, 0.0), cur_force))
                if held_name is not None else 0.0,
            'cur_f_crush': float(cur_f_crush),
            'up_z': up_z, 'cos_front': cos_front,
            'sin_front': sin_front, 'psi': psi,
            # cumulative counters: the chained selector adapter differences
            # these per box (ever_* booleans stay true after box 1 and would
            # make every later box "succeed" instantly)
            'grasped_count': len(env.ever_grasped),
            'lifted_count': len(env.ever_lifted),
            'held_count': len(held_names),
            'scene_type': getattr(self, 'scene_type', 'normal'),
            'observe_action': [float(v) for v in observe_action],
            'at_observe': dict(at_observe),
            'prev_action': [float(v) for v in _prev_a],
            'tcp': {s: [float(v) for v in
                        np.asarray(_tcp.get(s, np.zeros(3)), dtype=float)]
                    for s in SIDES},
        }
        state.update(carry)
        return state

    def _update_cur_tracking(self):
        """Per-object drop/peak bookkeeping after an env step.

        A held name that disappears unplaced and not resting on its pad
        is dropped; re-grasping it clears the drop (the old latch made
        lift_carry success unreachable after any drop). Attempt peak
        resets when a name is newly held and is forgotten on release, so
        no historic peak follows the box into its next attempt/box."""
        env = self.env
        held_now = set(env.held)
        for n in held_now:
            self._dropped_names.discard(n)
            fmax, _fmin, _side = self._held_force(n)
            if n not in self._prev_held_names:
                self._cur_peak_by_name[n] = fmax   # new grasp attempt
            else:
                self._cur_peak_by_name[n] = max(
                    self._cur_peak_by_name.get(n, 0.0), fmax)
        newly_placed = set(env.placed) - self._baseline_placed
        for n in self._prev_held_names - held_now:
            self._cur_peak_by_name.pop(n, None)
            if n not in newly_placed and not self._on_pad(n):
                self._dropped_names.add(n)
        self._dropped_names -= held_now | newly_placed
        # resting on its pad is a placement registering, not a lost drop
        self._dropped_names = {n for n in self._dropped_names
                               if not self._on_pad(n)}
        self.dropped = bool(self._dropped_names)
        self._prev_held_names = held_now
        self._was_held = bool(held_now)

    def _scoped_state(self, state):
        """Current-box view for skill_success (mirrors the selector's).

        Place counts only placed_count past the reset/pre-roll baseline;
        grasp/lift/drop are the cur_* fields, so a drop followed by
        re-grasp + re-lift can succeed. Force is NOT cur_force: the 18N
        line is a peak line, so peak_force is this skill episode's peak
        (skill steps + reset/jitter, expert pre-roll excluded) -- a spike
        that settles, or a release to 0N after crushing, still fails.
        (Chained multi-box transitions use the selector's per-box scope;
        the whole-episode force caliber is tracked by the evaluator.)"""
        scoped = dict(state)
        scoped.update({
            'grasped': state['cur_grasped'],
            'lifted': state['cur_lifted'],
            'dropped': state['cur_dropped'],
            'placed': state['placed_count'] > self._placed_baseline,
            'peak_force': max(float(state.get('peak_force', 0.0)),
                              float(state.get('cur_peak_force', 0.0)),
                              float(getattr(self, 'reset_force_peak', 0.0))),
            'f_crush': state['cur_f_crush'],
        })
        return scoped

    def step(self, action):
        # env.held only changes inside env.step; a mismatch at entry means
        # external state surgery (snapshot restore) -- resync instead of
        # inferring a drop that never happened in this env
        if set(self.env.held) != self._prev_held_names:
            self._prev_held_names = set(self.env.held)
            self._cur_peak_by_name = {
                n: self._held_force(n)[0] for n in self.env.held}
            self._dropped_names -= set(self.env.held) | \
                (set(self.env.placed) - self._baseline_placed)
            self.dropped = bool(self._dropped_names)
        obs, r, done, info = self.env.step(action)
        self.peak_force = max(self.peak_force,
                              float(max(self.env.forces[s].max() for s in SIDES)))
        # per-name drop tracking (a): a held name now neither held, newly
        # placed (b baselines: a pre-roll placement cannot mask a drop)
        # nor resting on its pad is dropped; re-grasp clears it.
        self._update_cur_tracking()
        self._held_names_prev = set(self.env.held)
        state = self._state()
        # stacked success: current-box increment (a scoped state) AND
        # carry-distribution arrival (b, inside skill_placed_success)
        # AND peak <= 18N (c force caliber, inside dual_success)
        # v8: potential-difference shaping toward this skill's predicate
        prev_state = getattr(self, '_prev_reward_state', None)
        if prev_state is not None:
            r += skill_shaping(self.skill, prev_state, state)
        self._prev_reward_state = dict(state)
        dual = dual_success(self.skill, self._scoped_state(state))
        info = dict(info)
        info.update({'skill': self.skill,
                     # skill_success = force caliber (18 N line), as before
                     'skill_success': dual['force_success'],
                     'placed_success': dual['placed_success'],
                     'force_success': dual['force_success'],
                     'force_ok': dual['force_ok'],
                     'peak_force': round(self.peak_force, 2),
                     'cur_force': round(state['cur_force'], 2),
                     'cur_peak_force': round(state['cur_peak_force'], 2),
                     'preroll_peak_force': round(
                         getattr(self, 'preroll_peak_force', 0.0), 2),
                     'scene_type': getattr(self, 'scene_type', 'normal'),
                     'placed_count': state['placed_count'],
                     'active_count': state['active_count'],
                     'preroll_ok': self.preroll_ok,
                     'carry_ready': bool(state['carry_ready']),
                     'carry_dist_xy': (None if state['carry_dist_xy'] == float('inf')
                                       else round(state['carry_dist_xy'], 4)),
                     'carry_clearance_m': (None if state['carry_clearance_m'] is None
                                           else round(state['carry_clearance_m'], 4))})
        info.update(self._reset_info_fields())
        if dual['placed_success']:
            # terminate on the placed predicate even when force already
            # failed the episode: v6 ran on to timeout because skill_success
            # could never become true again once peak crossed the limit.
            # info['success'] is the force caliber here too (the env's own
            # placed-only success stays available as placed_success).
            if not done:
                done = True
                if dual['force_success']:
                    r += SKILL_REWARD[self.skill]['complete']  # v8 per-skill table
            # SkillEnv.done mirrors self.env.done; without writing it back a
            # skill success (e.g. grasp at ~55 steps) returned done=True while
            # callers looping `while not env.done` kept running to timeout /
            # the whole-task end and recorded the final (non-held) state as
            # a failure.
            self.env.done = True
            info['success'] = dual['force_success']
            if not dual['force_success'] and not info.get('fail'):
                info['fail'] = 'force_over_18'
        return obs, float(r), bool(done), info


# ------------------------------------------------------------------ snapshot
def snapshot_state(env, expert):
    """Full restorable state at an expert phase transition (v7 complete).

    v6 captured poses/q/targets/expert only. restore then inherited z0,
    ever_grasped/ever_lifted, placed, held and obj_map from whatever
    SkillEnv.reset() had just run -- a different pre-roll -- so a restored
    place snapshot could read skill_success from a box placed before the
    snapshot (false success), and ever_lifted was judged against the wrong
    z0. Everything restore_state needs is captured here, deep-copied.
    """
    def dc(v):
        return copy.deepcopy(v)

    return {
        'steps': int(env.steps),
        'curriculum': int(env.curriculum),
        'active': list(env.active),
        'arm_q': {s: env._q_arm(s).copy() for s in SIDES},
        'grip_q': {s: float(env.grip_q[s]) for s in SIDES},
        'tgt_pos': {s: np.asarray(v, dtype=float).copy()
                    for s, v in env.tgt_pos.items()},
        'tgt_R': {s: np.asarray(v, dtype=float).copy()
                  for s, v in env.tgt_R.items()},
        'q_cmd': {s: (None if env.q_cmd.get(s) is None
                      else np.asarray(env.q_cmd[s], dtype=float).copy())
                  for s in SIDES},
        'prev_action': np.asarray(env.prev_action, dtype=float).copy(),
        'obj_poses': {n: env._obj_pose(n) for n in env.active},
        'obj_vel': {n: (np.asarray(env.obj_fb[n].get_global_linear_velocity(
                            env.data), dtype=float).copy(),
                        np.asarray(env.obj_fb[n].get_global_angular_velocity(
                            env.data), dtype=float).copy())
                    for n in env.active},
        'forces': {s: np.asarray(v, dtype=float).copy()
                   for s, v in env.forces.items()},
        # episode bookkeeping the success predicates and reward read
        'z0': dict(env.z0),
        'ever_grasped': set(env.ever_grasped),
        'ever_lifted': set(env.ever_lifted),
        'placed': set(env.placed),
        'placed_by': dict(env.placed_by),
        'disturbed': set(getattr(env, 'disturbed', set())),
        'milestones': set(env.milestones),
        'obj_ms': dc(env.obj_ms),
        'ok_count': dict(env.ok_count),
        'orient_count': dict(env.orient_count),
        'lift_prog': dict(env.lift_prog),
        'lift_best_z': dict(getattr(env, '_lift_best_z', {})),
        'airborne': set(env.airborne),
        'held': set(env.held),
        'held_by': {s: set(v) for s, v in env.held_by.items()},
        'held_est': dc(env.held_est),
        'held_rel_R': {s: np.asarray(v, dtype=float).copy()
                       for s, v in env.held_rel_R.items()},
        'held_rel_name': dict(env.held_rel_name),
        'held_prev': set(env._held_prev),
        'held_streak': int(env._held_streak),
        'held_steps': dict(getattr(env, '_held_steps', {})),
        'last_grasp_step': int(env.last_grasp_step),
        'focus': dict(env.focus),
        'arm_of': dict(env.arm_of),
        'slot_of': {n: sl['name'] for n, sl in env.slot_of.items()},
        # perception state: restoring the map (not clearing + re-perceiving)
        # is what makes the expert's next select/candidate step identical
        'obj_map': dc(env.obj_map),
        'perc_objects_by_side': dc(env.perc_objects_by_side),
        'perc_objects': dc(env.perc_objects),
        'last_perc_step': int(env.last_perc_step),
        'phi': float(env.phi),
        'shield_triggers': dict(env.shield_triggers),
        'shield_crush_triggers': dict(env.shield_crush_triggers),
        'hard_clamp_triggers': dict(env.hard_clamp_triggers),
        'prev_forces': {s: np.asarray(v, dtype=float).copy()
                        for s, v in env._prev_forces.items()},
        'expert': expert.snapshot(),
        'phases': dict(expert.phases),
    }


def restore_state(skill_env, snap):
    """Restore a snapshot into a SkillEnv as a fresh skill episode.

    Physics state (poses/velocities/q) and ALL episode bookkeeping come from
    the snapshot, never from the SkillEnv.reset() that built the scene.
    The skill clock restarts at 0 with the skill horizon, so step-stamped
    fields (obj_map last_seen/own_seen, last_perc_step, held_est last_step,
    last_grasp_step, expert last_perc) are shifted by -snapshot steps to
    stay consistent. Milestones already earned at snapshot time become the
    handover baselines: they remain true in env state but cannot by
    themselves satisfy skill_success (no false snapshot success).
    """
    env = skill_env.env
    shift = -int(snap.get('steps', 0))

    def shifted_step(v):
        v = int(v)
        return v + shift if v > -10 ** 8 else v

    env.curriculum = int(snap.get('curriculum', env.curriculum))
    env.active = list(snap['active'])
    for n, (p, R) in snap['obj_poses'].items():
        if n not in env.obj_fb:
            continue
        b = env.obj_fb[n]
        b.set_translation(env.data, np.asarray(p, dtype=float))
        b.set_rotation(env.data, rot_to_quat_xyzw(np.asarray(R, dtype=float)))
        lin, ang = snap.get('obj_vel', {}).get(
            n, (np.zeros(3), np.zeros(3)))
        b.set_global_linear_velocity(env.data, np.asarray(lin, dtype=float))
        b.set_global_angular_velocity(env.data, np.asarray(ang, dtype=float))
    for s in SIDES:
        env._set_arm(s, snap['arm_q'][s], float(snap['grip_q'][s]))
    # settle contacts so forces/grip read true; sampled into the reset trace
    skill_env._reset_trace = []
    skill_env._force_phase = 'restore_hold'
    for _ in range(2):
        env._hold_step(1)
        env._update_proprio()
        skill_env._record_force()
    skill_env._force_phase = 'env_reset_hold'
    skill_env._finish_reset_trace()

    env.tgt_pos = {s: np.asarray(v, dtype=float).copy()
                   for s, v in snap['tgt_pos'].items()}
    env.tgt_R = {s: np.asarray(v, dtype=float).copy()
                 for s, v in snap['tgt_R'].items()}
    env.q_cmd = {s: (env._q_arm(s) if snap.get('q_cmd', {}).get(s) is None
                     else np.asarray(snap['q_cmd'][s], dtype=float).copy())
                 for s in SIDES}
    env.prev_action = np.asarray(snap.get('prev_action', np.zeros(14)),
                                 dtype=float).copy()
    env.gt = {n: env._obj_pose(n) for n in env.active}
    env.z0 = {n: float(snap['z0'][n]) for n in env.active if n in snap['z0']}
    env.ever_grasped = set(snap.get('ever_grasped', set()))
    env.ever_lifted = set(snap.get('ever_lifted', set()))
    env.placed = set(snap.get('placed', set()))
    env.placed_by = dict(snap.get('placed_by', {s: False for s in SIDES}))
    env.disturbed = set(snap.get('disturbed', set()))
    env.milestones = set(snap.get('milestones', set()))
    env.obj_ms = copy.deepcopy(snap.get('obj_ms', {}))
    env.ok_count = dict(snap.get('ok_count', {}))
    env.orient_count = dict(snap.get('orient_count', {}))
    env.lift_prog = dict(snap.get('lift_prog', {}))
    env._lift_best_z = dict(snap.get('lift_best_z', {}))
    env.airborne = set(snap.get('airborne', set()))
    env.held = set(snap.get('held', set()))
    env.held_by = {s: set(snap.get('held_by', {}).get(s, set()))
                   for s in SIDES}
    env.held_est = copy.deepcopy(snap.get('held_est', env.held_est))
    for s in SIDES:
        he = env.held_est.get(s)
        if isinstance(he, dict) and he.get('last_step') is not None:
            he['last_step'] = shifted_step(he['last_step'])
    env.held_rel_R = {s: np.asarray(v, dtype=float).copy()
                      for s, v in snap.get('held_rel_R', {}).items()}
    env.held_rel_name = dict(snap.get('held_rel_name', {}))
    env._held_prev = set(snap.get('held_prev', set()))
    env._held_streak = int(snap.get('held_streak', 0))
    env._held_steps = dict(snap.get('held_steps', {}))
    env.last_grasp_step = shifted_step(snap.get('last_grasp_step', 0))
    env.focus = dict(snap.get('focus', {s: None for s in SIDES}))
    env.arm_of = dict(snap.get('arm_of', {}))
    slot_by_name = {sl['name']: sl for sl in env.slots}
    env.slot_of = {n: slot_by_name[name]
                   for n, name in snap.get('slot_of', {}).items()
                   if name in slot_by_name}
    env.obj_map = copy.deepcopy(snap.get('obj_map', []))
    for e in env.obj_map:
        for k in ('last_seen', 'own_seen'):
            if k in e:
                e[k] = shifted_step(e[k])
    env.perc_objects_by_side = copy.deepcopy(
        snap.get('perc_objects_by_side', {s: [] for s in SIDES}))
    env.perc_objects = copy.deepcopy(snap.get('perc_objects', []))
    env.last_perc_step = shifted_step(snap.get('last_perc_step', -10 ** 9))
    env.shield_triggers = dict(snap.get('shield_triggers', {}))
    env.shield_crush_triggers = dict(snap.get('shield_crush_triggers', {}))
    env.hard_clamp_triggers = dict(snap.get('hard_clamp_triggers', {}))
    env._prev_forces = {s: np.asarray(v, dtype=float).copy()
                        for s, v in snap.get('prev_forces', {}).items()}
    # no spurious phi delta on the first restored step from teleport/settle
    env.prev_phi = float(sum(env._phi_obj(n) for n in env.active))
    env.phi = env.prev_phi

    skill_env.expert.restore(copy.deepcopy(snap['expert']))
    for arm in getattr(skill_env.expert, 'arms', {}).values():
        if getattr(arm, 'last_perc', -1) is not None and arm.last_perc > -10 ** 8:
            arm.last_perc = shifted_step(arm.last_perc)
    # handover baselines: snapshot milestones are inherited, not earned here
    skill_env._baseline_grasped = set(env.ever_grasped)
    skill_env._baseline_lifted = set(env.ever_lifted)
    skill_env._baseline_placed = set(env.placed)
    skill_env.peak_force = 0.0
    skill_env.preroll_peak_force = 0.0
    skill_env.reset_force_peak = 0.0
    skill_env.dropped = False
    skill_env.preroll_ok = True
    skill_env._was_held = bool(env.held)
    skill_env._held_names_prev = set(env.held)
    skill_env._prev_held_names = set(env.held)
    skill_env._dropped_names = set()
    # v36: identity latch relatches from restored held state
    skill_env._latched_held_name = None
    skill_env._latched_held_side = None
    skill_env._cur_peak_by_name = {
        n: skill_env._held_force(n)[0] for n in env.held}
    skill_env._placed_baseline = len(env.placed)
    env.max_steps = int(skill_env.episode_max_steps)
    env.steps = 0
    env.done = False
    env._build_obs()
    env.info = {'success': False, 'steps': 0, 'fail': None, 'phi': env.phi,
                'skill': skill_env.skill, 'preroll_ok': True}
    env.info.update(skill_env._reset_info_fields())
    return env.obs.copy()
