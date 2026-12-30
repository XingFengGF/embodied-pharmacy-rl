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

import os
import sys

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)

from clutter_env import ClutterEnv, SIDES, rot_to_quat_xyzw  # noqa: E402
from clutter_expert import ClutterExpert  # noqa: E402
from g1_dual_arm_ik import axis_angle, rot_z  # noqa: E402
from skill_cfg import SKILLS, skill_success  # noqa: E402

# v6: stop AT the entry phase only. Stopping at air/lower meant the skill
# success predicate (ever_lifted / placed progress) was already partly true
# at handover and the demo distribution skipped the stage being trained.
_PREROLL_PHASE = {'lift_carry': ('lift',), 'place': ('carry',)}
_PREROLL_MAX_STEPS = 600


class SkillEnv:
    """ClutterEnv restricted to one skill; same obs/action/info contract."""

    def __init__(self, skill, seed=0, use_perception=False, perception_every=6,
                 force_shield=True, hard_clamp=True, randomize_scale=1.0,
                 abnormal_mode=None):
        if skill not in SKILLS:
            raise ValueError('unknown skill %r' % (skill,))
        self.skill = skill
        self.spec = SKILLS[skill]
        self.env = ClutterEnv(seed=seed, curriculum=self.spec['curriculum'],
                              use_perception=use_perception,
                              perception_every=perception_every,
                              max_steps=self.spec['max_steps'],
                              render_gui=False, force_shield=force_shield,
                              hard_clamp=hard_clamp)
        # orient demos need an expert that will grasp abnormal boxes (v6);
        # every other line keeps the whole-task candidate filter
        self.expert = ClutterExpert(self.env, allow_abnormal=(skill == 'orient'))
        self.randomize_scale = float(randomize_scale)   # 0 = no randomization (diagnosis)
        self.abnormal_mode = abnormal_mode              # force one abnormal mode
        self.rng = np.random.default_rng(seed + 4242)
        self.peak_force = 0.0
        self.dropped = False
        self._was_held = False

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
                mode = self.abnormal_mode or str(rng.choice(self.spec.get('abnormal', ('tilted',))))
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
        env._hold_step(30)  # settle
        env._reset_robot()
        env._hold_step(8)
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
        Returns False if the expert failed before reaching it (episode unusable)."""
        phases = _PREROLL_PHASE[self.skill]
        self.expert.reset()
        for _ in range(_PREROLL_MAX_STEPS):
            if self.expert.phase in phases:
                return True
            if self.env.done or self.expert.phase == 'done':
                return False
            self.env.step(np.clip(self.expert.act(self.env), -1.0, 1.0))
        return self.expert.phase in phases

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(int(seed) + 4242)
        obs, info = self.env.reset(seed=seed, curriculum=self.spec['curriculum'])
        self.peak_force = 0.0
        self.dropped = False
        self._was_held = False
        self.preroll_ok = True
        if self.skill == 'grasp':
            self._randomize_poses(abnormal=False)
        elif self.skill == 'orient':
            self._randomize_poses(abnormal=True)
        elif self.skill in _PREROLL_PHASE:
            self.preroll_ok = self._preroll()
            # interface noise: small random action jitter steps so the policy does
            # not only ever see the expert's exact handover state
            for _ in range(int(self.rng.integers(0, 4))):
                if not self.env.done:
                    self.env.step(self.rng.normal(0.0, 0.05, 14))
        # skill success must be earned inside the skill, not inherited from
        # pre-roll milestones (ever_lifted was already set at air handover)
        self.env.ever_grasped, self.env.ever_lifted = set(), set()
        if self.skill != 'place':
            self.env.placed = set()
        self._was_held = bool(self.env.held)
        self.env.steps = 0
        self.env.done = False
        info = dict(self.env.info)
        info['skill'] = self.skill
        info['preroll_ok'] = self.preroll_ok
        return self.env.obs.copy(), info

    # ------------------------------------------------------------------ state
    def _state(self):
        env = self.env
        held_names = [n for n in env.active if n in env.held]
        # up/front of the held box, else of the focus/target box (the selector
        # decide step needs the target pose BEFORE grasping; v5 returned 0/0,
        # which reads as maximally abnormal)
        name = held_names[0] if held_names else next(
            (env.focus[s] for s in SIDES if env.focus.get(s) in env.gt),
            env.active[0] if env.active else None)
        up_z, cos_front = 1.0, 1.0
        if name is not None:
            _p, R = env.gt[name]
            up_z = float(R[2, 2])
            cos_front = float(R[1, 1])
        return {
            'grasped': len(env.ever_grasped) > 0,
            'lifted': len(env.ever_lifted) > 0,
            'held': len(held_names) > 0,
            'placed': len(env.placed) > 0,
            'all_placed': len(env.placed) >= len(env.active) and len(env.active) > 0,
            'dropped': self.dropped,
            'peak_force': self.peak_force,
            'f_crush': min(env.F_crush[env.kind[n]] for n in env.active) if env.active else 18.0,
            'up_z': up_z, 'cos_front': cos_front,
            'placed_count': len(env.placed), 'active_count': len(env.active),
        }

    def step(self, action):
        obs, r, done, info = self.env.step(action)
        self.peak_force = max(self.peak_force,
                              float(max(self.env.forces[s].max() for s in SIDES)))
        if self._was_held and not self.env.held and not self.env.placed:
            self.dropped = True
        self._was_held = bool(self.env.held)
        state = self._state()
        success = skill_success(self.skill, state)
        info = dict(info)
        info.update({'skill': self.skill, 'skill_success': bool(success),
                     'peak_force': round(self.peak_force, 2),
                     'preroll_ok': self.preroll_ok})
        if success and not done:
            done = True
            info['success'] = True
            r += 10.0  # skill completion bonus, same scale as M_PLACE
        return obs, float(r), bool(done), info
