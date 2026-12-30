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
  * Transition guards reuse skill_cfg.skill_success verbatim, plus a
    confirm window: the success predicate must hold for `confirm_steps`
    consecutive steps before switching. Single-frame flicker (held flag
    toggling during pinch) must not hand a half-grasped box to lift_carry,
    whose start distribution assumes a stable grasp.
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
  * Crush guard: if measured peak force crosses f_crush the selector
    aborts the box immediately (zero action, event logged). The hard
    clamp should prevent this; the selector is the last line, not a
    substitute.
  * Global step budget with per-box reserve: later boxes keep a minimum
    slice so box 1 retries cannot starve boxes 2-4.

Agent contract (same as train_skills): agent.act(obs, deterministic=True,
rng=rng) -> (action, ...). Expert contract: expert_action(obs) -> action.
State dict contract: same keys as skill_cfg.skill_success, plus
'up_z'/'cos_front' of the *target* box before grasping (for the abnormal
decision) and optionally 'placed_count'/'active_count'.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from skill_cfg import SKILLS, skill_success
except ImportError:  # standalone use before the file lands in scripts/
    SKILLS = {
        'grasp': {'max_steps': 350}, 'orient': {'max_steps': 450},
        'lift_carry': {'max_steps': 300}, 'place': {'max_steps': 300},
    }

    def skill_success(skill, state):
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
        raise ValueError('unknown skill %r' % (skill,))


CHAIN = ('grasp', 'lift_carry', 'place')   # orient substitutes for grasp
# abnormal = the orient skill's success predicate is far from holding
ABNORMAL_UP_Z = 0.90
ABNORMAL_COS_FRONT = 0.85


class SkillSelector:
    """State machine switching between per-skill policy weights."""

    def __init__(self, agents, expert_action=None, n_boxes=4,
                 total_step_budget=9000, confirm_steps=5,
                 max_retries_per_box=2, place_retries=1,
                 min_steps_per_box=600, seed=0):
        missing = [s for s in ('grasp', 'orient', 'lift_carry', 'place')
                   if s not in agents]
        if missing:
            raise ValueError('missing skill agents: %s' % missing)
        self.agents = agents
        self.expert_action = expert_action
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
        return self

    def _log(self, event, detail=''):
        self.events.append((self.total_steps, self.box, event, detail))

    @property
    def done(self):
        return self.box >= self.n_boxes or \
            self.total_steps >= self.total_step_budget

    def _enter(self, skill, why):
        self.skill = skill
        self.skill_steps = 0
        self.confirm = 0
        if skill == 'place':
            self.place_tries += 1
        self._log('enter', '%s (%s)' % (skill, why))

    def _decide(self, state):
        """Pick grasp vs orient from the target box's current pose."""
        up_z = float(state.get('up_z', 1.0))
        cos_front = float(state.get('cos_front', 1.0))
        if up_z < ABNORMAL_UP_Z or cos_front < ABNORMAL_COS_FRONT:
            self._enter('orient', 'abnormal up_z=%.2f cos=%.2f' % (up_z, cos_front))
        else:
            self._enter('grasp', 'normal pose')

    def _next_box(self, how):
        if how == 'placed':
            self.boxes_done += 1
        elif how == 'expert':
            self.boxes_expert += 1
        else:
            self.boxes_aborted += 1
        self._log('box_done', how)
        self.box += 1
        self.skill = None
        self.retries = 0
        self.place_tries = 0

    def _fail_attempt(self, state, why):
        """Current skill failed: retry, expert-fallback, or abort the box."""
        self.retries += 1
        self._log('fail', '%s: %s (retry %d)' % (self.skill, why, self.retries))
        if self.retries <= self.max_retries_per_box:
            self.skill = None      # re-decide next step (pose may have changed)
            return
        if self.expert_action is not None:
            self._enter('expert', 'retries exhausted')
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
            return np.zeros(14), info
        self.total_steps += 1   # every call is one sim step, seams included
        if self._budget_left_for_box() <= 0 and self.skill != 'expert':
            self._log('fail', 'box budget exhausted')
            self._next_box('aborted')
            info.update(event='box_budget_exhausted')
            return np.zeros(14), info

        # crush guard: last line, hard clamp should have prevented this
        if float(state.get('peak_force', 0.0)) > float(state.get('f_crush', np.inf)):
            self._log('crush_abort', 'peak=%.1fN' % state['peak_force'])
            self._next_box('aborted')
            info.update(event='crush_abort')
            return np.zeros(14), info

        if self.skill is None:
            self._decide(state)
            info['skill'] = self.skill

        # drop detection mid-carry: re-decide from the new pose
        if self.skill in ('lift_carry', 'place') and state.get('dropped') \
                and not state.get('held'):
            self._fail_attempt(state, 'dropped')
            info.update(event='dropped', skill=self.skill)
            return np.zeros(14), info

        # transition guard with confirm window
        if self.skill != 'expert' and skill_success(self.skill, state):
            self.confirm += 1
            if self.confirm >= self.confirm_steps:
                nxt = {'grasp': 'lift_carry', 'orient': 'lift_carry',
                       'lift_carry': 'place', 'place': None}[self.skill]
                self._log('success', self.skill)
                info['event'] = 'skill_success:%s' % self.skill
                if nxt is None:
                    self._next_box('placed')
                else:
                    self._enter(nxt, 'prev success')
                info['skill'] = self.skill
                return np.zeros(14), info   # one settle step at the seam
        else:
            self.confirm = 0

        # per-skill horizon: out-of-distribution wandering is how v4 crushed
        if self.skill != 'expert' and \
                self.skill_steps >= SKILLS[self.skill]['max_steps']:
            if self.skill == 'place' and \
                    self.place_tries <= self.place_retries and state.get('held'):
                self._log('fail', 'place timeout, retry place')
                self._enter('place', 'place retry')
                info.update(event='place_retry', skill='place')
            else:
                self._fail_attempt(state, 'skill timeout')
                info.update(event='skill_timeout', skill=self.skill)
            return np.zeros(14), info

        self.skill_steps += 1
        if self.skill == 'expert':
            action = np.asarray(self.expert_action(obs), dtype=float)
            # expert finishes the box when the placed count moves
            if state.get('placed'):
                self._next_box('expert')
                info['event'] = 'expert_placed'
        else:
            action = np.asarray(
                self.agents[self.skill].act(obs, deterministic=True,
                                            rng=self.rng)[0], dtype=float)
        info['skill'] = self.skill
        return np.clip(action, -1.0, 1.0), info

    # ----------------------------------------------------------------- report
    def summary(self):
        return {
            'boxes_placed_by_model': self.boxes_done,
            'boxes_finished_by_expert': self.boxes_expert,
            'boxes_aborted': self.boxes_aborted,
            'total_steps': self.total_steps,
            'events': list(self.events),
        }


def load_skill_agents(ckpt_dir, agent_factory):
    """Load ckpt_skill_<name>.npz files written by train_skills.py.

    agent_factory() must return a fresh agent with .load(path) (PPOAgent).
    Raises with the missing names instead of silently chaining a stale or
    partial set -- a missing orient weight must be a loud error on
    2027-01-01, not a zero on the model item."""
    agents, missing = {}, []
    for name in ('grasp', 'orient', 'lift_carry', 'place'):
        path = os.path.join(ckpt_dir, 'ckpt_skill_%s.npz' % name)
        if not os.path.exists(path):
            missing.append(path)
            continue
        agent = agent_factory()
        agent.load(path)
        agents[name] = agent
    if missing:
        raise FileNotFoundError('missing skill checkpoints: %s' % missing)
    return agents
