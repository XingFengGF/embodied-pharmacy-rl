# -*- coding: utf-8 -*-
"""v7 chained evaluation: actually run SkillSelector against the simulator.

Why this file exists: through v6 nothing wired the selector to an env.
train_skills' `full` line evaluated the whole-task EXPERT (policy_prob=0),
so "chained" numbers were expert numbers and the selector had only ever
run against synthetic states in test_skill_selector.py. This script is the
missing wire, in two explicitly labelled modes that must never be mixed:

  --mode selector   SkillSelector switching between ckpt_skill_*.npz skill
                    weights, expert only as logged per-box fallback.
                    Report label: selector_chained.
  --mode expert     whole-task expert, same env/seeds/report shape, for
                    comparison. Report label: expert_chained.

Both report the v7 dual caliber (see skill_cfg): placed_success (all boxes
placed) and force_success (placed AND peak_force <= 18 N, the 2027-01-08
line), plus placed_count, per-box model/expert/aborted counts, fallback
count, peak-force frame distribution and selector events. A selector
episode finished by expert fallback is NOT a model success:
model_only_force_success requires every box placed by the model.

Cells: --curriculum 0 = 2 boxes (smoke / two-box test), 1 = 4 boxes
(contest-like). v10 budget: 50 Hz x 180 s = 9000 steps for BOTH modes
(skill_cfg.CHAINED_STEP_BUDGET); the serial selector's clean-path worst
case is 4 x 1560 = 6240, so 9000 covers it plus retries, and the expert
comparison runs on the same clock. SkillEnv.reset() must not overwrite
this back to a spec horizon (v7-v9 bug: 3600 -> 900 in reset's finally).

Run (sim venv python), from 03_matrix_pharmacy/:
  python scripts/eval_chained.py --mode selector --ckpt-dir logs/skills/run_v7 \
      --curriculum 0 --episodes 20 --out-dir logs/chained/selector_2box
  python scripts/eval_chained.py --mode selector --ckpt-dir logs/skills/run_v7 \
      --curriculum 1 --episodes 100 --out-dir logs/chained/selector_4box_100
  python scripts/eval_chained.py --mode expert --curriculum 1 --episodes 100 \
      --out-dir logs/chained/expert_4box_100
Outputs chained.csv (one row/episode) + chained_summary.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)

from skill_cfg import (CHAINED_STEP_BUDGET, DECISION_SEED_BASE,  # noqa: E402
                       FORCE_LIMIT_N, dual_rates,
                       peak_step_hist, rot_cap_for_skill,
                       seed_block_name)
from skill_selector import (SkillSelector, load_skill_agents,  # noqa: E402
                            skill_agent_paths)

CSV_FIELDS = [
    'mode', 'eval_mode', 'curriculum', 'episode', 'seed', 'steps',
    'placed_success', 'force_success', 'model_only_force_success',
    'placed_count', 'active_count', 'peak_force', 'peak_step',
    'first_frame_force', 'boxes_by_model', 'boxes_by_expert',
    'boxes_aborted', 'boxes_force_failed', 'expert_fallbacks', 'fail', 'wall_s',
    'model_steps', 'expert_steps', 'reset_seam_steps',
]


# ------------------------------------------------------------------ adapter
class ChainedStateAdapter:
    """Cumulative env state -> per-box selector state.

    SkillEnv._state() carries current-box cur_*/carry_*/psi fields (the
    selector's primary scope, passed through untouched) plus cumulative
    counters. The adapter snapshots the counters when the selector moves
    to a new box and differences them for the legacy grasped/lifted/
    placed/dropped view, so box 1's milestones cannot fake box 2.
    Pure logic, synthetic-tested in test_v7.py with a fake env."""

    def __init__(self):
        self.box = None
        self.base = {}
        self._was_held = False
        self._dropped = False

    def _snapshot(self, raw, box):
        self.box = box
        self.base = {k: int(raw.get(k, 0)) for k in
                     ('grasped_count', 'lifted_count', 'placed_count')}
        self._was_held = bool(raw.get('held'))
        self._dropped = False

    def adapt(self, raw, box):
        if box != self.box:
            self._snapshot(raw, box)
        placed_now = int(raw.get('placed_count', 0)) > self.base['placed_count']
        held = bool(raw.get('held'))
        if self._was_held and not held and not placed_now:
            self._dropped = True
        if held:
            self._dropped = False
        self._was_held = held
        state = dict(raw)
        state.update({
            'grasped': int(raw.get('grasped_count', 0)) > self.base['grasped_count']
                       or held,
            'lifted': int(raw.get('lifted_count', 0)) > self.base['lifted_count'],
            'placed': placed_now,
            'dropped': self._dropped,
        })
        return state


# ------------------------------------------------------------------ runners
def _track_peak(row_peak, state, step_idx):
    peak = float(state.get('peak_force', 0.0) or 0.0)
    if peak > row_peak[0]:
        return peak, step_idx
    return row_peak


def run_selector_episode(env, selector_factory, seed, max_steps):
    """env protocol: reset(seed)->obs, step(a)->(obs,r,done,info),
    state()->cumulative state dict. selector_factory(n_boxes)->SkillSelector
    (built after reset so n_boxes comes from the scene, not an assumption)."""
    t0 = time.time()
    obs = env.reset(seed=seed)
    raw = env.state()
    n_boxes = int(raw.get('active_count') or 4)
    selector = selector_factory(n_boxes)
    adapter = ChainedStateAdapter()
    peak, peak_step = 0.0, -1
    first_forces = []
    steps = 0
    fail = ''
    done = False
    while steps < int(max_steps) and not done:
        raw = env.state()
        state = adapter.adapt(raw, selector.box)
        action, _info = selector.step(obs, state)
        if selector.done:
            break
        obs, _r, done, info = env.step(np.clip(action, -1.0, 1.0))
        steps += 1
        raw = env.state()
        peak, peak_step = _track_peak((peak, peak_step), raw, steps - 1)
        if len(first_forces) < 10:
            first_forces.append(round(float(raw.get('peak_force', 0.0)), 2))
        if info.get('fail') and info['fail'] != 'force_over_18':
            fail = str(info['fail'])
    raw = env.state()
    peak, peak_step = _track_peak((peak, peak_step), raw, max(0, steps - 1))
    placed_count = int(raw.get('placed_count', 0))
    placed_ok = placed_count >= n_boxes and n_boxes > 0
    summ = selector.summary()
    # The env terminates the step the last box lands, before the selector's
    # confirm window can credit it. Reconcile: boxes placed but not yet
    # credited belong to whoever held control (place skill -> model,
    # expert fallback -> expert); without this the final box always
    # vanishes from boxes_by_model and model_only accounting.
    credited = (summ['boxes_placed_by_model']
                + summ['boxes_finished_by_expert'] + summ['boxes_aborted'])
    uncredited = placed_count - credited
    if uncredited > 0:
        if selector.skill == 'expert':
            summ['boxes_finished_by_expert'] += uncredited
        else:
            summ['boxes_placed_by_model'] += uncredited
        summ['events'] = list(summ['events']) + [
            (steps, selector.box, 'reconciled_final_box',
             '%d box(es) credited at env termination' % uncredited)]
    fallbacks = sum(1 for _s, _b, ev, _d in summ['events']
                    if ev == 'enter' and str(_d).startswith('expert'))
    if peak > FORCE_LIMIT_N and not fail:
        fail = 'force_over_18'
    elif not placed_ok and not fail:
        fail = 'timeout' if steps >= int(max_steps) else 'incomplete'
    return {
        'mode': 'selector', 'eval_mode': 'selector_chained',
        'seed': int(seed), 'steps': steps,
        'placed_success': int(placed_ok),
        'force_success': int(placed_ok and peak <= FORCE_LIMIT_N),
        'model_only_force_success': int(
            placed_ok and peak <= FORCE_LIMIT_N
            and summ['boxes_finished_by_expert'] == 0
            and summ['boxes_aborted'] == 0),
        'placed_count': placed_count, 'active_count': n_boxes,
        'peak_force': round(peak, 2), 'peak_step': peak_step,
        'first_frame_force': first_forces[0] if first_forces else 0.0,
        'first_forces': first_forces,
        'boxes_by_model': summ['boxes_placed_by_model'],
        'boxes_by_expert': summ['boxes_finished_by_expert'],
        'boxes_aborted': summ['boxes_aborted'],
        'boxes_force_failed': summ.get('boxes_force_failed', 0),
        'expert_fallbacks': int(fallbacks),
        'fail': fail, 'wall_s': round(time.time() - t0, 2),
        'model_steps': int(summ.get('model_steps', 0)),
        'expert_steps': int(summ.get('expert_steps', 0)),
        'reset_seam_steps': int(summ.get('reset_seam_steps', 0)),
        'confirm_steps': int(summ.get('confirm_steps', 0)),
        # v36 telemetry (108号): skill entries/successes, confirm
        # force-blocked steps, seam outcomes, target switches, and
        # env guard trigger counters at episode end
        'skill_entries': summ.get('skill_entries', {}),
        'skill_successes': summ.get('skill_successes', {}),
        'confirm_max': int(summ.get('confirm_max', 0)),
        'force_confirm_blocked_steps': int(
            summ.get('force_confirm_blocked_steps', 0)),
        'prev_act_resets': int(summ.get('prev_act_resets', 0)),
        'target_switches': int(summ.get('target_switches', 0)),
        'reset_seam_reached': int(summ.get('reset_seam_reached', 0)),
        'reset_seam_timeouts': int(summ.get('reset_seam_timeouts', 0)),
        'guard_triggers': raw.get('guard_triggers', {}),
        'model_participation': summ.get('model_participation', {}),
        'attempts_per_box': summ.get('attempts_per_box', {}),
        'events': [list(e) for e in summ['events']],
        'events_by_box': summ.get('events_by_box', {}),
    }


def run_expert_episode(env, seed, max_steps):
    """Whole-task expert through the same report shape. Labelled
    expert_chained everywhere; never a substitute for selector numbers."""
    t0 = time.time()
    env.reset(seed=seed)
    env.expert_reset()
    peak, peak_step = 0.0, -1
    first_forces = []
    steps = 0
    fail = ''
    done = False
    while steps < int(max_steps) and not done:
        obs, _r, done, info = env.step(
            np.clip(env.expert_action(), -1.0, 1.0))
        steps += 1
        raw = env.state()
        peak, peak_step = _track_peak((peak, peak_step), raw, steps - 1)
        if len(first_forces) < 10:
            first_forces.append(round(float(raw.get('peak_force', 0.0)), 2))
        if info.get('fail') and info['fail'] != 'force_over_18':
            fail = str(info['fail'])
    raw = env.state()
    n_boxes = int(raw.get('active_count') or 0)
    placed_count = int(raw.get('placed_count', 0))
    placed_ok = placed_count >= n_boxes and n_boxes > 0
    if peak > FORCE_LIMIT_N and not fail:
        fail = 'force_over_18'
    elif not placed_ok and not fail:
        fail = 'timeout' if steps >= int(max_steps) else 'incomplete'
    return {
        'mode': 'expert', 'eval_mode': 'expert_chained',
        'seed': int(seed), 'steps': steps,
        'placed_success': int(placed_ok),
        'force_success': int(placed_ok and peak <= FORCE_LIMIT_N),
        'model_only_force_success': 0,
        'placed_count': placed_count, 'active_count': n_boxes,
        'peak_force': round(peak, 2), 'peak_step': peak_step,
        'first_frame_force': first_forces[0] if first_forces else 0.0,
        'first_forces': first_forces,
        'boxes_by_model': 0, 'boxes_by_expert': placed_count,
        'boxes_aborted': 0, 'boxes_force_failed': int(peak > FORCE_LIMIT_N),
        'expert_fallbacks': 0, 'model_steps': 0,
        'expert_steps': steps, 'reset_seam_steps': 0,
        'fail': fail, 'wall_s': round(time.time() - t0, 2),
        'events': [],
    }


def summarize_chained(rows):
    rows = list(rows)
    n = len(rows)
    if not n:
        return {'episodes': 0}
    dual = dual_rates([{'placed_success': bool(r['placed_success']),
                        'force_success': bool(r['force_success']),
                        'peak_force': r['peak_force']} for r in rows])
    fails = {}
    for r in rows:
        if r.get('fail'):
            fails[r['fail']] = fails.get(r['fail'], 0) + 1
    return {
        'episodes': n,
        'eval_mode': rows[0]['eval_mode'],
        'placed_success_rate': dual['placed_success_rate'],
        'force_success_rate': dual['force_success_rate'],
        'model_only_force_success_rate': round(
            float(np.mean([r['model_only_force_success'] for r in rows])), 4),
        'placed_but_force_fail': dual['placed_but_force_fail'],
        'force_over_limit_rate': dual['force_over_limit_rate'],
        'force_limit_n': FORCE_LIMIT_N,
        'placed_count_mean': round(float(np.mean(
            [r['placed_count'] for r in rows])), 3),
        'placed_count_dist': {str(k): int(v) for k, v in zip(*np.unique(
            [r['placed_count'] for r in rows], return_counts=True))},
        'boxes_by_model_total': int(sum(r['boxes_by_model'] for r in rows)),
        'boxes_by_expert_total': int(sum(r['boxes_by_expert'] for r in rows)),
        'boxes_aborted_total': int(sum(r['boxes_aborted'] for r in rows)),
        # v34: box-level accounting the 100号 return lacked -- force-
        # failed boxes summed over episodes, and boxes the selector
        # never resolved (active - model - expert - aborted; a stuck
        # fallback eating the episode shows up here, not as 0 placed).
        'boxes_force_failed_total': int(sum(
            r.get('boxes_force_failed', 0) for r in rows)),
        'unresolved_boxes': int(sum(
            max(0, int(r.get('active_count', 0)) - r['boxes_by_model']
                - r['boxes_by_expert'] - r['boxes_aborted'])
            for r in rows)),
        'expert_fallbacks_total': int(sum(r['expert_fallbacks'] for r in rows)),
        'model_steps_total': int(sum(r.get('model_steps', 0) for r in rows)),
        'expert_steps_total': int(sum(r.get('expert_steps', 0) for r in rows)),
        'reset_seam_steps_total': int(sum(
            r.get('reset_seam_steps', 0) for r in rows)),
        'peak_force_mean': round(float(np.mean(
            [r['peak_force'] for r in rows])), 2),
        'peak_force_p95': round(float(np.percentile(
            [r['peak_force'] for r in rows], 95)), 2),
        'peak_step_hist': peak_step_hist(rows),
        # v36 aggregates (108号)
        'skill_successes_total': {
            s: int(sum(r.get('skill_successes', {}).get(s, 0)
                       for r in rows))
            for s in ('grasp', 'orient', 'lift_carry', 'place')},
        'skill_entries_total': {
            s: int(sum(r.get('skill_entries', {}).get(s, 0)
                       for r in rows))
            for s in ('grasp', 'orient', 'lift_carry', 'place',
                      'expert', 'reset_observe')},
        'force_confirm_blocked_steps_total': int(sum(
            r.get('force_confirm_blocked_steps', 0) for r in rows)),
        'target_switches_total': int(sum(
            r.get('target_switches', 0) for r in rows)),
        'reset_seam_reached_total': int(sum(
            r.get('reset_seam_reached', 0) for r in rows)),
        'reset_seam_timeouts_total': int(sum(
            r.get('reset_seam_timeouts', 0) for r in rows)),
        'guard_triggers_total': {
            k: {side: int(sum(
                r.get('guard_triggers', {}).get(k, {}).get(side, 0)
                for r in rows)) for side in ('right', 'left')}
            for k in ('shield_triggers', 'shield_crush_triggers',
                      'hard_clamp_triggers', 'anti_windup_triggers',
                      'shield_escape_triggers', 'escape_hold_steps',
                      'ik_reject_triggers',
                      'q_step_limit_triggers')},
        'first_frame_force_max': round(float(max(
            r['first_frame_force'] for r in rows)), 2),
        'steps_mean': round(float(np.mean([r['steps'] for r in rows])), 1),
        'fail_classes': dict(sorted(fails.items())),
    }


# ------------------------------------------------------------------ sim env
class SimChainedEnv:
    """SkillEnv('full') behind the runner protocol (simulator imported
    lazily so this module stays importable for synthetic tests)."""

    def __init__(self, curriculum=1, max_steps=CHAINED_STEP_BUDGET,
                 perception=False, force_shield=True, hard_clamp=True):
        from clutter_expert import ClutterExpert
        from skill_env import SkillEnv
        # v10: budget goes through SkillEnv(max_steps=...) so reset()
        # restores 9000, not full's old 900; crush does not terminate
        # chained episodes (force caliber recorded via peak instead)
        self.max_steps = int(max_steps)
        self.skill_env = SkillEnv(
            'full', use_perception=perception, force_shield=force_shield,
            hard_clamp=hard_clamp, curriculum=curriculum,
            max_steps=self.max_steps, crush_terminates=False)
        # fallback expert must accept abnormal boxes or it cannot finish a
        # box the orient skill failed on; separate instance, reset per ep
        self.fallback_expert = ClutterExpert(self.skill_env.env,
                                             allow_abnormal=True)
        self.expert = self.skill_env.expert

    def reset(self, seed=None):
        obs, _info = self.skill_env.reset(seed=seed)
        self.fallback_expert.reset()
        return obs

    def step(self, action):
        return self.skill_env.step(action)

    def state(self):
        return self.skill_env._state()

    def expert_reset(self):
        self.expert.reset()

    def expert_action(self):
        return self.expert.act(self.skill_env.env)

    def fallback_takeover(self, state):
        # v10: adopt current box/phase/gripper; never restart in select
        return self.fallback_expert.adopt(self.skill_env.env, state)

    def fallback_action(self, _obs):
        return self.fallback_expert.act(self.skill_env.env)

    def fallback_status(self):
        # v34: {side: (phase, fail_reason)} for the selector's
        # both-arms-done/failed expert exit.
        return {s: (a.phase, a.fail_reason)
                for s, a in self.fallback_expert.arms.items()}

    def close(self):
        self.skill_env.close()



def _ckpt_hashes(args):
    out = {}
    for name, path in skill_agent_paths(
            args.ckpt_dir, not args.no_prefer_best).items():
        if os.path.exists(path):
            h = hashlib.sha256()
            with open(path, 'rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    h.update(chunk)
            out[name] = h.hexdigest()[:16]
    return out


def main():
    ap = argparse.ArgumentParser(
        description='Chained selector/expert evaluation (dual caliber).')
    ap.add_argument('--mode', choices=('selector', 'expert'), required=True)
    ap.add_argument('--ckpt-dir', default='',
                    help='dir with ckpt_skill_<name>.npz (selector mode)')
    ap.add_argument('--curriculum', type=int, default=1,
                    help='0 = 2-box smoke cell, 1 = 4-box contest-like cell')
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--seed-base', type=int, default=DECISION_SEED_BASE,
                    help='v9: default is the DECISION block 970000, disjoint '
                         'from train_skills selection seeds 950000+; using '
                         'selection seeds here invalidates the 2027-01-08 '
                         'gate measurement')
    ap.add_argument('--allow-selection-seeds', action='store_true',
                    help='explicitly allow selection-block seeds (smoke '
                         'only; result must not be reported as decision)')
    ap.add_argument('--max-steps', type=int, default=CHAINED_STEP_BUDGET,
                    help='per-episode step budget, both modes '
                         '(default 50 Hz x 180 s = 9000)')
    ap.add_argument('--hidden', type=int, default=256)
    ap.add_argument('--perception', action='store_true')
    ap.add_argument('--no-force-shield', action='store_true')
    ap.add_argument('--no-hard-clamp', action='store_true')
    ap.add_argument('--no-prefer-best', action='store_true',
                    help='load ckpt_skill_<s>.npz (last round) instead of '
                         'ckpt_skill_<s>_best.npz (default: best)')
    ap.add_argument('--no-expert-fallback', action='store_true',
                    help='selector retries exhausted -> abort box (pure '
                         'model measurement, no expert rescue)')
    ap.add_argument('--confirm-steps', type=int, default=2)  # v35: was 5
    ap.add_argument('--max-retries-per-box', type=int, default=2)
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()

    if args.mode == 'selector' and not args.ckpt_dir:
        ap.error('--mode selector needs --ckpt-dir with ckpt_skill_*.npz')
    if seed_block_name(args.seed_base) == 'selection' \
            and not args.allow_selection_seeds:
        ap.error('--seed-base %d is in the SELECTION block (950000-950999) '
                 'used for checkpoint selection; decision measurement must '
                 'use the decision block (default %d). Pass '
                 '--allow-selection-seeds only for smoke runs.'
                 % (args.seed_base, DECISION_SEED_BASE))

    from clutter_env import ACT_DIM, CRITIC_OBS_DIM, OBS_DIM
    from ppo_numpy import PPOAgent

    env = SimChainedEnv(curriculum=args.curriculum, max_steps=args.max_steps,
                        perception=args.perception,
                        force_shield=not args.no_force_shield,
                        hard_clamp=not args.no_hard_clamp)
    agents = None
    if args.mode == 'selector':
        agents = load_skill_agents(
            args.ckpt_dir,
            lambda: PPOAgent(OBS_DIM, ACT_DIM, hidden=args.hidden,
                             critic_obs_dim=CRITIC_OBS_DIM, seed=0),
            prefer_best=not args.no_prefer_best)

    def selector_factory(n_boxes):
        return SkillSelector(
            agents,
            expert_action=None if args.no_expert_fallback
            else env.fallback_action,
            expert_takeover=None if args.no_expert_fallback
            else env.fallback_takeover,
            expert_status=None if args.no_expert_fallback
            else env.fallback_status,
            n_boxes=n_boxes, total_step_budget=args.max_steps,
            confirm_steps=args.confirm_steps,
            max_retries_per_box=args.max_retries_per_box,
            min_steps_per_box=max(1, args.max_steps // max(1, n_boxes) // 2),
            seed=args.seed_base)

    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    try:
        for ep in range(args.episodes):
            seed = args.seed_base + ep
            if args.mode == 'selector':
                row = run_selector_episode(env, selector_factory, seed,
                                           args.max_steps)
            else:
                row = run_expert_episode(env, seed, args.max_steps)
            row.update({'curriculum': args.curriculum, 'episode': ep})
            rows.append(row)
            print('[%s] ep %d/%d seed=%d placed=%d/%d placed_ok=%d '
                  'force_ok=%d model_only=%d peakF=%.1f peak_step=%d '
                  'fallbacks=%d fail=%s steps=%d' % (
                      row['eval_mode'], ep + 1, args.episodes, seed,
                      row['placed_count'], row['active_count'],
                      row['placed_success'], row['force_success'],
                      row['model_only_force_success'], row['peak_force'],
                      row['peak_step'], row['expert_fallbacks'],
                      row['fail'] or '-', row['steps']), flush=True)
    finally:
        env.close()

    csv_path = os.path.join(args.out_dir, 'chained.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    summary = summarize_chained(rows)
    summary.update({
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'mode': args.mode, 'curriculum': args.curriculum,
        'seed_base': args.seed_base,
        'seed_block': seed_block_name(args.seed_base),
        'max_steps': args.max_steps,
        'ckpt_dir': args.ckpt_dir,
        'ckpt_files': ({k: os.path.basename(v) for k, v in
                        skill_agent_paths(args.ckpt_dir,
                                          not args.no_prefer_best).items()}
                       if args.mode == 'selector' else {}),
        'expert_fallback': bool(
            args.mode == 'selector' and not args.no_expert_fallback),
        # v34: record the integration switches actually in force, so a
        # return can be audited without guessing env/flags (100号 lacked
        # cap/shield/agents and the run could not be reconstructed).
        'policy_pos_cap': float(os.environ.get(
            'EPR_V33_POLICY_POS_CAP', '0.5')),
        'expert_cap': float(os.environ.get(
            'EPR_V35_EXPERT_CAP',
            os.environ.get('EPR_V34_EXPERT_CAP', '0'))),
        'grasp_obs_mask': os.environ.get(
            'EPR_V34_GRASP_OBS_MASK', '1') != '0',
        # v35 audit fields (105号): a return must be reconstructable --
        # perception mode, confirm window, ckpt content hashes and
        # every EPR_V35_* switch actually in force.
        'perception': bool(args.perception),
        'confirm_steps': int(args.confirm_steps),
        'ckpt_sha256': _ckpt_hashes(args) if args.mode == 'selector'
                       else {},
        'v35_switches': {k: os.environ.get(k) for k in (
            'EPR_V35_ANTI_WINDUP', 'EPR_V35_SHIELD_ESCAPE',
            'EPR_V35_ROT_CAP', 'EPR_V35_CONFIRM_HOLD',
            'EPR_V35_OBSERVE_RESET', 'EPR_V35_EXPERT_FINISH_ALL',
            'EPR_V35_MODEL_BOX_CAP', 'EPR_V35_EXPERT_CAP',
            'EPR_V35_WRIST_DMIN_PRIM', 'EPR_V35_FIXED_SLOT')},
        'v36_switches': {k: os.environ.get(k) for k in (
            'EPR_V36_ANTI_WINDUP', 'EPR_V36_LEAD_SCALE',
            'EPR_V36_SHIELD_ESCAPE', 'EPR_V36_PLACED_CONFIRM',
            'EPR_V36_TARGET_LATCH', 'EPR_V36_PREV_ACT_RESET',
            'EPR_V36_RESET_CAP', 'EPR_V36_RESET_MAX_STEPS',
            'EPR_V36_OBSERVE_TCP', 'EPR_V36_IK_GATE',
            'EPR_V36_Q_STEP_RAD', 'EPR_V36_EXPERT_LEAD',
            'EPR_V36_SERVO_STALL', 'EPR_V36_SERVO_TCP_ERR',
            'EPR_V36_ROT_CAP_GRASP', 'EPR_V36_ROT_CAP_LIFT_CARRY',
            'EPR_V36_ROT_CAP_PLACE', 'EPR_V36_ROT_CAP_EXPERT')},
        # v37 (111号): dynamics-split switches + every EPR_* set
        'v37_switches': {k: os.environ.get(k) for k in (
            'EPR_V37_POLICY_V33', 'EPR_V37_POLICY_EXTREME_ESCAPE',
            'EPR_V37_EXPERT_WINDUP', 'EPR_V37_EXPERT_EXTREME',
            'EPR_V37_OBS_CLIP')},
        'epr_env': {k: v for k, v in sorted(os.environ.items())
                    if k.startswith('EPR_')},
        'rot_cap_by_skill': {s: rot_cap_for_skill(s) for s in (
            'grasp', 'lift_carry', 'place', 'expert')},
        'shield': bool(not args.no_force_shield),
        'clamp': bool(not args.no_hard_clamp),
        'agents_loaded': sorted(agents) if agents else [],
        'episodes_detail': rows,
    })
    json_path = os.path.join(args.out_dir, 'chained_summary.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    print('[%s] episodes=%d placed=%.3f force=%.3f model_only_force=%.3f '
          'placed_count_mean=%.2f fallbacks=%d peakF_p95=%.1f' % (
              summary['eval_mode'], summary['episodes'],
              summary['placed_success_rate'], summary['force_success_rate'],
              summary['model_only_force_success_rate'],
              summary['placed_count_mean'],
              summary['expert_fallbacks_total'], summary['peak_force_p95']),
          flush=True)
    print('[chained] wrote %s and %s' % (csv_path, json_path), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
