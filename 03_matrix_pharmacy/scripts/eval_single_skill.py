# -*- coding: utf-8 -*-
"""v37 single-skill policy re-evaluation (112号 step 2-3).

The 0.60 grasp placed rate was a single-skill selection eval under
v33 dynamics; chained v35 dynamics gave grasp 2/20. Before chaining
again, re-measure the SAME ckpt single-skill under current env
dynamics, with exactly the selector's execution caliber (pos cap,
per-skill rot cap, grasp obs mask, skill-relative time feature) so
single vs chained differ only in entry distribution / seams.

  python scripts/eval_single_skill.py --skill grasp \
      --ckpt-dir logs/skills/ckpt_merged_v33 --episodes 20 \
      --seed-base 950000 --out-dir logs/skills/single_v36_grasp

Outputs single_skill_summary.json + .csv: placed/force rates (dual
caliber, unchanged) plus the v37 usable caliber (steps=0 episodes
are expert preroll failures, excluded from usable rates; 111号),
peak p95, per-episode held/raw-fmin/raw-fmax/target/guard
telemetry, and every EPR_* variable in force. Selection seeds are
labelled, never a decision measure.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)

from skill_cfg import (FORCE_LIMIT_N, SKILLS, TIME_OBS_INDEX,  # noqa: E402
                       cap_policy_action, dual_rates, epr_env_snapshot,
                       mask_grasp_obs, rot_cap_for_skill,
                       seed_block_name, time_feature, usable_rates,
                       v37_dynamics)
from skill_selector import skill_agent_paths  # noqa: E402


def summarize_single(rows):
    rows = list(rows)
    if not rows:
        return {'episodes': 0}
    dual = dual_rates(rows)
    usable = usable_rates(rows)
    peaks = [r['peak_force'] for r in rows]
    return {
        'episodes': len(rows),
        'skill': rows[0]['skill'],
        'placed_success_rate': dual['placed_success_rate'],
        'force_success_rate': dual['force_success_rate'],
        # v37 usable caliber: steps=0 = preroll failure (policy
        # never acted), excluded; rates None if none usable
        'usable_episodes': usable['usable_episodes'],
        'preroll_fail_count': usable['preroll_fail_count'],
        'usable_placed_rate': usable['usable_placed_rate'],
        'usable_force_rate': usable['usable_force_rate'],
        'held_ever_count': int(sum(
            bool(r.get('held_ever')) for r in rows)),
        # raw finger-force maxima over all rows, held or not
        'raw_fmin_max': round(float(max(
            (r.get('raw_fmin_max', 0.0) or 0.0) for r in rows)), 2),
        'raw_fmax_max': round(float(max(
            (r.get('raw_fmax_max', 0.0) or 0.0) for r in rows)), 2),
        'placed_but_force_fail': dual['placed_but_force_fail'],
        'force_over_limit_rate': dual['force_over_limit_rate'],
        'force_limit_n': FORCE_LIMIT_N,
        'peak_force_mean': round(float(np.mean(peaks)), 2),
        'peak_force_p95': round(float(np.percentile(peaks, 95)), 2),
        'peak_force_max': round(float(np.max(peaks)), 2),
        'steps_mean': round(float(np.mean(
            [r['steps'] for r in rows])), 1),
        'guard_triggers_total': {
            k: {side: int(sum(
                r.get('guard_triggers', {}).get(k, {}).get(side, 0)
                for r in rows)) for side in ('right', 'left')}
            for k in ('shield_triggers', 'shield_crush_triggers',
                      'hard_clamp_triggers', 'anti_windup_triggers',
                      'shield_escape_triggers', 'escape_hold_steps',
                      'ik_reject_triggers',
                      'q_step_limit_triggers',
                      'v37_expert_extreme_triggers',
                      'v37_policy_extreme_triggers')},
    }


def run_episode(skill_env, agent, skill, seed):
    t0 = time.time()
    obs, reset_info = skill_env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    horizon = SKILLS[skill]['max_steps']
    pos_cap = float(os.environ.get('EPR_V33_POLICY_POS_CAP', '0.5'))
    rot_cap = rot_cap_for_skill(skill)
    steps = 0
    info = {}
    held_ever = False
    fmin_max = 0.0
    raw_fmin_max = 0.0
    raw_fmax_max = 0.0
    while not skill_env.done and steps < horizon:
        o = np.asarray(obs, dtype=float).copy()
        if o.size > TIME_OBS_INDEX:
            o[TIME_OBS_INDEX] = time_feature(steps, horizon)
        if skill == 'grasp' and os.environ.get(
                'EPR_V34_GRASP_OBS_MASK', '1') != '0':
            o = mask_grasp_obs(o)
        action = cap_policy_action(
            np.asarray(agent.act(o, deterministic=True, rng=rng)[0],
                       dtype=float), pos_cap, rot_cap=rot_cap)
        obs, _r, _done, info = skill_env.step(
            np.clip(action, -1.0, 1.0))
        steps += 1
        st = skill_env._state()
        held_ever = held_ever or bool(st.get('held'))
        fmin_max = max(fmin_max, float(st.get('cur_fmin', 0.0) or 0.0))
        # v37 raw finger forces, both arms, held or not: cur_fmin
        # is 0 until held, which hid pinch-but-never-held episodes
        for f in (getattr(skill_env.env, 'forces', {}) or {}).values():
            f = np.asarray(f, dtype=float)
            if f.size:
                raw_fmin_max = max(raw_fmin_max, float(f.min()))
                raw_fmax_max = max(raw_fmax_max, float(f.max()))
    st = skill_env._state()
    return {
        'skill': skill, 'seed': int(seed), 'steps': steps,
        'usable': bool(steps > 0),
        'preroll_ok': bool(reset_info.get('preroll_ok', steps > 0)),
        'preroll_fail_reason': reset_info.get(
            'preroll_fail_reason') or '',
        'preroll_peak_force': round(float(
            reset_info.get('preroll_peak_force', 0.0) or 0.0), 2),
        'raw_fmin_max': round(raw_fmin_max, 2),
        'raw_fmax_max': round(raw_fmax_max, 2),
        'placed_success': bool(info.get('placed_success')),
        'force_success': bool(info.get('force_success')),
        'peak_force': round(float(info.get('peak_force', 0.0)), 2),
        'fail': info.get('fail') or '',
        'held_ever': bool(held_ever),
        'fmin_max': round(fmin_max, 2),
        'held_name': st.get('held_name'),
        'target_name': st.get('target_name'),
        'latched_held_name': st.get('latched_held_name'),
        'guard_triggers': st.get('guard_triggers', {}),
        'wall_s': round(time.time() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser(
        description='Single-skill policy eval (dual caliber).')
    ap.add_argument('--skill', default='grasp',
                    choices=('grasp', 'orient', 'lift_carry', 'place'))
    ap.add_argument('--ckpt-dir', required=True)
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--seed-base', type=int, default=950000)
    ap.add_argument('--hidden', type=int, default=256)
    ap.add_argument('--perception', action='store_true')
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()

    from clutter_env import ACT_DIM, CRITIC_OBS_DIM, OBS_DIM
    from ppo_numpy import PPOAgent, obs_clip_limit
    from skill_env import SkillEnv

    path = skill_agent_paths(args.ckpt_dir)[args.skill]
    if not os.path.exists(path):
        ap.error('missing checkpoint %s' % path)
    agent = PPOAgent(OBS_DIM, ACT_DIM, hidden=args.hidden,
                     critic_obs_dim=CRITIC_OBS_DIM, seed=0)
    agent.load(path)
    env = SkillEnv(args.skill, use_perception=args.perception)
    rows = []
    try:
        for ep in range(args.episodes):
            row = run_episode(env, agent, args.skill,
                              args.seed_base + ep)
            rows.append(row)
            print('[single %s] ep %d/%d seed=%d placed=%d force=%d '
                  'peakF=%.1f held=%s fmin=%.1f fail=%s steps=%d'
                  % (args.skill, ep + 1, args.episodes, row['seed'],
                     row['placed_success'], row['force_success'],
                     row['peak_force'], row['held_ever'],
                     row['fmin_max'], row['fail'] or '-',
                     row['steps']), flush=True)
    finally:
        env.close()
    summary = summarize_single(rows)
    summary.update({
        'seed_base': args.seed_base,
        'seed_block': seed_block_name(args.seed_base),
        'ckpt_file': os.path.basename(path),
        'rot_cap': rot_cap_for_skill(args.skill),
        'v36_switches': {k: v for k, v in sorted(os.environ.items())
                         if k.startswith('EPR_V36_')},
        # v37: every EPR_* in force + resolved dynamics/obs clip,
        # so the return is reconstructable without guessing defaults
        'epr_env': epr_env_snapshot(),
        'v37_dynamics_policy': v37_dynamics(False),
        'v37_dynamics_expert': v37_dynamics(True),
        'obs_clip': obs_clip_limit(),
        'episodes_detail': rows,
    })
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'single_skill_summary.json'),
              'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    fields = ['skill', 'seed', 'steps', 'usable', 'preroll_ok',
              'preroll_fail_reason', 'preroll_peak_force',
              'placed_success', 'force_success', 'peak_force',
              'fail', 'held_ever', 'fmin_max', 'raw_fmin_max',
              'raw_fmax_max', 'held_name', 'target_name',
              'latched_held_name', 'wall_s']
    with open(os.path.join(args.out_dir, 'single_skill.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print('[single %s] placed=%.3f force=%.3f usable=%d/%d '
          'usable_placed=%s usable_force=%s preroll_fail=%d '
          'peak_p95=%.1f'
          % (args.skill, summary['placed_success_rate'],
             summary['force_success_rate'],
             summary['usable_episodes'], summary['episodes'],
             summary['usable_placed_rate'],
             summary['usable_force_rate'],
             summary['preroll_fail_count'],
             summary['peak_force_p95']), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
