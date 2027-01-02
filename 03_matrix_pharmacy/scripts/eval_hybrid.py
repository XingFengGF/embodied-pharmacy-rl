# -*- coding: utf-8 -*-
"""Paired-seed ablation judgment for the v38 hybrid residual (114/115号).

Modes (same seed list for every mode, curriculum 1 / 4 boxes by default).
Judgment set A-F -- the only variable is the residual source:
  A expert    residual disabled (bit-for-bit expert action)
  B trained   loaded residual weights (grasp+lift nodes, place off)
  C zero      wiring live, residual forced to zero
  D untrained fresh random-init net, same architecture/seed as B's start
  E fixed     constant bounded offset (half-limit positive by default)
  F shuffled  trained weights, fixed feature permutation
Attribution extras (reported, never part of the locking judgment):
  G grasp-only  trained weights, grasp node only
  H lift-only   trained weights, lift node only
  R random      seeded random bounded residual, same limits/ramp

Distributions (--distribution, clutter_env switch):
  current   historical curriculum placement (curriculum 1: yaw +-0.20,
            tilt +-0.03, slot xy +-0.003) -- default, pre-v38 behavior
  extended  skill_cfg.SCENE_TIERS['extended'] (yaw +-0.45, tilt +-0.15,
            extra xy +-0.015 clipped in-bin), the expert weak-spot set

Judgment (default: 100 paired seeds from block 970000, per distribution):
  1. B force-caliber success (placed AND peak force <= 18 N) >= 50%.
  2. Participation: B force-caliber strictly above max(C, D, E, F) on the
     same seeds. Without this the model is decoration, however high B is
     -- the expert alone can clear 50% on easy cells.
  3. B vs A paired (win/loss/tie per seed): extended requires B > A
     (max_regress_vs_a=-1), current requires B >= A - 5 episodes
     (= A - 5pp at 100 episodes; judge() takes the episode count).
Placed and force calibers are always reported separately, with peak-force
mean/p95/max, >18N and >500N counts, placed-box mean, step mean/max and
residual/guard telemetry per mode. Training seeds (<100000) and selection
seeds (950000) must not be reused here for the final judgment; selection
runs need --allow-selection-seeds and are smoke/attribution only.

A run whose modes do not cover A-F is a partial run: stats are written
and the exit code is 0, but it is NOT a judgment (printed as such).

Run (sim venv, local machine, from 03_matrix_pharmacy/):
  python scripts/eval_hybrid.py --modes ABCDEF --distribution extended \
      --episodes 100 --seed-base 970000 --curriculum 1 --max-steps 9000 \
      --weights logs/hybrid/residual_v38/residual.npz \
      --out-dir logs/hybrid/jud_v38_extended
  python scripts/eval_hybrid.py --self-test   # no simulator
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)

import hybrid_residual as hy  # noqa: E402
from eval_clutter import run_episode, summarize, wilson, CSV_FIELDS  # noqa: E402
from skill_cfg import epr_env_snapshot  # noqa: E402

FORCE_LIMIT_N = 18.0
JUDGMENT_MODES = 'ABCDEF'
EXTRA_MODES = 'GHR'
# 114号 locking line, in episodes of B-vs-A regression allowed:
# extended must strictly improve on the expert, current must not
# degrade by more than 5pp (= 5 episodes at the 100-episode judgment;
# at other episode counts this stays an episode count, so selection
# smoke gates in 115号 are read off the stats, not this check).
MAX_REGRESS_VS_A = {'current': 5, 'extended': -1}


def parse_modes(text):
    """Ablation letters from --modes/--mode, order kept, dupes dropped.
    Unknown letters raise ValueError (never silently dropped: a typo'd
    judgment run must not quietly become a 5-mode run)."""
    modes = []
    for c in str(text or '').upper():
        if c in ', ':
            continue
        if c not in hy.ABLATION_MODES:
            raise ValueError('unknown ablation mode %r (want letters from '
                             '%s)' % (c, ''.join(sorted(hy.ABLATION_MODES))))
        if c not in modes:
            modes.append(c)
    return modes


class HybridPolicy:
    """eval_clutter policy adapter: ClutterExpert + ablation residual.

    Every step is an expert-lead step: HybridExpert.act calls
    ClutterExpert.act(advance=True), which sets env._v36_expert_lead
    before the residual is folded in, so env.step applies expert
    dynamics to the whole (expert + bounded residual) action."""

    def __init__(self, env, letter, weights=None, seed=0, fixed=None):
        from clutter_expert import ClutterExpert
        self.name = 'hybrid_%s' % letter
        self.letter = letter
        self.hybrid = hy.HybridExpert(
            ClutterExpert(env),
            hy.make_ablation_policy(letter, weights=weights, seed=seed,
                                    fixed_residual=fixed))
        self._sat_steps = 0
        self._act_steps = 0
        self._applied_abs_max = np.zeros(len(hy.RESIDUAL_LIMITS))

    def reset(self, env):
        self.hybrid.reset()
        self._sat_steps = 0
        self._act_steps = 0
        self._applied_abs_max = np.zeros(len(hy.RESIDUAL_LIMITS))

    def act(self, env, obs, rng):
        action = self.hybrid.act(env)
        self._act_steps += 1
        applied = np.array(
            [[abs(self.hybrid.last_applied[s][k])
              for k in hy.RESIDUAL_NAMES] for s in hy.SIDES])
        self._applied_abs_max = np.maximum(
            self._applied_abs_max, applied.max(axis=0))
        if np.any(applied >= 0.99 * hy.RESIDUAL_LIMITS):
            self._sat_steps += 1
        return action

    def finished(self, env):
        return self.hybrid.expert.phase == 'done' and (
            self.hybrid.expert.failed or self.hybrid.expert.t_phase > 25)

    def episode_telemetry(self, env):
        """Per-episode residual/guard counters for the summary (115号
        附带读数). Env guard counters are zeroed at env.reset, so they
        read as this episode's totals; phase timeouts are counted from
        expert log lines (telemetry only, not a caliber)."""
        def env_total(attr):
            d = getattr(env, attr, {}) or {}
            return int(sum(d.values())) if isinstance(d, dict) else int(d)
        guard = sum(env_total(a) for a in (
            'shield_triggers', 'shield_crush_triggers',
            'hard_clamp_triggers', 'anti_windup_triggers',
            'shield_escape_triggers', 'escape_hold_steps',
            'v37_expert_extreme_triggers',
            'v37_policy_extreme_triggers'))
        expert = self.hybrid.expert
        timeouts = 0
        for arm in getattr(expert, 'arms', {}).values():
            guard += int(getattr(arm, 'guard_trigger_count', 0) or 0)
            timeouts += sum(1 for line in getattr(arm, 'log', [])
                            if 'timeout' in str(line))
        return {
            'residual_saturation_frac': round(
                self._sat_steps / max(1, self._act_steps), 4),
            'applied_abs_max': {
                k: round(float(self._applied_abs_max[i]), 4)
                for i, k in enumerate(hy.RESIDUAL_NAMES)},
            'guard_triggers_total': int(guard),
            'phase_timeout_log_count': int(timeouts),
        }


def judge(rows_by_mode, min_force_rate=0.50, max_regress_vs_a=2):
    """Pure judgment logic over per-mode row lists (paired by seed order).
    Rows need success_force / success_placed / peak_force; optional
    placed / steps / telemetry fields are aggregated when present.
    max_regress_vs_a is in episodes (negative = B must beat A)."""
    stats = {}
    for letter, rows in rows_by_mode.items():
        n = len(rows)
        kf = sum(int(r['success_force']) for r in rows)
        kp = sum(int(r['success_placed']) for r in rows)
        peaks = [float(r['peak_force']) for r in rows]
        lo, hi = wilson(kf, n)
        entry = {
            'episodes': n, 'force_success': kf,
            'force_rate': round(kf / n, 4) if n else None,
            'force_ci95': [round(lo, 4), round(hi, 4)],
            'placed_success': kp,
            'placed_rate': round(kp / n, 4) if n else None,
            'peak_force_mean': round(float(np.mean(peaks)), 2) if peaks else None,
            'peak_force_p95': round(float(np.percentile(peaks, 95)), 2)
            if peaks else None,
            'peak_force_max': round(float(max(peaks)), 2) if peaks else None,
            'over_18n': int(sum(1 for p in peaks if p > FORCE_LIMIT_N)),
            'over_500n': int(sum(1 for p in peaks if p > 500.0)),
        }
        if rows and 'placed' in rows[0]:
            entry['placed_boxes_mean'] = round(
                float(np.mean([float(r['placed']) for r in rows])), 3)
            entry['placed_boxes_hist'] = {
                str(k): int(sum(1 for r in rows
                                if int(r['placed']) == k))
                for k in sorted({int(r['placed']) for r in rows})}
        if rows and 'steps' in rows[0]:
            steps = [float(r['steps']) for r in rows]
            entry['steps_mean'] = round(float(np.mean(steps)), 1)
            entry['steps_max'] = int(max(steps))
        for key in ('residual_saturation_frac', 'guard_triggers_total',
                    'phase_timeout_log_count'):
            if rows and key in rows[0]:
                entry[key + '_mean'] = round(
                    float(np.mean([float(r[key]) for r in rows])), 4)
        stats[letter] = entry
    verdict = {'stats': stats, 'checks': {}, 'passed': False,
               'judgment_complete': all(c in stats for c in JUDGMENT_MODES)}
    if 'B' not in stats:
        verdict['checks']['b_present'] = False
        return verdict
    b = stats['B']
    verdict['checks']['b_force_rate_ge_50pct'] = bool(
        b['force_rate'] is not None and b['force_rate'] >= min_force_rate)
    controls = [stats[c]['force_success'] for c in 'CDEF' if c in stats]
    verdict['checks']['b_beats_controls_CDEF'] = bool(
        len(controls) == 4 and b['force_success'] > max(controls))
    if 'A' in stats:
        paired = list(zip(rows_by_mode['B'], rows_by_mode['A']))
        win = sum(1 for rb, ra in paired
                  if rb['success_force'] and not ra['success_force'])
        loss = sum(1 for rb, ra in paired
                   if ra['success_force'] and not rb['success_force'])
        verdict['paired_b_vs_a'] = {'win': win, 'loss': loss,
                                    'tie': len(paired) - win - loss}
        verdict['checks']['b_not_regress_vs_a'] = bool(
            b['force_success'] >= stats['A']['force_success']
            - max_regress_vs_a)
    verdict['passed'] = bool(verdict['judgment_complete']
                             and verdict['checks']
                             and all(verdict['checks'].values()))
    return verdict


def self_test():
    def rows(k_force, n=100, peak=10.0):
        return [{'success_force': int(i < k_force),
                 'success_placed': int(i < k_force + 5),
                 'peak_force': peak, 'placed': 4, 'steps': 500}
                for i in range(n)]
    good = judge({'A': rows(80), 'B': rows(85), 'C': rows(80),
                  'D': rows(60), 'E': rows(70), 'F': rows(65)})
    assert good['passed'], good
    decoration = judge({'A': rows(80), 'B': rows(80), 'C': rows(80),
                        'D': rows(60), 'E': rows(70), 'F': rows(65)})
    assert not decoration['passed']
    assert not decoration['checks']['b_beats_controls_CDEF']
    weak = judge({'A': rows(40), 'B': rows(45), 'C': rows(40),
                  'D': rows(30), 'E': rows(35), 'F': rows(32)})
    assert not weak['passed']
    assert not weak['checks']['b_force_rate_ge_50pct']
    regress = judge({'A': rows(90), 'B': rows(80), 'C': rows(70),
                     'D': rows(60), 'E': rows(65), 'F': rows(62)})
    assert not regress['passed']
    assert not regress['checks']['b_not_regress_vs_a']
    # extended line: B == A is not enough (B must strictly beat A)
    tie_ext = judge({'A': rows(80), 'B': rows(80), 'C': rows(70),
                     'D': rows(60), 'E': rows(65), 'F': rows(62)},
                    max_regress_vs_a=MAX_REGRESS_VS_A['extended'])
    assert not tie_ext['checks']['b_not_regress_vs_a']
    # extras never substitute for a missing judgment mode
    partial = judge({'B': rows(85), 'G': rows(84), 'H': rows(83),
                     'R': rows(60)})
    assert not partial['judgment_complete'] and not partial['passed']
    assert parse_modes('ABCDEF,GHR') == list('ABCDEFGHR')
    try:
        parse_modes('ABCX')
        raise AssertionError('parse_modes must reject unknown letters')
    except ValueError:
        pass
    print('[self-test] judge() OK: pass/decoration/weak/regress/'
          'extended-tie/partial/parse all correct')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out-dir', type=str, default='',
                    help='output dir for ablation_summary.json + ablation.csv')
    ap.add_argument('--weights', type=str, default='',
                    help='trained residual .npz (required for modes B/F/G/H)')
    ap.add_argument('--modes', type=str, default='ABCDEF',
                    help='ablation letters in one paired run (judgment: '
                         'ABCDEF; extras G/H/R may be added)')
    ap.add_argument('--mode', type=str, default='',
                    help='single ablation letter (overrides --modes; '
                         'partial run, not a judgment)')
    ap.add_argument('--distribution', choices=['current', 'extended'],
                    default='current',
                    help='scene distribution: current = curriculum '
                         'placement (default); extended = yaw +-0.45 / '
                         'tilt +-0.15 / xy +-0.015 (clutter_env switch, '
                         'skill_cfg.SCENE_TIERS extended tier)')
    ap.add_argument('--allow-selection-seeds', action='store_true',
                    help='required to run on the 950000 selection block')
    ap.add_argument('--episodes', type=int, default=100,
                    help='paired seeds per mode (judgment: 100)')
    ap.add_argument('--seed-base', type=int, default=970000,
                    help='judgment block; identical across modes')
    ap.add_argument('--curriculum', type=int, default=1,
                    help='box-count stage (judgment: 1 = 4 boxes)')
    ap.add_argument('--max-steps', type=int, default=1600,
                    help='per-episode step cap (judgment: 9000 = '
                         '50 Hz x 180 s contest clock)')
    ap.add_argument('--perception-every', type=int, default=5)
    ap.add_argument('--no-perception', action='store_true')
    ap.add_argument('--fixed-json', type=str, default='',
                    help='mode E constant residual as JSON dict')
    ap.add_argument('--self-test', action='store_true',
                    help='judge()/parse_modes synthetic checks, no simulator')
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if 950000 <= args.seed_base < 960000 and not args.allow_selection_seeds:
        ap.error('seed-base in selection block needs --allow-selection-seeds')
    try:
        modes = parse_modes(args.mode or args.modes)
    except ValueError as exc:
        ap.error(str(exc))
    if not modes or not args.out_dir:
        ap.error('--out-dir required and --modes must contain ablation letters')
    if any(c in modes for c in 'BFGH') and not (
            args.weights and os.path.isfile(args.weights)):
        ap.error('modes B/F/G/H need --weights pointing at an existing .npz')
    fixed = json.loads(args.fixed_json) if args.fixed_json else None

    from clutter_env import ClutterEnv
    os.makedirs(args.out_dir, exist_ok=True)
    env = ClutterEnv(seed=args.seed_base, curriculum=args.curriculum,
                     use_perception=not args.no_perception,
                     perception_every=args.perception_every,
                     max_steps=args.max_steps,
                     distribution=args.distribution)
    rows_by_mode = {}
    try:
        for letter in modes:
            policy = HybridPolicy(env, letter, weights=args.weights or None,
                                  fixed=fixed)
            rows = []
            for ep in range(args.episodes):
                seed = args.seed_base + ep       # paired across modes
                rng = np.random.default_rng(seed * 7919 + 13)
                row = run_episode(env, policy, seed, args.curriculum,
                                  args.max_steps, rng)
                row['cell'] = 'hybrid_%s' % letter
                row['episode'] = ep
                row['distribution'] = args.distribution
                row.update(policy.episode_telemetry(env))
                rows.append(row)
                print('[%s] ep %d/%d seed=%d placed=%d force=%d peakF=%.1f '
                      'fail=%s steps=%d' % (
                          letter, ep + 1, args.episodes, seed,
                          row['success_placed'], row['success_force'],
                          row['peak_force'], row['fail'] or row['fail_class'],
                          row['steps']), flush=True)
            rows_by_mode[letter] = rows
    finally:
        try:
            env.close()
        except Exception:
            pass

    verdict = judge(rows_by_mode,
                    max_regress_vs_a=MAX_REGRESS_VS_A[args.distribution])
    summary = {
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'weights': args.weights, 'modes': modes,
        'episodes_per_mode': args.episodes, 'seed_base': args.seed_base,
        'curriculum': args.curriculum, 'distribution': args.distribution,
        'max_steps': args.max_steps,
        'perception': not args.no_perception,
        'epr_env': epr_env_snapshot(),
        'ablation_modes': {c: hy.ABLATION_MODES[c] for c in modes},
        'max_regress_vs_a_episodes': MAX_REGRESS_VS_A[args.distribution],
        'verdict': verdict,
        'by_mode': summarize(
            [r for rows in rows_by_mode.values() for r in rows], ['cell']),
    }
    with open(os.path.join(args.out_dir, 'ablation_summary.json'), 'w',
              encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, 'ablation.csv'), 'w', newline='',
              encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction='ignore')
        w.writeheader()
        for rows in rows_by_mode.values():
            w.writerows(rows)
    print('\n=== hybrid ablation %s (paired seeds %d..%d) ==='
          % (args.distribution, args.seed_base,
             args.seed_base + args.episodes - 1))
    for letter in modes:
        st = verdict['stats'][letter]
        print('%s %-9s force %d/%d (%.1f%%, CI %.1f-%.1f) placed %.1f%% '
              'peakF mean %.1f p95 %.1f max %.1f' % (
                  letter, hy.ABLATION_MODES[letter].split('(')[0].strip(),
                  st['force_success'], st['episodes'],
                  100 * st['force_rate'], 100 * st['force_ci95'][0],
                  100 * st['force_ci95'][1], 100 * st['placed_rate'],
                  st['peak_force_mean'], st['peak_force_p95'],
                  st['peak_force_max']))
    print('checks:', verdict['checks'],
          'paired B vs A:', verdict.get('paired_b_vs_a'))
    if not verdict['judgment_complete']:
        print('PARTIAL RUN (modes %s do not cover A-F): stats written, '
              'this is not a judgment' % ''.join(modes))
        return 0
    print('JUDGMENT:', 'PASS' if verdict['passed'] else 'FAIL')
    return 0 if verdict['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
