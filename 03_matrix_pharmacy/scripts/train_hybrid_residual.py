# -*- coding: utf-8 -*-
"""Train the v38 hybrid residual (expert主体 + bounded grasp/lift residual).

Why this shape: model_only chained is 0/80 and the bare policy produces
10^3-10^5 N peaks, while the expert is at force-caliber 0.95 (current) /
0.74 (extended). The residual therefore never replaces the expert; it only
shifts grasp/lift target poses by <=2 cm (dyaw <=0.15 rad), under the
force guard in hybrid_residual.py. Training labels must come from outcomes,
not from imitating the expert (imitating the expert teaches a zero
residual), so collection is weak-spot mining + candidate search:

  1. Run the pure expert (ablation A) on each training seed.
  2. Weak spot = not placed-within-18N, or peak force > 12 N, or any
     grasp-entry |target yaw| > 0.20 rad (the expert's known large-yaw /
     descend weakness; extended tier is yaw +-0.45).
     Non-weak seeds emit zero-label samples at low weight (anti-drift:
     where the expert already works, the residual must stay near zero).
  3. Weak seeds: per arm, rerun the SAME seed with fixed candidate offsets
     on that arm only (other arm zero), score by placed fraction and peak
     force, refine once around the best. Best candidate (if it beats the
     zero candidate by a margin) is the BC label for that arm's grasp/lift
     node-entry features from the expert run; sample weight grows with the
     score improvement.
  4. Weighted BC (ResidualPolicy.fit_bc) -> weights .npz + report .json.

Seed hygiene: training block defaults to 10000 (<100000), disjoint from the
selection block 950000 and the judgment block 970000. Never train on
970000; the 100-paired-seed judgment lives in eval_hybrid.py.

Distributions (--distribution): current = curriculum placement,
extended = clutter_env extended switch (yaw +-0.45 / tilt +-0.15 /
xy +-0.015, skill_cfg.SCENE_TIERS tier), mixed = alternate
extended/current per seed starting with extended, so >=50% of
collected seeds are the expert weak-spot distribution (114号).
Candidate reruns of a seed always use that seed's distribution
(paired comparison); the per-seed distribution is recorded.

Run (sim venv, local machine, from 03_matrix_pharmacy/):
  python scripts/train_hybrid_residual.py --collect-episodes 60 \
      --epochs 200 --seed 10000 --distribution mixed \
      --curriculum 1 --max-steps 9000 \
      --out-dir logs/hybrid/residual_v38
  python scripts/train_hybrid_residual.py --fit-only \
      logs/hybrid/residual_v38/dataset.npz \
      --out-dir logs/hybrid/residual_v38
  python scripts/train_hybrid_residual.py --synthetic-smoke --out-dir /tmp/hy
      # no simulator: synthetic mapping -> fit -> assert val improves
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)

import hybrid_residual as hy  # noqa: E402
from skill_cfg import epr_env_snapshot  # noqa: E402

FORCE_LIMIT_N = 18.0
WEAK_PEAK_N = 12.0
WEAK_YAW_RAD = 0.20
IMPROVE_MARGIN = 0.02


# ------------------------------------------------------------------ scoring
def episode_score(placed_frac, peak_force, steps, max_steps):
    """Candidate score: placed first, force second, speed last. Placed but
    over 18 N is penalized below a clean partial placement on purpose --
    the judgment caliber counts it as failure."""
    score = 2.0 * float(placed_frac)
    score -= 0.5 * max(0.0, peak_force - FORCE_LIMIT_N) / FORCE_LIMIT_N
    score -= 0.1 * min(peak_force, 36.0) / 36.0
    score -= 0.05 * min(steps, max_steps) / float(max_steps)
    return float(score)


def is_weak(success_force, peak_force, entry_yaws):
    return (not success_force or peak_force > WEAK_PEAK_N
            or any(abs(y) > WEAK_YAW_RAD for y in entry_yaws))


def candidate_offsets(rng, n, entry_yaw):
    """Zero + yaw-compensation + random bounded candidates (grasp trio +
    lift dz). All inside RESIDUAL_LIMITS by construction."""
    cands = [np.zeros(5)]
    comp = np.zeros(5)
    comp[2] = float(np.clip(-0.5 * entry_yaw, -hy.RESIDUAL_LIMITS[2],
                            hy.RESIDUAL_LIMITS[2]))
    cands.append(comp)
    for _ in range(max(0, n)):
        c = np.zeros(5)
        c[0] = rng.uniform(-0.02, 0.02)
        c[1] = rng.uniform(-0.02, 0.02)
        c[2] = rng.uniform(-0.15, 0.15)
        c[3] = rng.choice([-0.01, 0.0, 0.01, 0.02])
        cands.append(c)
    return cands


def refine_offsets(rng, best, n):
    out = []
    for _ in range(max(0, n)):
        c = best.copy()
        c[0] += rng.normal(0, 0.005)
        c[1] += rng.normal(0, 0.005)
        c[2] += rng.normal(0, 0.04)
        c[3] += rng.choice([-0.01, 0.0, 0.01])
        out.append(np.clip(c, -hy.RESIDUAL_LIMITS, hy.RESIDUAL_LIMITS))
    return out


def offset_dict(vec):
    return {k: float(vec[i]) for i, k in enumerate(hy.RESIDUAL_NAMES)}


def seed_distribution(index, distribution):
    """Scene distribution for collect seed #index. 'mixed' alternates
    extended/current starting with extended (>=50% extended, 114号);
    'current'/'extended' are constant. Pure, synthetic-testable."""
    if distribution == 'mixed':
        return 'extended' if int(index) % 2 == 0 else 'current'
    if distribution in ('current', 'extended'):
        return distribution
    raise ValueError('unknown distribution %r (want current/extended/mixed)'
                     % (distribution,))


# ------------------------------------------------------------- sim episodes
def run_fixed_episode(env, ClutterExpert, seed, curriculum, fixed_per_arm,
                      max_steps, distribution='current'):
    """One episode: expert + per-arm fixed residual. Captures node-entry
    features per arm (first pregrasp / lift step of each box cycle)."""
    policy = hy.ResidualPolicy(mode='fixed', fixed_residual=fixed_per_arm)
    hybrid = hy.HybridExpert(ClutterExpert(env), policy)
    env.reset(seed=seed, curriculum=curriculum,
              distribution=distribution)
    hybrid.reset()
    entry_feats = {s: [] for s in hy.SIDES}   # (node, feat, yaw)
    prev_phase = {s: None for s in hy.SIDES}
    peak = {s: 0.0 for s in hy.SIDES}
    info = {}
    steps = 0
    while not env.done and steps < max_steps:
        for side in hy.SIDES:
            arm = hybrid.expert.arms[side]
            phase = arm.phase
            node = hy.NODE_OF_PHASE.get(phase)
            if node in ('grasp', 'lift') and prev_phase[side] != phase:
                state = hy.expert_arm_state(env, arm)
                entry_feats[side].append(
                    (node, hy.featurize(state, phase),
                     float(state.get('target_yaw', 0.0))))
            prev_phase[side] = phase
        action = np.clip(np.asarray(hybrid.act(env), dtype=float), -1, 1)
        _obs, _r, _done, info = env.step(action)
        steps += 1
        for side in hy.SIDES:
            try:
                peak[side] = max(peak[side],
                                 float(env.forces[side].max()))
            except Exception:
                pass
        if hybrid.expert.phase == 'done' and (
                hybrid.expert.failed or hybrid.expert.t_phase > 25):
            break
    active = list(getattr(env, 'active', []) or [])
    placed = list(info.get('placed') or [])
    peak_all = max(peak.values()) if peak else 0.0
    return {
        'success': bool(info.get('success')),
        'success_force': bool(info.get('success'))
        and peak_all <= FORCE_LIMIT_N,
        'placed_frac': len(placed) / max(1, len(active)),
        'peak_force': peak_all,
        'peak_by_arm': peak,
        'steps': steps,
        'entry_feats': entry_feats,
        'score': episode_score(len(placed) / max(1, len(active)),
                               peak_all, steps, max_steps),
    }


def collect(args):
    from clutter_env import ClutterEnv          # lazy: sim only here
    from clutter_expert import ClutterExpert
    env = ClutterEnv(seed=args.seed_base, curriculum=args.curriculum,
                     use_perception=not args.no_perception,
                     perception_every=args.perception_every,
                     max_steps=args.max_steps)
    rng = np.random.default_rng(args.seed_base ^ 0x5EED)
    feats, targets, weights, records = [], [], [], []
    zero_fixed = {s: {} for s in hy.SIDES}
    try:
        for i in range(args.seeds):
            seed = args.seed_base + i
            dist = seed_distribution(i, args.distribution)
            t0 = time.time()
            base = run_fixed_episode(env, ClutterExpert, seed,
                                     args.curriculum, zero_fixed,
                                     args.max_steps, distribution=dist)
            yaws = [y for s in hy.SIDES
                    for (node, _f, y) in base['entry_feats'][s]
                    if node == 'grasp']
            weak = is_weak(base['success_force'], base['peak_force'], yaws)
            rec = {'seed': seed, 'distribution': dist,
                   'weak': bool(weak),
                   'expert_score': round(base['score'], 4),
                   'expert_peak': round(base['peak_force'], 2),
                   'expert_success_force': base['success_force'],
                   'max_abs_yaw': round(max([abs(y) for y in yaws],
                                            default=0.0), 3),
                   'arms': {}}
            for side in hy.SIDES:
                entries = base['entry_feats'][side][:6]
                if not entries:
                    continue
                if not weak:
                    label, weight = np.zeros(5), 0.3
                    rec['arms'][side] = {'label': 'zero(non-weak)'}
                else:
                    entry_yaw = float(np.mean(
                        [y for (node, _f, y) in entries if node == 'grasp']
                        or [0.0]))
                    scored = [(base['score'], np.zeros(5))]
                    cands = candidate_offsets(rng, args.candidates,
                                              entry_yaw)[1:]
                    for cand in cands:
                        fixed = {s: (offset_dict(cand) if s == side else {})
                                 for s in hy.SIDES}
                        r = run_fixed_episode(env, ClutterExpert, seed,
                                              args.curriculum, fixed,
                                              args.max_steps,
                                              distribution=dist)
                        scored.append((r['score'], cand))
                    scored.sort(key=lambda t: -t[0])
                    for cand in refine_offsets(rng, scored[0][1],
                                               args.refine):
                        fixed = {s: (offset_dict(cand) if s == side else {})
                                 for s in hy.SIDES}
                        r = run_fixed_episode(env, ClutterExpert, seed,
                                              args.curriculum, fixed,
                                              args.max_steps,
                                              distribution=dist)
                        scored.append((r['score'], cand))
                    scored.sort(key=lambda t: -t[0])
                    best_score, best = scored[0]
                    improve = best_score - base['score']
                    if improve > IMPROVE_MARGIN:
                        label = best
                        weight = 1.0 + 4.0 * min(improve, 1.0)
                    else:
                        label, weight = np.zeros(5), 0.5
                    rec['arms'][side] = {
                        'best_score': round(best_score, 4),
                        'improve': round(improve, 4),
                        'label': [round(float(x), 4) for x in label],
                        'weight': round(weight, 3),
                        'candidates_tried': len(scored)}
                for _node, feat, _y in entries:
                    feats.append(feat)
                    targets.append(label)
                    weights.append(weight)
            records.append(rec)
            print('[collect] seed=%d dist=%s weak=%s expert_score=%.3f '
                  'peak=%.1f samples=%d %.0fs' % (
                      seed, dist, weak, base['score'],
                      base['peak_force'], len(feats),
                      time.time() - t0), flush=True)
            save_dataset(args, feats, targets, weights, records)
            summary = {
                'distribution': args.distribution,
                'extended_seeds': sum(
                    1 for r in records
                    if r.get('distribution') == 'extended'),
                'collected_seeds': len(records),
                'weak_seeds': sum(r['weak'] for r in records),
                'samples': len(feats),
                'nonzero_labels': int(np.sum(
                    np.any(np.asarray(targets) != 0, axis=1))) if targets else 0,
                'expert_force_fail_seeds': sum(
                    not r['expert_success_force'] for r in records),
                'seed_base': args.seed_base,
                'curriculum': args.curriculum,
                'epr_env': epr_env_snapshot()}
            with open(os.path.join(args.out_dir, 'collect_summary.json'),
                      'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
    finally:
        try:
            env.close()
        except Exception:
            pass
    return feats, targets, weights, records


def save_dataset(args, feats, targets, weights, records):
    os.makedirs(args.out_dir, exist_ok=True)
    meta = {'seed_base': args.seed_base, 'curriculum': args.curriculum,
            'distribution': getattr(args, 'distribution', 'current'),
            'perception': not args.no_perception,
            'candidates': args.candidates, 'refine': args.refine,
            'records': records}
    np.savez(os.path.join(args.out_dir, 'dataset.npz'),
             feats=np.asarray(feats, dtype=float),
             targets=np.asarray(targets, dtype=float),
             weights=np.asarray(weights, dtype=float),
             meta=np.array([json.dumps(meta, ensure_ascii=False)]))


def fit(feats, targets, weights, out_dir, epochs, seed=0):
    feats = np.asarray(feats, dtype=float)
    targets = np.asarray(targets, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if len(feats) < 10:
        raise SystemExit('too few samples to fit: %d' % len(feats))
    pol = hy.ResidualPolicy(seed=seed)
    losses = pol.fit_bc(feats, targets, epochs=epochs, weights=weights,
                        seed=seed)
    os.makedirs(out_dir, exist_ok=True)
    wpath = os.path.join(out_dir, 'residual.npz')
    pol.save(wpath)
    report = {'weights': wpath, 'samples': int(len(feats)),
              'nonzero_labels': int(np.sum(np.any(targets != 0, axis=1))),
              'label_abs_mean': [round(float(x), 5)
                                 for x in np.abs(targets).mean(axis=0)],
              'train_loss_first': losses[0], 'train_loss_last': losses[-1],
              'val_loss_first': pol.fit_history['val'][0],
              'val_loss_last': pol.fit_history['val'][-1],
              'n_val': pol.fit_history['n_val'],
              'active_nodes': list(pol.active_nodes),
              'epr_env': epr_env_snapshot(),
              'limits': [float(x) for x in hy.RESIDUAL_LIMITS]}
    with open(os.path.join(out_dir, 'train_report.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def synthetic_smoke(out_dir):
    """No simulator: residual = f(signed yaw, rel_x); fit must learn it."""
    rng = np.random.default_rng(11)
    feats, targets, weights = [], [], []
    for _ in range(600):
        yaw = rng.uniform(-0.45, 0.45)
        rel_x = rng.uniform(-0.06, 0.06)
        st = {'rel_pos': [rel_x, rng.uniform(-0.03, 0.03), 0.1],
              'up_z': 1.0, 'cos_front': float(np.cos(yaw)),
              'target_yaw': yaw, 'peak_force': 1.0, 'forces': [1, 1],
              'grip_frac': 0.0}
        feats.append(hy.featurize(st, 'descend'))
        targets.append([np.clip(-0.3 * rel_x, -0.02, 0.02), 0.0,
                        np.clip(-0.5 * yaw, -0.15, 0.15),
                        0.01 if abs(yaw) > 0.3 else 0.0, 0.0])
        weights.append(2.0 if abs(yaw) > 0.3 else 0.5)
    report = fit(feats, targets, weights, out_dir, epochs=150)
    assert report['val_loss_last'] < report['val_loss_first'] * 0.5, report
    print('[synthetic-smoke] OK val %.5f -> %.5f'
          % (report['val_loss_first'], report['val_loss_last']))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--seeds', '--collect-episodes', dest='seeds',
                    type=int, default=30)
    ap.add_argument('--seed-base', '--seed', dest='seed_base', type=int,
                    default=10000,
                    help='training block (<100000); disjoint from 950000/970000')
    ap.add_argument('--curriculum', type=int, default=1,
                    help='box-count stage (judgment: 1 = 4 boxes)')
    ap.add_argument('--distribution',
                    choices=['current', 'extended', 'mixed'],
                    default='current',
                    help='collect scene distribution; mixed alternates '
                         'extended/current per seed (>=50%% extended, '
                         '114号); default current = pre-v38 collect')
    ap.add_argument('--candidates', type=int, default=12)
    ap.add_argument('--refine', type=int, default=6)
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--max-steps', type=int, default=1600)
    ap.add_argument('--perception-every', type=int, default=5)
    ap.add_argument('--no-perception', action='store_true')
    ap.add_argument('--collect-only', action='store_true')
    ap.add_argument('--fit-only', type=str, default='',
                    help='dataset.npz from a previous collect')
    ap.add_argument('--synthetic-smoke', action='store_true')
    args = ap.parse_args()
    if args.synthetic_smoke:
        synthetic_smoke(args.out_dir)
        return 0
    if 950000 <= args.seed_base < 980000:
        ap.error('seed-base inside selection/judgment blocks; use <100000')
    if args.fit_only:
        z = np.load(args.fit_only)
        fit(z['feats'], z['targets'], z['weights'], args.out_dir,
            args.epochs)
        return 0
    feats, targets, weights, _records = collect(args)
    if not args.collect_only:
        fit(feats, targets, weights, args.out_dir, args.epochs)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
