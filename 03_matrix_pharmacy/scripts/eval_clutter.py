# -*- coding: utf-8 -*-
"""Independent held-out evaluation for the clutter grasping env (board task T-02).

Why this file exists: training runs only log a handful of eval episodes, and those reuse the
same seed stream the training curriculum draws from. This script is deliberately *outside* the
training loop — it builds ClutterEnv exactly the way `train_clutter_rl.py` does, then scores a
policy on a fixed, seeded, held-out grid:

    cells = curriculum 0 / 1 / 2  x  perception on / off      (6 cells by default)
    seeds = seed_base + episode index                          (identical across cells)

so two checkpoints (or expert vs PPO) can be compared tile by tile with binomial confidence
intervals instead of a single number.

What it writes (under --out-dir):
  eval.csv          one row per episode: outcome, failure class, sub-milestones, timings
  eval_summary.json per-cell + overall aggregates with Wilson 95% CIs, plus the run config

It never writes into logs/clutter_rl/run*/ — pass a fresh --out-dir.

Run (motrixsim venv, i.e. Python 3.13 + motrixsim):
  & '<sim venv>\\Scripts\\python.exe' scripts/eval_clutter.py --policy expert `
      --out-dir logs/eval_clutter/expert_<date> --episodes 100
  & '<sim venv>\\Scripts\\python.exe' scripts/eval_clutter.py --policy ppo `
      --ckpt logs/clutter_rl_run23/ckpt_ppo_latest.npz `
      --out-dir logs/eval_clutter/ppo_run23_<date> --episodes 100

Headless by default (--gui opens the MotrixSim window for a spot check). GPU YOLO is used when
the yolo venv is reachable (same fallback chain as training); pass --no-gpu-yolo to force the
CPU onnxruntime path.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import threading
import time
from datetime import datetime

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)

from skill_cfg import FORCE_LIMIT_N, dual_rates, peak_step_hist  # noqa: E402
try:  # lazy simulator imports: summarize/dual logic stays synthetic-testable
    from clutter_env import ClutterEnv, ACT_DIM, OBS_DIM, CRITIC_OBS_DIM
    from clutter_expert import ClutterExpert
except Exception:
    ClutterEnv = ClutterExpert = None
    ACT_DIM = OBS_DIM = CRITIC_OBS_DIM = None

CELLS = [('c0_perc', 0, True), ('c0_noperc', 0, False),
         ('c1_perc', 1, True), ('c1_noperc', 1, False),
         ('c2_perc', 2, True), ('c2_noperc', 2, False)]

CSV_FIELDS = [
    'cell', 'curriculum', 'perception', 'episode', 'seed', 'policy',
    # v7 dual caliber: success/success_placed = placed only (legacy column,
    # kept for old comparisons); success_force additionally requires
    # peak_force <= force_limit_n (18 N, the 2027-01-08 line). Report both;
    # the switch decision uses success_force.
    'success', 'success_placed', 'success_force', 'force_ok', 'force_limit_n',
    'fail', 'fail_class',
    'steps', 'wall_s', 'return', 'phi', 'active', 'placed', 'placed_left', 'placed_right',
    'grasp', 'lift', 'orient', 'place', 'drop', 'disturb',
    'peak_force', 'peak_step', 'first_frame_force',
    'frac_grasp', 'frac_lift', 'frac_orient', 'frac_place',
    'ms_step_mean', 'ms_step_p95', 'ms_perc_mean', 'action_jerk', 'milestones',
]


# ---------------------------------------------------------------------- stats helpers
def wilson(k, n, z=1.96):
    """Wilson score interval for a binomial proportion; n=0 -> (0, 0)."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def fail_class(info, peak_force=0.0):
    """One exclusive bucket. Placed-but-over-18N is its own class
    (force_over_18), not 'success': that gap is the dual caliber's point."""
    if info.get('success'):
        return 'force_over_18' if peak_force > FORCE_LIMIT_N else 'success'
    fail = info.get('fail')
    if fail in ('crush', 'fell', 'timeout'):
        return fail
    ms = set(info.get('milestones') or [])
    if 'grasp' not in ms:
        return 'no_grasp'
    if 'place' not in ms:
        return 'grasp_no_place'
    return 'incomplete'


def _milestone(stat_milestones, name):
    return int(name in (stat_milestones or []))


# ---------------------------------------------------------------------- GPU YOLO worker
def start_yolo_gpu(model_path, port=47811, yolo_py=None):
    """Launch the CUDA YOLO worker (yolo venv) and point the env at it via YOLO_GPU_ENDPOINT.

    Mirrors train_clutter_rl.start_yolo_gpu so the eval uses the same perception path; returns
    None (and the env falls back to CPU onnxruntime) whenever anything is missing.
    """
    worker = os.path.join(SCRIPTS, 'yolo_gpu_worker.py')
    if yolo_py is None:
        yolo_py = os.environ.get('YOLO_PY') or r'D:\具身智能项目、\medicine_yolo\.venv\Scripts\python.exe'
    if not (os.path.isfile(yolo_py) and os.path.isfile(worker) and os.path.isfile(model_path)):
        print('[yolo-gpu] yolo venv / worker / model missing -> CPU onnxruntime', flush=True)
        return None
    env = dict(os.environ)
    env['YOLO_MODEL_PATH'] = model_path
    p = subprocess.Popen([yolo_py, worker, str(port)], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                         env=env)
    t0 = time.time()
    ok = False
    while time.time() - t0 < 90.0:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith('READY'):
            ok = True
            print('[yolo-gpu]', line.strip(), flush=True)
            break
    if not ok:
        print('[yolo-gpu] worker failed to start -> CPU onnxruntime', flush=True)
        try:
            p.kill()
        except Exception:
            pass
        return None
    os.environ['YOLO_GPU_ENDPOINT'] = '127.0.0.1:%d' % port

    def _drain(pp):
        try:
            for ln in pp.stdout:
                s = ln.strip()
                if s:
                    print('[yolo-gpu]', s, flush=True)
        except Exception:
            pass

    threading.Thread(target=_drain, args=(p,), daemon=True).start()
    return p


# ---------------------------------------------------------------------- policies
class ExpertPolicy:
    """Scripted expert: the only policy with a non-zero baseline, so it is the sanity cell."""

    name = 'expert'

    def __init__(self, env):
        self.expert = ClutterExpert(env)

    def reset(self, env):
        self.expert.reset()

    def act(self, env, obs, rng):
        return self.expert.act(env)

    def finished(self, env):
        # the expert knows when it gave up; let a finished placement drain its hold window
        return self.expert.phase == 'done' and (self.expert.failed or self.expert.t_phase > 25)


class PPOPolicy:
    """A saved PPO checkpoint, run deterministically (no sampling noise in the metric)."""

    name = 'ppo'

    def __init__(self, ckpt, hidden=128, seed=0, lr=1.5e-4, gamma=0.997, lam=0.95,
                 log_std_init=-0.9):
        from ppo_numpy import PPOAgent
        self.agent = PPOAgent(OBS_DIM, ACT_DIM, hidden=hidden, lr=lr, gamma=gamma, lam=lam,
                              log_std_init=log_std_init, seed=seed, critic_obs_dim=CRITIC_OBS_DIM)
        self.agent.load(ckpt)

    def reset(self, env):
        return None

    def act(self, env, obs, rng):
        a, _, _ = self.agent.act(obs, deterministic=True, rng=rng, critic_obs=env.critic_obs)
        return a

    def finished(self, env):
        return False


# ---------------------------------------------------------------------- one episode
def run_episode(env, policy, seed, curriculum, max_steps, rng):
    t0 = time.time()
    obs, info = env.reset(seed=seed, curriculum=curriculum)
    policy.reset(env)
    step_ms, perc_ms = [], []
    prev_a = None
    jerk, jerk_n = 0.0, 0
    ret = 0.0
    peak_force = 0.0
    peak_step = -1
    first_forces = []
    while not env.done:
        a = np.clip(np.asarray(policy.act(env, obs, rng), dtype=float), -1.0, 1.0)
        if prev_a is not None:
            jerk += float(np.linalg.norm(a - prev_a))
            jerk_n += 1
        prev_a = a.copy()
        ts = time.perf_counter()
        obs, r, done, info = env.step(a)
        dt = (time.perf_counter() - ts) * 1000.0
        step_ms.append(dt)
        # a step that ran the YOLO/perception pass is the one tagged with this step number
        if getattr(env, 'last_perc_step', -1) == getattr(env, 'steps', -1):
            perc_ms.append(dt)
        ret += float(r)
        try:
            f_now = max(float(env.forces['right'].max()),
                        float(env.forces['left'].max()))
        except Exception:
            f_now = 0.0
        if len(first_forces) < 10:
            first_forces.append(round(f_now, 2))
        if f_now > peak_force:
            peak_force, peak_step = f_now, len(step_ms) - 1
        if info.get('steps', 0) >= max_steps:
            break
        if policy.finished(env):
            break

    active = list(getattr(env, 'active', []) or [])
    placed = list(info.get('placed') or [])
    placed_by = info.get('placed_by') or {}
    n_active = max(1, len(active))
    ms = info.get('milestones') or []
    row = {
        'cell': '', 'curriculum': curriculum, 'perception': int(env.use_perception),
        'episode': 0, 'seed': seed, 'policy': policy.name,
        'success': int(bool(info.get('success'))),
        'success_placed': int(bool(info.get('success'))),
        'success_force': int(bool(info.get('success'))
                             and peak_force <= FORCE_LIMIT_N),
        'force_ok': int(peak_force <= FORCE_LIMIT_N),
        'force_limit_n': FORCE_LIMIT_N,
        'fail': info.get('fail') or ('force_over_18'
                                     if info.get('success')
                                     and peak_force > FORCE_LIMIT_N else ''),
        'fail_class': fail_class(info, peak_force),
        'steps': int(info.get('steps') or len(step_ms)),
        'wall_s': round(time.time() - t0, 2),
        'return': round(ret, 2),
        'phi': round(float(info.get('phi') or 0.0), 4),
        'active': len(active), 'placed': len(placed),
        'placed_left': int(bool(placed_by.get('left'))),
        'placed_right': int(bool(placed_by.get('right'))),
        'grasp': _milestone(ms, 'grasp'), 'lift': _milestone(ms, 'lift'),
        'orient': _milestone(ms, 'orient'), 'place': _milestone(ms, 'place'),
        'drop': _milestone(ms, 'drop'), 'disturb': _milestone(ms, 'disturb'),
        'peak_force': round(peak_force, 2),
        'peak_step': peak_step,
        'first_frame_force': first_forces[0] if first_forces else 0.0,
        'first_forces': first_forces,
        'frac_grasp': round(_milestone(ms, 'grasp'), 3),
        'frac_lift': round(_milestone(ms, 'lift'), 3),
        'frac_orient': round(_milestone(ms, 'orient'), 3),
        'frac_place': round(len(placed) / n_active, 3),
        'ms_step_mean': round(float(np.mean(step_ms)), 1) if step_ms else 0.0,
        'ms_step_p95': round(float(np.percentile(step_ms, 95)), 1) if step_ms else 0.0,
        'ms_perc_mean': round(float(np.mean(perc_ms)), 1) if perc_ms else 0.0,
        'action_jerk': round(jerk / jerk_n, 5) if jerk_n else 0.0,
        'milestones': '|'.join(sorted(ms)),
    }
    return row


# ---------------------------------------------------------------------- aggregates

def summarize(rows, group_keys):
    groups = {}
    for r in rows:
        k = tuple(r[g] for g in group_keys)
        groups.setdefault(k, []).append(r)
    out = []
    for k, g in sorted(groups.items(), key=lambda kv: str(kv[0])):
        n = len(g)
        succ = sum(r['success'] for r in g)
        lo, hi = wilson(succ, n)
        classes = {}
        for r in g:
            classes[r['fail_class']] = classes.get(r['fail_class'], 0) + 1
        entry = {g_: k[i] for i, g_ in enumerate(group_keys)}
        dual = dual_rates([{'placed_success': bool(r.get(
                                'success_placed', r['success'])),
                            'force_success': bool(r.get(
                                'success_force', r['success'])),
                            'peak_force': r['peak_force'],
                            'peak_step': r.get('peak_step', -1)} for r in g])
        succ_f = int(round(dual['force_success_rate'] * n)) if n else 0
        lo_f, hi_f = wilson(succ_f, n)
        entry.update({
            'episodes': n,
            'success_n': succ,
            'success_rate': round(succ / n, 4) if n else 0.0,
            'placed_success_rate': dual['placed_success_rate'],
            'force_success_rate': dual['force_success_rate'],
            'force_success_n': succ_f,
            'force_ci95_low': round(lo_f, 4), 'force_ci95_high': round(hi_f, 4),
            'placed_but_force_fail': dual['placed_but_force_fail'],
            'force_over_limit_rate': dual['force_over_limit_rate'],
            'force_limit_n': FORCE_LIMIT_N,
            'peak_step_hist': peak_step_hist(g),
            'first_frame_force_max': round(float(max(
                (r.get('first_frame_force', 0.0) for r in g), default=0.0)), 2),
            'ci95_low': round(lo, 4), 'ci95_high': round(hi, 4),
            'grasp_rate': round(sum(r['grasp'] for r in g) / n, 4) if n else 0.0,
            'lift_rate': round(sum(r['lift'] for r in g) / n, 4) if n else 0.0,
            'orient_rate': round(sum(r['orient'] for r in g) / n, 4) if n else 0.0,
            'place_rate': round(sum(r['place'] for r in g) / n, 4) if n else 0.0,
            'drop_rate': round(sum(r['drop'] for r in g) / n, 4) if n else 0.0,
            'disturb_rate': round(sum(r['disturb'] for r in g) / n, 4) if n else 0.0,
            'placed_frac_mean': round(float(np.mean([r['frac_place'] for r in g])), 4),
            'steps_mean': round(float(np.mean([r['steps'] for r in g])), 1),
            'return_mean': round(float(np.mean([r['return'] for r in g])), 2),
            'phi_mean': round(float(np.mean([r['phi'] for r in g])), 4),
            'peak_force_p95': round(float(np.percentile([r['peak_force'] for r in g], 95)), 2),
            'ms_step_mean': round(float(np.mean([r['ms_step_mean'] for r in g])), 1),
            'ms_step_p95_mean': round(float(np.mean([r['ms_step_p95'] for r in g])), 1),
            'ms_perc_mean': round(float(np.mean([r['ms_perc_mean'] for r in g])), 1),
            'action_jerk_mean': round(float(np.mean([r['action_jerk'] for r in g])), 5),
            'fail_classes': dict(sorted(classes.items())),
            'wall_s_total': round(sum(r['wall_s'] for r in g), 1),
        })
        out.append(entry)
    return out


def print_table(summary, group_keys):
    cols = ['cell', 'curriculum', 'perception', 'episodes',
            'placed_success_rate', 'force_success_rate', 'ci95_low',
            'ci95_high', 'grasp_rate', 'lift_rate', 'place_rate', 'steps_mean']
    cols = [c for c in cols if c in summary[0]] if summary else []
    if not cols:
        return
    widths = {c: max(len(c), *(len(_fmt(r.get(c))) for r in summary)) for c in cols}
    print('  '.join(c.ljust(widths[c]) for c in cols), flush=True)
    for r in summary:
        print('  '.join(_fmt(r.get(c)).ljust(widths[c]) for c in cols), flush=True)
    print('', flush=True)
    for r in summary:
        key = '/'.join(str(r.get(g)) for g in group_keys)
        print('  %-22s fail_classes=%s  placed=%.2f  force_p95=%.1f  '
              'peak_step=%s firstF_max=%.1f jerk=%.3f' % (
                  key, r['fail_classes'], r['placed_frac_mean'],
                  r['peak_force_p95'], r['peak_step_hist'],
                  r['first_frame_force_max'], r['action_jerk_mean']),
              flush=True)


def _fmt(v):
    if isinstance(v, float):
        return ('%.4f' % v).rstrip('0').rstrip('.')
    return str(v)


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Held-out evaluation for the clutter grasp env (T-02).')
    ap.add_argument('--out-dir', type=str, required=True, help='fresh directory for eval.csv/json')
    ap.add_argument('--policy', choices=['expert', 'ppo'], default='expert')
    ap.add_argument('--ckpt', type=str, default='', help='PPO checkpoint (.npz) when --policy ppo')
    ap.add_argument('--episodes', type=int, default=100, help='episodes per cell')
    ap.add_argument('--cells', type=str, default='',
                    help='comma list, e.g. c0_perc,c2_noperc (default: all six)')
    ap.add_argument('--max-steps', type=int, default=1600)
    ap.add_argument('--perception-every', type=int, default=6)
    ap.add_argument('--seed-base', type=int, default=950000,
                    help='held-out seed block start; identical across cells (950000 avoids '
                         'training-time eval seeds 90000/90001 used by train_clutter_rl.py)')
    ap.add_argument('--hidden', type=int, default=256, help='PPO hidden width (must match --ckpt; pre-round-3 ckpts use 128)')
    ap.add_argument('--gui', action='store_true', help='open the MotrixSim window (1 episode/cell)')
    ap.add_argument('--no-force-shield', action='store_true',
                    help='disable the round-2 force shield (report shielded/unshielded separately)')
    ap.add_argument('--no-gpu-yolo', action='store_true')
    ap.add_argument('--yolo-port', type=int, default=47811)
    ap.add_argument('--yolo-python', type=str, default='', help='path to the yolo venv python')
    args = ap.parse_args()

    cells = CELLS
    if args.cells:
        want = {c.strip() for c in args.cells.split(',') if c.strip()}
        cells = [c for c in CELLS if c[0] in want]
        missing = want - {c[0] for c in cells}
        if missing:
            ap.error('unknown cell(s): %s (known: %s)' % (','.join(sorted(missing)),
                                                          ','.join(c[0] for c in CELLS)))
    if args.policy == 'ppo' and not (args.ckpt and os.path.isfile(args.ckpt)):
        ap.error('--policy ppo needs --ckpt pointing at an existing .npz')

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'eval.csv')
    json_path = os.path.join(out_dir, 'eval_summary.json')
    print('[eval] out_dir =', out_dir, flush=True)

    gpu_worker = None
    if any(c[2] for c in cells) and not args.no_gpu_yolo:
        model = os.path.join(PROJ, 'models', 'yolo', 'med4_det.torchscript')
        gpu_worker = start_yolo_gpu(model, args.yolo_port, args.yolo_python or None)

    rows = []
    run_info = []
    exc = None
    env = None
    try:
        for cell, curriculum, use_perc in cells:
            # one env per cell: perception on/off changes the model construction, not the task
            env = ClutterEnv(seed=args.seed_base, curriculum=curriculum, use_perception=use_perc,
                             perception_every=args.perception_every, max_steps=args.max_steps,
                             render_gui=args.gui, force_shield=not args.no_force_shield)
            policy = ExpertPolicy(env) if args.policy == 'expert' else PPOPolicy(
                args.ckpt, hidden=args.hidden, seed=0)
            n_eps = 1 if args.gui else args.episodes
            t_cell = time.time()
            ok = 0
            for ep in range(n_eps):
                seed = args.seed_base + ep
                rng = np.random.default_rng(seed * 7919 + 13)
                row = run_episode(env, policy, seed, curriculum, args.max_steps, rng)
                row['cell'] = cell
                row['episode'] = ep
                rows.append(row)
                ok += row['success']
                print('[%s] ep %d/%d seed=%d placed_ok=%d force_ok=%d '
                      'peakF=%.1f peak_step=%d fail=%s steps=%d '
                      'placed=%d/%d %.1fs' % (
                          cell, ep + 1, n_eps, seed, row['success_placed'],
                          row['success_force'], row['peak_force'],
                          row['peak_step'], row['fail'] or row['fail_class'],
                          row['steps'], row['placed'], row['active'],
                          row['wall_s']), flush=True)
            run_info.append({'cell': cell, 'curriculum': curriculum, 'perception': use_perc,
                             'episodes': n_eps, 'success': ok,
                             'wall_s': round(time.time() - t_cell, 1)})
            env.close()
            env = None
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:   # incremental save
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction='ignore')
                w.writeheader()
                w.writerows(rows)
    except KeyboardInterrupt:
        exc = 'KeyboardInterrupt'
        print('[eval] interrupted — partial rows kept', flush=True)
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        if gpu_worker is not None:
            try:
                gpu_worker.kill()
            except Exception:
                pass
        if rows:
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction='ignore')
                w.writeheader()
                w.writerows(rows)

    if not rows:
        print('[eval] no episodes completed', flush=True)
        return 1

    by_cell = summarize(rows, ['cell', 'curriculum', 'perception'])
    overall = summarize(rows, ['policy'])[0]
    summary = {
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'policy': args.policy,
        'ckpt': args.ckpt,
        'episodes_per_cell': args.episodes,
        'seed_base': args.seed_base,
        'max_steps': args.max_steps,
        'perception_every': args.perception_every,
        'gpu_yolo': gpu_worker is not None,
        'interrupted': exc,
        'cells': by_cell,
        'overall': overall,
        'runs': run_info,
    }
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print('\n=== per cell ===', flush=True)
    print_table(by_cell, ['cell', 'curriculum', 'perception'])
    print('=== overall ===', flush=True)
    print('episodes=%d placed_success=%.2f%% (95%% CI %.2f-%.2f%%) '
          'force_success(<=%.0fN)=%.2f%% (95%% CI %.2f-%.2f%%) '
          'placed_but_force_fail=%d grasp=%.1f%% lift=%.1f%% '
          'place=%.1f%% steps=%.0f' % (
              overall['episodes'], 100 * overall['placed_success_rate'],
              100 * overall['ci95_low'], 100 * overall['ci95_high'],
              FORCE_LIMIT_N, 100 * overall['force_success_rate'],
              100 * overall['force_ci95_low'], 100 * overall['force_ci95_high'],
              overall['placed_but_force_fail'],
              100 * overall['grasp_rate'], 100 * overall['lift_rate'],
              100 * overall['place_rate'], overall['steps_mean']), flush=True)
    print('peak_step_hist=%s first_frame_force_max=%.1f' % (
        overall['peak_step_hist'], overall['first_frame_force_max']),
        flush=True)
    print('fail classes: %s' % overall['fail_classes'], flush=True)
    print('[eval] wrote %s and %s' % (csv_path, json_path), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
