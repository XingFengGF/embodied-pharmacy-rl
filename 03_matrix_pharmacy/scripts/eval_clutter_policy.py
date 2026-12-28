"""Standalone held-out evaluation for clutter grasping policies (T-02).

Does NOT touch training code. Loads a checkpoint saved by PPOAgent.save() (PPO or BC warm start),
runs a fixed held-out seed set grouped by curriculum (deterministic policy), and writes:

  <out-dir>/eval_episodes.csv   one row per episode (all metrics below)
  <out-dir>/eval_summary.csv    overall + per-curriculum aggregates (success + Wilson 95% CI, ...)
  <out-dir>/eval_summary.json   structured summary + metadata (ckpt sha256, seeds, args)

Per-episode metrics:
  success, fail / fail_stage, steps, sim_time_s (steps / 50 Hz), wall_time_s,
  return, phi, placed_count / n_objects / place_frac, milestones (grasp/lift/orient/place/drop/disturb),
  force_max / force_mean / overforce_frac, action smoothness (mean / p95 / max of ||a_t - a_{t-1}||),
  control step latency (ms mean / p95), perception-step latency vs non-perception-step latency.

Held-out seeds are fixed and disjoint from training seeds (BC 1000+, DAgger 5000+, PPO 20000+,
in-training eval 90000+): seed = seed_base + curriculum * 1000 + i, seed_base = 950000 by default.

Run (motrixsim venv):
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts/eval_clutter_policy.py ^
      --ckpt logs/clutter_rl_run23/ckpt_ppo_latest.npz --episodes 100
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from datetime import datetime

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)

from clutter_env import ClutterEnv, ACT_DIM, OBS_DIM, CRITIC_OBS_DIM  # noqa: E402
from ppo_numpy import PPOAgent  # noqa: E402

CONTROL_HZ = 50.0  # CTRL_SUBSTEPS=5 physics steps at dt=0.004 s -> 50 Hz control

EPISODE_COLUMNS = [
    'idx', 'label', 'perception', 'curriculum', 'seed', 'success', 'fail', 'fail_stage',
    'steps', 'sim_time_s', 'wall_time_s', 'reset_s', 'return', 'phi',
    'placed_count', 'n_objects', 'place_frac', 'grasp', 'lift', 'orient', 'place', 'drop', 'disturb',
    'force_max', 'force_mean', 'overforce_frac',
    'act_smooth_mean', 'act_smooth_p95', 'act_smooth_max',
    'step_ms_mean', 'step_ms_p95', 'perc_step_ms_mean', 'nonperc_step_ms_mean', 'n_perc_steps',
]


# ---------------------------------------------------------------------- helpers
def _wilson(k, n, z=1.96):
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def _infer_hidden(ckpt):
    z = np.load(ckpt)
    if 'a_W0' in z.files:
        return int(z['a_W0'].shape[1])
    raise ValueError('cannot infer hidden size from %s' % ckpt)


def _sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------- one episode
def eval_episode(env, agent, seed, curriculum, max_steps):
    """Run one deterministic policy episode and return a metrics dict."""
    env.max_steps = int(max_steps)
    t_reset = time.perf_counter()
    obs, info = env.reset(seed=int(seed), curriculum=int(curriculum))
    reset_s = time.perf_counter() - t_reset

    prev_action = None
    actions = []
    rewards = []
    step_ms = []
    perc_step_ms = []
    nonperc_step_ms = []
    force_max = 0.0
    force_steps = []
    overforce_steps = 0
    prev_perc = env.last_perc_step
    f_safe = min(float(env.F_safe['box']), float(env.F_safe['bottle']))

    wall0 = time.perf_counter()
    while not env.done:
        t0 = time.perf_counter()
        a, _, _ = agent.act(obs, deterministic=True, critic_obs=env.critic_obs)
        a_exec = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
        obs, r, done, info = env.step(a_exec)
        dt = time.perf_counter() - t0

        actions.append(a_exec)
        rewards.append(float(r))
        fmax = float(max(env.forces['right'].max(), env.forces['left'].max()))
        force_max = max(force_max, fmax)
        force_steps.append(fmax)
        if fmax > f_safe:
            overforce_steps += 1
        ms_dt = dt * 1000.0
        step_ms.append(ms_dt)
        if env.last_perc_step != prev_perc:
            perc_step_ms.append(ms_dt)
            prev_perc = env.last_perc_step
        else:
            nonperc_step_ms.append(ms_dt)
        if int(info.get('steps', 0)) >= max_steps:
            break
    wall = time.perf_counter() - wall0

    steps = int(info.get('steps', len(rewards)))
    ms = set(info.get('milestones') or [])
    placed = info.get('placed') or []
    n_objects = len(env.active)
    success = bool(info.get('success'))
    fail = info.get('fail')

    if success:
        fail_stage = 'success'
    elif fail:
        fail_stage = str(fail)
    else:
        fail_stage = 'other'
    if fail_stage == 'timeout':
        if 'grasp' not in ms:
            fail_stage = 'timeout_no_grasp'
        elif 'lift' not in ms:
            fail_stage = 'timeout_grasp_no_lift'
        elif 'place' not in ms:
            fail_stage = 'timeout_no_place'
        else:
            fail_stage = 'timeout_partial_place'

    if len(actions) >= 2:
        A = np.asarray(actions, dtype=float)
        d = np.linalg.norm(np.diff(A, axis=0), axis=1)
        smooth_mean = float(d.mean())
        smooth_p95 = float(np.percentile(d, 95))
        smooth_max = float(d.max())
    else:
        smooth_mean = smooth_p95 = smooth_max = 0.0

    return {
        'curriculum': int(curriculum),
        'seed': int(seed),
        'success': success,
        'fail': fail,
        'fail_stage': fail_stage,
        'steps': steps,
        'sim_time_s': round(steps / CONTROL_HZ, 2),
        'wall_time_s': round(wall + reset_s, 2),
        'reset_s': round(reset_s, 2),
        'return': round(float(np.sum(rewards)), 2),
        'phi': round(float(info.get('phi', 0.0)), 4),
        'placed_count': len(placed),
        'n_objects': n_objects,
        'place_frac': round(len(placed) / max(1, n_objects), 3),
        'grasp': 'grasp' in ms,
        'lift': 'lift' in ms,
        'orient': 'orient' in ms,
        'place': 'place' in ms,
        'drop': 'drop' in ms,
        'disturb': 'disturb' in ms,
        'force_max': round(force_max, 2),
        'force_mean': round(float(np.mean(force_steps)), 2) if force_steps else 0.0,
        'overforce_frac': round(overforce_steps / max(1, len(rewards)), 4),
        'act_smooth_mean': round(smooth_mean, 4),
        'act_smooth_p95': round(smooth_p95, 4),
        'act_smooth_max': round(smooth_max, 4),
        'step_ms_mean': round(float(np.mean(step_ms)), 2) if step_ms else 0.0,
        'step_ms_p95': round(float(np.percentile(step_ms, 95)), 2) if step_ms else 0.0,
        'perc_step_ms_mean': round(float(np.mean(perc_step_ms)), 2) if perc_step_ms else 0.0,
        'nonperc_step_ms_mean': round(float(np.mean(nonperc_step_ms)), 2) if nonperc_step_ms else 0.0,
        'n_perc_steps': len(perc_step_ms),
    }


# ---------------------------------------------------------------------- worker pool
def _worker_main(conn, env_kwargs, ckpt, hidden):
    env = None
    try:
        agent = PPOAgent(OBS_DIM, ACT_DIM, hidden=int(hidden), critic_obs_dim=CRITIC_OBS_DIM)
        agent.load(ckpt)
        env = ClutterEnv(**env_kwargs)
        conn.send(('ready',))
        while True:
            cmd = conn.recv()
            if cmd is None or cmd[0] == 'close':
                break
            if cmd[0] == 'eval':
                _, seed, curriculum, max_steps = cmd
                res = eval_episode(env, agent, seed, curriculum, max_steps)
                conn.send(('result', res))
    except Exception:
        import traceback
        try:
            conn.send(('error', traceback.format_exc()))
        except Exception:
            pass
    finally:
        try:
            if env is not None:
                env.close()
        except Exception:
            pass


def _start_pool(n_workers, env_kwargs, ckpt, hidden):
    """Spawn headless eval workers one after another (scene loading must not overlap)."""
    ctx = mp.get_context('spawn')
    pool = []
    for k in range(int(n_workers)):
        parent, child = ctx.Pipe()
        p = ctx.Process(target=_worker_main, args=(child, env_kwargs, ckpt, hidden), daemon=True)
        p.start()
        msg = parent.recv() if parent.poll(180.0) else None
        if not msg or msg[0] != 'ready':
            print('[eval] worker %d failed to start: %r' % (k + 1, msg), flush=True)
            try:
                p.kill()
            except Exception:
                pass
            break
        pool.append({'proc': p, 'conn': parent, 'busy': False})
        print('[eval] worker %d/%d ready' % (k + 1, n_workers), flush=True)
    return pool


def _stop_pool(pool):
    for w in pool or []:
        try:
            w['conn'].send(('close',))
        except Exception:
            pass
    for w in pool or []:
        try:
            w['proc'].join(timeout=5.0)
            if w['proc'].is_alive():
                w['proc'].kill()
        except Exception:
            pass


def _run_tasks(pool, tasks, on_result=None):
    """Dispatch (seed, curriculum, max_steps) tasks across the pool, collect all results."""
    pending = list(tasks)
    results = []
    active = 0
    while pending or active:
        for w in pool:
            if not w['busy'] and pending:
                seed, cur, ms = pending.pop(0)
                w['conn'].send(('eval', seed, cur, ms))
                w['busy'] = True
                active += 1
        if active <= 0:
            continue
        busy = [w['conn'] for w in pool if w['busy']]
        ready = mp.connection.wait(busy, timeout=120.0)
        if not ready:
            for w in pool:
                if w['busy'] and not w['proc'].is_alive():
                    raise RuntimeError('eval worker died (exitcode=%s)' % w['proc'].exitcode)
            continue
        for w in pool:
            if w['busy'] and w['conn'] in ready:
                try:
                    msg = w['conn'].recv()
                except EOFError as exc:
                    raise RuntimeError('eval worker closed the pipe') from exc
                w['busy'] = False
                active -= 1
                if msg[0] == 'error':
                    raise RuntimeError(msg[1])
                res = msg[1]
                results.append(res)
                if on_result is not None:
                    on_result(res)
    return results


# ---------------------------------------------------------------------- aggregation
def _rate(rows, key):
    return round(sum(1 for r in rows if r[key]) / max(1, len(rows)), 4)


def _agg(rows):
    n = len(rows)
    k = sum(1 for r in rows if r['success'])
    lo, hi = _wilson(k, n)
    fails = {}
    for r in rows:
        fails[r['fail_stage']] = fails.get(r['fail_stage'], 0) + 1
    succ_steps = [r['steps'] for r in rows if r['success']]
    return {
        'n': n,
        'success': k,
        'success_rate': round(k / n, 4) if n else 0.0,
        'ci95_low': round(lo, 4),
        'ci95_high': round(hi, 4),
        'mean_steps': round(float(np.mean([r['steps'] for r in rows])), 1) if n else 0.0,
        'mean_sim_time_s': round(float(np.mean([r['sim_time_s'] for r in rows])), 2) if n else 0.0,
        'mean_steps_success': round(float(np.mean(succ_steps)), 1) if succ_steps else None,
        'mean_wall_time_s': round(float(np.mean([r['wall_time_s'] for r in rows])), 2) if n else 0.0,
        'mean_return': round(float(np.mean([r['return'] for r in rows])), 2) if n else 0.0,
        'mean_phi': round(float(np.mean([r['phi'] for r in rows])), 4) if n else 0.0,
        'grasp_rate': _rate(rows, 'grasp'),
        'lift_rate': _rate(rows, 'lift'),
        'orient_rate': _rate(rows, 'orient'),
        'place_milestone_rate': _rate(rows, 'place'),
        'drop_rate': _rate(rows, 'drop'),
        'disturb_rate': _rate(rows, 'disturb'),
        'mean_placed': round(float(np.mean([r['placed_count'] for r in rows])), 2) if n else 0.0,
        'mean_place_frac': round(float(np.mean([r['place_frac'] for r in rows])), 4) if n else 0.0,
        'full_place_rate': round(sum(1 for r in rows if r['place_frac'] >= 0.999) / max(1, n), 4),
        'force_max_mean': round(float(np.mean([r['force_max'] for r in rows])), 2) if n else 0.0,
        'force_mean_mean': round(float(np.mean([r['force_mean'] for r in rows])), 2) if n else 0.0,
        'overforce_frac_mean': round(float(np.mean([r['overforce_frac'] for r in rows])), 4) if n else 0.0,
        'act_smooth_mean': round(float(np.mean([r['act_smooth_mean'] for r in rows])), 4) if n else 0.0,
        'act_smooth_p95_mean': round(float(np.mean([r['act_smooth_p95'] for r in rows])), 4) if n else 0.0,
        'step_ms_mean': round(float(np.mean([r['step_ms_mean'] for r in rows])), 2) if n else 0.0,
        'step_ms_p95_mean': round(float(np.mean([r['step_ms_p95'] for r in rows])), 2) if n else 0.0,
        'perc_step_ms_mean': round(float(np.mean([r['perc_step_ms_mean'] for r in rows])), 2) if n else 0.0,
        'nonperc_step_ms_mean': round(float(np.mean([r['nonperc_step_ms_mean'] for r in rows])), 2) if n else 0.0,
        'fails': fails,
    }


def _parse_curricula(text):
    return [int(x) for x in str(text).replace(' ', '').split(',') if x != '']


def _parse_max_steps(text, curricula):
    parts = [int(x) for x in str(text).replace(' ', '').split(',') if x != '']
    if len(parts) == 1:
        return {c: parts[0] for c in curricula}
    if len(parts) != 3:
        raise ValueError('--max-steps must be a single int or "c0,c1,c2", got %r' % text)
    return {0: parts[0], 1: parts[1], 2: parts[2]}


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Held-out evaluation for clutter grasping policies (T-02).')
    ap.add_argument('--ckpt', required=True, help='checkpoint .npz saved by PPOAgent.save()')
    ap.add_argument('--out-dir', default='', help='output directory (default logs/evals/eval_<label>_<stamp>)')
    ap.add_argument('--label', default='', help='name recorded in outputs (default ckpt parent dir name)')
    ap.add_argument('--curricula', default='0,1,2', help='comma list of curricula to evaluate')
    ap.add_argument('--episodes', type=int, default=100,
                    help='total episodes, split evenly across --curricula (ignored if --episodes-per-curriculum set)')
    ap.add_argument('--episodes-per-curriculum', type=int, default=0,
                    help='override: fixed number of episodes per curriculum')
    ap.add_argument('--seed-base', type=int, default=950000,
                    help='held-out seed base; seed = seed_base + curriculum*1000 + i')
    ap.add_argument('--max-steps', default='400,1000,1600',
                    help='per-curriculum step cap: single int or "c0,c1,c2" (default 400,1000,1600)')
    ap.add_argument('--perception-every', type=int, default=8)
    ap.add_argument('--no-perception', action='store_true', help='disable RGB-D/YOLO perception (actor gets zeros)')
    ap.add_argument('--workers', type=int, default=4,
                    help='parallel env processes (each ~1.7 GB RAM + ~0.9 GB VRAM with perception)')
    ap.add_argument('--hidden', type=int, default=0, help='policy hidden size (0 = infer from checkpoint)')
    ap.add_argument('--yolo-port', type=int, default=47811)
    ap.add_argument('--no-gpu-yolo', action='store_true', help='use CPU onnxruntime instead of the CUDA worker')
    args = ap.parse_args()

    curricula = _parse_curricula(args.curricula)
    max_steps_map = _parse_max_steps(args.max_steps, curricula)
    if args.episodes_per_curriculum > 0:
        per_c = {c: args.episodes_per_curriculum for c in curricula}
    else:
        base = args.episodes // len(curricula)
        rem = args.episodes % len(curricula)
        per_c = {c: base + (1 if i < rem else 0) for i, c in enumerate(curricula)}

    ckpt = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(PROJ, args.ckpt)
    ckpt = os.path.abspath(ckpt)
    if not os.path.isfile(ckpt):
        raise SystemExit('checkpoint not found: %s' % ckpt)
    hidden = int(args.hidden) if args.hidden > 0 else _infer_hidden(ckpt)
    label = args.label or os.path.basename(os.path.dirname(ckpt))
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.out_dir or os.path.join(PROJ, 'logs', 'evals', 'eval_%s_%s' % (label, stamp))
    os.makedirs(out_dir, exist_ok=True)

    use_perception = not args.no_perception
    tasks = []
    for c in curricula:
        for i in range(per_c[c]):
            tasks.append((args.seed_base + c * 1000 + i, c, max_steps_map[c]))

    print('[eval] ckpt=%s' % ckpt, flush=True)
    print('[eval] label=%s hidden=%d perception=%s perception_every=%d workers=%d' % (
        label, hidden, use_perception, args.perception_every, args.workers), flush=True)
    print('[eval] tasks: %s  seeds: %s' % (
        {c: per_c[c] for c in curricula},
        {c: (args.seed_base + c * 1000, args.seed_base + c * 1000 + per_c[c] - 1) for c in curricula}), flush=True)
    print('[eval] out_dir=%s' % out_dir, flush=True)

    gpu_worker = None
    if use_perception and not args.no_gpu_yolo:
        from train_clutter_rl import start_yolo_gpu
        gpu_worker = start_yolo_gpu(os.path.join(PROJ, 'models', 'yolo', 'med4_det.torchscript'), args.yolo_port)
        if gpu_worker is None:
            print('[eval] GPU YOLO worker unavailable -> CPU onnxruntime fallback', flush=True)

    env_kwargs = dict(seed=0, curriculum=curricula[0], use_perception=use_perception,
                      perception_every=args.perception_every, max_steps=max(max_steps_map.values()),
                      render_gui=False)
    pool = _start_pool(args.workers, env_kwargs, ckpt, hidden)
    if not pool:
        raise SystemExit('no eval workers started')

    ep_csv_path = os.path.join(out_dir, 'eval_episodes.csv')
    ep_f = open(ep_csv_path, 'w', newline='', encoding='utf-8')
    ep_w = csv.DictWriter(ep_f, fieldnames=EPISODE_COLUMNS, extrasaction='ignore')
    ep_w.writeheader()
    ep_f.flush()
    counter = {'n': 0}
    t_all = time.time()

    def on_result(res):
        counter['n'] += 1
        row = dict(res)
        row['idx'] = counter['n']
        row['label'] = label
        row['perception'] = use_perception
        ep_w.writerow(row)
        ep_f.flush()
        print('  [eval %3d/%d] c%d seed=%d %s steps=%d ret=%.1f phi=%.2f ms=%.0f wall=%.1fs' % (
            counter['n'], len(tasks), res['curriculum'], res['seed'],
            'SUCCESS' if res['success'] else 'FAIL(%s)' % res['fail_stage'],
            res['steps'], res['return'], res['phi'], res['step_ms_mean'], res['wall_time_s']), flush=True)

    try:
        results = _run_tasks(pool, tasks, on_result=on_result)
    finally:
        ep_f.close()
        _stop_pool(pool)
        if gpu_worker is not None:
            try:
                gpu_worker.kill()
            except Exception:
                pass

    results.sort(key=lambda r: (r['curriculum'], r['seed']))
    overall = _agg(results)
    per_cur = {('c%d' % c): _agg([r for r in results if r['curriculum'] == c]) for c in curricula}

    meta = {
        'task': 'T-02 held-out evaluation',
        'created': datetime.now().isoformat(timespec='seconds'),
        'label': label,
        'ckpt': ckpt,
        'ckpt_sha256': _sha256(ckpt),
        'ckpt_size': os.path.getsize(ckpt),
        'hidden': hidden,
        'perception': use_perception,
        'perception_every': args.perception_every,
        'curricula': curricula,
        'episodes_per_curriculum': per_c,
        'seed_base': args.seed_base,
        'seed_rule': 'seed = seed_base + curriculum*1000 + i',
        'max_steps': max_steps_map,
        'workers': args.workers,
        'gpu_yolo_worker': gpu_worker is not None,
        'elapsed_s': round(time.time() - t_all, 1),
        'overall': overall,
        'per_curriculum': per_cur,
    }
    with open(os.path.join(out_dir, 'eval_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    sum_cols = ['group', 'n', 'success', 'success_rate', 'ci95_low', 'ci95_high',
                'mean_steps', 'mean_sim_time_s', 'mean_steps_success', 'mean_wall_time_s',
                'mean_return', 'mean_phi', 'grasp_rate', 'lift_rate', 'orient_rate',
                'place_milestone_rate', 'mean_placed', 'mean_place_frac', 'full_place_rate',
                'drop_rate', 'disturb_rate', 'force_max_mean', 'force_mean_mean', 'overforce_frac_mean',
                'act_smooth_mean', 'act_smooth_p95_mean', 'step_ms_mean', 'step_ms_p95_mean',
                'perc_step_ms_mean', 'nonperc_step_ms_mean', 'fails']
    with open(os.path.join(out_dir, 'eval_summary.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=sum_cols, extrasaction='ignore')
        w.writeheader()
        for gname, agg in [('overall', overall)] + list(per_cur.items()):
            row = dict(agg)
            row['group'] = gname
            row['fails'] = json.dumps(agg['fails'], ensure_ascii=False, sort_keys=True)
            w.writerow(row)

    print('\n=== held-out eval summary ===', flush=True)
    print('ckpt: %s  (hidden=%d, perception=%s)' % (ckpt, hidden, use_perception), flush=True)
    print('%-8s %5s %8s %-18s %8s %8s %8s %8s %8s %8s' % (
        'group', 'n', 'succ%', '95%CI', 'steps', 'grasp%', 'lift%', 'place%', 'drop%', 'forceN'), flush=True)
    for gname, agg in [('overall', overall)] + list(per_cur.items()):
        print('%-8s %5d %7.1f%% [%5.1f%%,%5.1f%%] %8.0f %7.1f%% %7.1f%% %7.1f%% %7.1f%% %8.1f' % (
            gname, agg['n'], 100.0 * agg['success_rate'], 100.0 * agg['ci95_low'], 100.0 * agg['ci95_high'],
            agg['mean_steps'], 100.0 * agg['grasp_rate'], 100.0 * agg['lift_rate'],
            100.0 * agg['place_milestone_rate'], 100.0 * agg['drop_rate'], agg['force_max_mean']), flush=True)
        if agg['fails']:
            print('         fails: %s' % json.dumps(agg['fails'], ensure_ascii=False, sort_keys=True), flush=True)
    print('outputs: %s' % out_dir, flush=True)
    print('  eval_episodes.csv / eval_summary.csv / eval_summary.json', flush=True)


if __name__ == '__main__':
    main()
