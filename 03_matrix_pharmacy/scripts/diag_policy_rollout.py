"""Diagnostic: compare expert / deterministic-mean policy / stochastic-sample policy step by step.

Writes one CSV per mode (per-step: phi, per-arm TCP distance to focus object, gripper command,
gripper closure, finger force, held count) + a compact summary JSON/printout.

Run (motrixsim venv, from 03_matrix_pharmacy):
  & '<SIM_PY>' scripts/diag_policy_rollout.py --ckpt logs/clutter_rl/run_.../ckpt_ppo_best.npz \
      --curriculum 0 --seed 950000 --max-steps 400 --perception-every 6 \
      --yolo-py 'D:\\具身智能项目、\\medicine_yolo\\.venv\\Scripts\\python.exe'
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
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)

from clutter_env import ClutterEnv, ACT_DIM, OBS_DIM, CRITIC_OBS_DIM, SIDES  # noqa: E402
from ppo_numpy import PPOAgent  # noqa: E402


def run_mode(mode, args, env, agent, expert):
    seed = args.seed
    obs, info = env.reset(seed=seed, curriculum=args.curriculum)
    rows = []
    t0 = time.time()
    while not env.done and info.get('steps', 0) < args.max_steps:
        if mode == 'expert':
            a = expert.act(env)
            a_exec = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
            det = True
        else:
            det = (mode == 'mean')
            a, _, _ = agent.act(obs, deterministic=det, critic_obs=env.critic_obs)
            a_exec = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
        obs, r, done, info = env.step(a_exec)
        row = {'step': int(info.get('steps', len(rows) + 1)), 'phi': round(float(info.get('phi', 0.0)), 4),
               'reward': round(float(r), 3), 'held_total': sum(len(v) for v in env.held_by.values()),
               'placed': len(info.get('placed') or [])}
        for i, s in enumerate(SIDES):
            fn = env.focus.get(s)
            d = float('nan')
            if fn and fn in env.gt:
                d = float(np.linalg.norm(env.gt[fn][0] - env.tcp[s]))
            row['d_' + s] = round(d, 4) if np.isfinite(d) else ''
            row['cmd_' + s] = round(float(a_exec[i * 7 + 6]), 3)
            row['gq_' + s] = round(float(env.grip_q[s]), 4)
            row['force_' + s] = round(float(env.forces[s].max()), 2)
            row['held_' + s] = len(env.held_by.get(s, ()))
        rows.append(row)
    wall = time.time() - t0
    ms = sorted(info.get('milestones') or [])
    summary = {
        'mode': mode, 'seed': seed, 'curriculum': args.curriculum,
        'success': bool(info.get('success')), 'fail': info.get('fail'),
        'steps': int(info.get('steps', len(rows))), 'wall_s': round(wall, 1),
        'return': round(float(sum(r['reward'] for r in rows)), 2),
        'phi_final': round(float(info.get('phi', 0.0)), 4),
        'phi_max': round(max((r['phi'] for r in rows), default=0.0), 4),
        'milestones': ms, 'placed': len(info.get('placed') or []),
    }
    for s in SIDES:
        ds = [(r['d_' + s], r['step'], r['cmd_' + s], r['gq_' + s], r['force_' + s]) for r in rows
              if r['d_' + s] != '']
        if ds:
            dmin = min(ds, key=lambda x: x[0])
            summary[s] = {
                'd_min': dmin[0], 'd_min_step': dmin[1], 'cmd_at_dmin': dmin[2],
                'gq_at_dmin': dmin[3], 'force_at_dmin': dmin[4],
                'cmd_min': min(r['cmd_' + s] for r in rows),
                'cmd_last50': round(float(np.mean([r['cmd_' + s] for r in rows[-50:]])), 3),
                'gq_max': max(r['gq_' + s] for r in rows),
                'force_max': max(r['force_' + s] for r in rows),
            }
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out-dir', default='')
    ap.add_argument('--curriculum', type=int, default=0)
    ap.add_argument('--seed', type=int, default=950000)
    ap.add_argument('--max-steps', type=int, default=400)
    ap.add_argument('--perception-every', type=int, default=6)
    ap.add_argument('--modes', default='expert,mean,sample')
    ap.add_argument('--yolo-port', type=int, default=47811)
    ap.add_argument('--yolo-py', default='')
    ap.add_argument('--no-gpu-yolo', action='store_true')
    args = ap.parse_args()

    ckpt = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(PROJ, args.ckpt)
    out_dir = args.out_dir or os.path.join(PROJ, 'logs', 'diag', 'diag_' + time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out_dir, exist_ok=True)
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]

    gpu = None
    if not args.no_gpu_yolo:
        from train_clutter_rl import start_yolo_gpu
        gpu = start_yolo_gpu(os.path.join(PROJ, 'models', 'yolo', 'med4_det.torchscript'), args.yolo_port,
                             yolo_py=(args.yolo_py or None))
        print('[diag] gpu yolo worker: %s' % ('ready' if gpu is not None else 'CPU fallback'), flush=True)

    env = ClutterEnv(seed=0, curriculum=args.curriculum, use_perception=True,
                     perception_every=args.perception_every, max_steps=args.max_steps, render_gui=False)
    agent = None
    if 'mean' in modes or 'sample' in modes:
        agent = PPOAgent(OBS_DIM, ACT_DIM, hidden=128, critic_obs_dim=CRITIC_OBS_DIM)
        agent.load(ckpt)
    expert = None
    if 'expert' in modes:
        from clutter_expert import ClutterExpert
        expert = ClutterExpert(env)

    all_sum = {}
    for mode in modes:
        rows, summary = run_mode(mode, args, env, agent, expert)
        all_sum[mode] = summary
        cols = list(rows[0].keys())
        with open(os.path.join(out_dir, 'diag_%s.csv' % mode), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print('[diag %s] %s' % (mode, json.dumps(summary, ensure_ascii=False)), flush=True)
        # compact trajectory sample every 20 steps
        for r in rows[::20]:
            print('   step=%3d phi=%.3f dR=%s cmdR=%s gqR=%s fR=%s dL=%s cmdL=%s gqL=%s fL=%s held=%d' % (
                r['step'], r['phi'], r['d_right'], r['cmd_right'], r['gq_right'], r['force_right'],
                r['d_left'], r['cmd_left'], r['gq_left'], r['force_left'], r['held_total']), flush=True)

    with open(os.path.join(out_dir, 'diag_summary.json'), 'w', encoding='utf-8') as f:
        json.dump({'ckpt': ckpt, 'args': vars(args), 'modes': all_sum}, f, ensure_ascii=False, indent=2)
    print('[diag] out_dir=%s' % out_dir, flush=True)
    try:
        env.close()
    except Exception:
        pass
    if gpu is not None:
        try:
            gpu.kill()
        except Exception:
            pass


if __name__ == '__main__':
    main()
