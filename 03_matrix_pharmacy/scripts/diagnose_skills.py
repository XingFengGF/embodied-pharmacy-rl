# -*- coding: utf-8 -*-
"""v6 skill-environment diagnosis: two expert gates, per scene type.

Gate A (environment check): snapshot / no-randomization expert episodes must
  be ~100% (default target 0.98). Failure here = env/expert wiring bug
  (reset state, action path, success predicate, timeout), not randomization.
Gate B (data check): expert under full training randomization must be
  >= 0.90 per skill AND per scene type (normal/inverted/side/tilted reported
  separately, never averaged away). Only then may BC train on the demos.

Also records, per episode, the first-10-frames finger forces and the step at
which peak force occurred, so force spikes can be attributed to reset
penetration/control-target jumps (peak_step ~0) vs grasping (peak_step late).

Snapshot mode runs the whole-task expert and saves a full state snapshot at
every expert phase transition (arm q, gripper, object poses, IK targets,
expert internal state), then restores the lift/carry snapshots into the
corresponding skill env and re-runs the same expert -- the direct test of
pre-roll handover correctness.

Run (sim venv python), from 03_matrix_pharmacy/:
  python scripts/diagnose_skills.py --gate both --episodes 100 --workers 11
  python scripts/diagnose_skills.py --snapshot --episodes 20
Outputs logs/skills/diagnose_<stamp>.json and prints the gate table.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)

GATE_A_TARGET = 0.98
GATE_B_TARGET = 0.90
SCENES = {  # skill -> [(scene_type, abnormal_mode)]
    'grasp': [('normal', None)],
    'orient': [('inverted', 'inverted'), ('side', 'side'), ('tilted', 'tilted')],
    'lift_carry': [('normal', None)],
    'place': [('normal', None)],
}


def summarize(stats):
    n = len(stats)
    if not n:
        return {'episodes': 0}
    peak_steps = [st['peak_step'] for st in stats]
    return {
        'episodes': n,
        'expert_success': round(float(np.mean([st['success'] for st in stats])), 3),
        'preroll_fail_rate': round(float(np.mean(
            [not st['preroll_ok'] for st in stats])), 3),
        'peak_force_p95': round(float(np.percentile(
            [st['peak_force'] for st in stats], 95)), 2),
        'crush_rate': round(float(np.mean(
            [st['fail'] == 'crush' for st in stats])), 3),
        # frame distribution of the force peak: ~0 = reset penetration /
        # control-target jump; late = grasp/carry contact
        'peak_step_hist': {
            '0-2': int(sum(1 for x in peak_steps if x <= 2)),
            '3-10': int(sum(1 for x in peak_steps if 3 <= x <= 10)),
            '11-50': int(sum(1 for x in peak_steps if 11 <= x <= 50)),
            '>50': int(sum(1 for x in peak_steps if x > 50)),
        },
        'first_frame_force_max': round(float(max(
            (st['first_forces'][0] if st['first_forces'] else 0.0)
            for st in stats)), 2),
        'fail_classes': {str(k): int(v) for k, v in
                         zip(*np.unique([str(st['fail']) for st in stats],
                                        return_counts=True))},
    }


def run_gate(gate, skills, episodes, workers, seed=0, perception=False):
    """Expert-only episodes per skill x scene type, via train_skills pools."""
    from train_skills import dispatch, start_line, stop_line
    scale = 0.0 if gate == 'a' else 1.0
    target = GATE_A_TARGET if gate == 'a' else GATE_B_TARGET
    report = {}
    for skill in skills:
        for scene, mode in SCENES[skill]:
            env_kwargs = dict(seed=seed, use_perception=perception,
                              randomize_scale=scale, abnormal_mode=mode)
            agent_kwargs = dict(obs_dim=254, act_dim=14, hidden=256,
                                critic_obs_dim=288, seed=seed)
            # obs dims are placeholders: policy_prob=0 never calls the agent,
            # but PPOAgent construction needs consistent shapes; read real
            # dims from clutter_env when available
            try:
                from clutter_env import ACT_DIM, CRITIC_OBS_DIM, OBS_DIM
                agent_kwargs = dict(obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=256,
                                    critic_obs_dim=CRITIC_OBS_DIM, seed=seed)
            except Exception:
                pass
            pool = start_line(skill, max(1, min(workers, episodes)),
                              env_kwargs, agent_kwargs)
            try:
                seeds = [seed + 700000 + i for i in range(episodes)]
                results = dispatch(pool, seeds, 0.0, deterministic=True)
            finally:
                stop_line(pool)
            stats = [r['stat'] for r in results]
            summ = summarize(stats)
            summ['target'] = target
            summ['pass'] = bool(summ.get('expert_success', 0) >= target)
            report.setdefault(skill, {})[scene] = summ
            print('[gate-%s] %-10s %-9s expert=%.3f target=%.2f %s '
                  'peakF_p95=%.1f peak_step=%s firstF_max=%.1f' %
                  (gate, skill, scene, summ['expert_success'], target,
                   'PASS' if summ['pass'] else 'FAIL', summ['peak_force_p95'],
                   summ['peak_step_hist'], summ['first_frame_force_max']),
                  flush=True)
    return report


# ------------------------------------------------------------------ snapshot
def snapshot_state(env, expert):
    """Full restorable state at an expert phase transition."""
    return {
        'steps': env.steps,
        'arm_q': {s: env._q_arm(s).copy() for s in env.tgt_pos},
        'grip_q': dict(env.grip_q),
        'tgt_pos': {s: v.copy() for s, v in env.tgt_pos.items()},
        'tgt_R': {s: v.copy() for s, v in env.tgt_R.items()},
        'obj_poses': {n: env._obj_pose(n) for n in env.active},
        'active': list(env.active),
        'expert': expert.snapshot(),
        'phases': dict(expert.phases),
        'forces': {s: np.asarray(v).copy() for s, v in env.forces.items()},
    }


def restore_state(skill_env, snap):
    """Restore a snapshot into a SkillEnv (same scene/curriculum assumed)."""
    from clutter_env import SIDES, rot_to_quat_xyzw
    env = skill_env.env
    for n, (p, R) in snap['obj_poses'].items():
        if n not in env.obj_fb:
            continue
        b = env.obj_fb[n]
        b.set_translation(env.data, np.asarray(p, dtype=float))
        b.set_rotation(env.data, rot_to_quat_xyzw(np.asarray(R, dtype=float)))
        b.set_global_linear_velocity(env.data, np.zeros(3))
        b.set_global_angular_velocity(env.data, np.zeros(3))
    for s in SIDES:
        env._set_arm(s, snap['arm_q'][s], float(snap['grip_q'][s]))
    env._hold_step(2)
    env._update_proprio()
    env.tgt_pos = {s: v.copy() for s, v in snap['tgt_pos'].items()}
    env.tgt_R = {s: v.copy() for s, v in snap['tgt_R'].items()}
    env.q_cmd = {s: env._q_arm(s) for s in SIDES}
    env.gt = {n: env._obj_pose(n) for n in env.active}
    env.obj_map = []
    if env.use_perception:
        env._perceive()
    else:
        env._perceive_gt()
    env._update_focus()
    env._build_obs()
    skill_env.expert.restore(copy.deepcopy(snap['expert']))
    skill_env.peak_force = 0.0
    skill_env.dropped = False
    skill_env._was_held = bool(env.held)
    env.steps = 0
    env.done = False
    return env.obs.copy()


def run_snapshot(episodes, seed=0):
    """Whole-task expert phase snapshots -> restore into skill env -> expert."""
    from clutter_env import ClutterEnv
    from clutter_expert import ClutterExpert
    from skill_env import SkillEnv
    want = {'lift': 'lift_carry', 'carry': 'place'}
    results = {v: [] for v in want.values()}
    for ep in range(episodes):
        env = ClutterEnv(seed=seed + ep, curriculum=1, use_perception=False,
                         max_steps=900, render_gui=False)
        expert = ClutterExpert(env)
        env.reset(seed=seed + ep, curriculum=1)
        expert.reset()
        seen = set()
        snaps = {}
        while not env.done:
            for s, ph in expert.phases.items():
                if ph in want and (s, ph) not in seen:
                    seen.add((s, ph))
                    snaps.setdefault(want[ph], snapshot_state(env, expert))
            env.step(np.clip(expert.act(env), -1.0, 1.0))
        env.close()
        for skill, snap in snaps.items():
            senv = SkillEnv(skill, seed=seed + ep)
            senv.reset(seed=seed + ep)   # build scene, then overwrite state
            restore_state(senv, snap)
            steps = 0
            ok = False
            while not senv.done and steps < senv.spec['max_steps']:
                _o, _r, done, info = senv.step(
                    np.clip(senv.expert.act(senv.env), -1.0, 1.0))
                ok = bool(info.get('skill_success'))
                steps += 1
                if done:
                    break
            results[skill].append({'success': ok, 'steps': steps,
                                   'peak_force': senv.peak_force})
            senv.close()
        print('[snapshot] ep %d %s' % (ep, {k: [r['success'] for r in v]
                                            for k, v in results.items()}),
              flush=True)
    return {k: {'episodes': len(v),
                'expert_success': round(float(np.mean(
                    [r['success'] for r in v])), 3) if v else None,
                'target': GATE_A_TARGET}
            for k, v in results.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gate', choices=('a', 'b', 'both'), default='both')
    ap.add_argument('--skills', default='grasp,orient,lift_carry,place')
    ap.add_argument('--episodes', type=int, default=100,
                    help='per skill x scene type (gate standard: >=100)')
    ap.add_argument('--workers', type=int, default=11)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--perception', action='store_true')
    ap.add_argument('--snapshot', action='store_true',
                    help='also run phase-snapshot restore test')
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    skills = [s.strip() for s in args.skills.split(',') if s.strip() in SCENES]
    report = {'episodes_per_cell': args.episodes, 'gates': {}}
    t0 = time.time()
    if args.snapshot:
        report['snapshot'] = run_snapshot(min(args.episodes, 20), args.seed)
    for gate in ('a', 'b'):
        if args.gate in (gate, 'both'):
            report['gates'][gate] = run_gate(
                gate, skills, args.episodes, args.workers, args.seed,
                perception=args.perception)
    report['elapsed_s'] = round(time.time() - t0, 1)
    out = args.out or os.path.join(
        PROJ, 'logs', 'skills',
        'diagnose_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print('[diagnose] wrote', out, flush=True)
    failed = [(g, s, sc) for g, rep in report['gates'].items()
              for s, scenes in rep.items() for sc, summ in scenes.items()
              if not summ['pass']]
    if failed:
        print('[diagnose] GATE FAILURES:', failed, flush=True)
        return 1
    print('[diagnose] all gates pass', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
