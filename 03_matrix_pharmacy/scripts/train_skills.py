# -*- coding: utf-8 -*-
"""v5 multi-line skill training: parallel skill lines on separate worker pools.

Lines (skill_cfg.SKILLS): grasp / orient / lift_carry / place / full(eval only).
Each line collects expert demos in its own short-episode skill env, fits BC, then
DAgger-mixes the policy with expert labels, and evaluates on fixed seeds. Lines
run concurrently: workers are allocated by skill_cfg.allocate_workers and every
line's episodes are dispatched before any result is collected.

Defaults target the local training machine: 11 workers (16 cores, headroom for
OS/YOLO/main), GUI off, pose-oracle perception (competition-legal pose reading,
skips the serial YOLO worker). Use --perception for wrist-camera training.

Run (sim venv python):
  python scripts/train_skills.py --workers 11 --rounds 4
Outputs logs/skills/run_<stamp>/{config.json,metrics.csv,ckpt_skill_<name>.npz}
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from datetime import datetime

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)

from clutter_env import ACT_DIM, CRITIC_OBS_DIM, OBS_DIM  # noqa: E402
from ppo_numpy import PPOAgent  # noqa: E402
from skill_cfg import (EXPERT_GATE, SKILLS, SKILL_ORDER, allocate_workers,  # noqa: E402
                       default_workers, gate_pass)
from train_clutter_rl import fit_policy  # noqa: E402

GAMMA = 0.99


# ---------------------------------------------------------------------- worker
_PREROLL_SKILLS = ('lift_carry', 'place')


def _skill_episode(skill_env, expert, agent, seed, policy_prob, rng, deterministic=False):
    obs, info = skill_env.reset(seed=seed)
    # v6 ROOT CAUSE: expert must be skill_env.expert (the instance that ran
    # pre-roll) and must NOT be reset for pre-roll skills. v5 created a second
    # expert and reset() it to 'select' while the arm was holding the box;
    # select servos to the observe pose with gripper cmd 0, i.e. it opened the
    # gripper and dropped the box (lift_carry collect 0.29; place 0.94 only
    # because the dropped box often landed on the pad).
    expert = skill_env.expert
    if skill_env.skill not in _PREROLL_SKILLS:
        expert.reset()
    ep_obs, ep_cobs, ep_act, ep_rew = [], [], [], []
    peak = 0.0
    peak_step = -1
    first_forces = []
    while not skill_env.done:
        use_policy = agent is not None and (deterministic or rng.random() < policy_prob)
        if use_policy:
            a_pol, _, _ = agent.act(obs, deterministic=deterministic, rng=rng,
                                    critic_obs=skill_env.critic_obs)
            a_exec = np.clip(a_pol, -1.0, 1.0)
            a_exp = expert.act(skill_env.env, advance=False)
        else:
            a_exp = expert.act(skill_env.env)
            a_exec = np.clip(a_exp, -1.0, 1.0)
        ep_obs.append(obs.copy())
        ep_cobs.append(np.asarray(skill_env.critic_obs).copy())
        ep_act.append(np.clip(a_exp, -1.0, 1.0))
        obs, r, done, info = skill_env.step(a_exec)
        ep_rew.append(r)
        f_now = float(max(skill_env.forces[s_].max() for s_ in skill_env.forces))
        if len(first_forces) < 10:
            first_forces.append(round(f_now, 2))
        if f_now > peak:
            peak, peak_step = f_now, len(ep_rew) - 1
    ok = bool(info.get('skill_success'))
    if ok:
        g, rs = 0.0, []
        for r in reversed(ep_rew):
            g = r + GAMMA * g
            rs.append(g)
        rets = rs[::-1]
    else:
        rets = [float('nan')] * len(ep_rew)
    return {'obs': np.asarray(ep_obs), 'cobs': np.asarray(ep_cobs),
            'act': np.asarray(ep_act), 'ret': np.asarray(rets),
            'stat': {'seed': seed, 'success': ok, 'steps': info.get('steps'),
                     'fail': info.get('fail'), 'peak_force': round(peak, 2),
                     'preroll_ok': bool(info.get('preroll_ok', True)),
                     'peak_step': peak_step, 'first_forces': first_forces,
                     'expert_phases': dict(expert.phases),
                     'return': round(float(sum(ep_rew)), 2)}}


def _worker_main(conn, skill, env_kwargs, agent_kwargs):
    from skill_env import SkillEnv
    env = None
    try:
        env = SkillEnv(skill, **env_kwargs)
        expert = env.expert   # v6: same instance that runs pre-roll
        agent = PPOAgent(**agent_kwargs)
        conn.send(('ready',))
        while True:
            cmd = conn.recv()
            if cmd is None or cmd[0] == 'close':
                break
            if cmd[0] == 'weights':
                agent.set_weights(cmd[1])
                continue
            _tag, seed, policy_prob, deterministic = cmd
            res = _skill_episode(env, expert, agent, seed, policy_prob,
                                 np.random.default_rng(seed + 31337), deterministic)
            conn.send(res)
    except Exception:
        import traceback
        try:
            conn.send({'error': traceback.format_exc()})
        except Exception:
            pass
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


def start_line(skill, n, env_kwargs, agent_kwargs):
    ctx = mp.get_context('spawn')
    pool = []
    for k in range(int(n)):
        parent, child = ctx.Pipe()
        p = ctx.Process(target=_worker_main, args=(child, skill, env_kwargs, agent_kwargs),
                        daemon=True)
        p.start()
        msg = parent.recv() if parent.poll(180.0) else None
        if not msg or msg[0] != 'ready':
            print('[pool] %s worker %d failed: %r' % (skill, k + 1, msg), flush=True)
            try:
                p.kill()
            except Exception:
                pass
            break
        pool.append({'proc': p, 'conn': parent})
        print('[pool] %s worker %d/%d ready' % (skill, k + 1, n), flush=True)
    return pool


def stop_line(pool):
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


def dispatch(pool, seeds, policy_prob, deterministic=False):
    """Send one episode per seed across the pool; returns list of results."""
    if not pool:
        raise RuntimeError('empty worker pool')
    results = [None] * len(seeds)
    pending = list(enumerate(seeds))
    busy = {}
    while pending or busy:
        for wi, w in enumerate(pool):
            if wi not in busy and pending:
                i, sd = pending.pop(0)
                prob = policy_prob[s] if isinstance(policy_prob, dict) else policy_prob
                w['conn'].send(('ep', int(sd), float(prob), bool(deterministic)))
                busy[wi] = i
        for wi in list(busy):
            if pool[wi]['conn'].poll(0.05):
                res = pool[wi]['conn'].recv()
                if isinstance(res, dict) and 'error' in res:
                    raise RuntimeError(res['error'])
                results[busy.pop(wi)] = res
    return results


def dispatch_many(pool_jobs, policy_prob, deterministic=False):
    # policy_prob may be a scalar or {skill: prob} (full line evaluates the
    # expert at 0.0 while skill lines evaluate the policy at 1.0)
    """Send episodes to ALL lines' pools concurrently; returns {skill: results}.

    Calling dispatch() line by line blocks on one pool while the other lines'
    workers sit idle; this keeps every pool fed at the same time so the skill
    lines truly run in parallel."""
    states = {}
    remaining = 0
    for s, (pool, seeds) in pool_jobs.items():
        if not pool:
            raise RuntimeError('empty worker pool')
        states[s] = {'pool': pool, 'pending': list(enumerate(seeds)),
                     'busy': {}, 'results': [None] * len(seeds)}
        remaining += len(seeds)
    while remaining > 0:
        progressed = False
        for s, st in states.items():
            pool, pending, busy, results = st['pool'], st['pending'], st['busy'], st['results']
            for wi, w in enumerate(pool):
                if wi not in busy and pending:
                    i, sd = pending.pop(0)
                    prob = policy_prob[s] if isinstance(policy_prob, dict) else policy_prob
                    w['conn'].send(('ep', int(sd), float(prob), bool(deterministic)))
                    busy[wi] = i
                    progressed = True
            for wi in list(busy):
                if pool[wi]['conn'].poll(0.0):
                    res = pool[wi]['conn'].recv()
                    if isinstance(res, dict) and 'error' in res:
                        raise RuntimeError(res['error'])
                    results[busy.pop(wi)] = res
                    remaining -= 1
                    progressed = True
        if not progressed:
            time.sleep(0.01)
    return {s: st['results'] for s, st in states.items()}


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=default_workers(),
                    help='total env processes across skill lines (default: cores-4, max 12)')
    ap.add_argument('--skills', type=str, default=','.join(SKILL_ORDER),
                    help='comma list of skill lines to run')
    ap.add_argument('--rounds', type=int, default=4, help='BC + DAgger rounds per line')
    ap.add_argument('--episodes-per-round', type=int, default=48)
    ap.add_argument('--eval-episodes', type=int, default=20)
    ap.add_argument('--bc-epochs', type=int, default=80)
    ap.add_argument('--hidden', type=int, default=256)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--perception', action='store_true',
                    help='wrist-camera/YOLO perception instead of pose-oracle')
    ap.add_argument('--no-force-shield', action='store_true')
    ap.add_argument('--no-hard-clamp', action='store_true')
    ap.add_argument('--expert-gate', type=float, default=EXPERT_GATE,
                    help='round-0 expert collect_success gate; lines below it '
                         'do not train (v6, default 0.90)')
    ap.add_argument('--no-expert-gate', action='store_true',
                    help='explicitly bypass the expert-demo gate (not recommended)')
    ap.add_argument('--out-dir', type=str, default='')
    args = ap.parse_args()

    skills = [s.strip() for s in args.skills.split(',') if s.strip() in SKILLS]
    alloc = allocate_workers(args.workers, skills)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.out_dir or os.path.join(PROJ, 'logs', 'skills', 'run_' + stamp)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump({'args': vars(args), 'allocation': alloc,
                   'skill_specs': {s: SKILLS[s] for s in skills}}, f,
                  ensure_ascii=False, indent=2, default=str)
    print('[run] out_dir=%s allocation=%s' % (out_dir, alloc), flush=True)

    env_kwargs = dict(seed=args.seed, use_perception=bool(args.perception),
                      force_shield=not args.no_force_shield,
                      hard_clamp=not args.no_hard_clamp)
    agent_kwargs = dict(obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=args.hidden,
                        critic_obs_dim=CRITIC_OBS_DIM, seed=args.seed)
    pools, agents, data = {}, {}, {}
    for s in skills:
        pools[s] = start_line(s, alloc[s], env_kwargs, agent_kwargs)
        agents[s] = PPOAgent(**agent_kwargs)
        data[s] = {'obs': [], 'cobs': [], 'act': [], 'ret': []}
    mf = open(os.path.join(out_dir, 'metrics.csv'), 'w', newline='', encoding='utf-8')
    mw = csv.writer(mf)
    mw.writerow(['skill', 'round', 'episodes', 'collect_success', 'eval_success',
                 'eval_peak_force_mean', 'eval_peak_force_p95', 'crush_rate',
                 'policy_prob', 'time_s', 'gate_pass', 'preroll_fail_rate',
                 'peak_step_median'])
    blocked = set()
    try:
        for rnd in range(args.rounds):
            t0 = time.time()
            policy_prob = 0.0 if rnd == 0 else min(0.8, 0.2 + 0.2 * rnd)
            # dispatch every line at once so lines truly run in parallel
            jobs = {}
            for s in skills:
                if s == 'full' or s in blocked:
                    continue  # full is evaluation-only; blocked = gate failed
                for w in pools[s]:
                    w['conn'].send(('weights', agents[s].get_weights()))
                seeds = [args.seed + rnd * 10000 + i for i in range(args.episodes_per_round)]
                jobs[s] = (pools[s], seeds)
            collected = dispatch_many(jobs, policy_prob) if jobs else {}
            line_stats = {}
            eval_jobs = {}
            for s, results in collected.items():
                stats = [r['stat'] for r in results]
                usable = [r for r in results if r['stat']['preroll_ok']]
                for r in usable:
                    if r['stat']['success']:  # success-only BC data (v4 lesson)
                        data[s]['obs'] += list(r['obs'])
                        data[s]['cobs'] += list(r['cobs'])
                        data[s]['act'] += list(r['act'])
                        data[s]['ret'] += list(r['ret'])
                collect_sr = float(np.mean([st['success'] for st in stats])) if stats else 0.0
                # v6 expert-demo gate: round 0 is pure expert; if the expert
                # cannot do the skill in this env, BC on its demos is poison.
                if rnd == 0 and not args.no_expert_gate and \
                        not gate_pass(collect_sr, args.expert_gate):
                    blocked.add(s)
                    print('[gate] %s BLOCKED: expert collect=%.3f < %.2f; '
                          'line will not train. Run diagnose_skills.py.' %
                          (s, collect_sr, args.expert_gate), flush=True)
                if s not in blocked and len(data[s]['obs']) >= 64:
                    obs = np.asarray(data[s]['obs'], dtype=float)
                    agents[s].set_obs_norm(obs, np.asarray(data[s]['cobs'], dtype=float))
                    fit_policy(agents[s], obs, np.asarray(data[s]['cobs'], dtype=float),
                               np.asarray(data[s]['act'], dtype=float),
                               np.asarray(data[s]['ret'], dtype=float),
                               epochs=args.bc_epochs, seed=args.seed + rnd, tag=s)
                    agents[s].save(os.path.join(out_dir, 'ckpt_skill_%s.npz' % s))
                line_stats[s] = (stats, collect_sr)
                if s in blocked:
                    continue
                # fixed-seed deterministic eval: send weights now, evaluate all lines together
                for w in pools[s]:
                    w['conn'].send(('weights', agents[s].get_weights()))
                eval_seeds = [950000 + i for i in range(args.eval_episodes)]
                eval_jobs[s] = (pools[s], eval_seeds)
            # v6: full line actually evaluated (expert chained whole task);
            # v5 skipped it and metrics.csv came back header-only
            eval_probs = {s: 1.0 for s in eval_jobs}
            if 'full' in skills and pools.get('full'):
                eval_jobs['full'] = (pools['full'],
                                     [950000 + i for i in range(args.eval_episodes)])
                eval_probs['full'] = 0.0
            evals = dispatch_many(eval_jobs, eval_probs, deterministic=True) if eval_jobs else {}
            if 'full' in evals:
                fstats = [r['stat'] for r in evals['full']]
                fsr = float(np.mean([st['success'] for st in fstats]))
                fforces = np.array([st['peak_force'] for st in fstats], dtype=float)
                mw.writerow(['full', rnd, len(fstats), round(fsr, 3), round(fsr, 3),
                             round(float(fforces.mean()), 2),
                             round(float(np.percentile(fforces, 95)), 2),
                             round(float(np.mean([st['fail'] == 'crush'
                                                  for st in fstats])), 3),
                             0.0, round(time.time() - t0, 1), '', 0.0,
                             int(np.median([st['peak_step'] for st in fstats]))])
                mf.flush()
                print('[full round %d] expert chained success=%.2f peakF p95=%.1f' %
                      (rnd, fsr, np.percentile(fforces, 95)), flush=True)
            for s, (stats, collect_sr) in line_stats.items():
                if s in blocked:
                    mw.writerow([s, rnd, len(stats), round(collect_sr, 3), 0.0,
                                 0.0, 0.0, 0.0, policy_prob,
                                 round(time.time() - t0, 1), 0,
                                 round(float(np.mean([not st['preroll_ok']
                                                      for st in stats])), 3),
                                 int(np.median([st['peak_step'] for st in stats]))])
                    mf.flush()
                    continue
                ev = evals[s]
                ev_stats = [r['stat'] for r in ev]
                eval_sr = float(np.mean([st['success'] for st in ev_stats]))
                forces = np.array([st['peak_force'] for st in ev_stats], dtype=float)
                crush = float(np.mean([st['fail'] == 'crush' for st in ev_stats]))
                mw.writerow([s, rnd, len(stats), round(collect_sr, 3), round(eval_sr, 3),
                             round(float(forces.mean()), 2),
                             round(float(np.percentile(forces, 95)), 2),
                             round(crush, 3), policy_prob, round(time.time() - t0, 1)])
                mf.flush()
                print('[%s round %d] collect=%.2f eval=%.2f (target %.2f) '
                      'peakF mean=%.1f p95=%.1f crush=%.2f' %
                      (s, rnd, collect_sr, eval_sr, SKILLS[s]['target'],
                       forces.mean(), np.percentile(forces, 95), crush), flush=True)
    finally:
        mf.close()
        for s in skills:
            stop_line(pools[s])
    print('[run] done ->', out_dir, flush=True)


if __name__ == '__main__':
    main()
