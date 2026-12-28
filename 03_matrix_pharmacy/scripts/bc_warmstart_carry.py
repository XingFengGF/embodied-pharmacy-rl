# -*- coding: utf-8 -*-
"""Behavior-cloning + DAgger warm start for the pick-carry-place task."""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)

from dual_arm_carry_env import DualArmCarryEnv
from carry_expert import ExpertCarryController
from ppo_numpy import PPOAgent


def collect_demos(env, episodes, seed0=10000, noise=0.0, agent=None, policy_prob=0.0):
    data_obs, data_act, data_ret, stats = [], [], [], []
    rng = np.random.default_rng(seed0 + 999)
    for i in range(episodes):
        obs, _ = env.reset(seed=seed0 + i)
        ctrl = ExpertCarryController(env)
        ep_obs, ep_act, ep_rew, ep_upz = [], [], [], []
        done = False
        info = {}
        while not done:
            st = env.last_state
            a = ctrl.act(env, st)
            use_policy = (agent is not None) and (rng.random() < policy_prob)
            if use_policy:
                a_pol, _, _ = agent.act(obs, deterministic=False, rng=rng)
                a_exec = np.clip(np.asarray(a_pol, dtype=float), -1.0, 1.0)
            else:
                a_exec = a.copy()
                if noise > 0.0:
                    nz = rng.normal(0.0, noise, 11)
                    a_exec[0:4] += nz[0:4]
                    a_exec[5:9] += nz[4:8]
                    a_exec[10:13] += nz[8:11]
                    a_exec = np.clip(a_exec, -1.0, 1.0)
            ep_upz.append(float(st['up_z']))
            obs_next, r, done, info = env.step(a_exec)
            ep_obs.append(obs.copy())
            ep_act.append(np.clip(a, -1.0, 1.0))
            ep_rew.append(r)
            obs = obs_next
        ret = float(sum(ep_rew))
        stats.append({'success': bool(info.get('success')), 'return': round(ret, 2),
                      'steps': info.get('steps'), 'lift': info.get('lift'),
                      'cos_front': info.get('cos_front'), 'up_z': info.get('up_z'), 'db': info.get('db')})
        if info.get('success'):
            g = 0.0
            rets = []
            for r in reversed(ep_rew):
                g = r + 0.98 * g
                rets.append(g)
            rets = rets[::-1]
        else:
            rets = [float('nan')] * len(ep_rew)
        for o, a_lab, rt, uz in zip(ep_obs, ep_act, rets, ep_upz):
            if uz > 0.90:
                data_obs.append(o); data_act.append(a_lab); data_ret.append(rt)
        print('[demo %3d] seed=%d success=%s steps=%s front=%s up=%s db=%s ret=%.1f' % (
            i + 1, seed0 + i, info.get('success'), info.get('steps'), info.get('cos_front'),
            info.get('up_z'), info.get('db'), ret), flush=True)
    return (np.asarray(data_obs, dtype=float), np.asarray(data_act, dtype=float),
            np.asarray(data_ret, dtype=float), stats)


def _snapshot(agent):
    return ([w.copy() for w in agent.actor.W], [b.copy() for b in agent.actor.b],
            [w.copy() for w in agent.critic.W], [b.copy() for b in agent.critic.b])


def _restore(agent, snap):
    for w, s in zip(agent.actor.W, snap[0]):
        w[:] = s
    for b, s in zip(agent.actor.b, snap[1]):
        b[:] = s
    for w, s in zip(agent.critic.W, snap[2]):
        w[:] = s
    for b, s in zip(agent.critic.b, snap[3]):
        b[:] = s


def fit_policy(agent, obs, act, ret, epochs=120, batch=128, lr_actor=1.5e-3, lr_critic=1.5e-3, seed=0):
    rng = np.random.default_rng(seed)
    n = len(obs)
    best_mse, best_snap = float('inf'), None
    params = []
    for i in range(len(agent.actor.W)):
        params.append(agent.actor.W[i]); params.append(agent.actor.b[i])
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for ep in range(epochs):
        perm = rng.permutation(n)
        tot = 0.0; nb = 0
        for s in range(0, n, batch):
            mb = perm[s:s + batch]
            mean, cache = agent.actor.forward(obs[mb])
            err = mean - act[mb]
            tot += float(np.mean(np.sum(err * err, axis=1)))
            nb += 1
            dW, db = agent.actor.backward(cache, 2.0 * err / len(mb))
            grads = []
            for i in range(len(dW)):
                grads.append(dW[i]); grads.append(db[i])
            gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
            if gnorm > 1.0:
                sc = 1.0 / (gnorm + 1e-8)
                grads = [g * sc for g in grads]
            t += 1
            lr_t = lr_actor * math.sqrt(1 - 0.999 ** t) / (1 - 0.9 ** t)
            for p, g, mm, vv in zip(params, grads, m, v):
                mm *= 0.9; mm += 0.1 * g
                vv *= 0.999; vv += 0.001 * (g * g)
                p -= lr_t * mm / (np.sqrt(vv) + 1e-8)
        if ep % 20 == 0 or ep == epochs - 1:
            print('[bc actor] epoch %3d mse %.4f' % (ep, tot / max(1, nb)), flush=True)
        if tot / max(1, nb) < best_mse:
            best_mse = tot / max(1, nb); best_snap = _snapshot(agent)
    _restore(agent, best_snap)
    print('[bc actor] best mse %.4f (restored)' % best_mse, flush=True)
    mask = np.isfinite(ret)
    obs_c, ret_c = obs[mask], ret[mask]
    n_c = len(obs_c)
    params = []
    for i in range(len(agent.critic.W)):
        params.append(agent.critic.W[i]); params.append(agent.critic.b[i])
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for ep in range(epochs):
        perm = rng.permutation(n_c)
        tot = 0.0; nb = 0
        for s in range(0, n_c, batch):
            mb = perm[s:s + batch]
            val, cache = agent.critic.forward(obs_c[mb])
            err = val[:, 0] - ret_c[mb]
            tot += float(np.mean(err * err)); nb += 1
            dW, db = agent.critic.backward(cache, (2.0 * err / len(mb))[:, None])
            grads = []
            for i in range(len(dW)):
                grads.append(dW[i]); grads.append(db[i])
            gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
            if gnorm > 1.0:
                sc = 1.0 / (gnorm + 1e-8)
                grads = [g * sc for g in grads]
            t += 1
            lr_t = lr_critic * math.sqrt(1 - 0.999 ** t) / (1 - 0.9 ** t)
            for p, g, mm, vv in zip(params, grads, m, v):
                mm *= 0.9; mm += 0.1 * g
                vv *= 0.999; vv += 0.001 * (g * g)
                p -= lr_t * mm / (np.sqrt(vv) + 1e-8)
        if ep % 20 == 0 or ep == epochs - 1:
            print('[bc critic] epoch %3d mse %.2f' % (ep, tot / max(1, nb)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--episodes', type=int, default=14)
    ap.add_argument('--epochs', type=int, default=120)
    ap.add_argument('--noise', type=float, default=0.08)
    ap.add_argument('--dagger-iters', type=int, default=2)
    ap.add_argument('--dagger-episodes', type=int, default=8)
    ap.add_argument('--dagger-epochs', type=int, default=60)
    ap.add_argument('--policy-prob', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out-dir', type=str, default=os.path.join(PROJ, 'logs', 'dual_arm_carry_bc'))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    env = DualArmCarryEnv(seed=args.seed)
    t0 = time.time()
    obs, act, ret, stats = collect_demos(env, args.episodes, seed0=30000, noise=args.noise)
    n_succ = sum(1 for s in stats if s['success'])
    print('[bc] demos: %d/%d successful, %d transitions, %.1fs' % (n_succ, len(stats), len(obs), time.time() - t0), flush=True)
    if n_succ == 0:
        raise SystemExit('no successful demonstrations collected')
    agent = PPOAgent(env.obs_dim, env.action_dim, hidden=args.hidden, log_std_init=-1.6, seed=args.seed)
    np.savez(os.path.join(args.out_dir, 'bc_data.npz'), obs=obs, act=act, ret=ret)
    fit_policy(agent, obs, act, ret, epochs=args.epochs, seed=args.seed)
    agent.save(os.path.join(args.out_dir, 'bc_policy.npz'))
    for it in range(args.dagger_iters):
        o2, a2, r2, s2 = collect_demos(env, args.dagger_episodes, seed0=40000 + it * 1000,
                                       noise=0.04, agent=agent, policy_prob=args.policy_prob)
        n2 = sum(1 for s in s2 if s['success'])
        obs = np.concatenate([obs, o2], axis=0)
        act = np.concatenate([act, a2], axis=0)
        ret = np.concatenate([ret, r2], axis=0)
        print('[dagger %d] rollouts %d/%d successful, dataset %d transitions' % (it + 1, n2, len(s2), len(obs)), flush=True)
        fit_policy(agent, obs, act, ret, epochs=args.dagger_epochs, lr_actor=6e-4, lr_critic=6e-4, seed=args.seed + it + 1)
        agent.save(os.path.join(args.out_dir, 'bc_policy.npz'))
    print('[bc] saved', os.path.join(args.out_dir, 'bc_policy.npz'), flush=True)


if __name__ == '__main__':
    main()
