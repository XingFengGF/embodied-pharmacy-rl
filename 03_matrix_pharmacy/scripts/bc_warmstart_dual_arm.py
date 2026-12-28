# -*- coding: utf-8 -*-
"""Behavior-cloning warm start for the dual-arm bottle PPO policy.

Collects demonstrations from a reactive scripted expert (front approach, pinch with both
grippers, lift, rotate bottle front outward, hold) under the same randomization as RL
(random bottle yaw +-30 deg, xy jitter, mass/friction scaling), fits the actor MLP by
supervised regression and the critic by Monte-Carlo return regression, then saves a
checkpoint compatible with train_dual_arm_bottle_rl.py --resume.

Run:
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts\\bc_warmstart_dual_arm.py --episodes 40
"""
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

import dual_arm_bottle_env as E
from ppo_numpy import PPOAgent

LIFT_H = 0.10


class ExpertController:
    """Scripted dual-arm expert (target-ramp schedule, same as the verified calibration).

    Actions are computed against the environment's *actual* current targets, so the expert
    actively corrects any perturbation (noise / policy drift) back onto its schedule.
    """

    def __init__(self, env):
        st = env.last_state
        self.goal = {s: st[s]['goal'].copy() for s in ('right', 'left')}
        self.start = {s: env._target_pos[s].copy() for s in ('right', 'left')}
        self.yaw0_b = math.atan2(float(st['front'][0]), -float(st['front'][1]))
        self.yaw_base = {s: float(E.YAW0[s]) for s in ('right', 'left')}
        self.phase = 'approach'
        self.step = 0
        self.hold_ok = 0

    def act(self, env, st):
        a = np.zeros(10, dtype=float)
        touch = st['touch']
        contact_R = float(np.clip(min(touch[0:2]) / E.TOUCH_REF, 0.0, 1.0))
        contact_L = float(np.clip(min(touch[2:4]) / E.TOUCH_REF, 0.0, 1.0))
        yaw_b = math.atan2(float(st['front'][0]), -float(st['front'][1]))
        new_tgt = {s: self.goal[s].copy() for s in ('right', 'left')}
        new_yaw = dict(self.yaw_base)
        grip_a = 0.0
        if self.phase == 'approach':
            i = min(10, self.step + 1)
            for s in ('right', 'left'):
                new_tgt[s] = self.start[s] + (self.goal[s] - self.start[s]) * (i / 10.0)
            if (self.step + 1 >= 12 and max(st['right']['dist'], st['left']['dist']) < 0.008) or self.step + 1 >= 26:
                self.phase = 'close'
                self.step = 0
                self.hold_ok = 0
        elif self.phase == 'close':
            if env._grip_cmd['right'] < 1.0 or env._grip_cmd['left'] < 1.0:
                grip_a = 1.0
            if contact_R > 0.5 and contact_L > 0.5:
                self.hold_ok += 1
            else:
                self.hold_ok = 0
            if (self.hold_ok >= 2 and env._grip_cmd['right'] >= 1.0 and env._grip_cmd['left'] >= 1.0) or self.step >= 60:
                self.phase = 'lift'
                self.step = 0
        elif self.phase == 'lift':
            i = min(10, self.step + 1)
            for s in ('right', 'left'):
                new_tgt[s] = self.goal[s].copy()
                new_tgt[s][2] = self.goal[s][2] + 0.01 * i
            if self.step + 1 >= 10:
                self.phase = 'rotate'
                self.step = 0
        elif self.phase == 'rotate':
            i = min(15, self.step + 1)
            for s in ('right', 'left'):
                new_tgt[s] = self.goal[s].copy()
                new_tgt[s][2] = self.goal[s][2] + 0.10
                new_yaw[s] = self.yaw_base[s] - self.yaw0_b * (i / 15.0)
            if (self.step + 1 >= 15 and abs(yaw_b) < 0.06) or self.step + 1 >= 30:
                self.phase = 'hold'
                self.step = 0
        elif self.phase == 'hold':
            for s in ('right', 'left'):
                new_tgt[s] = self.goal[s].copy()
                new_tgt[s][2] = self.goal[s][2] + 0.10
                new_yaw[s] = self.yaw_base[s] - self.yaw0_b
        for k, s in enumerate(('right', 'left')):
            cur_tgt = np.asarray(env._target_pos[s], dtype=float)
            cur_yaw = float(env._target_yaw[s])
            a[k * 5 + 0:k * 5 + 3] = np.clip((new_tgt[s] - cur_tgt) / E.ACT_POS, -1.0, 1.0)
            a[k * 5 + 3] = float(np.clip((new_yaw[s] - cur_yaw) / E.ACT_YAW, -1.0, 1.0))
            a[k * 5 + 4] = grip_a
        self.step += 1
        return a


def collect_demos(env, episodes, seed0=10000, noise=0.0, agent=None, policy_prob=0.0):
    """Collect (obs, expert_action) pairs. If agent is given, policy_prob of the steps execute
    the policy's action instead (DAgger) while the label remains the expert's corrective action."""
    data_obs, data_act, data_ret, stats = [], [], [], []
    rng = np.random.default_rng(seed0 + 999)
    for i in range(episodes):
        obs, _ = env.reset(seed=seed0 + i)
        ctrl = ExpertController(env)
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
                    nz = rng.normal(0.0, noise, 8)
                    a_exec[0:4] += nz[0:4]
                    a_exec[5:9] += nz[4:8]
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
                      'cos_front': info.get('cos_front'), 'up_z': info.get('up_z')})
        # keep labels from every step where the bottle is still upright (DAgger recovery states)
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
                data_obs.append(o)
                data_act.append(a_lab)
                data_ret.append(rt)
        print('[demo %3d] seed=%d success=%s steps=%s lift=%s front=%s up=%s ret=%.1f' % (
            i + 1, seed0 + i, info.get('success'), info.get('steps'), info.get('lift'),
            info.get('cos_front'), info.get('up_z'), ret), flush=True)
    return (np.asarray(data_obs, dtype=float), np.asarray(data_act, dtype=float),
            np.asarray(data_ret, dtype=float), stats)


def fit_policy(agent: PPOAgent, obs, act, ret, epochs=120, batch=128, lr_actor=1.5e-3, lr_critic=1.5e-3, seed=0):
    rng = np.random.default_rng(seed)
    n = len(obs)
    # actor regression
    params = []
    for i in range(len(agent.actor.W)):
        params.append(agent.actor.W[i]); params.append(agent.actor.b[i])
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for ep in range(epochs):
        perm = rng.permutation(n)
        tot = 0.0
        nb = 0
        for s in range(0, n, batch):
            mb = perm[s:s + batch]
            ob, ac = obs[mb], act[mb]
            mean, cache = agent.actor.forward(ob)
            err = mean - ac
            tot += float(np.mean(np.sum(err * err, axis=1)))
            nb += 1
            dout = 2.0 * err / len(mb)
            dW, db = agent.actor.backward(cache, dout)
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
    # critic regression on MC returns (successful episodes only)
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
        tot = 0.0
        nb = 0
        for s in range(0, n_c, batch):
            mb = perm[s:s + batch]
            ob, y = obs_c[mb], ret_c[mb]
            val, cache = agent.critic.forward(ob)
            err = val[:, 0] - y
            tot += float(np.mean(err * err))
            nb += 1
            dout = (2.0 * err / len(mb))[:, None]
            dW, db = agent.critic.backward(cache, dout)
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
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--noise', type=float, default=0.10, help='action noise injected while collecting demos (expert labels stay clean)')
    ap.add_argument('--dagger-iters', type=int, default=3)
    ap.add_argument('--dagger-episodes', type=int, default=12)
    ap.add_argument('--dagger-epochs', type=int, default=90)
    ap.add_argument('--policy-prob', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out-dir', type=str, default=os.path.join(PROJ, 'logs', 'dual_arm_bottle_rl_bc'))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    env = E.DualArmBottleEnv(seed=args.seed, max_steps=110)
    t0 = time.time()
    obs, act, ret, stats = collect_demos(env, args.episodes, seed0=10000, noise=args.noise)
    n_succ = sum(1 for s in stats if s['success'])
    print('[bc] demos: %d/%d successful, %d transitions, %.1fs' % (n_succ, len(stats), len(obs), time.time() - t0), flush=True)
    if n_succ == 0:
        raise SystemExit('no successful demonstrations collected')
    agent = PPOAgent(env.obs_dim, env.action_dim, log_std_init=-1.6, seed=args.seed)
    fit_policy(agent, obs, act, ret, epochs=args.epochs, lr_actor=1.5e-3, lr_critic=1.5e-3, seed=args.seed)
    agent.save(os.path.join(args.out_dir, 'bc_policy.npz'))
    for it in range(args.dagger_iters):
        o2, a2, r2, s2 = collect_demos(env, args.dagger_episodes, seed0=20000 + it * 1000,
                                       noise=0.05, agent=agent, policy_prob=args.policy_prob)
        n2 = sum(1 for s in s2 if s['success'])
        obs = np.concatenate([obs, o2], axis=0)
        act = np.concatenate([act, a2], axis=0)
        ret = np.concatenate([ret, r2], axis=0)
        print('[dagger %d] rollouts %d/%d successful, dataset %d transitions' % (it + 1, n2, len(s2), len(obs)), flush=True)
        fit_policy(agent, obs, act, ret, epochs=args.dagger_epochs, lr_actor=6e-4, lr_critic=6e-4, seed=args.seed + it + 1)
        agent.save(os.path.join(args.out_dir, 'bc_policy.npz'))
        agent.save(os.path.join(args.out_dir, 'bc_policy_iter%d.npz' % (it + 1)))
    out = os.path.join(args.out_dir, 'bc_policy.npz')
    print('[bc] saved', out, flush=True)


if __name__ == '__main__':
    main()
