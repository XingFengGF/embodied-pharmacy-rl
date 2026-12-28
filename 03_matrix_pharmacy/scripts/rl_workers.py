# -*- coding: utf-8 -*-
"""Persistent rollout workers for parallel PPO data collection (motrixsim CPU physics)."""
from __future__ import annotations

import os
import sys
import math

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
import dual_arm_bottle_env as E
from ppo_numpy import PPOAgent

_W = {}


def init_worker(worker_id, xml, yaw_range, jitter, max_steps, seed, task='pick', hidden=64):
    if task == 'carry':
        from dual_arm_carry_env import DualArmCarryEnv
        env = DualArmCarryEnv(xml=xml, seed=seed + 1000 * worker_id, max_steps=max_steps,
                              bottle_yaw_range=yaw_range, jitter=jitter)
    else:
        env = E.DualArmBottleEnv(xml=xml, seed=seed + 1000 * worker_id, max_steps=max_steps,
                                 bottle_yaw_range=yaw_range, jitter=jitter)
    _W['env'] = env
    _W['agent'] = PPOAgent(env.obs_dim, env.action_dim, hidden=hidden, seed=seed + worker_id)
    _W['rng'] = np.random.default_rng(seed + 77 * (worker_id + 1))


def ping(x):
    return int(x)


def _apply_params(agent, params):
    for tag, net in (('a', agent.actor), ('c', agent.critic)):
        for i in range(len(net.W)):
            net.W[i][:] = params['%s_W%d' % (tag, i)]
            net.b[i][:] = params['%s_b%d' % (tag, i)]
    agent.log_std[:] = params['log_std']


def rollout(task):
    """Run episodes with the given policy params; returns a list of per-episode dicts."""
    params, seeds, deterministic = task
    env = _W['env']
    agent = _W['agent']
    rng = _W['rng']
    _apply_params(agent, params)
    episodes = []
    for ep_seed in seeds:
        obs, _ = env.reset(seed=int(ep_seed))
        ep = {'obs': [], 'act': [], 'logp': [], 'val': [], 'rew': [], 'done': []}
        done = False
        ep_ret = 0.0
        info = {}
        while not done:
            a, logp, val = agent.act(obs, deterministic=deterministic, rng=rng)
            obs_next, r, done, info = env.step(a)
            ep['obs'].append(obs)
            ep['act'].append(np.asarray(a, dtype=float))  # raw sample: logp must match the stored action
            ep['logp'].append(logp)
            ep['val'].append(val)
            ep['rew'].append(r)
            ep['done'].append(done)
            ep_ret += r
            obs = obs_next
        ep['obs'] = np.asarray(ep['obs'], dtype=np.float32)
        ep['act'] = np.asarray(ep['act'], dtype=float)
        ep['logp'] = np.asarray(ep['logp'], dtype=float)
        ep['val'] = np.asarray(ep['val'], dtype=float)
        ep['rew'] = np.asarray(ep['rew'], dtype=float)
        ep['done'] = np.asarray(ep['done'], dtype=bool)
        ep['last_obs'] = np.asarray(obs, dtype=np.float32)
        ep['timeout'] = bool(info.get('timeout', False))
        ep['info'] = {k: info.get(k) for k in ('success', 'lift', 'cos_front', 'up_z', 'bottle_yaw_deg',
                                               'contact_R', 'contact_L', 'steps', 'dist_R', 'dist_L')}
        ep['info']['return'] = round(ep_ret, 3)
        episodes.append(ep)
    return episodes
