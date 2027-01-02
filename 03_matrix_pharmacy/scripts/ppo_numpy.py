# -*- coding: utf-8 -*-
"""Minimal PPO (clipped surrogate, GAE, Adam) in pure NumPy — no torch dependency.

Actor: MLP(obs -> 64 -> 64 -> act) tanh, Gaussian policy with state-independent log_std.
Critic: MLP(obs -> 64 -> 64 -> 1) tanh.
Works with the motrixsim venv (numpy only), small enough to train on CPU alongside physics.

Anti-collapse patch (2026-12-28, see anti_collapse_cfg.py):
- frozen obs normalization fitted on BC demos (stored in checkpoints, old ckpts still load)
- exploration std 0.04-0.20 on arm dims, 0.02-0.06 on gripper dims (init 0.10)
- PPO KL gate 0.02 (early stop) / KL rollback 0.08 (restore pre-update params)
- smaller entropy coef and KL anchor to the BC/DAgger reference policy
"""
from __future__ import annotations

import math
import os

import numpy as np

from anti_collapse_cfg import (ENT_COEF, KL_GATE, KL_REF_BETA, KL_ROLLBACK, LOG_STD_INIT,
                               init_log_std, log_std_bounds)

LOG2PI = math.log(2.0 * math.pi)


def obs_clip_limit(environ=None):
    """v37 (111号): normalized-obs clip in sigma units.

    EPR_V37_OBS_CLIP default 0 = NO clip, restoring the training
    distribution the v33 checkpoints were fitted under (the v34
    +-8 sigma clip was added after those ckpts and is one of the
    single-skill suspects). Set a positive value to clip at
    +-that many sigma; EPR_V37_OBS_CLIP=8 restores the v34-v36
    behaviour. Negative/unparseable = 0 (no clip). Read per call so
    ablations need no reload."""
    env = os.environ if environ is None else environ
    try:
        v = float(env.get('EPR_V37_OBS_CLIP', '0'))
    except (TypeError, ValueError):
        return 0.0
    return v if v > 0.0 else 0.0


class MLP:
    def __init__(self, sizes, rng, out_gain=1.0):
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            fan_in, fan_out = sizes[i], sizes[i + 1]
            gain = out_gain if i == len(sizes) - 2 else math.sqrt(2.0)
            w = rng.normal(0.0, 1.0, (fan_in, fan_out)) * (gain / math.sqrt(float(fan_in)))
            self.W.append(w)
            self.b.append(np.zeros(fan_out, dtype=float))

    def forward(self, x):
        a = x
        cache = [x]
        n = len(self.W)
        for i in range(n):
            z = a @ self.W[i] + self.b[i]
            a = np.tanh(z) if i < n - 1 else z
            cache.append(a)
        return a, cache

    def backward(self, cache, dout):
        n = len(self.W)
        dW = [None] * n
        db = [None] * n
        d = dout
        for i in range(n - 1, -1, -1):
            if i < n - 1:
                d = d * (1.0 - cache[i + 1] ** 2)
            dW[i] = cache[i].T @ d
            db[i] = d.sum(axis=0)
            if i > 0:
                d = d @ self.W[i].T
        return dW, db


class PPOAgent:
    def __init__(self, obs_dim, act_dim, hidden=64, lr=3e-4, gamma=0.98, lam=0.95,
                 clip=0.2, epochs=2, minibatch=128, ent_coef=ENT_COEF, vf_coef=0.5,
                 max_grad_norm=0.5, log_std_init=LOG_STD_INIT, seed=0, critic_obs_dim=None):
        rng = np.random.default_rng(seed)
        self.obs_dim, self.act_dim = int(obs_dim), int(act_dim)
        # asymmetric actor-critic: the critic may see extra privileged features (critic_obs_dim)
        self.critic_obs_dim = int(critic_obs_dim or obs_dim)
        self.actor = MLP([obs_dim, hidden, hidden, act_dim], rng, out_gain=0.01)
        self.critic = MLP([self.critic_obs_dim, hidden, hidden, 1], rng, out_gain=1.0)
        # anti-collapse PPO stabilisation (see anti_collapse_cfg.py)
        self.log_std_min, self.log_std_max = log_std_bounds(act_dim)
        if abs(float(log_std_init) - LOG_STD_INIT) < 1e-12:
            self.log_std = init_log_std(act_dim)
        else:
            self.log_std = np.clip(np.full(act_dim, float(log_std_init), dtype=float),
                                   self.log_std_min, self.log_std_max)
        self.gamma, self.lam, self.clip = float(gamma), float(lam), float(clip)
        self.epochs, self.minibatch = int(epochs), int(minibatch)
        self.ent_coef, self.vf_coef = float(ent_coef), float(vf_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.kl_gate = float(KL_GATE)
        self.kl_rollback = float(KL_ROLLBACK)
        self.kl_ref_beta = float(KL_REF_BETA)
        self.ref_actor = None
        # frozen observation normalization (fitted on BC demos; None = identity for old ckpts)
        self.obs_mean = None
        self.obs_std = None
        self.cobs_mean = None
        self.cobs_std = None
        self.lr = float(lr)
        self.lr_critic = float(lr) * 4.0
        self.vf_warm_epochs = 4
        self.beta1, self.beta2, self.eps = 0.9, 0.999, 1e-8
        self.t = 0
        # Adam state
        self.params = self._param_refs()
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]

    def _param_refs(self):
        refs = []
        for net in (self.actor, self.critic):
            for i in range(len(net.W)):
                refs.append(net.W[i])
                refs.append(net.b[i])
        refs.append(self.log_std)
        return refs

    # ------------------------------------------------------------------ obs normalization
    def set_obs_norm(self, obs, cobs=None):
        """Fit frozen mean/std on BC demo observations (actor obs, optionally critic obs).

        v34: std floor 0.05 (EPR_V34_OBS_STD_FLOOR overrides; <=0 restores
        the old 1e-3). Dims constant in demos (grasp candidate/wrist-count
        at curriculum 0) got std=1e-3, so chained curriculum-1 values
        normalized to 250-1000 sigma and saturated the policy."""
        floor = float(os.environ.get('EPR_V34_OBS_STD_FLOOR', '0.05'))
        if floor <= 0.0:
            floor = 1e-3
        obs = np.asarray(obs, dtype=float)
        self.obs_mean = obs.mean(axis=0)
        self.obs_std = np.clip(obs.std(axis=0), floor, 1e3)
        if cobs is not None and len(cobs) > 0:
            cobs = np.asarray(cobs, dtype=float)
            self.cobs_mean = cobs.mean(axis=0)
            self.cobs_std = np.clip(cobs.std(axis=0), floor, 1e3)
        else:
            self.cobs_mean, self.cobs_std = None, None

    def _norm_actor(self, obs):
        obs = np.asarray(obs, dtype=float)
        if self.obs_mean is None:
            return obs
        # v37: no clip by default (EPR_V37_OBS_CLIP, see
        # obs_clip_limit); =8 restores the v34 +-8 sigma defense for
        # checkpoints saved with 1e-3 std.
        z = (obs - self.obs_mean) / self.obs_std
        c = obs_clip_limit()
        return np.clip(z, -c, c) if c > 0.0 else z

    def _norm_critic(self, cobs):
        cobs = np.asarray(cobs, dtype=float)
        if self.cobs_mean is None:
            return cobs
        z = (cobs - self.cobs_mean) / self.cobs_std
        c = obs_clip_limit()
        return np.clip(z, -c, c) if c > 0.0 else z

    def actor_mean(self, obs):
        mean, _ = self.actor.forward(self._norm_actor(obs))
        return mean

    def critic_value(self, cobs):
        v, _ = self.critic.forward(self._norm_critic(cobs))
        return v[:, 0]

    def value(self, obs):
        v, _ = self.critic.forward(self._norm_critic(obs))
        return v[:, 0]

    def act(self, obs, deterministic=False, rng=None, critic_obs=None):
        obs = np.asarray(obs, dtype=float).reshape(1, -1)
        mean, _ = self.actor.forward(self._norm_actor(obs))
        mean = mean[0]
        # v33: critic_obs optional at eval (skill_selector does not pass
        # it); actor obs (254) fed to critic (288) crashed chained smoke.
        # Missing/mismatched critic obs -> value 0.0 (eval ignores it);
        # training paths pass matching critic_obs and are unaffected.
        co = None if critic_obs is None else np.asarray(
            critic_obs, dtype=float).reshape(1, -1)
        val = float(self.value(co)[0]) if (
            co is not None and co.shape[1] == self.critic_obs_dim) else 0.0
        if deterministic:
            return np.clip(mean, -1.0, 1.0), 0.0, val
        std = np.exp(self.log_std)
        rng = rng or np.random.default_rng()
        z = rng.normal(0.0, 1.0, self.act_dim)
        a = mean + std * z
        # the env executes clip(a, -1, 1): return the clipped action AND its own log-prob so the
        # stored logp always belongs to the executed action (epoch-0 ratio == 1, KL unbiased)
        a = np.clip(a, -1.0, 1.0)
        ze = (a - mean) / std
        logp = float(np.sum(-0.5 * ze * ze - self.log_std - 0.5 * LOG2PI))
        return a, logp, val

    def gae(self, rewards, values, dones, last_value=0.0):
        n = len(rewards)
        adv = np.zeros(n, dtype=float)
        last = 0.0
        for i in range(n - 1, -1, -1):
            next_v = last_value if i == n - 1 else values[i + 1]
            nonterminal = 1.0 - float(dones[i])
            delta = rewards[i] + self.gamma * next_v * nonterminal - values[i]
            last = delta + self.gamma * self.lam * nonterminal * last
            adv[i] = last
        ret = adv + values
        return adv, ret

    def _snapshot(self):
        return {
            'actor': [(w.copy(), b.copy()) for w, b in zip(self.actor.W, self.actor.b)],
            'critic': [(w.copy(), b.copy()) for w, b in zip(self.critic.W, self.critic.b)],
            'log_std': self.log_std.copy(),
            'm': [x.copy() for x in self.m],
            'v': [x.copy() for x in self.v],
            't': self.t,
        }

    def _restore(self, snap):
        for net, ws in ((self.actor, snap['actor']), (self.critic, snap['critic'])):
            for i, (wi, bi) in enumerate(ws):
                net.W[i][:] = wi
                net.b[i][:] = bi
        self.log_std[:] = snap['log_std']
        for a, b in zip(self.m, snap['m']):
            a[:] = b
        for a, b in zip(self.v, snap['v']):
            a[:] = b
        self.t = snap['t']
        self.params = self._param_refs()

    def update(self, obs, actions, logp_old, advantages, returns, critic_obs=None):
        obs = np.asarray(obs, dtype=float)
        actions = np.asarray(actions, dtype=float)
        logp_old = np.asarray(logp_old, dtype=float)
        advantages = np.asarray(advantages, dtype=float)
        returns = np.asarray(returns, dtype=float)
        cobs = None if critic_obs is None else np.asarray(critic_obs, dtype=float)
        # frozen normalization: forward everything in normalized space
        nobs = self._norm_actor(obs)
        ncobs = None if cobs is None else self._norm_critic(cobs)
        n = len(nobs)
        rng = np.random.default_rng(self.t + 12345)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        stats = {'pg_loss': 0.0, 'v_loss': 0.0, 'entropy': 0.0, 'kl': 0.0, 'clipfrac': 0.0,
                 'kl_ref': 0.0, 'kl_after': 0.0, 'rollback': 0.0,
                 'std': float(np.mean(np.exp(self.log_std)))}
        # snapshot for full-update rollback + old policy moments for the post-update KL
        snap = self._snapshot()
        mean_old, _ = self.actor.forward(nobs)
        std_old = np.exp(snap['log_std'])
        n_batches = 0
        # critic warm-up on the fresh returns (separate Adam state, larger lr) so the value
        # baseline is not wildly off (which would otherwise produce huge advantages)
        if ncobs is not None:
            cparams = []
            for i in range(len(self.critic.W)):
                cparams.append(self.critic.W[i])
                cparams.append(self.critic.b[i])
            cm = [np.zeros_like(p) for p in cparams]
            cv = [np.zeros_like(p) for p in cparams]
            ct = 0
            for _ in range(self.vf_warm_epochs):
                vperm = rng.permutation(n)
                for start in range(0, n, self.minibatch):
                    mb = vperm[start:start + self.minibatch]
                    if len(mb) < 4:
                        continue
                    v, vcache = self.critic.forward(ncobs[mb])
                    dv = (v[:, 0] - returns[mb]) * self.vf_coef / float(len(mb))
                    dW_c, db_c = self.critic.backward(vcache, dv[:, None])
                    grads = []
                    for i in range(len(dW_c)):
                        grads.append(dW_c[i])
                        grads.append(db_c[i])
                    gn = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
                    if gn > self.max_grad_norm:
                        sc = self.max_grad_norm / (gn + 1e-8)
                        grads = [g * sc for g in grads]
                    ct += 1
                    lr_t = self.lr_critic * math.sqrt(1.0 - self.beta2 ** ct) / (1.0 - self.beta1 ** ct)
                    for p, g, mm, vv in zip(cparams, grads, cm, cv):
                        mm *= self.beta1
                        mm += (1.0 - self.beta1) * g
                        vv *= self.beta2
                        vv += (1.0 - self.beta2) * (g * g)
                        p -= lr_t * mm / (np.sqrt(vv) + self.eps)
        stop = False
        for _ in range(self.epochs):
            epoch_kl = 0.0
            epoch_n = 0
            perm = rng.permutation(n)
            for start in range(0, n, self.minibatch):
                mb = perm[start:start + self.minibatch]
                if len(mb) < 4:
                    continue
                ob = nobs[mb]
                ac = actions[mb]
                lpo = logp_old[mb]
                adv = advantages[mb]
                ret = returns[mb]
                adv_n = adv
                std = np.exp(self.log_std)
                mean, acache = self.actor.forward(ob)
                z = (ac - mean) / std
                logp = np.sum(-0.5 * z * z - self.log_std - 0.5 * LOG2PI, axis=1)
                ratio = np.exp(np.clip(logp - lpo, -20.0, 20.0))
                unclipped = ratio * adv_n
                clipped = np.clip(ratio, 1.0 - self.clip, 1.0 + self.clip) * adv_n
                active = (unclipped <= clipped).astype(float)
                m = float(len(mb))
                dlogp = -(adv_n * ratio) * active / m                     # dL / dlogp per sample
                dmean = dlogp[:, None] * (ac - mean) / (std * std)
                if self.ref_actor is not None and self.kl_ref_beta > 0.0:
                    ref_mean, _ = self.ref_actor.forward(ob)
                    diff = mean - ref_mean
                    dmean = dmean + (self.kl_ref_beta / m) * diff / (std * std)
                    stats['kl_ref'] += float(0.5 * np.mean(np.sum(diff * diff / (std * std), axis=1)))
                dlogstd = np.sum(dlogp[:, None] * (z * z - 1.0), axis=0) - self.ent_coef
                dW_a, db_a = self.actor.backward(acache, dmean)

                v, vcache = self.critic.forward(ob if ncobs is None else ncobs[mb])
                dv = (v[:, 0] - ret) * self.vf_coef / m
                dW_c, db_c = self.critic.backward(vcache, dv[:, None])

                grads = []
                for i in range(len(dW_a)):
                    grads.append(dW_a[i])
                    grads.append(db_a[i])
                for i in range(len(dW_c)):
                    grads.append(dW_c[i])
                    grads.append(db_c[i])
                grads.append(dlogstd)
                gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
                if gnorm > self.max_grad_norm:
                    scale = self.max_grad_norm / (gnorm + 1e-8)
                    grads = [g * scale for g in grads]
                self.t += 1
                lr_t = self.lr * math.sqrt(1.0 - self.beta2 ** self.t) / (1.0 - self.beta1 ** self.t)
                for p, g, mm, vv in zip(self.params, grads, self.m, self.v):
                    mm *= self.beta1
                    mm += (1.0 - self.beta1) * g
                    vv *= self.beta2
                    vv += (1.0 - self.beta2) * (g * g)
                    p -= lr_t * mm / (np.sqrt(vv) + self.eps)

                stats['pg_loss'] += float(-np.mean(np.minimum(unclipped, clipped)))
                stats['v_loss'] += float(0.5 * np.mean((v[:, 0] - ret) ** 2))
                stats['entropy'] += float(np.sum(self.log_std + 0.5 * (1.0 + LOG2PI)))
                stats['kl'] += float(np.mean(lpo - logp))
                stats['clipfrac'] += float(np.mean(np.abs(ratio - 1.0) > self.clip))
                n_batches += 1
                epoch_kl += float(np.mean(lpo - logp))
                epoch_n += 1
                if epoch_n >= 2 and epoch_kl / epoch_n > self.kl_gate:
                    stop = True
                    break
            if stop or (epoch_n and epoch_kl / epoch_n > self.kl_gate):
                break
        for k in stats:
            if k not in ('rollback', 'std', 'kl_after'):
                stats[k] /= max(1, n_batches)
        # per-dim noise bounds (arm 0.04-0.20, gripper 0.02-0.06)
        self.log_std[:] = np.clip(self.log_std, self.log_std_min, self.log_std_max)
        # post-update KL(old || new) over the full batch: rollback the whole update if too large
        mean_new, _ = self.actor.forward(nobs)
        std_new = np.exp(self.log_std)
        kl_new = np.sum(np.log(std_new / std_old)[None, :] +
                        (std_old ** 2 + (mean_old - mean_new) ** 2) / (2.0 * std_new ** 2) - 0.5,
                        axis=1)
        kl_after = float(np.mean(kl_new))
        stats['kl_after'] = kl_after
        if kl_after > self.kl_rollback:
            self._restore(snap)
            stats['rollback'] = 1.0
            # keep the measured kl_after for logging (the params are restored, so the effective
            # KL after rollback is 0, but the printed value explains why the rollback happened)
        stats['std'] = float(np.mean(np.exp(self.log_std)))
        return stats

    def set_reference(self):
        """Snapshot the current actor as the BC/DAgger reference policy (KL anchor for PPO)."""
        ref = MLP([self.obs_dim, self.actor.W[0].shape[1], self.actor.W[1].shape[1], self.act_dim],
                  np.random.default_rng(0))
        for i in range(len(self.actor.W)):
            ref.W[i][:] = self.actor.W[i]
            ref.b[i][:] = self.actor.b[i]
        self.ref_actor = ref

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        data = {'log_std': self.log_std}
        for tag, net in (('a', self.actor), ('c', self.critic)):
            for i in range(len(net.W)):
                data['%s_W%d' % (tag, i)] = net.W[i]
                data['%s_b%d' % (tag, i)] = net.b[i]
        if self.obs_mean is not None:
            data['obs_mean'] = self.obs_mean
            data['obs_std'] = self.obs_std
        if self.cobs_mean is not None:
            data['cobs_mean'] = self.cobs_mean
            data['cobs_std'] = self.cobs_std
        np.savez(path, **data)

    def get_weights(self):
        """Snapshot of all parameters (for sending to parallel rollout workers)."""
        return {'log_std': self.log_std.copy(),
                'actor': [(w.copy(), b.copy()) for w, b in zip(self.actor.W, self.actor.b)],
                'critic': [(w.copy(), b.copy()) for w, b in zip(self.critic.W, self.critic.b)],
                'obs_mean': None if self.obs_mean is None else self.obs_mean.copy(),
                'obs_std': None if self.obs_std is None else self.obs_std.copy(),
                'cobs_mean': None if self.cobs_mean is None else self.cobs_mean.copy(),
                'cobs_std': None if self.cobs_std is None else self.cobs_std.copy()}

    def set_weights(self, w):
        self.log_std[:] = w['log_std']
        for net, ws in ((self.actor, w['actor']), (self.critic, w['critic'])):
            for i, (wi, bi) in enumerate(ws):
                net.W[i][:] = wi
                net.b[i][:] = bi
        self.obs_mean = None if w.get('obs_mean') is None else np.asarray(w['obs_mean'], dtype=float).copy()
        self.obs_std = None if w.get('obs_std') is None else np.asarray(w['obs_std'], dtype=float).copy()
        self.cobs_mean = None if w.get('cobs_mean') is None else np.asarray(w['cobs_mean'], dtype=float).copy()
        self.cobs_std = None if w.get('cobs_std') is None else np.asarray(w['cobs_std'], dtype=float).copy()
        self.params = self._param_refs()

    def load(self, path):
        z = np.load(path)
        self.log_std = np.asarray(z['log_std'], dtype=float).copy()
        for tag, net in (('a', self.actor), ('c', self.critic)):
            for i in range(len(net.W)):
                net.W[i][:] = z['%s_W%d' % (tag, i)]
                net.b[i][:] = z['%s_b%d' % (tag, i)]
        # old checkpoints have no normalization stats -> identity normalization
        self.obs_mean = np.asarray(z['obs_mean'], dtype=float).copy() if 'obs_mean' in z.files else None
        self.obs_std = np.asarray(z['obs_std'], dtype=float).copy() if 'obs_std' in z.files else None
        self.cobs_mean = np.asarray(z['cobs_mean'], dtype=float).copy() if 'cobs_mean' in z.files else None
        self.cobs_std = np.asarray(z['cobs_std'], dtype=float).copy() if 'cobs_std' in z.files else None
        self.params = self._param_refs()
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
