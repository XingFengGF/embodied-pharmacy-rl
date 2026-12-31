# -*- coding: utf-8 -*-
"""Clutter grasping RL: expert BC warm-start + DAgger + PPO (asymmetric actor-critic) + live view.

Live windows (unless --no-gui / --no-monitor):
  * MotrixSim 3D window: G1 at the bin; gizmos: focus object front (green/orange) & up (cyan),
    target pad (orange sphere)
  * monitor (matplotlib): return / success rate / milestone flags / force, and the wrist camera
    frame with YOLO boxes (what the actor actually perceives)

Every run writes its own folder: logs/clutter_rl/run_<timestamp>/
  config.json, metrics.csv, eval.csv, bc_data.npz, ckpt_bc.npz, ckpt_ppo_*.npz, frames/*.png

Run (motrixsim venv python, e.g. set as <SIM_PY>):
  & '<SIM_PY>' scripts/train_clutter_rl.py --bc-episodes 4 --updates 2
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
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

from clutter_env import ClutterEnv, ACT_DIM, OBS_DIM, CRITIC_OBS_DIM
from skill_cfg import ppo_gate_report  # v9: PPO fine-tune gate (doc 22)
from clutter_expert import ClutterExpert
from ppo_numpy import PPOAgent
from anti_collapse_cfg import (BC_WEIGHTS, DAGGER_EPISODES, DAGGER_EVAL_EPISODES, DAGGER_ITERS,
                               KL_REF_BETA, LOG_STD_INIT, PPO_EVAL_EPISODES, PPO_EVAL_EVERY,
                               PPO_EVAL_SEED0, PPO_LR, PPO_MIN_GRASP_RATE, PPO_PATIENCE_EVALS,
                               TRAIN_BC_EPISODES, TRAIN_BC_EPOCHS, TRAIN_CURRICULUM,
                               TRAIN_EPISODES_PER_UPDATE, TRAIN_HIDDEN, TRAIN_MAX_STEPS,
                               TRAIN_UPDATES, dagger_policy_prob, dagger_quality_gate,
                               dagger_score_key, should_run_ppo, weighted_huber_loss_and_grad)

GAMMA_BC = 0.99


# ---------------------------------------------------------------------- parallel env workers
def _rollout_episode(env, agent, seed, curriculum, max_steps, rng, deterministic=False,
                     live=None, live_curve_out=None):
    """One policy episode; the main process attaches the live view, workers run it headless."""
    obs, info = env.reset(seed=seed, curriculum=curriculum)
    ep_obs, ep_cobs, ep_act, ep_logp, ep_val, ep_rew = [], [], [], [], [], []
    curve = []
    while not env.done:
        a, logp, val = agent.act(obs, deterministic=deterministic, rng=rng, critic_obs=env.critic_obs)
        a_exec = np.clip(a, -1.0, 1.0)
        ep_obs.append(obs.copy()); ep_cobs.append(env.critic_obs.copy())
        ep_act.append(a_exec); ep_logp.append(logp); ep_val.append(val)
        obs, r, done, info = env.step(a_exec)
        ep_rew.append(r)
        curve.append(float(info.get('phi', 0.0)))
        if live is not None:
            live.frame()
            live.on_step(env, a_exec)
            live.draw()
        if info['steps'] >= max_steps:
            break
    tot = float(sum(ep_rew))
    force = float(max(env.forces['right'].max(), env.forces['left'].max()))
    # a max-step timeout is a truncation, not a terminal state: bootstrap the last value from
    # the final critic observation instead of treating it as zero
    truncated = bool(not info.get('success') and info.get('fail') == 'timeout')
    last_val = float(agent.value(np.asarray(env.critic_obs)[None])[0]) if truncated else 0.0
    stat = {'seed': seed, 'success': bool(info.get('success')), 'return': round(tot, 2),
            'steps': info.get('steps'), 'phi': round(float(info.get('phi', 0.0)), 3),
            'fail': info.get('fail'), 'milestones': info.get('milestones', []),
            'placed': info.get('placed'), 'force': round(force, 2)}
    if live is not None:
        live.log_episode(tot, info, tag='eval' if deterministic else 'ppo', force=force)
        if live_curve_out is not None:
            live_curve_out.clear(); live_curve_out.extend(curve)
        live.draw(live_curve_out)
    return {'obs': np.asarray(ep_obs), 'cobs': np.asarray(ep_cobs), 'act': np.asarray(ep_act),
            'logp': np.asarray(ep_logp), 'val': np.asarray(ep_val), 'rew': np.asarray(ep_rew),
            'curve': curve, 'stat': stat, 'force': force, 'truncated': truncated,
            'last_val': last_val}


def _demo_episode(env, expert, agent, seed, curriculum, max_steps, noise, policy_prob, rng,
                  live=None):
    """One expert (optionally DAgger-mixed) episode -> transitions with return-to-go."""
    obs, info = env.reset(seed=seed, curriculum=curriculum)
    expert.reset()
    ep_obs, ep_cobs, ep_act, ep_rew = [], [], [], []
    while not env.done:
        use_policy = (agent is not None) and (rng.random() < policy_prob)
        if use_policy:
            # DAgger label: expert action at this (policy-visited) state; the expert state
            # machine must NOT advance because its own action was not executed
            a_pol, _, _ = agent.act(obs, deterministic=False, rng=rng, critic_obs=env.critic_obs)
            a_exec = np.clip(a_pol, -1.0, 1.0)
            a_exp = expert.act(env, advance=False)
        else:
            a_exp = expert.act(env)
            a_exec = np.clip(a_exp, -1.0, 1.0)
            if noise > 0.0:
                a_exec = np.clip(a_exec + rng.normal(0.0, noise, ACT_DIM), -1.0, 1.0)
        ep_obs.append(obs.copy()); ep_cobs.append(env.critic_obs.copy())
        ep_act.append(np.clip(a_exp, -1.0, 1.0))
        obs, r, done, info = env.step(a_exec)
        ep_rew.append(r)
        if info['steps'] >= max_steps:
            break
        if live is not None:
            live.frame()
            live.on_step(env, a_exec)
            live.draw()
        # expert sequence finished: cut a failure short, let a placement finish its hold
        if expert.phase == 'done' and (expert.failed or expert.t_phase > 25):
            break
    tot = float(sum(ep_rew))
    ok = bool(info.get('success'))
    if ok:
        g, rs = 0.0, []
        for r in reversed(ep_rew):
            g = r + GAMMA_BC * g
            rs.append(g)
        rets = rs[::-1]
    else:
        rets = [float('nan')] * len(ep_rew)
    force = float(max(env.forces['right'].max(), env.forces['left'].max()))
    stat = {'seed': seed, 'success': ok, 'return': round(tot, 2), 'steps': info.get('steps'),
            'phi': round(float(info.get('phi', 0.0)), 3), 'fail': info.get('fail'),
            'milestones': info.get('milestones', []), 'placed': info.get('placed'),
            'force': round(force, 2)}
    return {'obs': np.asarray(ep_obs), 'cobs': np.asarray(ep_cobs), 'act': np.asarray(ep_act),
            'ret': np.asarray(rets), 'stat': stat, 'force': force}


def _worker_main(conn, env_kwargs, agent_kwargs):
    """Subprocess: owns one headless ClutterEnv and runs whole episodes on request."""
    env = None
    expert = None
    agent = PPOAgent(**agent_kwargs)
    try:
        env = ClutterEnv(**env_kwargs)
        expert = ClutterExpert(env)
        conn.send(('ready',))
        while True:
            cmd = conn.recv()
            if cmd is None or cmd[0] == 'close':
                break
            tag = cmd[0]
            if tag == 'weights':
                agent.set_weights(cmd[1])
                continue
            if tag == 'ppo':
                _, seed, curriculum, max_steps, deterministic = cmd
                res = _rollout_episode(env, agent, seed, curriculum, max_steps,
                                       np.random.default_rng(seed + 99), deterministic)
            elif tag == 'demo':
                _, seed, curriculum, max_steps, noise, policy_prob = cmd
                res = _demo_episode(env, expert, agent, seed, curriculum, max_steps, noise,
                                    policy_prob, np.random.default_rng(seed + 777))
            else:
                continue
            conn.send(res)
    except Exception:
        import traceback
        try:
            conn.send({'error': traceback.format_exc()})
        except Exception:
            pass
    finally:
        try:
            if env is not None:
                env.close()
        except Exception:
            pass


def start_workers(n, env_kwargs, agent_kwargs):
    """Spawn n background env processes (each with its own headless renderer + GPU YOLO client).
    The renderers are built one after another (waits for each worker's 'ready'): loading several
    scenes at the same time makes the render app's load-model channel time out."""
    ctx = mp.get_context('spawn')
    pool = []
    for k in range(int(n)):
        parent, child = ctx.Pipe()
        p = ctx.Process(target=_worker_main, args=(child, env_kwargs, agent_kwargs), daemon=True)
        p.start()
        msg = parent.recv() if parent.poll(120.0) else None
        if not msg or msg[0] != 'ready':
            print('[pool] worker %d failed to start: %r' % (k + 1, msg), flush=True)
            try:
                p.kill()
            except Exception:
                pass
            break
        pool.append({'proc': p, 'conn': parent})
        print('[pool] worker %d/%d ready' % (k + 1, n), flush=True)
    return pool


def stop_workers(pool):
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


# ---------------------------------------------------------------------- demos
def collect_demos(env, expert, episodes, seed0=1000, curriculum=2, noise=0.0, agent=None,
                  policy_prob=0.0, max_steps=1600, min_success=0, max_episodes=None, live=None,
                  pool=None, success_only=False):
    """Run the expert (optionally mixed with the policy for DAgger).  If min_success > 0 keep
    going past `episodes` (up to max_episodes) until enough successful episodes are collected,
    because only successful episodes give a return-to-go for the critic.  With a worker pool the
    episodes run in parallel: the main env runs the first one (live view), workers the rest."""
    rng = np.random.default_rng(seed0 + 777)
    data = {'obs': [], 'cobs': [], 'act': [], 'ret': [], 'rew': [], 'stats': []}
    n_ok = 0
    max_ep = int(max_episodes) if max_episodes else max(episodes, episodes * 3)
    i = 0
    while i < episodes or (n_ok < min_success and i < max_ep):
        need = (max_ep - i) if n_ok < min_success else (episodes - i)
        batch = 1 if not pool else min(max(1, need), 1 + len(pool))
        seeds = [seed0 + i + j for j in range(batch)]
        i += batch
        results = {}
        if pool and batch > 1:
            if agent is not None:
                for w in pool:
                    w['conn'].send(('weights', agent.get_weights()))
            for j, sd in enumerate(seeds[1:]):
                pool[j % len(pool)]['conn'].send(
                    ('demo', sd, curriculum, max_steps, noise,
                     policy_prob if agent is not None else 0.0))
            results[seeds[0]] = _demo_episode(env, expert, agent, seeds[0], curriculum, max_steps,
                                              noise, policy_prob, rng, live=live)
            for j, sd in enumerate(seeds[1:]):
                res = pool[j % len(pool)]['conn'].recv()
                if 'error' in res:
                    raise RuntimeError(res['error'])
                results[sd] = res
        else:
            for sd in seeds:
                results[sd] = _demo_episode(env, expert, agent, sd, curriculum, max_steps, noise,
                                            policy_prob, rng, live=live)
        for k, sd in enumerate(seeds):
            res = results[sd]
            st = res['stat']
            # failed expert episodes end in a timeout on a stuck/tilted box; their transitions
            # teach the policy the stuck loop rather than a return-to-go, so BC can drop them
            if (not success_only) or st['success']:
                data['obs'] += list(res['obs']); data['cobs'] += list(res['cobs'])
                data['act'] += list(res['act']); data['ret'] += list(res['ret'])
                data['rew'] += [0.0] * len(res['obs'])
            data['stats'].append(st)
            n_ok += int(st['success'])
            print('[demo %2d seed=%d] %s steps=%s ret=%.1f phi=%.2f fail=%s ms=%s' % (
                sd - seed0 + 1, sd, 'SUCCESS' if st['success'] else 'fail', st['steps'],
                st['return'], st['phi'], st['fail'], st['milestones']), flush=True)
            if live is not None and k > 0:
                live.log_episode(st['return'], st, tag='demo', force=res.get('force'))
                live.draw(force=True)
    data['n_ok'] = n_ok
    return data


def fit_policy(agent, obs, cobs, act, ret, epochs=80, batch=128, lr_actor=1.5e-3, lr_critic=1.5e-3,
               seed=0, tag='bc', val_obs=None, val_act=None, sample_weight=None):
    """Actor BC + critic value fit. If val_obs/val_act (clean expert demos) are given, the best
    actor snapshot is selected by MSE on that validation set (including the epoch-0 network),
    not by the training loss on the mixed dataset."""
    rng = np.random.default_rng(seed)
    n = len(obs)
    # v14: optional per-sample BC weight (transition-window samples x2).
    # Normalised to mean 1 so lr/loss scale are unchanged; None = old path.
    sw = None
    if sample_weight is not None and len(sample_weight) == n and n:
        sw = np.asarray(sample_weight, dtype=float)
        sw = sw / max(float(sw.mean()), 1e-9)
    # anti-collapse: fit on the frozen normalized observations (stats fitted on BC demos)
    nobs = agent._norm_actor(obs)
    ncobs = agent._norm_critic(cobs)

    def _val_mse(ob, ac):
        m, _ = agent.actor.forward(agent._norm_actor(np.asarray(ob, dtype=float)))
        return float(np.mean((m - ac) ** 2))

    def _adam(params, grads, m, v, t, lr):
        lr_t = lr * math.sqrt(1 - 0.999 ** t) / (1 - 0.9 ** t)
        for p, g, mm, vv in zip(params, grads, m, v):
            mm *= 0.9; mm += 0.1 * g
            vv *= 0.999; vv += 0.001 * (g * g)
            p -= lr_t * mm / (np.sqrt(vv) + 1e-8)

    def _grads(net, dW, db):
        out = []
        for i in range(len(dW)):
            out.append(dW[i]); out.append(db[i])
        gn = math.sqrt(sum(float(np.sum(g * g)) for g in out))
        if gn > 1.0:
            out = [g / (gn + 1e-8) for g in out]
        return out

    # actor
    params = []
    for i in range(len(agent.actor.W)):
        params.append(agent.actor.W[i]); params.append(agent.actor.b[i])
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    use_val = val_obs is not None and len(val_obs) > 0
    if use_val:
        # epoch-0 snapshot (pre-update network) is a candidate so the fit can never end worse
        # than the network it started from on the clean demos
        best_mse = _val_mse(val_obs, val_act)
        best_snap = ([w.copy() for w in agent.actor.W], [b.copy() for b in agent.actor.b])
    else:
        best_mse, best_snap = float('inf'), None
    t = 0
    for ep in range(epochs):
        perm = rng.permutation(n)
        tot, nb = 0.0, 0
        for s in range(0, n, batch):
            mb = perm[s:s + batch]
            # round 3: small normalized-obs noise so the policy tolerates perception jitter
            noisy = nobs[mb] + rng.normal(0.0, 0.02, size=nobs[mb].shape)
            mean, cache = agent.actor.forward(noisy)
            # anti-collapse: weighted Huber (pos 2, rot 1, gripper 4) instead of plain MSE
            loss, dmean = weighted_huber_loss_and_grad(mean, act[mb], BC_WEIGHTS)
            if sw is not None:
                dmean = dmean * sw[mb][:, None]
            tot += loss
            nb += 1
            dW, db = agent.actor.backward(cache, dmean)
            t += 1
            _adam(params, _grads(agent.actor, dW, db), m, v, t, lr_actor)
        mse = tot / max(1, nb)
        sel = _val_mse(val_obs, val_act) if use_val else mse
        if sel < best_mse:
            best_mse = sel
            best_snap = ([w.copy() for w in agent.actor.W], [b.copy() for b in agent.actor.b])
        if ep % 20 == 0 or ep == epochs - 1:
            print('[%s actor] epoch %3d huber %.4f%s' % (
                tag, ep, mse, ('  val_mse %.4f' % sel) if use_val else ''), flush=True)
    for w, s in zip(agent.actor.W, best_snap[0]):
        w[:] = s
    for b, s in zip(agent.actor.b, best_snap[1]):
        b[:] = s
    print('[%s actor] best %s loss %.4f' % (tag, 'val' if use_val else 'train', best_mse), flush=True)
    # critic (on critic obs with GT features)
    mask = np.isfinite(ret)
    oc, rc = ncobs[mask], ret[mask]
    if len(oc) >= 8:
        params = []
        for i in range(len(agent.critic.W)):
            params.append(agent.critic.W[i]); params.append(agent.critic.b[i])
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        for ep in range(max(20, epochs // 2)):
            perm = rng.permutation(len(oc))
            tot, nb = 0.0, 0
            for s in range(0, len(oc), batch):
                mb = perm[s:s + batch]
                val, cache = agent.critic.forward(oc[mb])
                err = val[:, 0] - rc[mb]
                tot += float(np.mean(err * err)); nb += 1
                dW, db = agent.critic.backward(cache, (2.0 * err / len(mb))[:, None])
                t += 1
                _adam(params, _grads(agent.critic, dW, db), m, v, t, lr_critic)
            if ep % 20 == 0 or ep == max(20, epochs // 2) - 1:
                print('[%s critic] epoch %3d mse %.1f' % (tag, ep, tot / max(1, nb)), flush=True)


# ---------------------------------------------------------------------- GPU YOLO worker
def _find_yolo_py(preferred=None):
    """Locate the CUDA-capable YOLO worker interpreter without a machine-specific path.

    优先级：命令行 --yolo-py（本函数 preferred）→ 环境变量 YOLO_PY（解释器全路径）→
    YOLO_VENV（venv 根目录，拼 Scripts/bin）→ PROJ / 仓库根 / 仓库根上一级 / 上两级的
    medicine_yolo|04_medicine_yolo 下的 .venv|venv → 找不到返回 None（调用方回退 CPU）。"""
    exe = os.path.join('Scripts', 'python.exe') if os.name == 'nt' else os.path.join('bin', 'python')
    cands = []
    for tag, val in (('--yolo-py', preferred), ('YOLO_PY', os.environ.get('YOLO_PY', ''))):
        val = (val or '').strip()
        if val:
            if os.path.isfile(val):
                return val
            print('[yolo-gpu] %s=%r is not an existing file, trying other candidates' % (tag, val),
                  flush=True)
    yolo_venv = os.environ.get('YOLO_VENV', '').strip()
    if yolo_venv:
        cands.append(yolo_venv if os.path.isfile(yolo_venv) else os.path.join(yolo_venv, exe))
    repo_root = os.path.normpath(os.path.join(PROJ, '..'))
    bases = [PROJ, repo_root, os.path.normpath(os.path.join(repo_root, '..')),
             os.path.normpath(os.path.join(repo_root, '..', '..'))]
    seen = set()
    for base in bases:
        if not base or base in seen:
            continue
        seen.add(base)
        for sub in ('medicine_yolo', '04_medicine_yolo'):
            for vdir in ('.venv', 'venv'):
                cands.append(os.path.join(base, sub, vdir, exe))
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


def start_yolo_gpu(model_path, port=47811, yolo_py=None):
    """The motrixsim venv's onnxruntime is CPU-only; launch the CUDA worker (YOLO venv, which
    has onnxruntime-gpu) and point OnnxYolo at it through YOLO_GPU_ENDPOINT."""
    found_py = _find_yolo_py(yolo_py)
    worker = os.path.join(SCRIPTS, 'yolo_gpu_worker.py')
    if found_py is None:
        print('[yolo-gpu] no CUDA YOLO interpreter found: pass --yolo-py <yolo_venv python.exe> '
              'or set env YOLO_PY=<python.exe> / YOLO_VENV=<venv dir>; '
              'falling back to CPU onnxruntime', flush=True)
        return None
    if not (os.path.isfile(found_py) and os.path.isfile(worker) and os.path.isfile(model_path)):
        return None
    print('[yolo-gpu] worker python =', found_py, flush=True)
    yolo_py = found_py
    env = dict(os.environ)
    env['YOLO_MODEL_PATH'] = model_path
    p = subprocess.Popen([yolo_py, worker, str(port)], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', env=env)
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
        print('[yolo-gpu] worker failed to start, falling back to CPU onnxruntime', flush=True)
        try:
            p.kill()
        except Exception:
            pass
        return None
    os.environ['YOLO_GPU_ENDPOINT'] = '127.0.0.1:%d' % port
    # keep draining the worker's stdout: its micro-batch stats show up in the console log and the
    # pipe can never fill up and block the worker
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


# ---------------------------------------------------------------------- live view
class ClutterLiveView:
    def __init__(self, env, use_gui=True, use_monitor=True):
        self.env = env
        self.render = env.render if (use_gui and env.render is not None) else None
        self.own_render = None
        self.Color = None
        if use_gui and self.render is None:
            from motrixsim.render import RenderApp, Color
            self.Color = Color
            self.own_render = RenderApp('warn')
            try:
                from motrixsim.render import RenderSettings
                rs = RenderSettings(simplify_render_mesh=True, enable_oit=False,
                                    share_lights_between_envs=False,
                                    enable_ssgi=False, enable_ssao=False, enable_shadow=False)
                self.own_render.launch(env.model, render_settings=rs)
            except Exception as exc:
                print('[view] render settings not applied:', repr(exc), flush=True)
                self.own_render.launch(env.model)
            self.render = self.own_render
        if self.render is not None:
            try:
                if self.Color is None:
                    from motrixsim.render import Color
                    self.Color = Color
                self.render.system_camera.set_view(lookat=[1.28, 2.44, 0.86], distance=1.45,
                                                   elevation=-24.0, azimuth=90.0)
            except Exception as exc:
                print('[view] set_view failed:', exc, flush=True)
        self.fig = None
        self.plt = None
        self.hist = {'ep': [], 'ret': [], 'succ': [], 'phi': [], 'grasp': [], 'lift': [], 'orient': [],
                     'force': [], 'tag': []}
        # rolling per-step sensor history (every channel of the robot's own sensors)
        self.N_HIST = 300
        self.s = {k: [] for k in ('step', 'fR0', 'fR1', 'fL0', 'fL1', 'qR', 'qL', 'gR', 'gL', 'cmdR',
                                  'tcp', 'vel', 'aw', 'phi', 'upz', 'cosf', 'held')}
        self.ep_step = 0
        self._frame_i = 0
        self.stage = 'init'
        self._last_draw = 0.0
        self._dirty = True
        self._draw_interval = 0.20   # seconds between monitor redraws (keeps the GUI responsive)
        # the dashboard lives in its own process (another CPU core): drawing a 12-panel figure
        # takes ~0.2 s on this machine, which inside the loop made every step feel frozen
        self.mq = None
        self.mon = None
        if use_monitor:
            try:
                import multiprocessing as mp
                from live_monitor import _monitor_proc
                self.mq = mp.get_context('spawn').Queue(maxsize=2)
                self.mon = mp.get_context('spawn').Process(target=_monitor_proc, args=(self.mq,), daemon=True)
                self.mon.start()
            except Exception as exc:
                print('[view] monitor disabled:', exc, flush=True)
                self.mq = None
                self.mon = None

    def alive(self):
        if self.render is None:
            return True
        try:
            return not self.render.is_closed()
        except Exception:
            return True

    def frame(self):
        if self.render is None:
            return
        # syncing the 3D preview every step saturates the render thread and makes the wrist
        # camera capture inside env.step wait behind it (~220 ms/step vs ~50 ms/step at 1/3)
        self._frame_i += 1
        if self._frame_i % 3 != 0:
            return
        try:
            giz = self.render.gizmos
            C = self.Color
            env = self.env
            for s_arm in ('right', 'left'):
                f_arm = env.focus.get(s_arm)
                if f_arm is not None and f_arm in env.gt:
                    p, R = env.gt[f_arm]
                    front = -R[:, 1]
                    up = R[:, 2]
                    fcol = C.rgb(0.1, 0.95, 0.3) if (-front[1]) > 0.94 else C.rgb(1.0, 0.55, 0.1)
                    ucol = C.rgb(0.2, 0.8, 1.0) if up[2] > 0.97 else C.rgb(1.0, 0.2, 0.2)
                    giz.draw_arrow(start=p, end=p + front * 0.08, color=fcol)
                    giz.draw_arrow(start=p, end=p + up * 0.07, color=ucol)
            for sl in env.slots:
                col = C.rgb(1.0, 0.45, 0.05) if sl['arm'] == 'left' else C.rgb(0.1, 0.45, 1.0)
                giz.draw_sphere(0.012, np.array([sl['xy'][0], sl['xy'][1], sl['z'] + 0.004]), color=col)
            self.render.sync(env.data)
        except Exception as exc:
            print('[view] frame failed:', repr(exc), flush=True)
            self.render = None

    def on_step(self, env, action=None):
        """Record one control step of every sensor channel (robot's own sensors only:
        joint encoders, finger contact forces, gripper opening, TCP pose/speed, wrist camera)."""
        s = self.s
        self.ep_step += 1
        s['step'].append(self.ep_step)
        fr, fl = env.forces['right'], env.forces['left']
        s['fR0'].append(float(fr[0])); s['fR1'].append(float(fr[1]))
        s['fL0'].append(float(fl[0])); s['fL1'].append(float(fl[1]))
        s['qR'].append(np.asarray(env._q_arm('right'), dtype=float).copy())
        s['qL'].append(np.asarray(env._q_arm('left'), dtype=float).copy())
        s['gR'].append(float(env.grip_q['right'])); s['gL'].append(float(env.grip_q['left']))
        s['cmdR'].append(0.5 * (float(action[6]) + 1.0) if action is not None else np.nan)
        s['tcp'].append(np.asarray(env.tcp['right'], dtype=float).copy())
        s['vel'].append(float(np.linalg.norm(env.tcp_vel['right'])))
        aw = env.Rtcp['right'] @ env.ik.arm['right']['B_l'][:, 0]
        s['aw'].append(np.asarray(aw, dtype=float).copy())
        s['phi'].append(float(env.phi))
        f = env.focus.get('right')
        if f is not None and f in env.gt:
            R = env.gt[f][1]
            s['upz'].append(float(R[2, 2])); s['cosf'].append(float(-R[1, 1]))
            s['held'].append(1.0 if f in env.held else 0.0)
        else:
            s['upz'].append(np.nan); s['cosf'].append(np.nan); s['held'].append(0.0)
        for v in s.values():
            if len(v) > self.N_HIST:
                del v[0]
        self._dirty = True
        self._push(env)

    def log_episode(self, ret, info, tag='ppo', force=None):
        self.ep_step = 0
        self.hist['ep'].append(len(self.hist['ep']) + 1)
        self.hist['ret'].append(ret)
        self.hist['succ'].append(1.0 if info.get('success') else 0.0)
        self.hist['phi'].append(float(info.get('phi', 0.0)))
        ms = set(info.get('milestones') or [])
        self.hist['grasp'].append(1.0 if 'grasp' in ms else 0.0)
        self.hist['lift'].append(1.0 if 'lift' in ms else 0.0)
        self.hist['orient'].append(1.0 if 'orient' in ms else 0.0)
        if force is None:
            force = float(max(self.env.forces['right'].max(), self.env.forces['left'].max()))
        self.hist['force'].append(float(force))
        self.hist['tag'].append(tag)

    def draw(self, live_curve=None, force=False):
        if self.mq is None:
            return
        if force or live_curve is not None:
            self._push(self.env, live_curve)

    def _text(self, env):
        f = env.focus.get('right')
        kind_f = env.kind[f] if (f and f in env.kind) else 'box'
        s = self.s
        lines = ['阶段 %s  回合 %d  步 %d/%d  held %s' % (
            self.stage, len(self.hist['ep']), self.ep_step, env.max_steps, ','.join(sorted(env.held)) or '-'),
            'focus: %s (%s)' % (f, kind_f)]
        if f is not None and f in env.gt:
            pp, R = env.gt[f]
            lines.append('  GT (%.3f,%.3f,%.3f) up %.3f cosF %.3f' % (pp[0], pp[1], pp[2], R[2, 2], -R[1, 1]))
        lines.append('Phi %.3f  里程碑 %s' % (env.phi, ','.join(sorted(env.milestones)) or '-'))
        lines.append('力 R(%.1f,%.1f) L(%.1f,%.1f)  safe %.0f crush %.0f' % (
            env.forces['right'][0], env.forces['right'][1], env.forces['left'][0], env.forces['left'][1],
            env.F_safe[kind_f], env.F_crush[kind_f]))
        aw = env.Rtcp['right'] @ env.ik.arm['right']['B_l'][:, 0]
        lines.append('夹爪 qR %.3f cmdR %.2f qL %.3f' % (
            env.grip_q['right'], s['cmdR'][-1] if s['cmdR'] else 0.0, env.grip_q['left']))
        lines.append('TCP R (%.3f,%.3f,%.3f) |v| %.3f' % (
            env.tcp['right'][0], env.tcp['right'][1], env.tcp['right'][2], s['vel'][-1] if s['vel'] else 0.0))
        lines.append('  approach (%.2f,%.2f,%.2f) yaw %.0f°' % (aw[0], aw[1], aw[2],
                                                              np.degrees(np.arctan2(aw[0], aw[1]))))
        lines.append('课程 %d 物体 %d 感知 %d (raw %d)' % (
            env.curriculum, len(env.active), len(env.perc_objects), getattr(env, 'perc_raw', 0)))
        for t in env.perc_objects[:4]:
            lines.append(' %s(%.3f,%.3f,%.3f) t%.3f c%.2f f%.2f u%.2f' % (
                t['kind'][:1].upper(), t['center'][0], t['center'][1], t['center'][2],
                float(t['top_z']) if t.get('top_z') is not None else -1.0, t['conf'], t['front_conf'], t['up'][2]))
        return '\n'.join(lines)

    def _push(self, env, live_curve=None):
        if self.mq is None:
            return
        try:
            objs = list(env.perc_objects)[:6]
            boxes = []
            for t in objs:
                if t.get('bbox') is not None:
                    x1, y1, x2, y2 = t['bbox']
                    boxes.append((x1, y1, x2, y2, t['kind'], '%s %.2f fc%.1f' % (t['kind'][:1], t['conf'], t['front_conf'])))
            bars = []
            for k in range(4):
                if k < len(objs):
                    t = objs[k]
                    bars += [float(t['conf']), float(t['front_conf']), float(t['up'][2]), float(-t['front'][1])]
                else:
                    bars += [0.0, 0.0, 0.0, 0.0]
            f = env.focus.get('right')
            kind_f = env.kind[f] if (f and f in env.kind) else 'box'
            snap = {'rgb': env.last_rgb, 'depth': getattr(env, 'last_depth', None),
                    'min_depth': env.perc['right'].min_depth,
                    'intr': tuple(env.perc['right'].rgb_intr), 'boxes': boxes, 'bars': bars,
                    's': {k: list(v) for k, v in self.s.items()},
                    'hist': {k: list(v) for k, v in self.hist.items()},
                    'text': self._text(env), 'fs': float(env.F_safe[kind_f]), 'fc': float(env.F_crush[kind_f]),
                    'live_curve': live_curve}
            self.mq.put_nowait(snap)
        except Exception:
            pass

    def _draw_sensors(self):
        env = self.env
        s = self.s
        plt = self.plt
        # ---------------- (0,0) wrist camera RGB + YOLO boxes ----------------
        a = self.ax_cam
        a.clear(); a.axis('off')
        a.set_title('腕部相机 RGB + YOLO (每 %d 步刷新)' % env.perception_every, fontsize=9)
        if env.last_rgb is not None:
            a.imshow(env.last_rgb)
            cols = {'box': '#ff4d4f', 'bottle': '#40a9ff'}
            for t in env.perc_objects:
                bx = t.get('bbox')
                if bx is None:
                    continue
                x1, y1, x2, y2 = bx
                col = cols.get(t['kind'], '#ffffff')
                a.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=col, lw=1.5))
                a.text(x1 + 2, max(10, y1 - 4), '%s %.2f fc%.1f' % (t['kind'], t['conf'], t['front_conf']),
                       color=col, fontsize=6.5)
        # ---------------- (0,1) depth map + projected boxes ----------------
        a = self.ax_depth
        a.clear(); a.axis('off')
        dmin = float(env.perc['right'].min_depth)
        a.set_title('深度相机 48x64 m (有效>%.3f)' % dmin, fontsize=9)
        d = getattr(env, 'last_depth', None)
        if d is not None:
            dd = np.array(d, dtype=float)
            dd = np.ma.masked_where(~(dd > max(0.02, dmin)), dd)
            a.imshow(dd, cmap='turbo', vmin=0.16, vmax=0.55)
            fx, fy, cx, cy = env.perc['right'].rgb_intr
            cols = {'box': '#ffffff', 'bottle': '#ffe066'}
            for t in env.perc_objects:
                bx = t.get('bbox')
                if bx is None:
                    continue
                x1, y1, x2, y2 = bx
                u1 = 32 + 50 * ((x1 - cx) / fx); u2 = 32 + 50 * ((x2 - cx) / fx)
                v1 = 24 - 50 * ((cy - y1) / fy); v2 = 24 - 50 * ((cy - y2) / fy)
                a.add_patch(plt.Rectangle((u1, min(v1, v2)), max(1.0, u2 - u1), abs(v2 - v1),
                                          fill=False, ec=cols.get(t['kind'], '#ffffff'), lw=1.2))
        # ---------------- (0,2) finger forces ----------------
        a = self.ax_force
        a.clear()
        st = np.array(s['step'])
        if len(st):
            for key, col, lab in (('fR0', '#e03131', 'R finger0'), ('fR1', '#ff8787', 'R finger1'),
                                  ('fL0', '#1971c2', 'L finger0'), ('fL1', '#74c0fc', 'L finger1')):
                a.plot(st, s[key], color=col, lw=1.2, label=lab)
            kind_f = env.kind[env.focus['right']] if (env.focus.get('right') in env.kind) else 'box'
            a.axhline(env.F_safe[kind_f], color='#f08c00', ls='--', lw=0.9)
            a.axhline(env.F_crush[kind_f], color='#c92a2a', ls=':', lw=0.9)
            a.text(1, env.F_safe[kind_f] + 0.3, 'F_safe %.0f' % env.F_safe[kind_f], color='#f08c00', fontsize=6.5)
            a.text(1, env.F_crush[kind_f] + 0.3, 'F_crush %.0f' % env.F_crush[kind_f], color='#c92a2a', fontsize=6.5)
        a.set_title('指力 N (net contact force)', fontsize=9)
        a.set_ylim(bottom=0.0)
        a.grid(alpha=0.25)
        a.legend(loc='upper left', fontsize=6.5, ncol=2)
        # ---------------- (0,3) gripper opening ----------------
        a = self.ax_grip
        a.clear()
        if len(st):
            a.plot(st, s['gR'], color='#2b8a3e', lw=1.4, label='q right (m)')
            a.plot(st, s['gL'], color='#5c940d', lw=1.0, ls='--', label='q left (m)')
            a.plot(st, s['cmdR'], color='#9c36b5', lw=0.9, alpha=0.8, label='cmd right 0..1')
        a.set_title('夹爪开合 (编码器 m) / 指令', fontsize=9)
        a.grid(alpha=0.25)
        a.legend(loc='upper left', fontsize=6.5)
        # ---------------- (1,0)/(1,1) joint encoders ----------------
        for ax_, key, title in ((self.ax_qr, 'qR', '右臂 7 关节编码器 rad'),
                                (self.ax_ql, 'qL', '左臂 7 关节编码器 rad')):
            ax_.clear()
            if len(s[key]):
                q = np.array(s[key])
                for j in range(q.shape[1]):
                    ax_.plot(st, q[:, j], lw=1.0, label='j%d' % (j + 1))
            ax_.set_title(title, fontsize=9)
            ax_.grid(alpha=0.25)
            ax_.legend(loc='upper left', fontsize=6.0, ncol=4)
        # ---------------- (1,2) TCP position + speed ----------------
        a = self.ax_tcp
        a.clear()
        if len(s['tcp']):
            p = np.array(s['tcp'])
            for j, (col, lab) in enumerate((('#e8590c', 'x'), ('#2f9e44', 'y'), ('#1971c2', 'z'))):
                a.plot(st, p[:, j], color=col, lw=1.2, label='tcp %s' % lab)
            a2 = a.twinx()
            a2.plot(st, s['vel'], color='#868e96', lw=0.9, ls='--', label='|v| m/s')
            a2.set_ylim(bottom=0.0)
            a2.tick_params(labelsize=6.5)
            a2.set_ylabel('|v| m/s', fontsize=7)
        a.set_title('右臂 TCP 位置 m (编码器正解) + 速度', fontsize=9)
        a.grid(alpha=0.25)
        a.legend(loc='upper left', fontsize=6.5, ncol=3)
        # ---------------- (1,3) TCP orientation ----------------
        a = self.ax_att
        a.clear()
        if len(s['aw']):
            w = np.array(s['aw'])
            for j, (col, lab) in enumerate((('#e8590c', 'a_w x'), ('#2f9e44', 'a_w y'), ('#1971c2', 'a_w z'))):
                a.plot(st, w[:, j], color=col, lw=1.2, label=lab)
            yaw = np.degrees(np.arctan2(w[:, 0], w[:, 1]))
            a.plot(st, yaw / 90.0, color='#9c36b5', lw=0.9, ls=':', label='yaw/90deg')
        a.set_title('右臂 TCP 姿态: approach 方向 (世界系)', fontsize=9)
        a.set_ylim(-1.15, 1.15)
        a.grid(alpha=0.25)
        a.legend(loc='upper left', fontsize=6.5, ncol=2)
        # ---------------- (2,0) perceived object state ----------------
        a = self.ax_obj
        a.clear()
        objs = list(env.perc_objects)
        names, vals, colors = [], [], []
        for k, t in enumerate(objs[:4]):
            tag = '%s%d' % ('B' if t['kind'] == 'box' else 'V', k)
            names.append(tag + ' conf'); vals.append(float(t['conf'])); colors.append('#1971c2')
            names.append(tag + ' fconf'); vals.append(float(t['front_conf'])); colors.append('#0ca678')
            names.append(tag + ' upz'); vals.append(float(t['up'][2])); colors.append('#f08c00')
            cf = float(-t['front'][1])
            names.append(tag + ' cosf'); vals.append(cf); colors.append('#9c36b5')
        if vals:
            a.bar(np.arange(len(vals)), vals, color=colors, width=0.75)
            a.set_xticks(np.arange(len(vals)))
            a.set_xticklabels(names, rotation=90, fontsize=5.5)
        a.set_ylim(0, 1.08)
        a.set_title('感知物体: conf / front_conf / up_z / cos_front', fontsize=9)
        a.grid(alpha=0.25, axis='y')
        # ---------------- (2,3) numeric readout ----------------
        a = self.ax_txt
        a.clear(); a.axis('off')
        env = self.env
        f = env.focus.get('right')
        kind_f = env.kind[f] if (f and f in env.kind) else 'box'
        lines = []
        lines.append('阶段 %s   回合 %d   步 %d/%d   held %s' % (
            self.stage, len(self.hist['ep']), self.ep_step, env.max_steps,
            ','.join(sorted(env.held)) if env.held else '-'))
        lines.append('focus: %s (%s)' % (f, kind_f))
        if f is not None and f in env.gt:
            p, R = env.gt[f]
            lines.append('  GT pos (%.3f,%.3f,%.3f) up_z %.3f cos_front %.3f' % (
                p[0], p[1], p[2], R[2, 2], -R[1, 1]))
        lines.append('Phi %.3f   里程碑 %s' % (env.phi, ','.join(sorted(env.milestones)) or '-'))
        lines.append('力 R(%.1f,%.1f) L(%.1f,%.1f) N  F_safe %.0f F_crush %.0f' % (
            env.forces['right'][0], env.forces['right'][1], env.forces['left'][0], env.forces['left'][1],
            env.F_safe[kind_f], env.F_crush[kind_f]))
        aw = env.Rtcp['right'] @ env.ik.arm['right']['B_l'][:, 0]
        lines.append('夹爪 qR %.3f cmdR %.2f  qL %.3f' % (
            env.grip_q['right'], s['cmdR'][-1] if s['cmdR'] else 0.0, env.grip_q['left']))
        lines.append('TCP R (%.3f,%.3f,%.3f) |v| %.3f' % (
            env.tcp['right'][0], env.tcp['right'][1], env.tcp['right'][2], s['vel'][-1] if s['vel'] else 0.0))
        lines.append('  approach (%.2f,%.2f,%.2f) yaw %.0f deg' % (aw[0], aw[1], aw[2],
                                                               np.degrees(np.arctan2(aw[0], aw[1]))))
        lines.append('课程 %d  物体 %d  感知轨迹 %d (raw %d)' % (
            env.curriculum, len(env.active), len(env.perc_objects), getattr(env, 'perc_raw', 0)))
        for k, t in enumerate(env.perc_objects[:5]):
            lines.append('  %s (%.3f,%.3f,%.3f) top %.3f c%.2f fc%.2f up%.2f front(%.2f,%.2f)' % (
                t['kind'][:1].upper(), t['center'][0], t['center'][1], t['center'][2],
                float(t['top_z']) if t.get('top_z') is not None else -1.0, t['conf'], t['front_conf'],
                t['up'][2], t['front'][0], t['front'][1]))
        a.text(0.0, 1.0, '\n'.join(lines), va='top', ha='left', fontsize=7.4,
               family=['Microsoft YaHei', 'SimHei', 'DejaVu Sans'], transform=a.transAxes)

    def _draw_train(self, live_curve=None):
        if self.hist['ep']:
            ep = np.array(self.hist['ep'])
            ret = np.array(self.hist['ret'])
            succ = np.array(self.hist['succ'])
            force_h = np.array(self.hist['force'])
            phi_h = np.array(self.hist['phi'])
        else:
            ep = np.array([1]); ret = np.array([0.0]); succ = np.array([0.0])
            force_h = np.array([0.0]); phi_h = np.array([0.0])
        win = min(20, len(ret))
        a = self.ax_train
        a.clear()
        a.plot(ep, ret, color='#7aa7ff', lw=1.0, alpha=0.6, label='episode return')
        if win > 1:
            a.plot(ep[win - 1:], np.convolve(ret, np.ones(win) / win, mode='valid'),
                   color='#1f6feb', lw=1.8, label='return MA%d' % win)
        if win > 1:
            a.plot(ep[win - 1:], np.convolve(succ, np.ones(win) / win, mode='valid') * 100.0,
                   color='#12a150', lw=1.8, label='success % MA%d' % win)
        for key, col in (('grasp', '#f08c00'), ('lift', '#1f6feb'), ('orient', '#9c36b5')):
            v = np.array(self.hist[key]) if self.hist[key] else np.array([0.0])
            a.plot(ep, np.convolve(v, np.ones(max(1, win)) / max(1, win), mode='same') * 100.0,
                   color=col, lw=1.0, label='%s %%' % key)
        a.set_ylim(-40, 115)
        a.set_ylabel('return / percent')
        a.set_xlabel('episode')
        a.grid(alpha=0.25)
        a.legend(loc='lower right', fontsize=6.2, ncol=2)
        a.set_title('训练指标 — 共 %d 回合' % len(self.hist['ep']), fontsize=9)
        c = self.ax_phi
        c.clear()
        c.plot(ep, phi_h, color='#0c8599', lw=1.2, label='final Phi')
        c.plot(ep, force_h / 20.0, color='#e03131', lw=0.8, alpha=0.6,
               label='max finger force / 20N')
        if live_curve is not None and len(live_curve) > 1:
            c.plot(np.arange(1, len(live_curve) + 1) / float(len(live_curve)) * max(1.0, ep[-1]),
                   live_curve, color='#ff922b', lw=1.4, label='live episode Phi')
        c.set_ylim(-0.05, 1.15)
        c.set_xlabel('episode')
        c.grid(alpha=0.25)
        c.legend(loc='lower right', fontsize=6.5)
        c.set_title('Phi 进度 / 最大指力 / 实时 Phi', fontsize=9)

    def close(self):
        if getattr(self, 'mon', None) is not None:
            try:
                if self.mq is not None:
                    self.mq.put_nowait(None)
                self.mon.join(timeout=1.0)
                if self.mon.is_alive():
                    self.mon.terminate()
            except Exception:
                pass
            self.mon = None
            self.mq = None
        if self.own_render is not None:
            try:
                self.own_render.close()
            except Exception:
                pass
            self.own_render = None


# ---------------------------------------------------------------------- ppo rollout
def ppo_rollout(env, agent, episodes, seed0, curriculum, max_steps, rng, live=None, deterministic=False,
                live_curve_out=None, pool=None):
    obs_buf, cobs_buf, act_buf, logp_buf, adv_buf, ret_buf = [], [], [], [], [], []
    stats = []
    seeds = [seed0 + i for i in range(episodes)]
    results = {}
    if pool and episodes > 1 and not deterministic:
        # main process runs episode 0 (with the live view); background workers run the rest
        for w in pool:
            w['conn'].send(('weights', agent.get_weights()))
        for j, sd in enumerate(seeds[1:]):
            pool[j % len(pool)]['conn'].send(('ppo', sd, curriculum, max_steps, False))
        results[seeds[0]] = _rollout_episode(env, agent, seeds[0], curriculum, max_steps, rng,
                                             False, live=live, live_curve_out=live_curve_out)
        for j, sd in enumerate(seeds[1:]):
            res = pool[j % len(pool)]['conn'].recv()
            if 'error' in res:
                raise RuntimeError(res['error'])
            results[sd] = res
    else:
        for sd in seeds:
            results[sd] = _rollout_episode(env, agent, sd, curriculum, max_steps, rng, deterministic,
                                           live=live, live_curve_out=live_curve_out)
    for i, sd in enumerate(seeds):
        res = results[sd]
        ep_rew = res['rew']
        dones = [0.0] * (len(ep_rew) - 1) + [0.0 if res.get('truncated') else 1.0]
        adv, ret = agent.gae(ep_rew, res['val'], dones, last_value=float(res.get('last_val', 0.0)))
        obs_buf += list(res['obs']); cobs_buf += list(res['cobs']); act_buf += list(res['act'])
        logp_buf += list(res['logp']); adv_buf += list(adv); ret_buf += list(ret)
        st = res['stat']
        stats.append(st)
        if live is not None and i > 0:
            live.log_episode(st['return'], st, tag='ppo', force=res.get('force'))
            live.draw(live_curve_out)
        print('  [%s %2d seed=%d] %s steps=%s ret=%.1f phi=%.2f fail=%s ms=%s' % (
            'eval' if deterministic else 'ppo', i + 1, sd,
            'SUCCESS' if st['success'] else 'fail', st['steps'], st['return'], st['phi'],
            st['fail'], st['milestones']), flush=True)
    return (np.asarray(obs_buf, dtype=float), np.asarray(cobs_buf, dtype=float),
            np.asarray(act_buf, dtype=float), np.asarray(logp_buf, dtype=float),
            np.asarray(adv_buf, dtype=float), np.asarray(ret_buf, dtype=float), stats)


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=str, default='')
    ap.add_argument('--curriculum', type=int, default=TRAIN_CURRICULUM)
    ap.add_argument('--max-steps', type=int, default=TRAIN_MAX_STEPS,
                    help='anti-collapse default: c0 / 400 steps (c1 -> ~900, c2 -> 1600)')
    ap.add_argument('--perception-every', type=int, default=6)
    ap.add_argument('--pure-rl', action='store_true',
                    help='skip BC/DAgger demos entirely: train PPO from scratch with the curriculum')
    ap.add_argument('--bc-episodes', type=int, default=TRAIN_BC_EPISODES)
    ap.add_argument('--bc-epochs', type=int, default=TRAIN_BC_EPOCHS)
    ap.add_argument('--bc-min-success', type=int, default=0,
                    help='keep collecting expert episodes (up to --bc-max-episodes) until this many succeeded')
    ap.add_argument('--bc-max-episodes', type=int, default=0,
                    help='safety cap for demo collection (0 = max(bc_episodes, 3*bc_episodes))')
    ap.add_argument('--dagger-iters', type=int, default=DAGGER_ITERS)
    ap.add_argument('--dagger-episodes', type=int, default=DAGGER_EPISODES)
    ap.add_argument('--dagger-min-success', type=int, default=0)
    ap.add_argument('--dagger-eval-episodes', type=int, default=DAGGER_EVAL_EPISODES,
                    help='fixed-seed closed-loop episodes for DAgger selection (anti-collapse: 20)')
    ap.add_argument('--updates', type=int, default=TRAIN_UPDATES)
    ap.add_argument('--episodes-per-update', type=int, default=TRAIN_EPISODES_PER_UPDATE)
    ap.add_argument('--eval-every', type=int, default=PPO_EVAL_EVERY)
    ap.add_argument('--eval-episodes', type=int, default=PPO_EVAL_EPISODES,
                    help='round 2: 20 fixed-seed episodes for PPO selection (was 3, too noisy)')
    ap.add_argument('--kl-ref', type=float, default=KL_REF_BETA,
                    help='PPO KL penalty weight toward the BC/DAgger reference policy (0 disables)')
    ap.add_argument('--ppo-min-grasp', type=float, default=PPO_MIN_GRASP_RATE,
                    help='skip PPO when BC/DAgger closed-loop grasp rate is below this (0 disables)')
    ap.add_argument('--allow-ppo-ungated', action='store_true',
                    help='v9: explicitly bypass the ppo_allowed gate '
                         '(skill success>=0.50 and crush<=0.05, doc 22); '
                         'bypass is logged, default is gated')
    ap.add_argument('--hidden', type=int, default=TRAIN_HIDDEN,
                    help='round 3: 256 (eval of new checkpoints needs --hidden 256)')
    ap.add_argument('--lr', type=float, default=PPO_LR,
                    help='round 2: 4e-5 (T-22 at 1.5e-4 rolled back 33/60 updates)')
    ap.add_argument('--gamma', type=float, default=0.995)
    ap.add_argument('--lam', type=float, default=0.95)
    ap.add_argument('--log-std-init', type=float, default=LOG_STD_INIT)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gui', action='store_true',
                    help='v4: GUI is opt-in (training with GUI inflated eval cost 3-5x in v3)')
    ap.add_argument('--monitor', action='store_true', help='v4: live monitor opt-in')
    ap.add_argument('--no-gui', action='store_true', help='kept for compatibility; GUI is off by default')
    ap.add_argument('--no-monitor', action='store_true', help='kept for compatibility')
    ap.add_argument('--no-gpu-yolo', action='store_true', help='use the CPU onnxruntime instead of the CUDA worker')
    ap.add_argument('--pose-oracle', action='store_true',
                    help='use ground-truth medicine-box poses (allowed by competition rules) instead of '
                         'wrist cameras / YOLO; trains pose-input policies that migrate directly to the official scene')
    ap.add_argument('--yolo-py', type=str, default='',
                    help='python.exe of the CUDA-capable YOLO venv (overrides YOLO_PY / YOLO_VENV / auto-probe)')
    ap.add_argument('--yolo-port', type=int, default=47811)
    from skill_cfg import default_workers as _default_workers
    ap.add_argument('--workers', type=int, default=_default_workers(),
                    help='parallel env processes: 1 main env + N-1 background workers '
                         '(v5: CPU was never half used at 5 workers on 16 cores; default '
                         'cores-4 capped at 12. Pose-oracle mode skips YOLO VRAM; with '
                         'perception watch RAM/VRAM per env)')
    ap.add_argument('--resume', type=str, default='')
    ap.add_argument('--init-from', type=str, default='',
                    help='load policy weights as the starting point but still run BC/DAgger '
                         '(curriculum warm start, e.g. c0 policy -> c1 fine-tune)')
    ap.add_argument('--no-force-shield', action='store_true',
                    help='disable the round-2 controller-layer force shield (ablation only)')
    ap.add_argument('--no-hard-clamp', action='store_true',
                    help='disable the v5 measured-force hard clamp (ablation only)')
    args = ap.parse_args()

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.out_dir or os.path.join(PROJ, 'logs', 'clutter_rl', 'run_' + stamp)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)
    print('[run] out_dir =', out_dir, flush=True)

    gpu_worker = None
    use_perc = not args.pose_oracle
    if not args.no_gpu_yolo and use_perc:
        gpu_worker = start_yolo_gpu(os.path.join(PROJ, 'models', 'yolo', 'med4_det.torchscript'),
                                    args.yolo_port, args.yolo_py or None)
    env = ClutterEnv(seed=args.seed, curriculum=args.curriculum, use_perception=use_perc,
                     perception_every=args.perception_every, max_steps=args.max_steps,
                     render_gui=bool(args.gui and not args.no_gui), force_shield=not args.no_force_shield,
                     hard_clamp=not args.no_hard_clamp)
    print('[run] force_shield=%s lr=%g kl_ref=%g eval=%d eps every %d (fixed seeds %d+)'
          % (not args.no_force_shield, args.lr, args.kl_ref, args.eval_episodes,
             args.eval_every, PPO_EVAL_SEED0), flush=True)
    expert = ClutterExpert(env)
    live = ClutterLiveView(env, use_gui=bool(args.gui and not args.no_gui),
                           use_monitor=bool(args.monitor and not args.no_monitor))
    live.stage = 'BC demo'
    agent = PPOAgent(OBS_DIM, ACT_DIM, hidden=args.hidden, lr=args.lr, gamma=args.gamma, lam=args.lam,
                     log_std_init=args.log_std_init, seed=args.seed, critic_obs_dim=CRITIC_OBS_DIM)
    agent.kl_ref_beta = float(args.kl_ref)
    if args.init_from and os.path.isfile(args.init_from):
        agent.load(args.init_from)
        print('[run] initialized policy from', args.init_from, flush=True)
    pool = []
    if args.workers > 1:
        pool = start_workers(
            args.workers - 1,
            dict(seed=args.seed, curriculum=args.curriculum, use_perception=use_perc,
                 perception_every=args.perception_every, max_steps=args.max_steps,
                 render_gui=False, force_shield=not args.no_force_shield,
                 hard_clamp=not args.no_hard_clamp),
            dict(obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=args.hidden, lr=args.lr,
                 gamma=args.gamma, lam=args.lam, log_std_init=args.log_std_init,
                 critic_obs_dim=CRITIC_OBS_DIM, seed=args.seed))
        print('[pool] %d background env workers + 1 main env' % len(pool), flush=True)
    metrics_path = os.path.join(out_dir, 'metrics.csv')
    mf = open(metrics_path, 'w', newline='', encoding='utf-8')
    mw = csv.writer(mf)
    mw.writerow(['stage', 'iter', 'episodes', 'success_rate', 'return_mean', 'phi_mean', 'steps_mean',
                 'grasp_rate', 'lift_rate', 'orient_rate', 'force_mean', 'time_s',
                 'placed_mean', 'action_std', 'kl', 'kl_ref', 'rollback'])

    def _summary(stats):
        n = max(1, len(stats))
        ms = [set(s.get('milestones') or []) for s in stats]
        return (sum(1 for s in stats if s['success']) / n,
                float(np.mean([s['return'] for s in stats])),
                float(np.mean([s['phi'] for s in stats])),
                float(np.mean([s['steps'] or 0 for s in stats])),
                sum(1 for m in ms if 'grasp' in m) / n,
                sum(1 for m in ms if 'lift' in m) / n,
                sum(1 for m in ms if 'orient' in m) / n,
                float(np.mean([len(s.get('placed') or []) for s in stats])))

    def _write_metrics(stage, it, stats, time_s, force_mean=0.0, action_std=0.0, kl=0.0,
                       kl_ref=0.0, rollback=0):
        sr, rm, pm, sm, gr, lr_, orr, plm = _summary(stats)
        mw.writerow([stage, it, len(stats), round(sr, 3), round(rm, 2), round(pm, 3), round(sm, 1),
                     round(gr, 3), round(lr_, 3), round(orr, 3), round(force_mean, 2),
                     round(time_s, 1), round(plm, 2), round(float(action_std), 4),
                     round(float(kl), 5), round(float(kl_ref), 5), int(rollback)])
        mf.flush()
        return sr, rm, pm, sm, gr, lr_, orr, plm

    t_start = time.time()
    if args.resume and os.path.isfile(args.resume):
        agent.load(args.resume)
        print('[run] resumed from', args.resume, flush=True)
    elif not args.pure_rl:
        # ---------------- BC warm start ----------------
        t0 = time.time()
        demos = collect_demos(env, expert, args.bc_episodes, seed0=1000 + args.seed * 100,
                              curriculum=args.curriculum, max_steps=args.max_steps,
                              min_success=args.bc_min_success, max_episodes=args.bc_max_episodes,
                              live=live, pool=pool, success_only=True)
        n_ok = sum(1 for s in demos['stats'] if s['success'])
        print('[bc] demos %d/%d successful, %d transitions, %.0fs' % (
            n_ok, len(demos['stats']), len(demos['obs']), time.time() - t0), flush=True)
        if n_ok == 0:
            print('[bc] WARNING: expert had no success; check perception before training', flush=True)
        obs = np.asarray(demos['obs'], dtype=float)
        cobs = np.asarray(demos['cobs'], dtype=float)
        act = np.asarray(demos['act'], dtype=float)
        ret = np.asarray(demos['ret'], dtype=float)
        np.savez(os.path.join(out_dir, 'bc_data.npz'), obs=obs, cobs=cobs, act=act, ret=ret)
        live.stage = 'BC fit'
        # anti-collapse: fit frozen obs normalization on BC demos (shared by train/workers/eval)
        agent.set_obs_norm(obs, cobs)
        print('[bc] obs norm fitted: mean/std over %d transitions (frozen)' % len(obs), flush=True)
        fit_policy(agent, obs, cobs, act, ret, epochs=args.bc_epochs, seed=args.seed, tag='bc')
        agent.save(os.path.join(out_dir, 'ckpt_bc.npz'))
        _write_metrics('bc', 0, demos['stats'], time.time() - t_start,
                       action_std=float(np.mean(np.exp(agent.log_std))))
        # ---------------- DAgger (anti-collapse: 8 iters, policy_prob 0.2->0.8, fixed 20-seed selection) ----------------
        def _quick_eval(seed0):
            _, _, _, _, _, _, st = ppo_rollout(env, agent, max(1, args.dagger_eval_episodes), seed0,
                                               args.curriculum, args.max_steps,
                                               np.random.default_rng(args.seed + 321), live=live,
                                               deterministic=True)
            sr, rm, pm, sm, gr, lr_, orr, plm = _summary(st)
            return dagger_score_key(sr, plm, gr, pm, rm, lift_rate=lr_, orient_rate=orr), \
                (sr, rm, pm, sm, gr, lr_, orr, plm), st

        best_score = (-1.0, -1.0, -1.0, -1.0, -1.0, -1e9, -1e9)  # v4 key has lift/orient
        w_best = agent.get_weights()
        last_ev = None
        best_st = None
        if args.dagger_eval_episodes > 0:
            best_score, ev, est = _quick_eval(70000 + args.seed * 10)
            last_ev, best_st = ev, est
            print('[dagger] BC policy closed-loop eval (n=%d) succ=%.2f placed=%.2f grasp=%.2f '
                  'phi=%.2f ret=%.1f' % (args.dagger_eval_episodes, ev[0], ev[7], ev[4], ev[2], ev[1]),
                  flush=True)
            _write_metrics('eval_bc', 0, est, time.time() - t_start,
                           action_std=float(np.mean(np.exp(agent.log_std))))
        pprob_override = None
        dagger_bad_rounds = 0
        for it in range(args.dagger_iters):
            live.stage = 'DAgger %d' % (it + 1)
            t0 = time.time()
            pprob = pprob_override if pprob_override is not None else \
                dagger_policy_prob(it, args.dagger_iters)
            d2 = collect_demos(env, expert, args.dagger_episodes, seed0=5000 + it * 1000 + args.seed * 100,
                               curriculum=args.curriculum, noise=0.02, agent=agent, policy_prob=pprob,
                               max_steps=args.max_steps, min_success=args.dagger_min_success,
                               max_episodes=args.bc_max_episodes, live=live, pool=pool)
            n2 = sum(1 for s in d2['stats'] if s['success'])
            _csr, _crm, _cpm, _csm, _cgr, _clr, _cor, _cplm = _summary(d2['stats'])
            keep_data, next_p, dagger_bad_rounds, dagger_stop = dagger_quality_gate(
                _csr, _cgr, pprob, dagger_bad_rounds)
            pprob_override = next_p if dagger_bad_rounds else None
            if keep_data:
                obs = np.concatenate([obs, np.asarray(d2['obs'], dtype=float)], axis=0)
                cobs = np.concatenate([cobs, np.asarray(d2['cobs'], dtype=float)], axis=0)
                act = np.concatenate([act, np.asarray(d2['act'], dtype=float)], axis=0)
                ret = np.concatenate([ret, np.asarray(d2['ret'], dtype=float)], axis=0)
            else:
                print('[dagger %d] quality gate: collection succ=%.2f grasp=%.2f -> data '
                      'dropped, next policy_prob=%.2f' % (it + 1, _csr, _cgr, next_p),
                      flush=True)
            print('[dagger %d] policy_prob=%.2f %d/%d successful, dataset %d, %.0fs' % (
                it + 1, pprob, n2, len(d2['stats']), len(obs), time.time() - t0), flush=True)
            # T-06: fit on the combined dataset without open-loop MSE snapshot selection
            # (MSE on clean BC demos kept selecting the most BC-like snapshot and rejected the
            # corrective behaviour DAgger is meant to add); closed-loop eval decides below.
            fit_policy(agent, obs, cobs, act, ret, epochs=max(20, args.bc_epochs // 2),
                       lr_actor=4e-4, lr_critic=4e-4, seed=args.seed + it + 1, tag='dagger%d' % (it + 1))
            if args.dagger_eval_episodes > 0:
                score, ev, est = _quick_eval(70000 + args.seed * 10)
                last_ev, best_st = ev, est
                print('[dagger %d] closed-loop eval (n=%d) succ=%.2f placed=%.2f grasp=%.2f phi=%.2f '
                      'ret=%.1f lift=%.2f (best placed=%.2f succ=%.2f lift=%.2f)' % (
                          it + 1, args.dagger_eval_episodes, ev[0], ev[7], ev[4], ev[2], ev[1],
                          ev[5], best_score[0], best_score[1], best_score[2]), flush=True)
                if score > best_score:
                    best_score = score
                    w_best = agent.get_weights()
                    best_st = est
                    print('[dagger %d] accepted (new best)' % (it + 1), flush=True)
                else:
                    agent.set_weights(w_best)
                    print('[dagger %d] rejected -> rolled back to best policy' % (it + 1), flush=True)
            else:
                w_best = agent.get_weights()
            agent.save(os.path.join(out_dir, 'ckpt_dagger_%d.npz' % (it + 1)))
            _write_metrics('dagger', it + 1, d2['stats'], time.time() - t_start,
                           action_std=float(np.mean(np.exp(agent.log_std))))
            if dagger_stop:
                print('[dagger] quality gate: %d consecutive bad collection rounds -> '
                      'stop DAgger, keep best policy' % dagger_bad_rounds, flush=True)
                break
        np.savez(os.path.join(out_dir, 'bc_data_all.npz'), obs=obs, cobs=cobs, act=act, ret=ret)
        # anti-collapse gate: do not let PPO refine a policy that never grasps in closed loop
        best_grasp = best_score[4] if best_score is not None else (last_ev[4] if last_ev else 0.0)
        if args.ppo_min_grasp > 0.0 and last_ev is not None and not should_run_ppo(best_grasp, args.ppo_min_grasp):
            print('[ppo] SKIPPED by anti-collapse gate: best closed-loop grasp rate %.2f < %.2f '
                  '(BC/DAgger checkpoints kept)' % (best_grasp, args.ppo_min_grasp), flush=True)
            agent.save(os.path.join(out_dir, 'ckpt_ppo_latest.npz'))
            mf.close(); live.close(); stop_workers(pool)
            if gpu_worker is not None:
                try:
                    gpu_worker.kill()
                except Exception:
                    pass
            env.close()
            print('[run] done (PPO skipped) -> %s' % out_dir, flush=True)
            return
        if best_st is not None and args.dagger_eval_episodes > 0:
            _write_metrics('eval_bc', 0, best_st, time.time() - t_start,
                           action_std=float(np.mean(np.exp(agent.log_std))))

    # ---------------- PPO gate (v9, doc 22) ----------------
    # PPO is optional fine-tune only: it may start only when the BC/DAgger
    # policy already works (success>=0.50, crush<=0.05 on closed-loop eval).
    # v8 shipped ppo_allowed() with no caller; this is the caller. No eval
    # stats (pure-RL / dagger-eval off) = no evidence = refused, unless the
    # explicit --allow-ppo-ungated override is given (and logged).
    _gate_stats = best_st if 'best_st' in locals() else None
    if _gate_stats:
        _sr = float(np.mean([bool(s.get('success')) for s in _gate_stats]))
        _cr = float(np.mean([s.get('fail') == 'crush' for s in _gate_stats]))
        _ok, _msg = ppo_gate_report(_sr, _cr)
    else:
        _ok, _msg = False, ('ppo_allowed: no closed-loop eval stats '
                            '(pure-RL or --dagger-eval-episodes 0); '
                            'no evidence the policy works -> REFUSED')
    print('[ppo-gate] %s' % _msg, flush=True)
    if not _ok and not args.allow_ppo_ungated:
        print('[ppo] REFUSED by ppo_allowed gate (doc 22); BC/DAgger '
              'checkpoints kept. Pass --allow-ppo-ungated to override '
              'explicitly.', flush=True)
        agent.save(os.path.join(out_dir, 'ckpt_ppo_latest.npz'))
        mf.close(); live.close(); stop_workers(pool)
        if gpu_worker is not None:
            try:
                gpu_worker.kill()
            except Exception:
                pass
        env.close()
        print('[run] done (PPO refused by gate) -> %s' % out_dir, flush=True)
        return
    if not _ok:
        print('[ppo-gate] WARNING: gate bypassed via --allow-ppo-ungated',
              flush=True)

    # ---------------- PPO ----------------
    # T-06: anchor PPO to the BC/DAgger policy with a KL penalty; pure-RL from scratch has no anchor
    if args.kl_ref > 0.0 and (not args.pure_rl or args.resume):
        agent.set_reference()
        print('[ppo] KL anchor to reference policy enabled (beta=%.2f)' % args.kl_ref, flush=True)
    rng = np.random.default_rng(args.seed + 7)
    live_curve = []
    best_eval = None            # best PPO eval key so far
    # Round 3: the delivered checkpoint is the best across BC/DAgger AND PPO on the
    # same fixed seeds, never a PPO checkpoint that is worse than the DAgger best.
    overall_best_key = None
    overall_best_weights = agent.get_weights()
    if 'best_score' in locals() and best_score is not None and best_score[0] >= 0:
        # v4 dagger_score_key is (placed, succ, lift, orient, grasp, phi, return);
        # PPO eval key below uses the same lift-before-grasp order
        overall_best_key = (best_score[1], best_score[0], best_score[2], best_score[3],
                            best_score[4], best_score[5], best_score[6])
    agent.save(os.path.join(out_dir, 'ckpt_best_overall.npz'))
    evals_since_best = 0
    for u in range(1, args.updates + 1):
        live.stage = 'PPO %d/%d' % (u, args.updates)
        t0 = time.time()
        obs, cobs, act, logp, adv, ret, st = ppo_rollout(
            env, agent, args.episodes_per_update, 20000 + u * 100 + args.seed * 1000, args.curriculum,
            args.max_steps, rng, live=live, live_curve_out=live_curve, pool=pool)
        up = agent.update(obs, act, logp, adv, ret, critic_obs=cobs)
        force_mean = float(np.mean([float(s.get('force', 0.0)) for s in st])) if st else 0.0
        a_std = float(np.mean(np.exp(agent.log_std)))
        sr, rm, pm, sm, gr, lr_, orr, plm = _write_metrics(
            'ppo', u, st, time.time() - t_start, force_mean=force_mean, action_std=a_std,
            kl=up.get('kl_after', up['kl']), kl_ref=up.get('kl_ref', 0.0),
            rollback=int(up.get('rollback', 0)))
        if up.get('rollback', 0.0) > 0.5:
            print('[ppo %3d] ROLLBACK: kl_after=%.4f > %.2f -> update discarded' % (
                u, up.get('kl_after', 0.0), agent.kl_rollback), flush=True)
        print('[ppo %3d] n=%d succ=%.2f placed=%.2f ret=%.1f phi=%.2f steps=%.0f grasp=%.2f lift=%.2f '
              'orient=%.2f | pg=%.4f v=%.2f kl=%.4f kl_after=%.4f kl_ref=%.4f ent=%.2f std=%.3f rb=%d | %.0fs' % (
                  u, len(st), sr, plm, rm, pm, sm, gr, lr_, orr, up['pg_loss'], up['v_loss'], up['kl'],
                  up.get('kl_after', 0.0), up.get('kl_ref', 0.0), up['entropy'], up.get('std', a_std),
                  int(up.get('rollback', 0)), time.time() - t0), flush=True)
        agent.save(os.path.join(out_dir, 'ckpt_ppo_latest.npz'))
        if args.eval_every > 0 and u % args.eval_every == 0:
            # Round 2: same fixed seeds every eval, so best-checkpoint selection
            # compares policies, not seed luck.
            _, _, _, _, _, _, est = ppo_rollout(env, agent, args.eval_episodes,
                                                PPO_EVAL_SEED0 + args.seed * 10,
                                                args.curriculum, args.max_steps, rng, live=live,
                                                deterministic=True)
            esr, erm, epm, esm, egr, elr, eor, eplm = _write_metrics(
                'eval', u, est, time.time() - t_start, action_std=a_std)
            print('[eval %3d] succ=%.2f placed=%.2f ret=%.1f phi=%.2f steps=%.0f grasp=%.2f lift=%.2f '
                  'orient=%.2f' % (u, esr, eplm, erm, epm, esm, egr, elr, eor), flush=True)
            # T-06b/anti-collapse: rank by success -> placed -> grasp -> lift -> orient -> phi -> return
            key = (esr, eplm, elr, eor, egr, epm, erm)  # v4: lift/orient before grasp
            if best_eval is None or key > best_eval:
                best_eval = key
                evals_since_best = 0
                agent.save(os.path.join(out_dir, 'ckpt_ppo_best.npz'))
                print('[eval %3d] new best (succ=%.2f placed=%.2f grasp=%.2f lift=%.2f phi=%.2f ret=%.1f) '
                      '-> ckpt_ppo_best.npz' % (u, esr, eplm, egr, elr, epm, erm), flush=True)
            else:
                evals_since_best += 1
            if overall_best_key is None or key > overall_best_key:
                overall_best_key = key
                overall_best_weights = agent.get_weights()
                agent.save(os.path.join(out_dir, 'ckpt_best_overall.npz'))
                print('[eval %3d] new overall best -> ckpt_best_overall.npz' % u, flush=True)
            if evals_since_best >= PPO_PATIENCE_EVALS:
                print('[ppo] early stop: %d evals without improvement; restoring overall best'
                      % evals_since_best, flush=True)
                agent.set_weights(overall_best_weights)
                agent.save(os.path.join(out_dir, 'ckpt_ppo_latest.npz'))
                break
        live.draw(live_curve)
    mf.close()
    live.close()
    stop_workers(pool)
    if gpu_worker is not None:
        try:
            gpu_worker.kill()
        except Exception:
            pass
    env.close()
    print('[run] done -> %s' % out_dir, flush=True)


if __name__ == '__main__':
    main()
