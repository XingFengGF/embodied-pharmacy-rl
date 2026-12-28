# -*- coding: utf-8 -*-
"""PPO training for dual-arm cooperative medicine-bottle grasping with a LIVE model window.

What you see
  * MotrixSim 3D window: the G1 robot in real time. Both grippers learn to pinch
    medicine_bottle_012 on shelf_03_layer_01, lift it, and present it upright with the
    FRONT label facing outward. Gizmos: green arrow = bottle front direction,
    cyan arrow = bottle up axis, orange sphere = presentation target.
  * Live monitor window (matplotlib): episode return, success rate, front alignment cos,
    upright cos, lift height.

Hard constraints baked into reward / termination
  * upright: up.z > 0.97 at success; inverted (up.z < 0.35) terminates with a big penalty
  * front outward (-Y): cos(front, outward) > 0.94 at success
  * both grippers must be in contact and closed; bottle lifted >= 8 cm and held 10 steps
  * material randomization each episode: bottle mass + friction; random bottle yaw +-30 deg

Parallel rollouts: N worker processes collect episodes with the current policy while the
main process renders one live episode per update (same policy), then PPO updates.

Run (opens live windows):
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts/train_dual_arm_bottle_rl.py
Headless smoke test:
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts/train_dual_arm_bottle_rl.py --no-gui --workers 0 --updates 2 --episodes-per-update 3
"""
from __future__ import annotations

import argparse
import csv
import json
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
from rl_workers import init_worker, rollout, ping


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=str, default='pick', choices=['pick', 'carry'])
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--updates', type=int, default=60)
    ap.add_argument('--episodes-per-update', type=int, default=16)
    ap.add_argument('--main-episodes', type=int, default=1, help='episodes rendered live in the GUI env per update')
    ap.add_argument('--workers', type=int, default=12, help='parallel rollout worker processes (0 = single process)')
    ap.add_argument('--max-steps', type=int, default=110)
    ap.add_argument('--eval-every', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out-dir', type=str, default=os.path.join(PROJ, 'logs', 'dual_arm_bottle_rl'))
    ap.add_argument('--resume', type=str, default='')
    ap.add_argument('--no-gui', action='store_true')
    ap.add_argument('--no-monitor', action='store_true')
    ap.add_argument('--render-every', type=int, default=1)
    ap.add_argument('--yaw-range-deg', type=float, default=30.0)
    ap.add_argument('--jitter', type=float, default=0.005)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--ent-coef', type=float, default=0.003)
    ap.add_argument('--log-std-init', type=float, default=None, help='override exploration log_std (e.g. -2.0 for fine-tuning)')
    ap.add_argument('--save-every', type=int, default=1)
    return ap.parse_args()


def agent_params(agent: PPOAgent):
    p = {'log_std': agent.log_std.copy()}
    for tag, net in (('a', agent.actor), ('c', agent.critic)):
        for i in range(len(net.W)):
            p['%s_W%d' % (tag, i)] = net.W[i].copy()
            p['%s_b%d' % (tag, i)] = net.b[i].copy()
    return p


class LiveView:
    """MotrixSim RenderApp window + immediate-mode gizmos + matplotlib training monitor."""

    def __init__(self, env, use_gui=True, use_monitor=True, task='pick'):
        self.env = env
        self.render = None
        self.fig = None
        self.plt = None
        self.hist = {'ep': [], 'ret': [], 'succ': [], 'cos_front': [], 'up_z': [], 'lift': []}
        self.target_pt = np.array([E.BOTTLE_REST[0], E.BOTTLE_REST[1] + 0.01, E.BOTTLE_REST[2] + 0.095])
        self.place_pt = None
        if task == 'carry':
            self.place_pt = np.array([2.39, 2.64, 0.895])
        if use_gui:
            from motrixsim.render import RenderApp, Color
            self.Color = Color
            self.render = RenderApp('warn')
            self.render.launch(env.model)
            try:
                # over-the-shoulder view of the shelf: azimuth +90 puts the camera behind the robot (-Y side)
                if task == 'carry':
                    self.render.system_camera.set_view(lookat=[1.80, 2.30, 0.88], distance=2.15,
                                                       elevation=-22.0, azimuth=90.0)
                else:
                    self.render.system_camera.set_view(lookat=[1.21, 2.48, 0.88], distance=1.15,
                                                       elevation=-20.0, azimuth=90.0)
            except Exception as exc:
                print('[view] set_view failed:', exc)
        if use_monitor:
            try:
                import matplotlib
                matplotlib.use('TkAgg')
                import matplotlib.pyplot as plt
                self.plt = plt
                plt.ion()
                self.fig, (self.ax, self.ax2) = plt.subplots(2, 1, figsize=(7.2, 5.4), num='训练监控 (PPO)')
                self.fig.tight_layout(pad=2.2)
                self.ax_r = self.ax.twinx()
                self.arrange_windows()
            except Exception as exc:
                print('[view] monitor disabled:', exc)
                self.fig = None

    def alive(self):
        if self.render is None:
            return True
        try:
            return not self.render.is_closed()
        except Exception:
            return True

    def arrange_windows(self):
        """Bring the 3D window to the front and dock the monitor on the right side of the screen."""
        try:
            import ctypes
            from ctypes import wintypes
            user32 = ctypes.windll.user32
            user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                            ctypes.c_int, ctypes.c_int, ctypes.c_uint]
            user32.SetWindowPos.restype = wintypes.BOOL
            user32.GetSystemMetrics.argtypes = [ctypes.c_int]
            user32.GetSystemMetrics.restype = ctypes.c_int
            user32.IsWindowVisible.argtypes = [wintypes.HWND]
            user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
            pid = os.getpid()
            found = {}
            proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

            def cb(hwnd, lparam):
                p = wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(p))
                if p.value == pid and user32.IsWindowVisible(hwnd):
                    buf = ctypes.create_unicode_buffer(256)
                    user32.GetWindowTextW(hwnd, buf, 256)
                    if buf.value in ('MotrixRender', '训练监控 (PPO)'):
                        found[buf.value] = hwnd
                return True

            user32.EnumWindows(proc_type(cb), 0)
            HWND_TOPMOST = wintypes.HWND(-1)
            SWP_SHOWWINDOW = 0x0040
            sw = user32.GetSystemMetrics(0)
            # order matters: 3D window first, monitor last so the monitor stays on top
            if 'MotrixRender' in found:
                user32.SetWindowPos(found['MotrixRender'], HWND_TOPMOST, 0, 0, 0, 0,
                                    0x0002 | 0x0001 | SWP_SHOWWINDOW)
            if '训练监控 (PPO)' in found:
                w, h = 660, 500
                user32.SetWindowPos(found['训练监控 (PPO)'], HWND_TOPMOST, max(0, sw - w - 40), 60, w, h,
                                    SWP_SHOWWINDOW)
        except Exception as exc:
            print('[view] arrange_windows failed:', repr(exc), flush=True)

    def frame(self, state=None):
        if self.render is None:
            return
        giz = self.render.gizmos
        C = self.Color
        st = state if state is not None else self.env.last_state
        if st is not None:
            p = np.asarray(st['bottle_pos'], dtype=float)
            front = np.asarray(st['front'], dtype=float)
            up = np.asarray(st['up'], dtype=float)
            fcol = C.rgb(0.1, 0.95, 0.3) if st['cos_front'] > 0.94 else C.rgb(1.0, 0.55, 0.1)
            ucol = C.rgb(0.2, 0.8, 1.0) if st['up_z'] > 0.97 else C.rgb(1.0, 0.2, 0.2)
            giz.draw_arrow(start=p, end=p + front * 0.09, color=fcol)
            giz.draw_arrow(start=p, end=p + up * 0.075, color=ucol)
        giz.draw_sphere(0.011, self.target_pt, color=C.rgb(1.0, 0.75, 0.1))
        if self.place_pt is not None:
            giz.draw_sphere(0.013, self.place_pt, color=C.rgb(1.0, 0.35, 0.05))
        self.render.sync(self.env.data)

    def log_episode(self, ep_idx, ret, info, greedy=False):
        self.hist['ep'].append(ep_idx)
        self.hist['ret'].append(ret)
        self.hist['succ'].append(1.0 if info.get('success') else 0.0)
        self.hist['cos_front'].append(info.get('cos_front', 0.0) or 0.0)
        self.hist['up_z'].append(info.get('up_z', 0.0) or 0.0)
        self.hist['lift'].append(info.get('lift', 0.0) or 0.0)
        if self.fig is None:
            return
        try:
            ep = np.array(self.hist['ep'])
            ret = np.array(self.hist['ret'])
            succ = np.array(self.hist['succ'])
            win = min(20, len(ret))
            rm = np.convolve(ret, np.ones(win) / win, mode='valid')
            self.ax.clear()
            self.ax_r.clear()
            self.ax.plot(ep, ret, color='#7aa7ff', lw=1.0, alpha=0.6, label='episode return')
            self.ax.plot(ep[win - 1:], rm, color='#1f6feb', lw=1.8, label=f'return (MA{win})')
            self.ax.set_ylabel('return')
            self.ax.grid(alpha=0.25)
            sr = np.convolve(succ, np.ones(win) / win, mode='valid') * 100.0
            self.ax_r.plot(ep[win - 1:], sr, color='#12a150', lw=1.8, label=f'success pct (MA{win})')
            self.ax_r.set_ylim(0, 105)
            self.ax_r.set_ylabel('success %')
            self.ax.set_title(f'Dual-arm bottle RL — episode {int(ep[-1])}')
            lines = self.ax.get_lines() + self.ax_r.get_lines()
            self.ax.legend(lines, [l.get_label() for l in lines], loc='lower right', fontsize=8)
            self.ax2.clear()
            self.ax2.plot(ep, self.hist['cos_front'], color='#12a150', lw=1.2, label='front alignment cos (>=0.94)')
            self.ax2.plot(ep, self.hist['up_z'], color='#1f6feb', lw=1.2, label='upright cos (>=0.97)')
            self.ax2.plot(ep, self.hist['lift'], color='#f08c00', lw=1.2, label='lift (>=0.85)')
            self.ax2.axhline(0.94, color='#12a150', ls='--', lw=0.8, alpha=0.6)
            self.ax2.axhline(0.97, color='#1f6feb', ls='--', lw=0.8, alpha=0.6)
            self.ax2.axhline(0.85, color='#f08c00', ls='--', lw=0.8, alpha=0.6)
            self.ax2.set_ylim(-0.05, 1.05)
            self.ax2.set_xlabel('episode')
            self.ax2.grid(alpha=0.25)
            self.ax2.legend(loc='lower right', fontsize=8)
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
        except Exception as exc:
            if not getattr(self, '_monitor_err', False):
                self._monitor_err = True
                print('[view] monitor update failed:', repr(exc), flush=True)

    def close(self):
        if self.fig is not None and self.plt is not None:
            try:
                self.plt.close(self.fig)
            except Exception:
                pass


def collect_episode(env, agent, rng, greedy=False, seed=None, view=None, render_every=1):
    """Run one episode on the main env (optionally rendered live) and return an episode dict."""
    obs, _ = env.reset(seed=seed)
    ep = {'obs': [], 'act': [], 'logp': [], 'val': [], 'rew': [], 'done': []}
    ep_ret = 0.0
    done = False
    step = 0
    info = {}
    while not done:
        a, logp, val = agent.act(obs, deterministic=greedy, rng=rng)
        obs_next, r, done, info = env.step(a)
        ep['obs'].append(obs)
        ep['act'].append(np.asarray(a, dtype=float))  # raw sample: logp must match the stored action
        ep['logp'].append(logp)
        ep['val'].append(val)
        ep['rew'].append(r)
        ep['done'].append(done)
        ep_ret += r
        step += 1
        if view is not None and step % max(1, render_every) == 0:
            view.frame(env.last_state)
        obs = obs_next
    ep['obs'] = np.asarray(ep['obs'], dtype=np.float32)
    ep['act'] = np.asarray(ep['act'], dtype=float)
    for k in ('logp', 'val', 'rew'):
        ep[k] = np.asarray(ep[k], dtype=float)
    ep['done'] = np.asarray(ep['done'], dtype=bool)
    ep['last_obs'] = np.asarray(obs, dtype=np.float32)
    ep['timeout'] = bool(info.get('timeout', False))
    ep['info'] = {k: info.get(k) for k in ('success', 'lift', 'cos_front', 'up_z', 'bottle_yaw_deg',
                                           'contact_R', 'contact_L', 'steps', 'dist_R', 'dist_L')}
    ep['info']['return'] = round(ep_ret, 3)
    return ep


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.task == 'carry':
        from dual_arm_carry_env import DualArmCarryEnv, CARRY_XML
        env = DualArmCarryEnv(seed=args.seed, max_steps=args.max_steps,
                              bottle_yaw_range=math.radians(args.yaw_range_deg), jitter=args.jitter)
        xml_path = CARRY_XML
    else:
        env = E.DualArmBottleEnv(seed=args.seed, max_steps=args.max_steps,
                                 bottle_yaw_range=math.radians(args.yaw_range_deg), jitter=args.jitter)
        xml_path = E.XML
    agent = PPOAgent(env.obs_dim, env.action_dim, hidden=args.hidden, lr=args.lr, ent_coef=args.ent_coef,
                     log_std_init=(args.log_std_init if args.log_std_init is not None else -0.9), seed=args.seed)
    if args.resume and os.path.exists(args.resume):
        agent.load(args.resume)
        if args.log_std_init is not None:
            agent.log_std[:] = float(args.log_std_init)
        print('[train] resumed from', args.resume)
    print('[train] obs_dim=%d action_dim=%d workers=%d | checkpoint dir: %s' % (
        env.obs_dim, env.action_dim, args.workers, args.out_dir), flush=True)

    use_gui = not args.no_gui
    rng = np.random.default_rng(args.seed + 777)

    # Spawn and warm up workers BEFORE opening the render window (avoids GPU/RAM startup spikes).
    pool = None
    if args.workers > 0:
        import multiprocessing as mp
        ctx = mp.get_context('spawn')
        pool = ctx.Pool(processes=args.workers, initializer=init_worker,
                        initargs=(args.workers, xml_path, math.radians(args.yaw_range_deg),
                                  args.jitter, args.max_steps, args.seed, args.task, args.hidden))
        print('[train] starting %d rollout workers ...' % args.workers, flush=True)
        pool.map(ping, range(args.workers))
        print('[train] rollout workers ready', flush=True)

    view = LiveView(env, use_gui=use_gui, use_monitor=(not args.no_monitor) and use_gui, task=args.task)

    csv_path = os.path.join(args.out_dir, 'episodes.csv')
    new_csv = not os.path.exists(csv_path)
    f_csv = open(csv_path, 'a', newline='', encoding='utf-8')
    writer = csv.writer(f_csv)
    if new_csv:
        writer.writerow(['update', 'episode', 'greedy', 'return', 'success', 'lift', 'cos_front', 'up_z',
                         'bottle_yaw_deg', 'contact_R', 'contact_L', 'steps', 'dist_R', 'dist_L'])

    best_success_rate = -1.0
    best_score = -1e9
    total_ep = 0
    total_steps = 0
    t_start = time.time()
    metrics = {'updates': [], 'best_success_rate': 0.0, 'total_episodes': 0, 'elapsed_s': 0.0}
    stop = False
    try:
        # baseline greedy evaluation of the starting policy (rendered live)
        if args.eval_every > 0 and view.alive():
            g_ep = collect_episode(env, agent, rng, greedy=True, seed=int(rng.integers(0, 2 ** 31 - 1)),
                                   view=view, render_every=args.render_every)
            total_ep += 1
            g_info = g_ep['info']
            base_success = bool(g_info.get('success'))
            writer.writerow([0, total_ep, 1, g_info['return'], int(base_success), g_info.get('lift'),
                             g_info.get('cos_front'), g_info.get('up_z'), g_info.get('bottle_yaw_deg'),
                             g_info.get('contact_R'), g_info.get('contact_L'), g_info.get('steps'),
                             g_info.get('dist_R'), g_info.get('dist_L')])
            f_csv.flush()
            view.log_episode(total_ep, g_info['return'], g_info, greedy=True)
            best_score = (1000.0 if base_success else 0.0) + float(g_info['return'])
            metrics['baseline_greedy_success'] = base_success
            agent.save(os.path.join(args.out_dir, 'checkpoint_best.npz'))
            print('[train] baseline greedy eval: success=%s return=%.1f lift=%s front=%s up=%s' % (
                base_success, g_info['return'], g_info.get('lift'), g_info.get('cos_front'), g_info.get('up_z')), flush=True)
            view.arrange_windows()
        for update in range(1, args.updates + 1):
            if not view.alive():
                break
            n_eps = args.episodes_per_update
            n_main = max(0, min(args.main_episodes, n_eps)) if args.workers > 0 else n_eps
            seeds = [int(x) for x in rng.integers(0, 2 ** 31 - 1, size=n_eps)]

            # launch parallel worker rollouts (non-rendered episodes)
            async_res = None
            if pool is not None and n_eps > n_main:
                w_seeds = seeds[n_main:]
                chunks = [w_seeds[i::args.workers] for i in range(args.workers)]
                tasks = [(agent_params(agent), ch, False) for ch in chunks if ch]
                async_res = pool.map_async(rollout, tasks)

            episodes = []
            # rendered live episodes with the current policy (main env)
            for k in range(n_main):
                if not view.alive():
                    stop = True
                    break
                ep = collect_episode(env, agent, rng, greedy=False, seed=seeds[k], view=view,
                                     render_every=args.render_every)
                episodes.append(ep)
            if stop:
                break
            if async_res is not None:
                for eps in async_res.get():
                    episodes.extend(eps)

            # assemble PPO batch + log episodes
            buf_obs, buf_act, buf_logp, buf_adv, buf_ret = [], [], [], [], []
            ep_returns, ep_succ, ep_lift, ep_front, ep_up = [], [], [], [], []
            for ep in episodes:
                last_val = float(agent.value(ep['last_obs'][None, :])[0]) if ep['timeout'] else 0.0
                adv, ret = agent.gae(ep['rew'], ep['val'], ep['done'], last_val)
                buf_obs.append(ep['obs']); buf_act.append(ep['act']); buf_logp.append(ep['logp'])
                buf_adv.append(adv); buf_ret.append(ret)
                info = ep['info']
                total_ep += 1
                total_steps += len(ep['rew'])
                ep_returns.append(info['return'])
                ep_succ.append(1.0 if info.get('success') else 0.0)
                ep_lift.append(info.get('lift') or 0.0)
                ep_front.append(info.get('cos_front') or 0.0)
                ep_up.append(info.get('up_z') or 0.0)
                writer.writerow([update, total_ep, 0, info['return'], int(bool(info.get('success'))),
                                 info.get('lift'), info.get('cos_front'), info.get('up_z'),
                                 info.get('bottle_yaw_deg'), info.get('contact_R'), info.get('contact_L'),
                                 info.get('steps'), info.get('dist_R'), info.get('dist_L')])
                view.log_episode(total_ep, info['return'], info, greedy=False)
            obs_all = np.concatenate(buf_obs, axis=0)
            act_all = np.concatenate(buf_act, axis=0)
            logp_all = np.concatenate(buf_logp, axis=0)
            adv_all = np.concatenate(buf_adv, axis=0)
            ret_all = np.concatenate(buf_ret, axis=0)
            stats = agent.update(obs_all, act_all, logp_all, adv_all, ret_all)

            # greedy evaluation episode (rendered live)
            eval_success = None
            if args.eval_every > 0 and update % args.eval_every == 0 and view.alive():
                g_ep = collect_episode(env, agent, rng, greedy=True, seed=int(rng.integers(0, 2 ** 31 - 1)),
                                       view=view, render_every=args.render_every)
                total_ep += 1
                g_info = g_ep['info']
                eval_success = bool(g_info.get('success'))
                writer.writerow([update, total_ep, 1, g_info['return'], int(eval_success), g_info.get('lift'),
                                 g_info.get('cos_front'), g_info.get('up_z'), g_info.get('bottle_yaw_deg'),
                                 g_info.get('contact_R'), g_info.get('contact_L'), g_info.get('steps'),
                                 g_info.get('dist_R'), g_info.get('dist_L')])
                view.log_episode(total_ep, g_info['return'], g_info, greedy=True)
                score = (1000.0 if eval_success else 0.0) + float(g_info['return'])
                if score > best_score:
                    best_score = score
                    agent.save(os.path.join(args.out_dir, 'checkpoint_best.npz'))
                    metrics['best_greedy'] = {'update': update, 'success': eval_success,
                                              'return': g_info['return']}
            f_csv.flush()

            elapsed = time.time() - t_start
            m = {
                'update': update, 'episodes': total_ep, 'mean_return': round(float(np.mean(ep_returns)), 2),
                'success_rate': round(float(np.mean(ep_succ)), 3), 'mean_lift': round(float(np.mean(ep_lift)), 3),
                'mean_cos_front': round(float(np.mean(ep_front)), 3), 'mean_up_z': round(float(np.mean(ep_up)), 3),
                'greedy_success': eval_success, 'pg_loss': round(stats['pg_loss'], 4),
                'v_loss': round(stats['v_loss'], 4), 'entropy': round(stats['entropy'], 3),
                'kl': round(stats['kl'], 4), 'clipfrac': round(stats['clipfrac'], 3),
                'steps_per_s': round(total_steps / max(1e-6, elapsed), 1), 'elapsed_s': round(elapsed, 1),
            }
            metrics['updates'].append(m)
            metrics['total_episodes'] = total_ep
            metrics['elapsed_s'] = round(elapsed, 1)
            if m['success_rate'] > best_success_rate:
                best_success_rate = m['success_rate']
                metrics['best_success_rate'] = best_success_rate
            if update % max(1, args.save_every) == 0:
                agent.save(os.path.join(args.out_dir, 'checkpoint.npz'))
                with open(os.path.join(args.out_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
                    json.dump(metrics, f, ensure_ascii=False, indent=2)
            print('[upd %3d] ep=%4d ret=%7.2f succ=%.2f lift=%.2f front=%.2f up=%.2f greedy=%s '
                  'kl=%.4f ent=%.2f steps/s=%.0f t=%.0fs' % (
                      update, total_ep, m['mean_return'], m['success_rate'], m['mean_lift'], m['mean_cos_front'],
                      m['mean_up_z'], eval_success, m['kl'], m['entropy'], m['steps_per_s'], elapsed), flush=True)

        # final greedy evaluation x3
        final_success = []
        for _ in range(3):
            if not view.alive():
                break
            g_ep = collect_episode(env, agent, rng, greedy=True, seed=int(rng.integers(0, 2 ** 31 - 1)),
                                   view=view, render_every=args.render_every)
            total_ep += 1
            g_info = g_ep['info']
            final_success.append(1.0 if g_info.get('success') else 0.0)
            writer.writerow([args.updates + 1, total_ep, 1, g_info['return'], int(bool(g_info.get('success'))),
                             g_info.get('lift'), g_info.get('cos_front'), g_info.get('up_z'),
                             g_info.get('bottle_yaw_deg'), g_info.get('contact_R'), g_info.get('contact_L'),
                             g_info.get('steps'), g_info.get('dist_R'), g_info.get('dist_L')])
            view.log_episode(total_ep, g_info['return'], g_info, greedy=True)
        f_csv.flush()
        metrics['final_greedy_success'] = final_success
        metrics['final_greedy_success_rate'] = float(np.mean(final_success)) if final_success else None
        agent.save(os.path.join(args.out_dir, 'checkpoint.npz'))
        with open(os.path.join(args.out_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        print('[train] done | final greedy success: %s | checkpoints in %s' % (final_success, args.out_dir), flush=True)
    finally:
        f_csv.close()
        if pool is not None:
            try:
                pool.terminate()
                pool.join()
            except Exception:
                pass
        view.close()


if __name__ == '__main__':
    main()
