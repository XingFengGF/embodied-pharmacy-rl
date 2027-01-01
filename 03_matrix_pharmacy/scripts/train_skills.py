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

from ppo_numpy import PPOAgent  # noqa: E402
from skill_cfg import (ACTIVE_SKILL_ORDER, DECISION_SEED_BASE,  # noqa: E402
                       DEFERRED_SKILLS, EXPERT_GATE, METRICS_FIELDS,
                       SELECTION_SEED_BASE, SKILLS, SKILL_ORDER,
                       allocate_workers, checkpoint_key, collect_stats,
                       default_workers, dual_rates, expert_gate_ok,
                       expert_terminal_fail, force_peak_stats,
                       gate_by_scene, merge_peak, metrics_row,
                       cap_policy_action, dagger_keep_episode,
                       rot_cap_for_skill,
                       policy_prob_schedule, resolve_policy_prob,
                       scene_breakdown_str,
                       seed_block_name, summarize_reset_trace)
try:  # simulator imports are lazy so dispatch/metrics logic stays
    from clutter_env import ACT_DIM, CRITIC_OBS_DIM, OBS_DIM  # noqa: E402
    from train_clutter_rl import fit_policy  # noqa: E402
except Exception:  # no motrixsim (synthetic checks): main() will refuse
    ACT_DIM = CRITIC_OBS_DIM = OBS_DIM = None
    fit_policy = None

GAMMA = 0.99

# v14 (LingYu-inspired): keep stage-transition segments in demos instead
# of trimming them. Skill chaining loses exactly at the seams (grasp
# success state vs lift_carry start distribution, seam zero-action), and
# LingYu v1.1.0 long-task demos keep transitions uncut for the same
# reason. We mark a window around every expert phase change, keep those
# samples in BC (they already were -- success-only filter is per
# episode, not per step; this makes retention explicit and measured),
# up-weight them in the BC fit, and report their share separately.
TRANSITION_WINDOW = 10        # steps either side of a phase change
TRANSITION_WEIGHT = 2.0       # BC sample weight inside the window


def transition_mask(phases_seq, window=TRANSITION_WINDOW):
    """phases_seq: per-step tuple/dict of expert phases. Returns bool
    array, True within `window` steps of any phase change (either arm).
    Pure logic, synthetic-tested; empty input -> empty mask."""
    n = len(phases_seq)
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask
    def key(ph):
        return tuple(sorted(ph.items())) if isinstance(ph, dict) else ph
    keys = [key(ph) for ph in phases_seq]
    for i in range(1, n):
        if keys[i] != keys[i - 1]:
            mask[max(0, i - window):min(n, i + window)] = True
    return mask


def training_record_template(skill=''):
    """v14 ABot-Sim-style training-record table (template only; the
    training algorithm is unchanged). ABot-Sim reported ~1000 pure-sim
    trajectories fine-tuned to 91.67% real success on shelf restocking;
    the comparable quantities for our records are demo count, fine-tune
    rounds and success by caliber -- recorded side by side so the
    2027-01-08 decision and MODEL.md cite measured numbers, not vibes.
    External figure is a feed summary, unverified against the paper;
    do not copy it into submission material without checking source."""
    return (
        '# 训练记录 %s\n\n'
        '| 项 | 本轮实测 | ABot-Sim 对照（外部摘要，未核原文） |\n'
        '|---|---|---|\n'
        '| 演示条数（成功局/采集局） | TODO | 约 1000 条纯仿真轨迹 |\n'
        '| 演示步数 / 过渡段占比 | TODO | 长任务过渡段保留 |\n'
        '| BC epochs / DAgger 轮次 | TODO | 微调（细节未核） |\n'
        '| placed 成功率（局数/种子块） | TODO | 真机 91.67%%（拣选） |\n'
        '| 力口径成功率（>18N 失败） | TODO | 无对应口径 |\n'
        '| crush 率 / 峰值力 p95 | TODO | 无对应口径 |\n'
        '| ckpt 文件 | TODO | - |\n\n'
        '注：对照列仅作量级参考；初赛口径以 placed/力口径双报为准，'
        '判定种子块 970000 不参与选模。\n' % (skill or '<skill>'))


def training_record_measured(skill, rows, bc_epochs=80):
    """v31: fill the v14 record table from measured metrics rows.

    rows: list of dicts keyed by METRICS_FIELDS for this skill.
    Demo counts are the kept (force-caliber success) episodes/steps
    actually fed to BC; eval rates are the best round by force
    caliber. No TODO survives a completed run."""
    rows = [r for r in rows if r.get('eval_mode') == 'policy'] or list(rows)
    kept = sum(int(r.get('demo_kept_episodes') or 0) for r in rows)
    kept_steps = sum(int(r.get('demo_kept_steps') or 0) for r in rows)
    filtered = sum(int(r.get('demo_filtered_episodes') or 0) for r in rows)
    force_filtered = sum(int(r.get('demo_force_filtered_episodes') or 0)
                         for r in rows)
    trans = [float(r['transition_frac_mean']) for r in rows
             if r.get('transition_frac_mean') not in ('', None)]
    best = max(rows, key=lambda r: (float(r.get('eval_force_success') or 0),
                                    float(r.get('eval_placed_success') or 0)),
               default={})
    return (
        '# 训练记录 %s\n\n'
        '| 项 | 本轮实测 | ABot-Sim 对照（外部摘要，未核原文） |\n'
        '|---|---|---|\n'
        '| 演示条数（成功局/采集局） | %d kept / %d usable'
        '（过滤 %d，其中 placed 但 >18N %d） | 约 1000 条纯仿真轨迹 |\n'
        '| 演示步数 / 过渡段占比 | %d 步 / %.3f | 长任务过渡段保留 |\n'
        '| BC epochs / DAgger 轮次 | %d / %d 轮 | 微调（细节未核） |\n'
        '| placed 成功率（局数/种子块） | %.4f（best round %s，'
        'selection 950000） | 真机 91.67%%（拣选） |\n'
        '| 力口径成功率（>18N 失败） | %.4f | 无对应口径 |\n'
        '| crush 率 / 峰值力 p95 | %.4f / %.2f N（force 口径，'
        'pre-roll p95 %.2f N 单列） | 无对应口径 |\n'
        '| ckpt 文件 | ckpt_skill_%s_best.npz / ckpt_skill_%s.npz | - |\n\n'
        '注：对照列仅作量级参考；初赛口径以 placed/力口径双报为准，'
        '判定种子块 970000 不参与选模。\n'
        % (skill, kept, kept + filtered, filtered, force_filtered,
           kept_steps, float(np.mean(trans)) if trans else 0.0,
           int(bc_epochs), len(rows),
           float(best.get('eval_placed_success') or 0),
           best.get('round', '-'),
           float(best.get('eval_force_success') or 0),
           float(best.get('crush_rate') or 0),
           float(best.get('eval_peak_force_p95') or 0),
           float(best.get('eval_preroll_peak_force_p95') or 0),
           skill, skill))


# ---------------------------------------------------------------------- worker
_PREROLL_SKILLS = ('lift_carry', 'place')


def _contact_baseline(expert):
    """Per-arm snapshot of the v17 contact counters, so an episode
    stat reports only what happened inside the episode (pre-roll
    skills do not reset the expert at handover)."""
    return {side: (getattr(arm, 'guard_trigger_count', 0),
                   len(getattr(arm, 'directed_offs', [])),
                   getattr(arm, 'close_corner_freezes', 0),
                   getattr(arm, 'close_df_freezes', 0),
                   dict(getattr(arm, 'close_reason_counts', {}) or {}),
                   getattr(arm, 'close_steps', 0),
                   len(getattr(arm, 'spike_events', []) or []),
                   getattr(arm, 'desc_contact_stop_count', 0),
                   getattr(arm, 'adm_events', 0))
            for side, arm in expert.arms.items()}


def _contact_stats(expert, base=None):
    """v17 diagnose fields: descend-guard triggers, applied
    directed-offset magnitudes (mm), close corner/df freeze steps.
    base=None reports cumulative counters (pre-roll failure path,
    where the counters ARE the pre-roll evidence)."""
    guard = corner = df = steps = cstop = adm = 0
    offs_mm = []
    spike_events = []
    reasons = {}
    cmd_hashes = {}
    for side, arm in expert.arms.items():
        g0, n0, c0, d0, r0, s0, e0, cs0, ad0 = (base or {}).get(
            side, (0, 0, 0, 0, {}, 0, 0, 0, 0))
        guard += getattr(arm, 'guard_trigger_count', 0) - g0
        cstop += getattr(arm, 'desc_contact_stop_count', 0) - cs0
        adm += getattr(arm, 'adm_events', 0) - ad0
        corner += getattr(arm, 'close_corner_freezes', 0) - c0
        df += getattr(arm, 'close_df_freezes', 0) - d0
        steps += getattr(arm, 'close_steps', 0) - s0
        for k, v in (getattr(arm, 'close_reason_counts', {})
                     or {}).items():
            reasons[k] = reasons.get(k, 0) + int(v) - int(r0.get(k, 0))
        cmd_hashes[side] = int(getattr(arm, 'close_cmd_hash', 0))
        for ev in (getattr(arm, 'spike_events', []) or [])[e0:]:
            spike_events.append(dict(ev, side=side))
        offs_mm += [round(abs(o) * 1e3, 2)
                    for o in getattr(arm, 'directed_offs', [])[n0:]]
    # v18: intervention steps = every non-free close decision
    # (contact creep scaling counts: ramp differs from v16 there)
    interv = sum(v for k, v in reasons.items() if k != 'free')
    return {'guard_trigger_count': int(guard),
            'directed_off_mm': offs_mm,
            'close_corner_freezes': int(corner),
            'close_df_freezes': int(df),
            'close_reason_counts': reasons,
            'close_steps': int(steps),
            'close_intervention_steps': int(interv),
            'close_cmd_hash': cmd_hashes,
            'desc_contact_stop_count': int(cstop),
            'adm_events': int(adm),
            'spike_events': spike_events,
            'rel_yaw_max_deg': round(max(
                [getattr(arm, 'rel_yaw_max_deg', 0.0)
                 for arm in expert.arms.values()] or [0.0]), 1),
            'hand_yaw_max_deg': round(max(
                [getattr(arm, 'hand_yaw_max_deg', 0.0)
                 for arm in expert.arms.values()] or [0.0]), 1),
            'fast_retry_cnt': int(sum(
                getattr(arm, 'fast_retry_cnt', 0)
                for arm in expert.arms.values())),
            'fast_retry_total': int(sum(
                getattr(arm, 'fast_retry_total', 0)
                for arm in expert.arms.values()))}


def _skill_episode(skill_env, expert, agent, seed, policy_prob, rng, deterministic=False):
    obs, info = skill_env.reset(seed=seed)
    if not info.get('preroll_ok', True):
        # v7: pre-roll failure = expert never reached the skill start. The
        # episode does not run (SkillEnv leaves it done), enters no BC data,
        # and is excluded from the collect_success denominator; it is
        # counted only in preroll_fail_rate (skill_cfg.collect_stats).
        reset_summ = {'peak_force': float(info.get('reset_peak_force', 0.0)),
                      'peak_step': info.get('reset_peak_step'),
                      'peak_phase': info.get('reset_peak_phase')}
        peak = merge_peak(reset_summ, 0.0, -1)
        return {'obs': np.zeros((0,) + np.asarray(obs).shape),
                'cobs': np.zeros((0,) + np.asarray(skill_env.critic_obs).shape),
                'act': np.zeros((0, 14)), 'ret': np.zeros((0,)),
                'trans': np.zeros((0,), dtype=bool),
                'wgt': np.zeros((0,)),
                'stat': {'seed': seed, 'success': False,
                         'placed_success': False, 'force_success': False,
                         'scene_type': info.get(
                             'scene_type',
                             getattr(skill_env, 'scene_type', 'normal')),
                         'placed_count': int(info.get('placed_count', 0)),
                         'active_count': int(info.get('active_count', 0)),
                         'steps': 0,
                         'fail': 'preroll_failed',
                         'peak_force': round(peak['peak_force'], 2),
                         'force_peak_force': round(
                             float(getattr(skill_env, 'reset_force_peak',
                                           0.0)), 2),
                         'preroll_peak_force': round(
                             float(info.get('preroll_peak_force', 0.0)), 2),
                         'skill_peak_force': 0.0,
                         'reset_peak_force': round(reset_summ['peak_force'], 2),
                         'preroll_ok': False,
                         'peak_step': peak['peak_step'],
                         'peak_phase': peak['peak_phase'],
                         'peak_expert_phase': None,
                         'peak_fmin': 0.0, 'peak_fmax': 0.0,
                         'crush_step': None, 'crush_phase': None,
                         'preroll_fail_reason': info.get(
                             'preroll_fail_reason'),
                         'first_forces': list(info.get('first_forces_reset', [])),
                         'expert_phases': dict(skill_env.expert.phases),
                         **_contact_stats(skill_env.expert),
                         'transition_steps': 0,
                         'transition_frac': 0.0,
                         'return': 0.0}}
    # v6 ROOT CAUSE: expert must be skill_env.expert (the instance that ran
    # pre-roll) and must NOT be reset for pre-roll skills. v5 created a second
    # expert and reset() it to 'select' while the arm was holding the box;
    # select servos to the observe pose with gripper cmd 0, i.e. it opened the
    # gripper and dropped the box (lift_carry collect 0.29; place 0.94 only
    # because the dropped box often landed on the pad).
    expert = skill_env.expert
    if skill_env.skill not in _PREROLL_SKILLS:
        expert.reset()
    contact_base = _contact_baseline(expert)
    ep_obs, ep_cobs, ep_act, ep_rew = [], [], [], []
    ep_phases = []  # v14 transition-window marking
    peak = 0.0
    peak_step = -1
    first_forces = []
    # v12 phase attribution: which expert phase produced the peak / first
    # crush-level force, and the finger fmin/fmax there. Gate json used
    # to record only peak_step>50, so inverted crush (86%) could not be
    # split between close / reorient / carry without a re-run guess.
    peak_expert_phase = None
    peak_fmin = peak_fmax = 0.0
    crush_step = None
    crush_phase = None
    expert_term_fail = None
    while not skill_env.done:
        # policy_prob == 0 means expert-only (e.g. diagnose_skills gates pass
        # deterministic=True with policy_prob=0.0); never let deterministic
        # override an explicit zero policy probability
        use_policy = agent is not None and policy_prob > 0.0 and (
            deterministic or rng.random() < policy_prob)
        # v33: one cap value for policy execution AND the BC label.
        # Expert labels reach pos norm 1 while policy execution is
        # capped at 0.5; teaching the uncapped magnitude makes BC
        # saturate and rely on the execution cap to rescale, a
        # train/execute mismatch. Cap the label identically.
        pos_cap = float(os.environ.get('EPR_V33_POLICY_POS_CAP', '0.5'))
        # v36 per-skill rot cap, execution AND label (grasp uncapped
        # = ckpt_merged_v33 training distribution; selector matches)
        rot_cap = rot_cap_for_skill(skill_env.skill)
        if use_policy:
            a_pol, _, _ = agent.act(obs, deterministic=deterministic, rng=rng,
                                    critic_obs=skill_env.critic_obs)
            # cap policy arm speed (saturated 15mm/step into rigid
            # contact = 10^4N single-step peaks; shield is reactive)
            a_exec = cap_policy_action(a_pol, pos_cap, rot_cap=rot_cap)
            a_exp = expert.act(skill_env.env, advance=False)
        else:
            a_exp = expert.act(skill_env.env)
            a_exec = np.clip(a_exp, -1.0, 1.0)
        ep_obs.append(obs.copy())
        ep_cobs.append(np.asarray(skill_env.critic_obs).copy())
        ep_act.append(cap_policy_action(a_exp, pos_cap, rot_cap=rot_cap))
        phases_before = dict(expert.phases)
        ep_phases.append(phases_before)
        obs, r, done, info = skill_env.step(a_exec)
        ep_rew.append(r)
        # arm that produced the largest finger force this step
        side_peak = max(skill_env.forces,
                        key=lambda s_: float(skill_env.forces[s_].max()))
        f_now = float(skill_env.forces[side_peak].max())
        if len(first_forces) < 10:
            first_forces.append(round(f_now, 2))
        if f_now > peak:
            peak, peak_step = f_now, len(ep_rew) - 1
            peak_expert_phase = phases_before.get(side_peak)
            peak_fmax = f_now
            peak_fmin = float(skill_env.forces[side_peak].min())
        if crush_step is None and (info.get('crush') or f_now > 18.0):
            crush_step = len(ep_rew) - 1
            crush_phase = phases_before.get(side_peak)
        # v25: expert-only episode, both arms terminal 'done' -> outcome
        # cannot change (done arms hold pose, gripper open, no exit);
        # stop instead of burning the horizon into a fake 'timeout'.
        # Success is still only the predicate (info skill_success);
        # done alone never counts. Policy/DAgger episodes excluded:
        # expert state does not advance on policy steps there.
        if agent is None or policy_prob <= 0.0:
            if not info.get('placed_success'):
                term = expert_terminal_fail(
                    expert.phases,
                    [getattr(a, 'fail_reason', None)
                     for a in expert.arms.values()],
                    getattr(expert, 't_phase', 0))
                if term:
                    expert_term_fail = term
                    break
    ok = bool(info.get('skill_success'))          # force caliber (18 N)
    placed_ok = bool(info.get('placed_success', ok))
    # v7: overall peak covers reset/pre-roll (negative peak_step + phase tag)
    # as well as skill steps; first_forces starts at reset, not skill step 0.
    # force_peak excludes the expert pre-roll spike (reported apart) and is
    # what dual_rates' over-limit count judges.
    reset_summ = summarize_reset_trace(getattr(skill_env, '_reset_trace', []))
    peak_all = merge_peak(reset_summ, peak, peak_step)
    force_peak = max(peak, float(getattr(skill_env, 'reset_force_peak', 0.0)))
    first_forces = (reset_summ['first_forces'] + first_forces)[:10]
    if ok:
        g, rs = 0.0, []
        for r in reversed(ep_rew):
            g = r + GAMMA * g
            rs.append(g)
        rets = rs[::-1]
    else:
        rets = [float('nan')] * len(ep_rew)
    trans = transition_mask(ep_phases)
    wgt = np.where(trans, TRANSITION_WEIGHT, 1.0)
    return {'obs': np.asarray(ep_obs), 'cobs': np.asarray(ep_cobs),
            'act': np.asarray(ep_act), 'ret': np.asarray(rets),
            'trans': trans, 'wgt': wgt,
            'stat': {'seed': seed, 'success': ok, 'placed_success': placed_ok,
                     'force_success': ok,
                     'scene_type': info.get('scene_type', 'normal'),
                     'placed_count': int(info.get('placed_count', 0)),
                     'active_count': int(info.get('active_count', 0)),
                     'steps': info.get('steps'),
                     'fail': expert_term_fail or info.get('fail'),
                     'expert_fail_reasons': sorted({
                         getattr(a, 'fail_reason', None)
                         for a in expert.arms.values()
                         if getattr(a, 'fail_reason', None)}),
                     'peak_force': round(peak_all['peak_force'], 2),
                     'force_peak_force': round(force_peak, 2),
                     'skill_peak_force': round(peak, 2),
                     'reset_peak_force': round(reset_summ['peak_force'], 2),
                     'preroll_peak_force': round(
                         float(info.get('preroll_peak_force', 0.0)), 2),
                     'preroll_ok': bool(info.get('preroll_ok', True)),
                     'peak_step': peak_all['peak_step'],
                     'peak_phase': peak_all['peak_phase'],
                     # v12 phase attribution (see loop): peak/crush expert
                     # phase + finger force spread at the peak; final
                     # phases say where a timeout/failure was sitting
                     'peak_expert_phase': peak_expert_phase,
                     'peak_fmin': round(peak_fmin, 2),
                     'peak_fmax': round(peak_fmax, 2),
                     'crush_step': crush_step,
                     'crush_phase': crush_phase,
                     'first_forces': first_forces,
                     'expert_phases': dict(expert.phases),
                     **_contact_stats(expert, contact_base),
                     'transition_steps': int(trans.sum()),
                     'transition_frac': round(
                         float(trans.mean()) if len(trans) else 0.0, 3),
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


def dispatch(pool, seeds, policy_prob, deterministic=False, skill=None):
    """Send one episode per seed across the pool; returns list of results.

    policy_prob: scalar, or {skill: prob} with skill= naming the line.
    v6 indexed the dict with an undefined variable and crashed on any
    dict input; resolve_policy_prob raises a clear error instead."""
    if not pool:
        raise RuntimeError('empty worker pool')
    prob = resolve_policy_prob(policy_prob, skill)
    results = [None] * len(seeds)
    pending = list(enumerate(seeds))
    busy = {}
    while pending or busy:
        for wi, w in enumerate(pool):
            if wi not in busy and pending:
                i, sd = pending.pop(0)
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
                    prob = resolve_policy_prob(policy_prob, s)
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
    ap.add_argument('--skills', type=str,
                    default=','.join(ACTIVE_SKILL_ORDER),  # v13: orient deferred
                    help='comma list of skill lines to run')
    ap.add_argument('--rounds', type=int, default=4, help='BC + DAgger rounds per line')
    ap.add_argument('--episodes-per-round', type=int, default=48)
    ap.add_argument('--eval-episodes', type=int, default=20)
    ap.add_argument('--eval-seed-base', type=int, default=SELECTION_SEED_BASE,
                    help='selection-eval seed base (v9: default selection '
                         'block 950000; the 2027-01-08 decision block is '
                         '970000 and must stay untouched by selection)')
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
    # v33 grasp recipe knobs (92号: BC weak + DAgger collapse)
    ap.add_argument('--policy-prob-max', type=float, default=0.5,
                    help='DAgger mixing cap (v32 schedule reached 0.8)')
    ap.add_argument('--dagger-keep-all', action=argparse.BooleanOptionalAction,
                    default=True,
                    help='keep all DAgger episodes as corrective data '
                         '(--no-dagger-keep-all = v32 success-only)')
    ap.add_argument('--policy-pos-cap', type=float, default=0.5,
                    help='per-arm policy pos-action norm cap (0/1=off)')
    ap.add_argument('--round0-mult', type=int, default=1,
                    help='round-0 expert demo episodes multiplier')
    args = ap.parse_args()
    if OBS_DIM is None or fit_policy is None:
        raise RuntimeError('clutter_env/train_clutter_rl unavailable '
                           '(motrixsim missing); run in the sim venv')

    skills = [s.strip() for s in args.skills.split(',') if s.strip() in SKILLS]
    alloc = allocate_workers(args.workers, skills)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.out_dir or os.path.join(PROJ, 'logs', 'skills', 'run_' + stamp)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump({'args': vars(args), 'allocation': alloc,
                   'seed_blocks': {'selection_eval': args.eval_seed_base,
                                   'selection_block': seed_block_name(
                                       args.eval_seed_base),
                                   'decision_reserved': DECISION_SEED_BASE},
                   'skill_specs': {s: SKILLS[s] for s in skills}}, f,
                  ensure_ascii=False, indent=2, default=str)
    print('[run] out_dir=%s allocation=%s' % (out_dir, alloc), flush=True)
    with open(os.path.join(out_dir, 'training_record.md'), 'w',
              encoding='utf-8') as f:
        for s_ in skills:
            f.write(training_record_template(s_) + '\n')

    os.environ['EPR_V33_POLICY_POS_CAP'] = str(args.policy_pos_cap)
    env_kwargs = dict(seed=args.seed, use_perception=bool(args.perception),
                      force_shield=not args.no_force_shield,
                      hard_clamp=not args.no_hard_clamp)
    agent_kwargs = dict(obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=args.hidden,
                        critic_obs_dim=CRITIC_OBS_DIM, seed=args.seed)
    pools, agents, data = {}, {}, {}
    for s in skills:
        pools[s] = start_line(s, alloc[s], env_kwargs, agent_kwargs)
        agents[s] = PPOAgent(**agent_kwargs)
        data[s] = {'obs': [], 'cobs': [], 'act': [], 'ret': [], 'wgt': []}
    mf = open(os.path.join(out_dir, 'metrics.csv'), 'w', newline='', encoding='utf-8')
    mw = csv.writer(mf)
    mw.writerow(METRICS_FIELDS)  # v7: rows built via metrics_row(), never short
    blocked = set()
    record_rows = {s: [] for s in skills}
    best_ckpt = {}  # v9: skill -> (checkpoint_key, round); ckpt_skill_<s>_best.npz
    try:
        for rnd in range(args.rounds):
            t0 = time.time()
            policy_prob = policy_prob_schedule(rnd, args.policy_prob_max)
            # dispatch every line at once so lines truly run in parallel
            jobs = {}
            for s in skills:
                if s == 'full' or s in blocked:
                    continue  # full is evaluation-only; blocked = gate failed
                for w in pools[s]:
                    w['conn'].send(('weights', agents[s].get_weights()))
                n_ep = args.episodes_per_round * (
                    args.round0_mult if rnd == 0 else 1)
                seeds = [args.seed + rnd * 10000 + i for i in range(n_ep)]
                jobs[s] = (pools[s], seeds)
            collected = dispatch_many(jobs, policy_prob) if jobs else {}
            line_stats = {}
            eval_jobs = {}
            for s, results in collected.items():
                stats = [r['stat'] for r in results]
                usable = [r for r in results if r['stat']['preroll_ok']]
                for r in usable:
                    # v33: round0 success-only; DAgger rounds keep-all
                    # corrective data (success-only starved grasp)
                    if dagger_keep_episode(r['stat'], rnd,
                                           args.dagger_keep_all):
                        data[s]['obs'] += list(r['obs'])
                        data[s]['cobs'] += list(r['cobs'])
                        data[s]['act'] += list(r['act'])
                        data[s]['ret'] += list(r['ret'])
                        data[s]['wgt'] += list(r.get('wgt', []))
                # collect denominator = usable (pre-roll-ok) episodes only;
                # pre-roll failures are gated on their own rate (per scene
                # and pooled), not folded into collect. collect_success is
                # the force caliber; placed caliber reported beside it.
                cs = collect_stats(stats)
                usable_stats = [st for st in stats if st['preroll_ok']]
                collect_dual = dual_rates(usable_stats)
                collect_sr = cs['collect_success']
                # v6 expert-demo gate + v7 per-scene: round 0 is pure
                # expert; if the expert cannot do the skill in this env,
                # BC on its demos is poison. Judged per scene type on the
                # force caliber (orient inverted/side/tilted each >= gate):
                # a pooled average hid a failing slice in v6.
                gate_report = gate_by_scene(stats, s, args.expert_gate)
                if rnd == 0 and not args.no_expert_gate and \
                        not (gate_report['_pass']
                             and expert_gate_ok(stats, args.expert_gate)):
                    blocked.add(s)
                    print('[gate] %s BLOCKED: expert collect placed=%.3f '
                          'force=%.3f (usable %d/%d) preroll_fail=%.3f, '
                          'per-scene force %s < %.2f; line will not train. '
                          'Run diagnose_skills.py.' %
                          (s, collect_dual['placed_success_rate'], collect_sr,
                           cs['usable'], cs['episodes'],
                           cs['preroll_fail_rate'],
                           scene_breakdown_str(gate_report),
                           args.expert_gate), flush=True)
                if s not in blocked and len(data[s]['obs']) >= 64:
                    obs = np.asarray(data[s]['obs'], dtype=float)
                    # v33: freeze obs norm after round0; refitting on
                    # growing DAgger data shifts the input distribution
                    # under the already-fitted actor every round
                    if rnd == 0:
                        agents[s].set_obs_norm(
                            obs, np.asarray(data[s]['cobs'], dtype=float))
                    fit_policy(agents[s], obs, np.asarray(data[s]['cobs'], dtype=float),
                               np.asarray(data[s]['act'], dtype=float),
                               np.asarray(data[s]['ret'], dtype=float),
                               epochs=args.bc_epochs, seed=args.seed + rnd, tag=s,
                               sample_weight=np.asarray(data[s]['wgt'],
                                                        dtype=float))
                    agents[s].save(os.path.join(out_dir, 'ckpt_skill_%s.npz' % s))
                kept = [r for r in usable if dagger_keep_episode(
                    r['stat'], rnd, args.dagger_keep_all)]
                demo_counts = {
                    'demo_kept_episodes': len(kept),
                    'demo_kept_steps': int(sum(len(r['obs']) for r in kept)),
                    'demo_filtered_episodes': len(usable) - len(kept),
                    # placed but over the 18N line: the peak<=18 demo
                    # filter proper (success == force caliber)
                    'demo_force_filtered_episodes': int(sum(
                        1 for r in usable
                        if r['stat'].get('placed_success')
                        and not r['stat']['success'])),
                    'transition_frac_mean': round(float(np.mean(
                        [r['stat'].get('transition_frac', 0.0)
                         for r in kept])) if kept else 0.0, 3)}
                cpeak = force_peak_stats(stats)['force_peak']
                demo_counts['collect_peak_force_mean'] = cpeak['mean']
                demo_counts['collect_peak_force_p95'] = cpeak['p95']
                line_stats[s] = (stats, collect_sr, collect_dual,
                                 gate_report, demo_counts)
                if s in blocked:
                    continue
                # fixed-seed deterministic eval: send weights now, evaluate all lines together
                for w in pools[s]:
                    w['conn'].send(('weights', agents[s].get_weights()))
                eval_seeds = [args.eval_seed_base + i for i in range(args.eval_episodes)]
                eval_jobs[s] = (pools[s], eval_seeds)
            # v6: full line actually evaluated (expert chained whole task);
            # v5 skipped it and metrics.csv came back header-only
            eval_probs = {s: 1.0 for s in eval_jobs}
            if 'full' in skills and pools.get('full'):
                eval_jobs['full'] = (pools['full'],
                                     [args.eval_seed_base + i
                                      for i in range(args.eval_episodes)])
                eval_probs['full'] = 0.0
            evals = dispatch_many(eval_jobs, eval_probs, deterministic=True) if eval_jobs else {}
            if 'full' in evals:
                # v7 label: this is the whole-task EXPERT chained, NOT the
                # skill selector. Selector numbers come only from
                # eval_chained.py --mode selector (selector_chained).
                fstats = [r['stat'] for r in evals['full']]
                fdual = dual_rates(fstats)
                fsr = fdual['force_success_rate']
                fpeak = force_peak_stats(fstats)
                fforces = np.array([st.get('force_peak_force', 0.0)
                                    for st in fstats], dtype=float)
                mw.writerow(metrics_row(
                    skill='full', round=rnd, episodes=len(fstats),
                    collect_success=round(fsr, 3), eval_success=round(fsr, 3),
                    eval_peak_force_mean=fpeak['force_peak']['mean'],
                    eval_peak_force_p95=fpeak['force_peak']['p95'],
                    eval_preroll_peak_force_p95=fpeak['preroll_peak']['p95'],
                    crush_rate=round(float(np.mean(
                        [st['fail'] == 'crush' for st in fstats])), 3),
                    policy_prob=0.0, time_s=round(time.time() - t0, 1),
                    gate_pass='', preroll_fail_rate=0.0,
                    peak_step_median=int(np.median(
                        [st['peak_step'] for st in fstats])),
                    collect_placed_success=fdual['placed_success_rate'],
                    eval_placed_success=fdual['placed_success_rate'],
                    collect_force_success=fsr, eval_force_success=fsr,
                    eval_mode='expert_chained',
                    scene_breakdown=scene_breakdown_str(
                        gate_by_scene(fstats, 'full', args.expert_gate)),
                    placed_count_mean=round(float(np.mean(
                        [st['placed_count'] for st in fstats])), 3)))
                mf.flush()
                print('[full round %d] expert_chained (NOT selector) '
                      'placed=%.2f force=%.2f peakF p95=%.1f; selector: '
                      'eval_chained.py --mode selector' %
                      (rnd, fdual['placed_success_rate'], fsr,
                       np.percentile(fforces, 95)), flush=True)
            for s, (stats, collect_sr, collect_dual, gate_report,
                    demo_counts) in line_stats.items():
                common = dict(
                    skill=s, round=rnd, episodes=len(stats),
                    collect_success=round(collect_sr, 3),
                    collect_placed_success=collect_dual['placed_success_rate'],
                    collect_force_success=collect_sr,
                    policy_prob=policy_prob,
                    time_s=round(time.time() - t0, 1),
                    preroll_fail_rate=round(
                        collect_stats(stats)['preroll_fail_rate'], 3),
                    peak_step_median=(int(np.median(
                        [st['peak_step'] for st in stats
                         if st.get('peak_step') is not None]))
                        if any(st.get('peak_step') is not None
                               for st in stats) else ''),
                    scene_breakdown=scene_breakdown_str(gate_report),
                    placed_count_mean=round(float(np.mean(
                        [st['placed_count'] for st in stats])), 3),
                    **demo_counts)
                if s in blocked:
                    mw.writerow(metrics_row(
                        **common, eval_success=0.0, eval_placed_success=0.0,
                        eval_force_success=0.0, eval_peak_force_mean=0.0,
                        eval_peak_force_p95=0.0, crush_rate=0.0, gate_pass=0,
                        eval_mode='blocked'))
                    mf.flush()
                    continue
                ev = evals[s]
                ev_stats = [r['stat'] for r in ev]
                # eval on the same usable-only denominator as collect
                eval_dual = dual_rates(
                    [st for st in ev_stats if st['preroll_ok']])
                eval_sr = eval_dual['force_success_rate']
                epeak = force_peak_stats(ev_stats)
                forces = np.array([st.get('force_peak_force', 0.0)
                                   for st in ev_stats
                                   if st.get('preroll_ok', True)],
                                  dtype=float)
                crush = float(np.mean([st['fail'] == 'crush' for st in ev_stats]))
                mw.writerow(metrics_row(
                    **common, eval_success=round(eval_sr, 3),
                    eval_placed_success=eval_dual['placed_success_rate'],
                    eval_force_success=eval_sr,
                    eval_peak_force_mean=epeak['force_peak']['mean'],
                    eval_peak_force_p95=epeak['force_peak']['p95'],
                    eval_preroll_peak_force_p95=epeak['preroll_peak']['p95'],
                    crush_rate=round(crush, 3),
                    gate_pass=(1 if gate_report['_pass'] else 0) if rnd == 0 else '',
                    eval_mode='policy'))
                mf.flush()
                record_rows[s].append(dict(
                    common, eval_placed_success=eval_dual['placed_success_rate'],
                    eval_force_success=eval_sr, crush_rate=round(crush, 3),
                    eval_peak_force_p95=epeak['force_peak']['p95'],
                    eval_preroll_peak_force_p95=epeak['preroll_peak']['p95'],
                    eval_mode='policy'))
                # v9: retain best checkpoint by force caliber; the plain
                # ckpt_skill_<s>.npz is overwritten every round and a late
                # regression (v5 lift_carry) used to destroy the best.
                _key = checkpoint_key(eval_sr,
                                      eval_dual['placed_success_rate'], crush)
                if s not in best_ckpt or _key > best_ckpt[s][0]:
                    best_ckpt[s] = (_key, rnd)
                    agents[s].save(os.path.join(
                        out_dir, 'ckpt_skill_%s_best.npz' % s))
                    print('[%s round %d] new best ckpt (force=%.3f '
                          'placed=%.3f crush=%.3f) -> ckpt_skill_%s_best.npz'
                          % (s, rnd, _key[0], _key[1], crush, s), flush=True)
                print('[%s round %d] collect placed=%.2f force=%.2f '
                      'eval placed=%.2f force=%.2f (target %.2f) scenes=%s '
                      'peakF mean=%.1f p95=%.1f crush=%.2f' %
                      (s, rnd, collect_dual['placed_success_rate'], collect_sr,
                       eval_dual['placed_success_rate'], eval_sr,
                       SKILLS[s]['target'],
                       scene_breakdown_str(gate_report),
                       forces.mean(), np.percentile(forces, 95), crush),
                      flush=True)
    finally:
        mf.close()
        for s in skills:
            stop_line(pools[s])
    with open(os.path.join(out_dir, 'training_record.md'), 'w',
              encoding='utf-8') as f:
        for s_ in skills:
            f.write(training_record_measured(
                s_, record_rows.get(s_, []), args.bc_epochs) + '\n')
    print('[run] best checkpoints (force caliber): %s' % {
        s: {'key': k, 'round': r} for s, (k, r) in best_ckpt.items()},
        flush=True)
    print('[run] done ->', out_dir, flush=True)


if __name__ == '__main__':
    main()
