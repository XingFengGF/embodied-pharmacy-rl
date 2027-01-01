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
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)
from skill_cfg import (FORCE_LIMIT_N, SCENE_TIER_ORDER, dual_rates,
                       force_peak_stats)  # noqa: E402

GATE_A_TARGET = 0.98
GATE_B_TARGET = 0.90
SCENES = {  # skill -> [(scene_type, abnormal_mode)]
    'grasp': [('normal', None)],
    'orient': [('inverted', 'inverted'), ('side', 'side'), ('tilted', 'tilted')],
    'lift_carry': [('normal', None)],
    'place': [('normal', None)],
}


def summarize(stats):
    from skill_cfg import collect_stats
    n = len(stats)
    if not n:
        return {'episodes': 0}
    peak_steps = [st['peak_step'] for st in stats
                  if st.get('peak_step') is not None]
    cs = collect_stats(stats)
    # dual caliber on the usable (pre-roll-ok) denominator: pre-roll
    # failures are reported/gated separately, not folded into the rates
    dual = dual_rates([st for st in stats if st.get('preroll_ok', True)])
    return {
        'episodes': n,
        'usable': cs['usable'],
        # expert_success = force caliber (what both gates judge);
        # placed caliber beside it exposes placed-but-over-18N episodes
        'expert_success': dual['force_success_rate'],
        'expert_placed_success': dual['placed_success_rate'],
        'expert_force_success': dual['force_success_rate'],
        'placed_but_force_fail': dual['placed_but_force_fail'],
        'force_over_limit_rate': dual['force_over_limit_rate'],
        'force_limit_n': FORCE_LIMIT_N,
        'placed_count_mean': round(float(np.mean(
            [st.get('placed_count', 0) for st in stats
             if st.get('preroll_ok', True)] or [0])), 3),
        'preroll_fail_rate': round(cs['preroll_fail_rate'], 3),
        # v31: judged caliber (force_peak, usable only); overall incl.
        # pre-roll and pre-roll alone beside it (91号离群大力归因)
        'peak_force_p95': force_peak_stats(stats)['force_peak']['p95'],
        'peak_force_overall_p95': force_peak_stats(stats)['overall_peak']['p95'],
        'preroll_peak_force_p95': force_peak_stats(stats)['preroll_peak']['p95'],
        'crush_rate': round(float(np.mean(
            [st['fail'] == 'crush' for st in stats])), 3),
        # frame distribution of the force peak. v7 step convention: negative
        # = reset/pre-roll sample before handover (phase in peak_phase_hist),
        # 0-2 = handover/control-target jump, late = grasp/carry contact
        'peak_step_hist': {
            'reset(<0)': int(sum(1 for x in peak_steps if x < 0)),
            '0-2': int(sum(1 for x in peak_steps if 0 <= x <= 2)),
            '3-10': int(sum(1 for x in peak_steps if 3 <= x <= 10)),
            '11-50': int(sum(1 for x in peak_steps if 11 <= x <= 50)),
            '>50': int(sum(1 for x in peak_steps if x > 50)),
        },
        'peak_phase_hist': {str(k): int(v) for k, v in
                            zip(*np.unique([str(st.get('peak_phase'))
                                            for st in stats],
                                           return_counts=True))},
        'first_frame_force_max': round(float(max(
            (st['first_forces'][0] if st['first_forces'] else 0.0)
            for st in stats)), 2),
        'fail_classes': {str(k): int(v) for k, v in
                         zip(*np.unique([str(st['fail']) for st in stats],
                                        return_counts=True))},
        # v12 phase attribution: where peaks/crushes/failures happen in
        # the expert state machine (close vs reorient vs carry ...)
        'peak_expert_phase_hist': _hist(
            [st.get('peak_expert_phase') for st in stats]),
        'crush_phase_hist': _hist(
            [st.get('crush_phase') for st in stats
             if st.get('crush_phase') is not None]),
        'fail_expert_phase_hist': _hist(
            [ph for st in stats if st.get('fail')
             for ph in (st.get('expert_phases') or {}).values()]),
        # v25: why expert arms went terminal-done (71号 done记timeout);
        # fail_classes now splits expert_failed:<reason> from timeout
        'expert_fail_reason_hist': _hist(
            [r for st in stats
             for r in (st.get('expert_fail_reasons') or [])]),
        'peak_fmin_median': round(float(np.median(
            [st.get('peak_fmin', 0.0) for st in stats])), 2),
        'peak_fmax_median': round(float(np.median(
            [st.get('peak_fmax', 0.0) for st in stats])), 2),
        'preroll_fail_reasons': _hist(
            [st.get('preroll_fail_reason') for st in stats
             if st.get('preroll_fail_reason')]),
        # v17 contact statistics (doc 43 asked, gate json could not
        # answer): descend-guard triggers per episode, applied
        # directed-offset magnitudes pooled across episodes (8 mm =
        # v16 clamp; full_frac near 1 means still saturating), and
        # close corner/df freeze steps (v17 intervention load)
        'guard_trigger_count': _count_dist(
            [st.get('guard_trigger_count', 0) for st in stats]),
        'directed_off_mm': _directed_dist(
            [mm for st in stats
             for mm in (st.get('directed_off_mm') or [])]),
        'close_corner_freezes_mean': round(float(np.mean(
            [st.get('close_corner_freezes', 0) for st in stats])), 2),
        'close_df_freezes_mean': round(float(np.mean(
            [st.get('close_df_freezes', 0) for st in stats])), 2),
        # v18: full close-reason accounting (doc 48 blind spot:
        # over_safe/contact interventions were uncounted, freeze
        # mean 0.0 was uninterpretable). reason hist = total close
        # steps by branch; intervention = non-free steps/episode;
        # per-episode rows enable same-seed ablation on/off diff
        # (cmd hash differs => curve ran, even if rates coincide)
        'close_reason_hist': _reason_hist(stats),
        'close_intervention_steps': _count_dist(
            [st.get('close_intervention_steps', 0) for st in stats]),
        'close_steps': _count_dist(
            [st.get('close_steps', 0) for st in stats]),
        'close_episodes': [
            {'seed': st.get('seed'),
             'reasons': st.get('close_reason_counts') or {},
             'intervention_steps': st.get(
                 'close_intervention_steps', 0),
             'close_steps': st.get('close_steps', 0),
             'cmd_hash': st.get('close_cmd_hash') or {},
             'peak_force': st.get('peak_force'),
             'spike_events': len(st.get('spike_events') or [])}
            for st in stats],
        # v19: frozen +-5-step windows around every >18 N sample
        'desc_contact_stop_count': _count_dist(
            [st.get('desc_contact_stop_count', 0) for st in stats]),
        'adm_events': _count_dist(
            [st.get('adm_events', 0) for st in stats]),
        'spike_event_count': sum(len(st.get('spike_events') or [])
                                 for st in stats),
        'rel_yaw_max_deg': _count_dist(
            [st.get('rel_yaw_max_deg', 0.0) for st in stats]),
        'hand_yaw_max_deg': _count_dist(
            [st.get('hand_yaw_max_deg', 0.0) for st in stats]),
        'fast_retry_cnt': _count_dist(
            [st.get('fast_retry_cnt', 0) for st in stats]),
        'fast_retry_total': _count_dist(
            [st.get('fast_retry_total', 0) for st in stats]),
        'spike_events': [dict(ev, seed=st.get('seed'))
                         for st in stats
                         for ev in (st.get('spike_events') or [])],
    }


def _reason_hist(stats):
    hist = {}
    for st in stats:
        for k, v in (st.get('close_reason_counts') or {}).items():
            hist[str(k)] = hist.get(str(k), 0) + int(v)
    return hist


def _count_dist(values):
    vals = [float(v) for v in values]
    if not vals:
        return {'mean': 0.0, 'max': 0, 'total': 0}
    return {'mean': round(float(np.mean(vals)), 3),
            'max': int(max(vals)), 'total': int(sum(vals))}


def _directed_dist(mags_mm):
    vals = [abs(float(v)) for v in mags_mm]
    if not vals:
        return {'count': 0, 'mean': 0.0, 'max': 0.0,
                'full_8mm_frac': 0.0}
    return {'count': len(vals),
            'mean': round(float(np.mean(vals)), 2),
            'max': round(float(max(vals)), 2),
            'full_8mm_frac': round(float(np.mean(
                [v >= 7.99 for v in vals])), 3)}


def _hist(values):
    vals = [str(v) for v in values if v is not None]
    if not vals:
        return {}
    return {str(k): int(v) for k, v in
            zip(*np.unique(vals, return_counts=True))}


def run_gate(gate, skills, episodes, workers, seed=0, perception=False,
             tier='current'):
    """Expert-only episodes per skill x scene type, via train_skills pools."""
    from train_skills import dispatch, start_line, stop_line
    scale = 0.0 if gate == 'a' else 1.0
    target = GATE_A_TARGET if gate == 'a' else GATE_B_TARGET
    report = {}
    for skill in skills:
        for scene, mode in SCENES[skill]:
            env_kwargs = dict(seed=seed, use_perception=perception,
                              randomize_scale=scale, abnormal_mode=mode,
                              scene_tier=tier)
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
            # pre-roll reliability is part of the gate: excluding its
            # failures from the denominator must not hide a broken handover
            summ['pass'] = bool(summ.get('usable', 0) > 0
                                and summ.get('expert_success', 0) >= target
                                and summ.get('preroll_fail_rate', 1.0)
                                <= 1.0 - target + 1e-9)
            report.setdefault(skill, {})[scene] = summ
            print('[gate-%s tier=%s] %-10s %-9s placed=%.3f force=%.3f '
                  'target=%.2f %s peakF_p95=%.1f peak_step=%s '
                  'firstF_max=%.1f' %
                  (gate, tier, skill, scene,
                   summ['expert_placed_success'],
                   summ['expert_force_success'], target,
                   'PASS' if summ['pass'] else 'FAIL', summ['peak_force_p95'],
                   summ['peak_step_hist'], summ['first_frame_force_max']),
                  flush=True)
    return report


# ------------------------------------------------------------------ snapshot
def snapshot_state(env, expert):
    """Full restorable state at an expert phase transition.

    v7: canonical implementation lives in skill_env (complete bookkeeping:
    z0, ever_*/placed, held, obj_map, ...); this wrapper keeps the diagnose
    API. The v6 local version omitted that state, so restore inherited it
    from an unrelated reset and could report false snapshot success."""
    from skill_env import snapshot_state as _snapshot_state
    return _snapshot_state(env, expert)


def restore_state(skill_env, snap):
    """Restore a snapshot into a SkillEnv (see skill_env.restore_state)."""
    from skill_env import restore_state as _restore_state
    return _restore_state(skill_env, snap)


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
            ok = placed_ok = False
            while not senv.done and steps < senv.spec['max_steps']:
                _o, _r, done, info = senv.step(
                    np.clip(senv.expert.act(senv.env), -1.0, 1.0))
                ok = bool(info.get('skill_success'))       # force caliber
                placed_ok = bool(info.get('placed_success', ok))
                steps += 1
                if done:
                    break
            results[skill].append({
                'success': ok,
                'placed_success': placed_ok,
                'force_success': ok,
                'steps': steps, 'peak_force': senv.peak_force})
            senv.close()
        print('[snapshot] ep %d %s' % (ep, {k: [r['success'] for r in v]
                                            for k, v in results.items()}),
              flush=True)
    out = {}
    for k, v in results.items():
        dual = dual_rates(v)
        out[k] = {'episodes': len(v),
                  'expert_success': dual['force_success_rate'] if v else None,
                  'expert_placed_success': dual['placed_success_rate']
                  if v else None,
                  'expert_force_success': dual['force_success_rate']
                  if v else None,
                  'target': GATE_A_TARGET,
                  'pass': bool(v) and dual['force_success_rate']
                  >= GATE_A_TARGET}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gate', choices=('a', 'b', 'both'), default='both')
    ap.add_argument('--skills', default='grasp,lift_carry,place')  # v13 orient deferred
    ap.add_argument('--episodes', type=int, default=100,
                    help='per skill x scene type (gate standard: >=100)')
    ap.add_argument('--workers', type=int, default=11)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--perception', action='store_true')
    ap.add_argument('--snapshot', action='store_true',
                    help='also run phase-snapshot restore test')
    ap.add_argument('--out', default='')
    # v16 ablation switches (forwarded to spawn workers via env vars;
    # defaults = v16 behaviour: directed offset ON, pause OFF)
    ap.add_argument('--no-directed-offset', action='store_true',
                    help='ablation: descend guard retries use blind table only')
    ap.add_argument('--first-contact-pause', action='store_true',
                    help='ablation: re-enable v15 close first-contact pause (10-step cap)')
    # v17: close-curve ablation + scene generalization tier
    ap.add_argument('--no-close-v17', action='store_true',
                    help='ablation: restore v16 reactive close path')
    # v19 pieces, each independently ablatable
    ap.add_argument('--no-close-v19-thresh', action='store_true',
                    help='ablation: v17 thresholds (corner 5N/contact 2N/df 3N)')
    ap.add_argument('--no-close-v19-predict', action='store_true',
                    help='ablation: no pre-contact predictive ramp cap')
    ap.add_argument('--no-close-v19-rate', action='store_true',
                    help='ablation: no cmd rate cap at |rel_yaw|>=8deg')
    ap.add_argument('--no-descend-v19-slow', action='store_true',
                    help='ablation: v18 descend final-approach speed')
    # v20 descend pieces, each independently ablatable
    ap.add_argument('--no-descend-v20-speed', action='store_true',
                    help='ablation: no staged descend step cap')
    ap.add_argument('--no-descend-v20-contact', action='store_true',
                    help='ablation: v13 3-step descend guard only')
    ap.add_argument('--descend-v20-contact', action='store_true',
                    help='v21: contact-stop default OFF (58号 harmful);'
                         ' opt back in for ablation')
    ap.add_argument('--no-descend-v21-segment', action='store_true',
                    help='ablation: v20 single-stage hover approach')
    ap.add_argument('--no-descend-v21-admit', action='store_true',
                    help='ablation: no admittance z lift in descend')
    ap.add_argument('--no-descend-v21-soft', action='store_true',
                    help='ablation: no soft gain near grasp point')
    ap.add_argument('--no-descend-v20-height', action='store_true',
                    help='ablation: no grasp-z top floor')
    ap.add_argument('--no-descend-v22-zfloor', action='store_true',
                    help='ablation: no v22 hard z floor (top-12mm)')
    ap.add_argument('--no-descend-v22-admit2', action='store_true',
                    help='ablation: v21 admittance params (6mm cap)')
    ap.add_argument('--no-descend-v23-hover', action='store_true',
                    help='ablation: v22 pregrasp/hover heights')
    ap.add_argument('--no-descend-v23-stage0', action='store_true',
                    help='ablation: v22 stage0/1 cap+gain')
    ap.add_argument('--no-descend-v23-zfloor8', action='store_true',
                    help='ablation: v22 hard floor top-12mm')
    # v24 timeout pieces (68号: spikes solved, timeout bottleneck)
    ap.add_argument('--no-descend-v24-stage1', action='store_true',
                    help='ablation: v23 slow stage1 hover transit')
    ap.add_argument('--no-descend-v24-align', action='store_true',
                    help='ablation: v23 xy align tol 3mm (v24: 5mm)')
    # v26 failure-recovery pieces (74号)
    ap.add_argument('--no-v26-task-skip', action='store_true',
                    help='ablation: attempts-exhausted terminal-fails '
                         'arm (v26: skip to next task)')
    ap.add_argument('--no-v26-blind-clamp', action='store_true',
                    help='ablation: v25 blind table +-16mm '
                         '(v26: clamped inside 9mm slack)')
    ap.add_argument('--no-v26-phase-exits', action='store_true',
                    help='ablation: no stage0/1 + peer-wait timeout '
                         'exits (v25 no-exit loops)')
    ap.add_argument('--no-v26-hover-raise', action='store_true',
                    help='ablation: no corridor raise after '
                         'stage<2 scrape')
    ap.add_argument('--no-v27-skip-guard', action='store_true',
                    help='ablation: v26 unconditional peer-wait skip '
                         '+ unskip attempts reset (77号 churn)')
    ap.add_argument('--no-v27-contact-z', action='store_true',
                    help='ablation: fixed top-8mm floor on stage-2 '
                         'contact retry (v27: 8->5->3mm)')
    # v28 extended-generalization pieces (80号)
    ap.add_argument('--no-v28-predict', action='store_true',
                    help='ablation: v19 predict cap 0.003 whole '
                         'free segment (v28: two-segment)')
    ap.add_argument('--no-v28-corner', action='store_true',
                    help='ablation: full corner backoff every hit '
                         '(v28: budget then creep)')
    ap.add_argument('--no-v28-missed', action='store_true',
                    help='ablation: close-missed bound 160 '
                         '(v28: 240 large rel_yaw corner)')
    # v29 extended large-rel_yaw timeout pieces (83号)
    ap.add_argument('--no-v29-hand-yaw', action='store_true',
                    help='ablation: symmetric +-8deg hand clamp '
                         '(v29: conditional 16deg favourable)')
    ap.add_argument('--no-v29-fast-retry', action='store_true',
                    help='ablation: retry via select/observe '
                         '(v29: in-place fast retry x2)')
    # v30 hand-yaw16 spike pieces (86号)
    ap.add_argument('--no-v30-yaw-cap12', action='store_true',
                    help='ablation: favourable cap 16deg '
                         '(v30: 12deg compromise)')
    ap.add_argument('--no-v30-stage2-slow', action='store_true',
                    help='ablation: stage2 gain by rel_yaw only '
                         '(v30: hand_yaw>8deg slow)')
    # v32 extended timeout pieces (94号回传 timeout 11/50)
    ap.add_argument('--no-v32-close-stall', action='store_true',
                    help='ablation: loaded close creeps to 380 '
                         '(v32: stall abort at 240, rel>=8deg)')
    ap.add_argument('--no-v32-creep-floor', action='store_true',
                    help='ablation: contact creep floor 0.0006 '
                         '(v32: 0.0012 rel>=8deg fmax<=f_hi)')
    ap.add_argument('--no-v32-fast-retry4', action='store_true',
                    help='ablation: fast retry cap 2 '
                         '(v32: cap 4 consecutive)')
    ap.add_argument('--horizon-v23', action='store_true',
                    help='ablation: grasp horizon 680 (v24: 780, '
                         'descend-timeout mirror correction)')
    ap.add_argument('--tier', choices=SCENE_TIER_ORDER, default='current',
                    help='scene randomization tier (default current = '
                         'gate-B cell, behaviour unchanged)')
    args = ap.parse_args()
    os.environ['EPR_DIRECTED_OFFSET'] = '0' if args.no_directed_offset else '1'
    os.environ['EPR_FIRST_CONTACT_PAUSE'] = \
        '1' if args.first_contact_pause else '0'
    os.environ['EPR_CLOSE_V17'] = '0' if args.no_close_v17 else '1'
    os.environ['EPR_CLOSE_V19_THRESH'] = \
        '0' if args.no_close_v19_thresh else '1'
    os.environ['EPR_CLOSE_V19_PREDICT'] = \
        '0' if args.no_close_v19_predict else '1'
    os.environ['EPR_CLOSE_V19_RATE'] = \
        '0' if args.no_close_v19_rate else '1'
    os.environ['EPR_DESCEND_V19_SLOW'] = \
        '0' if args.no_descend_v19_slow else '1'
    os.environ['EPR_DESCEND_V20_SPEED'] = \
        '0' if args.no_descend_v20_speed else '1'
    os.environ['EPR_DESCEND_V20_CONTACT'] = \
        '1' if args.descend_v20_contact else '0'
    os.environ['EPR_DESCEND_V21_SEGMENT'] = \
        '0' if args.no_descend_v21_segment else '1'
    os.environ['EPR_DESCEND_V21_ADMIT'] = \
        '0' if args.no_descend_v21_admit else '1'
    os.environ['EPR_DESCEND_V21_SOFT'] = \
        '0' if args.no_descend_v21_soft else '1'
    os.environ['EPR_DESCEND_V20_HEIGHT'] = \
        '0' if args.no_descend_v20_height else '1'
    os.environ['EPR_DESCEND_V22_ZFLOOR'] = \
        '0' if args.no_descend_v22_zfloor else '1'
    os.environ['EPR_DESCEND_V22_ADMIT2'] = \
        '0' if args.no_descend_v22_admit2 else '1'
    os.environ['EPR_DESCEND_V23_HOVER'] = \
        '0' if args.no_descend_v23_hover else '1'
    os.environ['EPR_DESCEND_V23_STAGE0'] = \
        '0' if args.no_descend_v23_stage0 else '1'
    os.environ['EPR_DESCEND_V23_ZFLOOR8'] = \
        '0' if args.no_descend_v23_zfloor8 else '1'
    os.environ['EPR_DESCEND_V24_STAGE1'] = \
        '0' if args.no_descend_v24_stage1 else '1'
    os.environ['EPR_DESCEND_V24_ALIGN'] = \
        '0' if args.no_descend_v24_align else '1'
    os.environ['EPR_V26_TASK_SKIP'] = \
        '0' if args.no_v26_task_skip else '1'
    os.environ['EPR_V26_BLIND_CLAMP'] = \
        '0' if args.no_v26_blind_clamp else '1'
    os.environ['EPR_V26_PHASE_EXITS'] = \
        '0' if args.no_v26_phase_exits else '1'
    os.environ['EPR_V26_HOVER_RAISE'] = \
        '0' if args.no_v26_hover_raise else '1'
    os.environ['EPR_V27_SKIP_GUARD'] = \
        '0' if args.no_v27_skip_guard else '1'
    os.environ['EPR_V27_CONTACT_Z'] = \
        '0' if args.no_v27_contact_z else '1'
    os.environ['EPR_V28_PREDICT'] = '0' if args.no_v28_predict else '1'
    os.environ['EPR_V28_CORNER'] = '0' if args.no_v28_corner else '1'
    os.environ['EPR_V28_MISSED'] = '0' if args.no_v28_missed else '1'
    os.environ['EPR_V29_HAND_YAW'] = '0' if args.no_v29_hand_yaw else '1'
    os.environ['EPR_V29_FAST_RETRY'] = \
        '0' if args.no_v29_fast_retry else '1'
    os.environ['EPR_V30_YAW_CAP12'] = \
        '0' if args.no_v30_yaw_cap12 else '1'
    os.environ['EPR_V30_STAGE2_SLOW'] = \
        '0' if args.no_v30_stage2_slow else '1'
    os.environ['EPR_V32_CLOSE_STALL'] = \
        '0' if args.no_v32_close_stall else '1'
    os.environ['EPR_V32_CREEP_FLOOR'] = \
        '0' if args.no_v32_creep_floor else '1'
    os.environ['EPR_V32_FAST_RETRY4'] = \
        '0' if args.no_v32_fast_retry4 else '1'
    os.environ['EPR_HORIZON_V23'] = '1' if args.horizon_v23 else '0'
    # v30: unknown skill names must fail loudly -- silently dropping
    # them ran zero cells and exited 0 (false pass)
    requested = [s.strip() for s in args.skills.split(',') if s.strip()]
    unknown = [s for s in requested if s not in SCENES]
    if unknown or not requested:
        ap.error('unknown skill(s) %r; valid: %s'
                 % (unknown or requested, ','.join(sorted(SCENES))))
    if args.episodes < 1:
        ap.error('--episodes must be >= 1, got %d' % args.episodes)
    skills = requested
    report = {'episodes_per_cell': args.episodes, 'gates': {},
              'tier': args.tier,
              'ablation': {
                  'directed_offset': not args.no_directed_offset,
                  'first_contact_pause': bool(args.first_contact_pause),
                  'close_v17': not args.no_close_v17,
                  'close_v19_thresh': not args.no_close_v19_thresh,
                  'close_v19_predict': not args.no_close_v19_predict,
                  'close_v19_rate': not args.no_close_v19_rate,
                  'descend_v19_slow': not args.no_descend_v19_slow,
                  'descend_v20_speed': not args.no_descend_v20_speed,
                  'descend_v20_contact': bool(args.descend_v20_contact),
                  'descend_v21_segment': not args.no_descend_v21_segment,
                  'descend_v21_admit': not args.no_descend_v21_admit,
                  'descend_v21_soft': not args.no_descend_v21_soft,
                  'descend_v20_height': not args.no_descend_v20_height,
                  'descend_v22_zfloor': not args.no_descend_v22_zfloor,
                  'descend_v22_admit2': not args.no_descend_v22_admit2,
                  'descend_v23_hover': not args.no_descend_v23_hover,
                  'descend_v23_stage0': not args.no_descend_v23_stage0,
                  'descend_v23_zfloor8': not args.no_descend_v23_zfloor8,
                  'descend_v24_stage1': not args.no_descend_v24_stage1,
                  'descend_v24_align': not args.no_descend_v24_align,
                  'v26_task_skip': not args.no_v26_task_skip,
                  'v26_blind_clamp': not args.no_v26_blind_clamp,
                  'v26_phase_exits': not args.no_v26_phase_exits,
                  'v26_hover_raise': not args.no_v26_hover_raise,
                  'v27_skip_guard': not args.no_v27_skip_guard,
                  'v27_contact_z': not args.no_v27_contact_z,
                  'v28_predict': not args.no_v28_predict,
                  'v28_corner': not args.no_v28_corner,
                  'v28_missed': not args.no_v28_missed,
                  'v29_hand_yaw': not args.no_v29_hand_yaw,
                  'v29_fast_retry': not args.no_v29_fast_retry,
                  'v30_yaw_cap12': not args.no_v30_yaw_cap12,
                  'v30_stage2_slow': not args.no_v30_stage2_slow,
                  'v32_close_stall': not args.no_v32_close_stall,
                  'v32_creep_floor': not args.no_v32_creep_floor,
                  'v32_fast_retry4': not args.no_v32_fast_retry4,
                  'horizon_v23': bool(args.horizon_v23)}}
    t0 = time.time()
    if args.snapshot:
        report['snapshot'] = run_snapshot(min(args.episodes, 20), args.seed)
    for gate in ('a', 'b'):
        if args.gate in (gate, 'both'):
            report['gates'][gate] = run_gate(
                gate, skills, args.episodes, args.workers, args.seed,
                perception=args.perception, tier=args.tier)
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
    # v30: snapshot restore failures count toward the exit code too
    failed += [('snapshot', s, '') for s, summ
               in report.get('snapshot', {}).items() if not summ['pass']]
    if failed:
        print('[diagnose] GATE FAILURES:', failed, flush=True)
        return 1
    print('[diagnose] all gates pass', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
