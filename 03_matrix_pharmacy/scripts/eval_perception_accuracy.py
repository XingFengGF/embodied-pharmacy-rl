# -*- coding: utf-8 -*-
"""T-03 perception accuracy evaluation for the clutter pharmacy scene (diagnostics only).

Measures the wrist RGB-D + YOLO 3D perception chain against simulator ground truth:

  a) GT matching       : env.gt (active objects) vs fused env.obj_map (kind-aware greedy NN)
                         -> recall / false positives / misses / dx,dy,dz,xy,3D error
  b) orientation       : up angle error, front azimuth error, binned by front_conf
  c) depth / fit       : raycast depth valid ratio + range (env.last_depth_by_side),
                         front_conf / conf / n_pts distributions, top_z error
  d) dual-camera fusion: single-wrist live tracks (env.perc_objects_by_side, miss == 0) vs
                         fused obj_map; per-GT inter-wrist disagreement; duplicate entries

Nothing is written back to the simulator/training state; objects are never stepped.
Results are written to --out-dir (default PROJ/logs/perception_eval_<timestamp>/):
  episodes.jsonl  per-instance detail rows (one JSON object per GT object / fused entry /
                  single-wrist track / depth summary)
  summary.json    structured aggregate for machine reading
  report.md       Chinese Markdown report (tables per curriculum x kind, fusion vs single
                  wrist, front_conf bins, depth/fit quality, failure samples)

Run (motrixsim venv python, e.g. <SIM_PY>):
  & '<SIM_PY>' scripts/eval_perception_accuracy.py --episodes 8 --curriculums 0,1,2
Optional CUDA YOLO worker (much faster, auto falls back to CPU onnxruntime):
  & '<SIM_PY>' scripts/eval_perception_accuracy.py --gpu-yolo
Self-test of the matching/stats/report logic with synthetic data (any Python + numpy only):
  python scripts/eval_perception_accuracy.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

SIDES = ('right', 'left')
KINDS = ('box', 'bottle')
FRONT_CONF_BINS = (
    ('low (<0.15)', 0.0, 0.15),
    ('mid (0.15-0.5)', 0.15, 0.5),
    ('high (>0.5)', 0.5, 1.0001),
)
DEFAULT_MATCH_XY = 0.08     # m, horizontal gate for a GT <-> perception match
DEFAULT_MATCH_Z = 0.03      # m, vertical gate (stacked boxes are 0.05 m apart)
DEFAULT_MATCH_3D = 0.10     # m, 3D distance gate
DEFAULT_INTER_WRIST = 0.03  # m, max distance between two wrist tracks of the same GT
N_PTS_MIN = 4               # env uses n_pts >= 4 as the "shape fit reliable" flag
DEPTH_INVALID_BELOW = 0.03  # env sets WristPerception.min_depth = 0.03
DEPTH_PAIR_RADIUS = 0.10    # m, for the per-GT depth-point diagnostic (diagnostic only)


# ====================================================================== stats
def _f(x):
    """numpy scalar -> plain JSON float (nan/inf -> None)."""
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    if not math.isfinite(v):
        return None
    return v


def _vals(v):
    return [float(x) for x in v if x is not None and math.isfinite(float(x))]


def stat_summary(vals, scale=1.0):
    """mean/std/p50/p90/max/min/count of a list of finite values (scaled, e.g. m -> mm)."""
    a = np.asarray(_vals(vals), dtype=float)
    if a.size == 0:
        return {'n': 0, 'mean': None, 'std': None, 'p50': None, 'p90': None, 'max': None, 'min': None}
    return {
        'n': int(a.size),
        'mean': _f(a.mean() * scale),
        'std': _f(a.std() * scale),
        'p50': _f(np.percentile(a, 50) * scale),
        'p90': _f(np.percentile(a, 90) * scale),
        'max': _f(a.max() * scale),
        'min': _f(a.min() * scale),
    }


def quantile(vals, q, scale=1.0):
    a = np.asarray(_vals(vals), dtype=float)
    if a.size == 0:
        return None
    return _f(np.percentile(a, q) * scale)


def quantile_table(vals, scale=1.0):
    """Distribution table: count, min, p10, p50, p90, max, mean, std (scaled)."""
    a = np.asarray(_vals(vals), dtype=float)
    if a.size == 0:
        return {'n': 0, 'min': None, 'p10': None, 'p50': None, 'p90': None, 'max': None,
                'mean': None, 'std': None}
    return {
        'n': int(a.size),
        'min': _f(a.min() * scale),
        'p10': _f(np.percentile(a, 10) * scale),
        'p50': _f(np.percentile(a, 50) * scale),
        'p90': _f(np.percentile(a, 90) * scale),
        'max': _f(a.max() * scale),
        'mean': _f(a.mean() * scale),
        'std': _f(a.std() * scale),
    }


def fmt_num(v, nd=1):
    if v is None:
        return '-'
    try:
        return ('%.' + str(nd) + 'f') % float(v)
    except Exception:
        return str(v)


def mean_of(vals):
    a = np.asarray(_vals(vals), dtype=float)
    return _f(a.mean()) if a.size else None


def pct(num, den):
    return (100.0 * float(num) / float(den)) if den else None


def angle_deg(u, v):
    """Angle between two 3D vectors in degrees (finite, 0 when degenerate)."""
    a = np.asarray(u, dtype=float).reshape(3)
    b = np.asarray(v, dtype=float).reshape(3)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return None
    c = float(np.clip(float(a @ b) / (na * nb), -1.0, 1.0))
    return float(math.degrees(math.acos(c)))


def azimuth_err_deg(pred, gt):
    """Unsigned horizontal angle (deg) between the xy projections of two directions (0..180)."""
    a = np.asarray(pred, dtype=float).reshape(-1)[:2]
    b = np.asarray(gt, dtype=float).reshape(-1)[:2]
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return None
    c = float(np.clip(float(a @ b) / (na * nb), -1.0, 1.0))
    return float(math.degrees(math.acos(c)))


def signed_azimuth_deg(pred, gt):
    """Signed horizontal angle pred - gt (deg, -180..180)."""
    a = np.asarray(pred, dtype=float).reshape(-1)[:2]
    b = np.asarray(gt, dtype=float).reshape(-1)[:2]
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return None
    c0, s0 = float(b[0]) / nb, float(b[1]) / nb
    c1, s1 = float(a[0]) / na, float(a[1]) / na
    return float(math.degrees(math.atan2(s1 * c0 - c1 * s0, c1 * c0 + s1 * s0)))


def gt_front(R):
    """GT front direction (world xy, unit): manifest green label sits on local -Y (perception/probe)."""
    f = -np.asarray(R, dtype=float)[:, 1]
    out = np.array([float(f[0]), float(f[1]), 0.0])
    n = float(np.linalg.norm(out[:2]))
    if n < 1e-9:
        return None
    return out / n


def gt_up(R):
    u = np.asarray(R, dtype=float)[:, 2]
    n = float(np.linalg.norm(u))
    if n < 1e-9:
        return None
    return u / n


def front_conf_bin(fc):
    v = float(fc or 0.0)
    for name, lo, hi in FRONT_CONF_BINS:
        if lo <= v < hi:
            return name
    return FRONT_CONF_BINS[-1][0]


# ====================================================================== matching
def match_greedy(gts, preds, xy_thr=DEFAULT_MATCH_XY, z_thr=DEFAULT_MATCH_Z, thr3d=DEFAULT_MATCH_3D):
    """Kind-aware greedy nearest-neighbour one-to-one matching of GT objects to perception
    entries (same convention as the old _probe_eval.py, with kind + 3D gates).

    gts  : list of dicts {name, kind, pos(np3), ...}
    preds: list of dicts {kind, center(np3), ...}
    Returns (matches, unmatched_gt_idx, unmatched_pred_idx); matches = [(gi, pi, err_dict), ...].
    """
    pairs = []
    for gi, g in enumerate(gts):
        gp = np.asarray(g['pos'], dtype=float)
        gk = g.get('kind')
        for pi, p in enumerate(preds):
            c = np.asarray(p['center'], dtype=float)
            if gk is not None and p.get('kind') is not None and p.get('kind') != gk:
                continue
            d = np.asarray(c - gp, dtype=float)
            dxy = float(math.hypot(d[0], d[1]))
            dz = float(d[2])
            d3 = float(math.sqrt(float(d @ d)))
            if dxy <= xy_thr and abs(dz) <= z_thr and d3 <= thr3d:
                pairs.append((d3, gi, pi))
    pairs.sort(key=lambda t: t[0])
    used_g, used_p = set(), set()
    matches = []
    for d3, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        gp = np.asarray(gts[gi]['pos'], dtype=float)
        c = np.asarray(preds[pi]['center'], dtype=float)
        d = c - gp
        matches.append((gi, pi, {
            'dx': float(d[0]), 'dy': float(d[1]), 'dz': float(d[2]),
            'dxy': float(math.hypot(d[0], d[1])),
            'd3': float(math.sqrt(float(d @ d))),
        }))
    matches.sort(key=lambda t: t[0])
    miss_g = [i for i in range(len(gts)) if i not in used_g]
    fp_p = [i for i in range(len(preds)) if i not in used_p]
    return matches, miss_g, fp_p


def inter_wrist_pairs(gt_items, side_tracks, max_dist=DEFAULT_INTER_WRIST):
    """For each GT object, pair the right-wrist and left-wrist tracks that both match it
    (each track is used at most once across the whole episode).

    gt_items   : list of dicts {name, kind, pos}
    side_tracks: {'right': [pred, ...], 'left': [pred, ...]} (pred has kind/center)
    Returns list of dicts {name, kind, right, left, dxy, d3, dz}.
    """
    out = []
    used = {'right': set(), 'left': set()}
    for g in gt_items:
        gp = np.asarray(g['pos'], dtype=float)
        gk = g.get('kind')
        near = {}
        for s in SIDES:
            best = None
            for i, t in enumerate(side_tracks.get(s, [])):
                if i in used[s]:
                    continue
                if gk is not None and t.get('kind') is not None and t.get('kind') != gk:
                    continue
                c = np.asarray(t['center'], dtype=float)
                d = c - gp
                dxy = float(math.hypot(d[0], d[1]))
                dz = float(d[2])
                d3 = float(math.sqrt(float(d @ d)))
                if dxy <= DEFAULT_MATCH_XY and abs(dz) <= DEFAULT_MATCH_Z and d3 <= DEFAULT_MATCH_3D:
                    if best is None or d3 < best[0]:
                        best = (d3, i)
            if best is not None:
                used[s].add(best[1])
                near[s] = side_tracks[s][best[1]]
        if 'right' in near and 'left' in near:
            cr = np.asarray(near['right']['center'], dtype=float)
            cl = np.asarray(near['left']['center'], dtype=float)
            d = cr - cl
            dxy = float(math.hypot(d[0], d[1]))
            d3 = float(math.sqrt(float(d @ d)))
            if d3 <= max_dist:
                out.append({'name': g['name'], 'kind': gk, 'dxy': dxy, 'dz': float(d[2]),
                            'd3': d3,
                            'right_center': cr.tolist(), 'left_center': cl.tolist()})
    return out


# ====================================================================== depth helpers
def depth_stats(depth, min_valid=DEPTH_INVALID_BELOW):
    """Valid-pixel ratio and depth range of one wrist raycast depth image.

    perception_yolo treats depth <= max(0.02, min_depth) as invalid and the env sets
    min_depth = 0.03; the raw last_depth_by_side is that depth channel only."""
    if depth is None:
        return None
    d = np.asarray(depth, dtype=float)
    if d.ndim > 2:
        d = d[..., 0]
    total = int(d.size)
    if total == 0:
        return None
    valid = np.isfinite(d) & (d > float(min_valid))
    nv = int(valid.sum())
    v = d[valid]
    return {
        'shape': list(d.shape),
        'n_pixels': total,
        'n_valid': nv,
        'valid_ratio': float(nv) / float(total),
        'valid_ratio_gt0': float((np.isfinite(d) & (d > 0.0)).sum()) / float(total),
        'd_min': _f(v.min()) if nv else None,
        'd_p10': _f(np.percentile(v, 10)) if nv else None,
        'd_p50': _f(np.percentile(v, 50)) if nv else None,
        'd_p90': _f(np.percentile(v, 90)) if nv else None,
        'd_max': _f(v.max()) if nv else None,
    }


def depth_near_points(depth, cloud_fn, cam_pose, points, intr=None, radius_px=8.0):
    """Diagnostic: for each world point, the valid raycast points whose projected RGB pixel lies
    within radius_px of the point's projection -> {'n': int, 'dist': median distance to camera,
    'z': median world z} (or {'n': 0}).  cloud_fn(depth, cam_pose) is env.perc[s]._cloud,
    intr = env.perc[s].rgb_intr (fx, fy, cx, cy)."""
    if depth is None or cloud_fn is None or cam_pose is None:
        return None
    try:
        from perception_yolo import qmat_xyzw
        if intr is None or len(intr) < 4:
            fy = (480.0 / 2.0) / math.tan(math.radians(45.0) / 2.0)
            intr = (fy, fy, 320.0, 240.0)
        fx, fy, cx, cy = [float(v) for v in intr[:4]]
        pos = np.asarray(cam_pose[:3], dtype=float)
        Rm = qmat_xyzw(cam_pose[3:7])
        cloud = cloud_fn(depth, cam_pose)
        uv, dv, wv, valid = cloud['uv'], cloud['dist'], cloud['world'], cloud['valid']
        out = []
        for p in points:
            p = np.asarray(p, dtype=float)
            pc = (p - pos) @ Rm
            zc = -float(pc[2])
            if zc <= 1e-6:
                out.append({'n': 0})
                continue
            u = cx + fx * float(pc[0]) / zc
            v = cy - fy * float(pc[1]) / zc
            sel = valid & ((uv[..., 0] - u) ** 2 + (uv[..., 1] - v) ** 2 <= radius_px * radius_px)
            n = int(sel.sum())
            if n == 0:
                out.append({'n': 0})
            else:
                out.append({'n': n, 'dist': float(np.median(dv[sel])),
                            'z': float(np.median(wv[sel][:, 2]))})
        return out
    except Exception:
        return None


# ====================================================================== report tables
def _md_table(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |',
           '|' + '|'.join(['---'] * len(headers)) + '|']
    for r in rows:
        out.append('| ' + ' | '.join('' if c is None else str(c) for c in r) + ' |')
    return '\n'.join(out)


def _row_stats(label, stats, nd=1, suffix=''):
    return [label, stats.get('n', 0), fmt_num(stats.get('mean'), nd), fmt_num(stats.get('std'), nd),
            fmt_num(stats.get('p50'), nd), fmt_num(stats.get('p90'), nd),
            fmt_num(stats.get('max'), nd)]


def _row_q(label, q, nd=3):
    return [label, q.get('n', 0), fmt_num(q.get('p10'), nd), fmt_num(q.get('p50'), nd),
            fmt_num(q.get('p90'), nd), fmt_num(q.get('max'), nd), fmt_num(q.get('mean'), nd)]


def _vec3(v):
    if v is None:
        return None
    try:
        a = np.asarray(v, dtype=float).reshape(-1)
        if a.size < 3 or not np.all(np.isfinite(a[:3])):
            return None
        return a[:3]
    except Exception:
        return None


def _entry_snapshot(e):
    """JSON-safe snapshot of one perceived pose entry (tracker track or obj_map entry)."""
    if e is None:
        return None
    c = _vec3(e.get('center'))
    out = {
        'kind': e.get('kind'),
        'center': c.tolist() if c is not None else None,
        'up': _vec3(e.get('up')).tolist() if _vec3(e.get('up')) is not None else None,
        'front': _vec3(e.get('front')).tolist() if _vec3(e.get('front')) is not None else None,
        'front_conf': _f(e.get('front_conf')) if e.get('front_conf') is not None else None,
        'conf': _f(e.get('conf')) if e.get('conf') is not None else None,
        'n_pts': int(e['n_pts']) if e.get('n_pts') is not None else None,
        'top_z': _f(e.get('top_z')) if e.get('top_z') is not None else None,
        'seen_by': e.get('seen_by'),
        'miss': int(e['miss']) if e.get('miss') is not None else None,
        'age': int(e['age']) if e.get('age') is not None else None,
        'hits': int(e['hits']) if e.get('hits') is not None else None,
        'last_seen': e.get('last_seen'),
    }
    return out


def _pose_errors(entry, g):
    """Position / orientation errors of one perceived entry against GT dict g."""
    c = _vec3(entry.get('center'))
    gp = np.asarray(g['pos'], dtype=float)
    if c is None:
        return None
    d = c - gp
    out = {
        'dx': float(d[0]), 'dy': float(d[1]), 'dz': float(d[2]),
        'dxy': float(math.hypot(d[0], d[1])),
        'd3': float(math.sqrt(float(d @ d))),
    }
    up = _vec3(entry.get('up'))
    fr = _vec3(entry.get('front'))
    out['up_err_deg'] = angle_deg(up, g['up_gt']) if (up is not None and g['up_gt'] is not None) else None
    out['front_err_deg'] = (azimuth_err_deg(fr, g['front_gt'])
                            if (fr is not None and g['front_gt'] is not None) else None)
    out['front_signed_deg'] = (signed_azimuth_deg(fr, g['front_gt'])
                               if (fr is not None and g['front_gt'] is not None) else None)
    if fr is not None:
        out['front_xy_norm'] = float(np.linalg.norm(fr[:2]))
        out['cos_front_pred'] = float(-fr[1])
    else:
        out['front_xy_norm'] = None
        out['cos_front_pred'] = None
    out['cos_front_gt'] = float(-g['front_gt'][1]) if g['front_gt'] is not None else None
    tz = _f(entry.get('top_z'))
    out['top_z_pred'] = tz
    out['top_gt'] = _f(g['top_gt'])
    out['top_err'] = (tz - g['top_gt']) if (tz is not None and g['top_gt'] is not None) else None
    out['conf'] = _f(entry.get('conf'))
    out['front_conf'] = _f(entry.get('front_conf'))
    out['n_pts'] = int(entry['n_pts']) if entry.get('n_pts') is not None else None
    out['seen_by'] = entry.get('seen_by')
    return out


def evaluate_episode(env, seed, curriculum, settle_frames=2, min_depth=DEPTH_INVALID_BELOW,
                     xy_thr=DEFAULT_MATCH_XY, z_thr=DEFAULT_MATCH_Z, thr3d=DEFAULT_MATCH_3D,
                     depth_diag=True):
    """One episode: reset(seed, curriculum), take a static perception snapshot (reset already
    runs one perception frame; `settle_frames` extra frames call env._perceive()) and compare
    the fused obj_map + both wrist tracker lists against env.gt.  Physics is not stepped.

    Returns (rows, ep_record).
    """
    t0 = time.time()
    env.reset(seed=int(seed), curriculum=int(curriculum))
    t_reset = time.time() - t0
    n_extra = 0
    t1 = time.time()
    if settle_frames > 0 and hasattr(env, '_perceive'):
        for _ in range(int(settle_frames)):
            env._perceive()
            n_extra += 1
    t_perceive = time.time() - t1

    gt = getattr(env, 'gt', {}) or {}
    active = list(getattr(env, 'active', []) or [])
    kind_of = getattr(env, 'kind', {}) or {}
    half_h = getattr(env, 'half_h', {}) or {}
    gts = []
    for n in active:
        if n not in gt:
            continue
        p, R = gt[n]
        p = np.asarray(p, dtype=float).reshape(-1)[:3]
        R = np.asarray(R, dtype=float).reshape(3, 3)
        half = float(half_h.get(n, 0.0)) if n in half_h else None
        gts.append({'name': n, 'kind': kind_of.get(n, '?'), 'pos': p, 'up_gt': gt_up(R),
                    'front_gt': gt_front(R),
                    'top_gt': (float(p[2]) + half) if half is not None else None,
                    'half_h': half})

    obj_map = list(getattr(env, 'obj_map', []) or [])
    matches, miss_g, fp_p = match_greedy(gts, obj_map, xy_thr, z_thr, thr3d)
    m_by_g = {gi: (pi, err) for gi, pi, err in matches}

    per_side = {}
    for s in SIDES:
        raw_tracks = list((getattr(env, 'perc_objects_by_side', {}) or {}).get(s, []) or [])
        live = [t for t in raw_tracks if int(t.get('miss', 1)) == 0]
        mm, m_miss, m_fp = match_greedy(gts, live, xy_thr, z_thr, thr3d)
        per_side[s] = {
            'tracks': raw_tracks, 'live': live,
            'by_g': {gi: (pi, err) for gi, pi, err in mm},
            'miss': m_miss, 'fp': m_fp,
        }

    # optional raycast depth diagnostics around object centres (GT vs perceived)
    cam_poses = None
    if depth_diag:
        try:
            cp = np.asarray(env.model.get_camera_poses(env.data), dtype=float)
            cam_poses = {s: cp[env.perc[s].cam_idx] for s in SIDES}
        except Exception:
            cam_poses = None
    depth_near = {}
    for s in SIDES:
        depth_near[s] = None
        if cam_poses is not None:
            try:
                d = (getattr(env, 'last_depth_by_side', {}) or {}).get(s)
                intr = getattr(env.perc[s], 'rgb_intr', None)
                depth_near[s] = depth_near_points(d, env.perc[s]._cloud, cam_poses[s],
                                                  [g['pos'] for g in gts], intr=intr)
            except Exception:
                depth_near[s] = None

    rows = []
    base = {'episode': None, 'seed': int(seed), 'curriculum': int(curriculum)}
    # ---------------- GT rows
    gt_rows = []
    for gi, g in enumerate(gts):
        row = dict(base)
        row.update({'record': 'gt', 'obj': g['name'], 'kind': g['kind'],
                    'gt': g['pos'].tolist(), 'top_gt': _f(g['top_gt']),
                    'front_gt': g['front_gt'].tolist() if g['front_gt'] is not None else None,
                    'up_gt': g['up_gt'].tolist() if g['up_gt'] is not None else None})
        if gi in m_by_g:
            pi, err = m_by_g[gi]
            entry = obj_map[pi]
            pe = _pose_errors(entry, g)
            row.update({
                'matched': True, 'p_index': pi, 'perceived': _vec3(entry.get('center')).tolist(),
                'p_kind': entry.get('kind'), 'error': err,
                'dx': err['dx'], 'dy': err['dy'], 'dz': err['dz'], 'dxy': err['dxy'], 'd3': err['d3'],
                'up_err_deg': pe['up_err_deg'], 'front_err_deg': pe['front_err_deg'],
                'front_signed_deg': pe['front_signed_deg'],
                'front_conf': pe['front_conf'], 'conf': pe['conf'], 'n_pts': pe['n_pts'],
                'top_z_pred': pe['top_z_pred'], 'top_err': pe['top_err'],
                'seen_by': pe['seen_by'], 'last_seen': entry.get('last_seen'),
                'hits': int(entry['hits']) if entry.get('hits') is not None else None,
                'n_samples': len(entry.get('samples', []) or []),
            })
            if pe['n_pts'] is not None:
                row['n_pts_ge4'] = bool(int(pe['n_pts']) >= N_PTS_MIN)
        else:
            row.update({'matched': False, 'p_index': None, 'perceived': None,
                        'p_kind': None, 'error': None,
                        'dx': None, 'dy': None, 'dz': None, 'dxy': None, 'd3': None,
                        'up_err_deg': None, 'front_err_deg': None, 'front_signed_deg': None,
                        'front_conf': None, 'conf': None, 'n_pts': None,
                        'top_z_pred': None, 'top_err': None, 'seen_by': None,
                        'last_seen': None, 'hits': None, 'n_samples': None,
                        'n_pts_ge4': None})
            # diagnostic: is there an entry with the wrong kind near the GT?
            near = None
            for pi, e in enumerate(obj_map):
                c = _vec3(e.get('center'))
                if c is None:
                    continue
                dd = float(np.linalg.norm(c - g['pos']))
                if dd <= max(xy_thr, thr3d) and (near is None or dd < near[0]):
                    near = (dd, pi, e)
            if near is not None:
                row['kind_mismatch'] = (near[2].get('kind') != g['kind'])
                row['near_pred_kind'] = near[2].get('kind')
                row['near_pred_dist'] = near[0]
        # per-wrist live track matched to this GT
        for side in SIDES:
            sd = per_side[side]['by_g'].get(gi)
            if sd is None:
                row['side_%s' % side] = None
                continue
            spi, serr = sd
            se = _pose_errors(per_side[side]['live'][spi], g)
            se['miss'] = int(per_side[side]['live'][spi].get('miss', 0))
            se['age'] = per_side[side]['live'][spi].get('age')
            row['side_%s' % side] = se
        row['seen_by_tracks'] = ('both' if (row.get('side_right') and row.get('side_left'))
                                 else ('right' if row.get('side_right') else
                                       ('left' if row.get('side_left') else 'none')))
        # depth diagnostic around GT vs perceived centre
        if depth_near.get('right') is not None or depth_near.get('left') is not None:
            dn = {}
            for side in SIDES:
                arr = depth_near.get(side)
                if arr is None or gi >= len(arr) or gi < 0:
                    continue
                if arr[gi] is not None and arr[gi].get('n', 0) > 0:
                    dn[side] = arr[gi]
            if dn:
                # which camera sees the object's side: x < bin centre -> left camera
                bx = getattr(env, 'bin_center', None)
                own = None
                if bx is not None and len(bx) >= 1:
                    own = 'left' if float(g['pos'][0]) < float(bx[0]) else 'right'
                row['depth_near_gt'] = dn.get(own) if own in dn else dn.get('left' if own == 'right' else 'right')
                row['depth_near_side'] = own
        gt_rows.append(row)

    # ---------------- fused false-positive rows
    fp_rows = []
    matched_centers = []
    for gi, (pi, err) in m_by_g.items():
        c = _vec3(obj_map[pi].get('center'))
        if c is not None:
            matched_centers.append((gi, c))
    dup_count = 0
    for pi in fp_p:
        e = obj_map[pi]
        c = _vec3(e.get('center'))
        near = None
        if c is not None:
            for gi, mc in matched_centers:
                dd = float(np.linalg.norm(c - mc))
                if dd < 0.035 and (near is None or dd < near[0]):
                    near = (dd, gi)
        is_dup = near is not None
        if is_dup:
            dup_count += 1
        row = dict(base)
        row.update({'record': 'fp', 'source': 'fused', 'obj': None, 'p_kind': e.get('kind'),
                    'perceived': c.tolist() if c is not None else None,
                    'conf': _f(e.get('conf')), 'front_conf': _f(e.get('front_conf')),
                    'n_pts': int(e['n_pts']) if e.get('n_pts') is not None else None,
                    'seen_by': e.get('seen_by'), 'hits': e.get('hits'),
                    'last_seen': e.get('last_seen'), 'duplicate_of_gt': gts[near[1]]['name'] if is_dup else None,
                    'duplicate_dist': near[0] if is_dup else None})
        fp_rows.append(row)

    # ---------------- single-wrist false-positive rows
    side_fp_rows = []
    for side in SIDES:
        for pi in per_side[side]['fp']:
            t = per_side[side]['live'][pi]
            row = dict(base)
            row.update({'record': 'fp', 'source': side, 'obj': None, 'p_kind': t.get('kind'),
                        'perceived': _vec3(t.get('center')).tolist() if _vec3(t.get('center')) is not None else None,
                        'conf': _f(t.get('conf')), 'front_conf': _f(t.get('front_conf')),
                        'n_pts': int(t['n_pts']) if t.get('n_pts') is not None else None,
                        'seen_by': side, 'hits': None, 'last_seen': None,
                        'duplicate_of_gt': None, 'duplicate_dist': None})
            side_fp_rows.append(row)
    # single-wrist duplicate rate inside the side list (two live tracks matched to different GTs
    # are fine; two tracks closer than 3.5 cm to each other are duplicates)
    for side in SIDES:
        live = per_side[side]['live']
        for i in range(len(live)):
            ci = _vec3(live[i].get('center'))
            if ci is None:
                continue
            for j in range(i + 1, len(live)):
                cj = _vec3(live[j].get('center'))
                if cj is None:
                    continue
                if float(np.linalg.norm(ci - cj)) < 0.035:
                    row = dict(base)
                    row.update({'record': 'dup', 'source': side,
                                'obj': None, 'p_kind': live[i].get('kind'),
                                'perceived': ci.tolist(), 'conf': None, 'front_conf': None,
                                'n_pts': None, 'seen_by': side, 'hits': None, 'last_seen': None,
                                'duplicate_of_gt': None, 'duplicate_dist': float(np.linalg.norm(ci - cj))})
                    side_fp_rows.append(row)

    # ---------------- inter-wrist rows
    iw = inter_wrist_pairs(gts, {'right': per_side['right']['live'],
                                 'left': per_side['left']['live']})
    iw_rows = []
    for p in iw:
        row = dict(base)
        row.update({'record': 'interwrist', 'obj': p['name'], 'kind': p['kind'],
                    'dxy': p['dxy'], 'dz': p['dz'], 'd3': p['d3'],
                    'right_center': p['right_center'], 'left_center': p['left_center']})
        iw_rows.append(row)

    # ---------------- depth rows
    depth_rows = []
    for s in SIDES:
        d = (getattr(env, 'last_depth_by_side', {}) or {}).get(s)
        ds = depth_stats(d, min_valid=min_depth)
        tr_all = per_side[s]['tracks']
        row = dict(base)
        row.update({'record': 'depth', 'source': s, 'kind': None,
                    'depth': ds,
                    'raw_dets': int((getattr(env, 'perc_raw_by_side', {}) or {}).get(s, 0) or 0),
                    'n_live_tracks': len(per_side[s]['live']),
                    'n_tracks_all': len(tr_all),
                    'n_live_matched': len(per_side[s]['by_g']),
                    'n_live_fp': len(per_side[s]['fp']),
                    'n_gt': len(gts),
                    'n_matched': len(matches),
                    'n_fp': len(fp_p), 'dup_fused': dup_count,
                    'n_interwrist': len(iw_rows)})
        depth_rows.append(row)

    ep_rec = dict(base)
    ep_rec.update({
        'episode': None,
        'n_gt': len(gts), 'n_pred': len(obj_map), 'n_matched': len(matches),
        'n_miss': len(miss_g), 'n_fp': len(fp_p), 'n_dup': dup_count,
        'n_interwrist': len(iw_rows),
        'n_live_right': len(per_side['right']['live']),
        'n_live_left': len(per_side['left']['live']),
        'n_matched_right': len(per_side['right']['by_g']),
        'n_matched_left': len(per_side['left']['by_g']),
        't_reset_s': round(t_reset, 3), 't_perceive_s': round(t_perceive, 3),
        'n_extra_perceive': n_extra,
        't_total_s': round(time.time() - t0, 3),
    })
    rows.extend(gt_rows)
    rows.extend(fp_rows)
    rows.extend(side_fp_rows)
    rows.extend(iw_rows)
    rows.extend(depth_rows)
    return rows, ep_rec


def _gt_metrics(gt_rows):
    """Aggregate metrics over a list of 'gt' rows."""
    n = len(gt_rows)
    matched = [r for r in gt_rows if r.get('matched')]
    nm = len(matched)
    out = {
        'n_gt': n, 'n_matched': nm,
        'recall': _f(pct(nm, n) / 100.0) if n else None,
    }
    if nm:
        out.update({
            'dx_mm': stat_summary([r.get('dx') for r in matched], 1000.0),
            'dy_mm': stat_summary([r.get('dy') for r in matched], 1000.0),
            'dz_mm': stat_summary([r.get('dz') for r in matched], 1000.0),
            'dxy_mm': stat_summary([r.get('dxy') for r in matched], 1000.0),
            'd3_mm': stat_summary([r.get('d3') for r in matched], 1000.0),
            'abs_dz_mm': stat_summary([abs(r['dz']) for r in matched if r.get('dz') is not None], 1000.0),
            'up_err_deg': stat_summary([r.get('up_err_deg') for r in matched], 1.0),
            'front_err_deg': stat_summary([r.get('front_err_deg') for r in matched], 1.0),
            'front_signed_deg': stat_summary([r.get('front_signed_deg') for r in matched], 1.0),
            'front_err_cos_gt015_deg': stat_summary(
                [r.get('front_err_deg') for r in matched
                 if (r.get('front_conf') or 0.0) > 0.15], 1.0),
            'top_err_mm': stat_summary([r.get('top_err') for r in matched if r.get('top_err') is not None], 1000.0),
            'abs_top_err_mm': stat_summary([abs(r['top_err']) for r in matched
                                            if r.get('top_err') is not None], 1000.0),
            'front_conf': quantile_table([r.get('front_conf') for r in matched], 1.0),
            'conf': quantile_table([r.get('conf') for r in matched], 1.0),
            'n_pts': quantile_table([r.get('n_pts') for r in matched], 1.0),
            'n_pts_ge4_ratio': (_f(sum(1 for r in matched if (r.get('n_pts') or 0) >= N_PTS_MIN)
                                   / float(nm)) if nm else None),
        })
    else:
        out.update({
            'dx_mm': stat_summary([]), 'dy_mm': stat_summary([]), 'dz_mm': stat_summary([]),
            'dxy_mm': stat_summary([]), 'd3_mm': stat_summary([]), 'abs_dz_mm': stat_summary([]),
            'up_err_deg': stat_summary([]), 'front_err_deg': stat_summary([]),
            'front_signed_deg': stat_summary([]), 'front_err_cos_gt015_deg': stat_summary([]),
            'top_err_mm': stat_summary([]), 'abs_top_err_mm': stat_summary([]),
            'front_conf': quantile_table([]), 'conf': quantile_table([]), 'n_pts': quantile_table([]),
            'n_pts_ge4_ratio': None,
        })
    return out


def _side_metrics(gt_rows, side):
    """Metrics of one wrist camera's live tracks evaluated against the GT objects."""
    key = 'side_%s' % side
    rows = [r for r in gt_rows if r.get(key)]
    out = {
        'n_gt': len(gt_rows), 'n_matched': len(rows),
        'recall': _f(len(rows) / float(len(gt_rows))) if gt_rows else None,
        'dxy_mm': stat_summary([r[key].get('dxy') for r in rows], 1000.0),
        'd3_mm': stat_summary([r[key].get('d3') for r in rows], 1000.0),
        'dz_mm': stat_summary([r[key].get('dz') for r in rows], 1000.0),
        'up_err_deg': stat_summary([r[key].get('up_err_deg') for r in rows], 1.0),
        'front_err_deg': stat_summary([r[key].get('front_err_deg') for r in rows], 1.0),
        'front_err_cos_gt015_deg': stat_summary(
            [r[key].get('front_err_deg') for r in rows if (r[key].get('front_conf') or 0.0) > 0.15], 1.0),
        'front_conf': quantile_table([r[key].get('front_conf') for r in rows], 1.0),
        'conf': quantile_table([r[key].get('conf') for r in rows], 1.0),
        'n_pts': quantile_table([r[key].get('n_pts') for r in rows], 1.0),
        'n_pts_ge4_ratio': (_f(sum(1 for r in rows if (r[key].get('n_pts') or 0) >= N_PTS_MIN)
                               / float(len(rows))) if rows else None),
    }
    return out


def _fusion_vs_side(gt_rows, side):
    """Fused obj_map error vs single-wrist error on the SAME GT subset (GT matched by both),
    plus a head-to-head count: how often fusion is closer than the wrist estimate."""
    key = 'side_%s' % side
    both = [r for r in gt_rows if r.get('matched') and r.get(key)]
    fused = [r.get('d3') for r in both]
    sidev = [r[key].get('d3') for r in both]
    better = sum(1 for a, b in zip(fused, sidev) if a is not None and b is not None and a < b - 1e-9)
    worse = sum(1 for a, b in zip(fused, sidev) if a is not None and b is not None and a > b + 1e-9)
    diff = [(a - b) for a, b in zip(fused, sidev) if a is not None and b is not None]
    return {
        'n_common': len(both),
        'fusion_d3_mm': stat_summary(fused, 1000.0),
        'side_d3_mm': stat_summary(sidev, 1000.0),
        'fusion_dxy_mm': stat_summary([r.get('dxy') for r in both], 1000.0),
        'side_dxy_mm': stat_summary([r[key].get('dxy') for r in both], 1000.0),
        'fusion_better_count': better, 'side_better_count': worse,
        'equal_count': len(both) - better - worse,
        'd3_diff_mm': stat_summary(diff, 1000.0),
    }


def _front_conf_bins(gt_rows):
    out = {}
    for name, lo, hi in FRONT_CONF_BINS:
        rows = [r for r in gt_rows if r.get('matched') and r.get('front_conf') is not None
                and lo <= float(r['front_conf']) < hi]
        out[name] = {
            'n': len(rows),
            'front_err_deg': stat_summary([r.get('front_err_deg') for r in rows], 1.0),
            'front_err_le15_ratio': (_f(sum(1 for r in rows if r.get('front_err_deg') is not None
                                           and r['front_err_deg'] <= 15.0) / float(len(rows)))
                                     if rows else None),
            'front_err_le30_ratio': (_f(sum(1 for r in rows if r.get('front_err_deg') is not None
                                           and r['front_err_deg'] <= 30.0) / float(len(rows)))
                                     if rows else None),
            'front_err_ge90_ratio': (_f(sum(1 for r in rows if r.get('front_err_deg') is not None
                                           and r['front_err_deg'] >= 90.0) / float(len(rows)))
                                     if rows else None),
            'up_err_deg': stat_summary([r.get('up_err_deg') for r in rows], 1.0),
            'n_pts_ge4_ratio': (_f(sum(1 for r in rows if (r.get('n_pts') or 0) >= N_PTS_MIN)
                                   / float(len(rows))) if rows else None),
        }
    return out


def _seen_by_counts(gt_rows, fp_rows):
    out = {'fused_seen_by': {}, 'tracks_seen_by': {}}
    for r in gt_rows:
        if not r.get('matched'):
            continue
        k = r.get('seen_by') or 'missing'
        out['fused_seen_by'][k] = out['fused_seen_by'].get(k, 0) + 1
        t = r.get('seen_by_tracks') or 'none'
        out['tracks_seen_by'][t] = out['tracks_seen_by'].get(t, 0) + 1
    return out


def _counts_block(gt_rows, fp_fused_rows):
    n = len(gt_rows)
    nm = sum(1 for r in gt_rows if r.get('matched'))
    nfp = len(fp_fused_rows)
    return {
        'n_gt': n, 'n_matched': nm, 'n_miss': n - nm,
        'n_fp': nfp,
        'recall': _f(nm / float(n)) if n else None,
        'precision': _f(nm / float(nm + nfp)) if (nm + nfp) else None,
    }


def _inter_wrist_block(iw_rows):
    return {
        'n_pairs': len(iw_rows),
        'dxy_mm': stat_summary([r.get('dxy') for r in iw_rows], 1000.0),
        'dz_mm': stat_summary([r.get('dz') for r in iw_rows], 1000.0),
        'd3_mm': stat_summary([r.get('d3') for r in iw_rows], 1000.0),
    }


def _depth_block(depth_rows):
    out = {}
    for s in SIDES:
        sub = [r for r in depth_rows if r.get('source') == s and r.get('depth')]
        if not sub:
            continue
        ds = [r['depth'] for r in sub]
        out[s] = {
            'n_episodes': len(sub),
            'valid_ratio_mean': _f(mean_of([d.get('valid_ratio') for d in ds])),
            'valid_ratio_p10': quantile([d.get('valid_ratio') for d in ds], 10),
            'valid_ratio_p90': quantile([d.get('valid_ratio') for d in ds], 90),
            'valid_ratio_gt0_mean': _f(mean_of([d.get('valid_ratio_gt0') for d in ds])),
            'd_min_mm': _f(mean_of([d.get('d_min') for d in ds]) * 1000.0) if mean_of([d.get('d_min') for d in ds]) is not None else None,
            'd_p50_mm': _f(mean_of([d.get('d_p50') for d in ds]) * 1000.0) if mean_of([d.get('d_p50') for d in ds]) is not None else None,
            'd_p90_mm': _f(mean_of([d.get('d_p90') for d in ds]) * 1000.0) if mean_of([d.get('d_p90') for d in ds]) is not None else None,
            'd_max_mm': _f(mean_of([d.get('d_max') for d in ds]) * 1000.0) if mean_of([d.get('d_max') for d in ds]) is not None else None,
            'raw_dets_mean': _f(mean_of([r.get('raw_dets') for r in sub])),
            'n_live_tracks_mean': _f(mean_of([r.get('n_live_tracks') for r in sub])),
            'n_live_matched_mean': _f(mean_of([r.get('n_live_matched') for r in sub])),
            'n_live_fp_mean': _f(mean_of([r.get('n_live_fp') for r in sub])),
        }
    return out


def _group_block(gt_rows, fp_fused_rows, fp_rows_all, iw_rows, depth_rows, ep_rows):
    """One complete metrics block for a subset (e.g. one curriculum or one kind)."""
    c = _counts_block(gt_rows, fp_fused_rows)
    gm = _gt_metrics(gt_rows)
    n_dup = sum(1 for r in fp_fused_rows if r.get('duplicate_of_gt'))
    block = {
        'counts': c,
        'n_pred': c['n_matched'] + c['n_fp'],
        'n_dup_fused': n_dup,
        'error': gm,
        'front_conf_bins': _front_conf_bins(gt_rows),
        'seen_by': _seen_by_counts(gt_rows, fp_fused_rows),
        'single_wrist': {
            'right': dict(_side_metrics(gt_rows, 'right'), n_fp=sum(
                1 for r in fp_rows_all if r.get('source') == 'right' and r.get('record') == 'fp')),
            'left': dict(_side_metrics(gt_rows, 'left'), n_fp=sum(
                1 for r in fp_rows_all if r.get('source') == 'left' and r.get('record') == 'fp')),
            'fusion': {
                'dxy_mm': gm['dxy_mm'], 'd3_mm': gm['d3_mm'], 'dz_mm': gm['dz_mm'],
                'up_err_deg': gm['up_err_deg'], 'front_err_deg': gm['front_err_deg'],
            },
            'fusion_vs_right': _fusion_vs_side(gt_rows, 'right'),
            'fusion_vs_left': _fusion_vs_side(gt_rows, 'left'),
        },
        'inter_wrist': _inter_wrist_block(iw_rows),
        'depth': _depth_block(depth_rows),
        'episodes': ep_rows,
    }
    return block


def summarize(rows, episodes, meta):
    """Build the summary.json structure from the per-instance rows."""
    gt_all = [r for r in rows if r.get('record') == 'gt']
    fp_all = [r for r in rows if r.get('record') == 'fp']
    fp_fused = [r for r in fp_all if r.get('source') == 'fused']
    fp_side_all = [r for r in fp_all if r.get('source') in SIDES] + \
                  [r for r in rows if r.get('record') == 'dup']
    iw_all = [r for r in rows if r.get('record') == 'interwrist']
    depth_all = [r for r in rows if r.get('record') == 'depth']

    curriculums = sorted({int(r['curriculum']) for r in gt_all} | {int(e['curriculum']) for e in episodes})
    kinds = sorted({r['kind'] for r in gt_all if r.get('kind')})

    # ---- episodes detail (kind breakdown included for convenience)
    ep_detail = []
    for e in episodes:
        cur = int(e['curriculum'])
        seed = int(e['seed'])
        rec = dict(e)
        rec['by_kind'] = {}
        for k in kinds:
            kr = [r for r in gt_all if int(r['curriculum']) == cur and int(r['seed']) == seed
                  and r.get('kind') == k]
            if not kr:
                continue
            rec['by_kind'][k] = {
                'n_gt': len(kr),
                'n_matched': sum(1 for r in kr if r.get('matched')),
                'n_miss': sum(1 for r in kr if not r.get('matched')),
                'dxy_mm_mean': _f(mean_of([r.get('dxy') for r in kr if r.get('matched')]) * 1000.0),
                'd3_mm_mean': _f(mean_of([r.get('d3') for r in kr if r.get('matched')]) * 1000.0),
            }
        ep_detail.append(rec)

    # ---- failure samples
    failures = []
    for r in gt_all:
        if not r.get('matched'):
            f = {'type': 'miss', 'episode': r.get('episode'), 'seed': r['seed'],
                 'curriculum': r['curriculum'], 'obj': r['obj'], 'kind': r['kind'],
                 'gt': r['gt']}
            if r.get('near_pred_kind') is not None:
                f['near_pred_kind'] = r.get('near_pred_kind')
                f['kind_mismatch'] = bool(r.get('kind_mismatch'))
                f['near_pred_dist_mm'] = _f((r.get('near_pred_dist') or 0.0) * 1000.0)
            failures.append(f)
            continue
        if r.get('d3') is not None and r['d3'] > 0.02:
            failures.append({'type': 'large_pos_error', 'episode': r.get('episode'),
                             'seed': r['seed'], 'curriculum': r['curriculum'], 'obj': r['obj'],
                             'kind': r['kind'], 'gt': r['gt'], 'perceived': r['perceived'],
                             'dxy_mm': _f(r['dxy'] * 1000.0), 'dz_mm': _f(r['dz'] * 1000.0),
                             'd3_mm': _f(r['d3'] * 1000.0), 'conf': r.get('conf'),
                             'front_conf': r.get('front_conf'), 'n_pts': r.get('n_pts')})
        if (r.get('front_conf') or 0.0) > 0.15 and (r.get('front_err_deg') or 0.0) > 30.0:
            failures.append({'type': 'front_error_high_conf', 'episode': r.get('episode'),
                             'seed': r['seed'], 'curriculum': r['curriculum'], 'obj': r['obj'],
                             'kind': r['kind'], 'front_err_deg': _f(r['front_err_deg']),
                             'front_conf': r.get('front_conf'), 'd3_mm': _f((r.get('d3') or 0.0) * 1000.0)})
        if (r.get('up_err_deg') or 0.0) > 20.0:
            failures.append({'type': 'up_error', 'episode': r.get('episode'), 'seed': r['seed'],
                             'curriculum': r['curriculum'], 'obj': r['obj'], 'kind': r['kind'],
                             'up_err_deg': _f(r['up_err_deg']), 'front_conf': r.get('front_conf')})
        if r.get('top_err') is not None and abs(r['top_err']) > 0.008:
            failures.append({'type': 'top_z_error', 'episode': r.get('episode'), 'seed': r['seed'],
                             'curriculum': r['curriculum'], 'obj': r['obj'], 'kind': r['kind'],
                             'top_err_mm': _f(r['top_err'] * 1000.0), 'n_pts': r.get('n_pts'),
                             'front_conf': r.get('front_conf')})
    for r in fp_fused:
        failures.append({'type': 'false_positive', 'episode': r.get('episode'), 'seed': r['seed'],
                         'curriculum': r['curriculum'], 'kind': r.get('p_kind'),
                         'perceived': r.get('perceived'), 'conf': r.get('conf'),
                         'front_conf': r.get('front_conf'), 'n_pts': r.get('n_pts'),
                         'seen_by': r.get('seen_by'), 'hits': r.get('hits'),
                         'duplicate_of_gt': r.get('duplicate_of_gt'),
                         'duplicate_dist_mm': _f((r.get('duplicate_dist') or 0.0) * 1000.0)
                         if r.get('duplicate_dist') is not None else None})

    # ---- depth-point diagnostics (how many valid raycast pixels around each GT)
    dn_gt = [r.get('depth_near_gt') for r in gt_all if r.get('depth_near_gt')]
    depth_near_block = {
        'n_objects_with_pts': len(dn_gt),
        'n_pts': stat_summary([d.get('n') for d in dn_gt], 1.0),
        'dist_mm': stat_summary([d.get('dist') for d in dn_gt], 1000.0),
        'z_mm': stat_summary([d.get('z') for d in dn_gt], 1000.0),
        'n_objects_total': len(gt_all),
    }

    summary = {
        'meta': meta,
        'overall': _group_block(gt_all, fp_fused, fp_side_all, iw_all, depth_all, ep_detail),
        'by_curriculum': {},
        'by_kind': {},
        'by_curriculum_kind': {},
        'depth_near_gt': depth_near_block,
        'failures': failures[:500],
        'n_failures_total': len(failures),
        'counts': {
            'episodes': len(episodes),
            'episodes_ok': sum(1 for e in episodes if not e.get('error')),
            'episodes_failed': sum(1 for e in episodes if e.get('error')),
            'gt_total': len(gt_all),
            'fused_pred_total': sum(1 for r in gt_all if r.get('matched')) + len(fp_fused),
        },
    }
    for cur in curriculums:
        g = [r for r in gt_all if int(r['curriculum']) == cur]
        fp = [r for r in fp_fused if int(r['curriculum']) == cur]
        fps = [r for r in fp_side_all if int(r['curriculum']) == cur]
        iw = [r for r in iw_all if int(r['curriculum']) == cur]
        dd = [r for r in depth_all if int(r['curriculum']) == cur]
        ee = [e for e in ep_detail if int(e['curriculum']) == cur]
        summary['by_curriculum'][str(cur)] = _group_block(g, fp, fps, iw, dd, ee)
    for k in kinds:
        g = [r for r in gt_all if r.get('kind') == k]
        fp = [r for r in fp_fused if r.get('p_kind') == k]
        fps = [r for r in fp_side_all if r.get('p_kind') == k]
        iw = [r for r in iw_all if r.get('kind') == k]
        summary['by_kind'][k] = _group_block(g, fp, fps, iw, [], [])
    for cur in curriculums:
        for k in kinds:
            g = [r for r in gt_all if int(r['curriculum']) == cur and r.get('kind') == k]
            if not g:
                continue
            fp = [r for r in fp_fused if int(r['curriculum']) == cur and r.get('p_kind') == k]
            fps = [r for r in fp_side_all if int(r['curriculum']) == cur and r.get('p_kind') == k]
            iw = [r for r in iw_all if int(r['curriculum']) == cur and r.get('kind') == k]
            summary['by_curriculum_kind']['%d/%s' % (cur, k)] = _group_block(g, fp, fps, iw, [], [])
    return summary


# ====================================================================== report
def _pct_s(v):
    return ('%.1f%%' % (100.0 * float(v))) if v is not None else '-'


def _stats_triple(st, scale_nd=1):
    """'mean / p50 / p90 / max' compact string."""
    if not st or not st.get('n'):
        return '-'
    return '%s / %s / %s / %s' % (fmt_num(st.get('mean'), scale_nd), fmt_num(st.get('p50'), scale_nd),
                                  fmt_num(st.get('p90'), scale_nd), fmt_num(st.get('max'), scale_nd))


def _loc_row(label, block):
    e = block['error']
    c = block['counts']
    return [
        label, c['n_gt'], c['n_matched'], _pct_s(c['recall']), c['n_fp'],
        _pct_s(c['precision']),
        fmt_num((e['dxy_mm'] or {}).get('mean'), 1), fmt_num((e['dxy_mm'] or {}).get('p90'), 1),
        fmt_num((e['d3_mm'] or {}).get('mean'), 1), fmt_num((e['d3_mm'] or {}).get('p90'), 1),
        fmt_num((e['d3_mm'] or {}).get('max'), 1),
        fmt_num((e['dz_mm'] or {}).get('mean'), 1),
        fmt_num((e['abs_dz_mm'] or {}).get('p90'), 1),
        fmt_num((e['abs_top_err_mm'] or {}).get('mean'), 1),
        fmt_num((e['up_err_deg'] or {}).get('mean'), 1),
        fmt_num((e['front_err_deg'] or {}).get('mean'), 1),
        _pct_s(e.get('n_pts_ge4_ratio')),
    ]


_LOC_HEADERS = ['组', 'GT', '匹配', 'recall', 'FP', 'precision', 'dxy mean', 'dxy p90',
                '3D mean', '3D p90', '3D max', 'dz mean', '|dz| p90', '|top| mean',
                'up° mean', 'front° mean', 'n_pts≥4']
_LOC_UNITS = '（位置/误差单位 mm；up°/front° 为度）'


def render_report(summary, meta=None):
    """Chinese Markdown report generated from summary.json (same numbers)."""
    meta = meta or summary.get('meta', {})
    ov = summary['overall']
    e = ov['error']
    L = []
    A = L.append
    A('# 感知精度评估报告（T-03，自动生成）')
    A('')
    A('> 生成时间：%s' % meta.get('timestamp', '-'))
    A('> 运行命令：`%s`' % meta.get('run_cmd', '-'))
    A('> 脚本：`03_matrix_pharmacy/scripts/eval_perception_accuracy.py`（只读感知字段 vs `env.gt`，不修改仿真/训练状态）')
    A('> 基础种子：`%s`（每局 seed = seed_base + curriculum×100 + 局序号）；curriculums：`%s`；每个 curriculum %s 局；'
      'perception_every=%s；settle_frames=%s（reset 后额外调用 `env._perceive()` 的次数）'
      % (meta.get('seed_base'), meta.get('curriculums'), meta.get('episodes'), meta.get('perception_every'),
         meta.get('settle_frames')))
    A('> 环境：Python %s；numpy %s；motrixsim %s；YOLO ONNX：`%s`；GPU worker：%s'
      % (meta.get('python', '-'), meta.get('numpy', '-'), meta.get('motrixsim', '-'),
         meta.get('det_onnx', '-'), meta.get('yolo_gpu', '-')))
    A('> 匹配口径：kind 一致 + dxy≤%.0f mm + |dz|≤%.0f mm + 3D≤%.0f mm 的贪心最近邻（一对一）；'
      '单腕 live track 取 `perc_objects_by_side[s]` 且 `miss==0`；深度有效阈值 `depth > %.2f m`'
      % (meta.get('match_xy_m', DEFAULT_MATCH_XY) * 1000.0, meta.get('match_z_m', DEFAULT_MATCH_Z) * 1000.0,
         meta.get('match_3d_m', DEFAULT_MATCH_3D) * 1000.0, meta.get('depth_valid_below', DEPTH_INVALID_BELOW)))
    A('> 朝向真值口径：up_gt = R[:,2]，front_gt = -R[:,1]（manifest 药店绿标位于物体局部 -Y，与 perception_yolo/旧探针一致）；'
      'front 误差为 xy 平面无向方位角误差（0~180°）。')
    A('')

    # ---------------------------------------------------------------- overview
    A('## 1. 总览')
    A('')
    rows = [
        ['评估局数（成功/失败）', '%d（%d / %d）' % (summary['counts']['episodes'],
                                           summary['counts']['episodes_ok'],
                                           summary['counts']['episodes_failed'])],
        ['GT 物体总数', ov['counts']['n_gt']],
        ['融合地图条目数（匹配 / 误检）', '%d（%d / %d）' % (ov['n_pred'], ov['counts']['n_matched'],
                                                   ov['counts']['n_fp'])],
        ['recall / precision', '%s / %s' % (_pct_s(ov['counts']['recall']), _pct_s(ov['counts']['precision']))],
        ['漏检 / 误检 / 重复条目', '%d / %d / %d' % (ov['counts']['n_miss'], ov['counts']['n_fp'], ov['n_dup_fused'])],
        ['dxy 误差 mm（mean / p50 / p90 / max）', _stats_triple(e['dxy_mm'])],
        ['3D 误差 mm（mean / p50 / p90 / max）', _stats_triple(e['d3_mm'])],
        ['dx / dy / dz mm（mean / std）', '%s / %s  |  %s / %s  |  %s / %s' % (
            fmt_num((e['dx_mm'] or {}).get('mean'), 1), fmt_num((e['dx_mm'] or {}).get('std'), 1),
            fmt_num((e['dy_mm'] or {}).get('mean'), 1), fmt_num((e['dy_mm'] or {}).get('std'), 1),
            fmt_num((e['dz_mm'] or {}).get('mean'), 1), fmt_num((e['dz_mm'] or {}).get('std'), 1))],
        ['|dz| mm（mean / p90 / max）', _stats_triple(e['abs_dz_mm'])],
        ['|top_z| 误差 mm（mean / p90 / max）', _stats_triple(e['abs_top_err_mm'])],
        ['up 误差 °（mean / p50 / p90 / max）', _stats_triple(e['up_err_deg'])],
        ['front 误差 °（全部匹配）', _stats_triple(e['front_err_deg'])],
        ['front 误差 °（front_conf>0.15）', _stats_triple(e['front_err_cos_gt015_deg'])],
        ['n_pts≥4 比例（匹配物体）', _pct_s(e.get('n_pts_ge4_ratio'))],
        ['front_conf（p10 / p50 / p90 / max）', '%s / %s / %s / %s' % (
            fmt_num((e['front_conf'] or {}).get('p10'), 3), fmt_num((e['front_conf'] or {}).get('p50'), 3),
            fmt_num((e['front_conf'] or {}).get('p90'), 3), fmt_num((e['front_conf'] or {}).get('max'), 3))],
        ['conf（p10 / p50 / p90 / max）', '%s / %s / %s / %s' % (
            fmt_num((e['conf'] or {}).get('p10'), 3), fmt_num((e['conf'] or {}).get('p50'), 3),
            fmt_num((e['conf'] or {}).get('p90'), 3), fmt_num((e['conf'] or {}).get('max'), 3))],
        ['n_pts（p10 / p50 / p90 / max）', '%s / %s / %s / %s' % (
            fmt_num((e['n_pts'] or {}).get('p10'), 1), fmt_num((e['n_pts'] or {}).get('p50'), 1),
            fmt_num((e['n_pts'] or {}).get('p90'), 1), fmt_num((e['n_pts'] or {}).get('max'), 1))],
        ['两腕同时看到同一 GT 的 pair 数 / 两腕定位差 3D mean / p90 mm',
         '%d / %s / %s' % (ov['inter_wrist']['n_pairs'],
                           fmt_num((ov['inter_wrist']['d3_mm'] or {}).get('mean'), 1),
                           fmt_num((ov['inter_wrist']['d3_mm'] or {}).get('p90'), 1))],
    ]
    A(_md_table(['指标', '值'], rows))
    A('')

    # ---------------------------------------------------------------- by curriculum x kind
    A('## 2. 按 curriculum × kind 定位误差 ' + _LOC_UNITS)
    A('')
    rows = [_loc_row('cur=%s 全部' % cur, blk) for cur, blk in sorted(summary['by_curriculum'].items())]
    rows += [_loc_row('%s' % key, blk) for key, blk in sorted(summary['by_curriculum_kind'].items())]
    for k, blk in sorted(summary['by_kind'].items()):
        rows.append(_loc_row('全部/%s' % k, blk))
    A(_md_table(_LOC_HEADERS, rows))
    A('')
    A('注：FP = 融合地图中未匹配到任何 GT 的条目（含同一物体的重复条目）；curriculum 0/1 仅含药盒，curriculum 2 含 4 盒 + 2 瓶。')
    A('')

    # ---------------------------------------------------------------- front_conf bins
    A('## 3. 朝向误差与 front_conf 分箱')
    A('')
    A('### 3.1 总体朝向误差（融合地图匹配物体）')
    A('')
    up = e['up_err_deg']
    fr = e['front_err_deg']
    A(_md_table(['指标', 'n', 'mean', 'p50', 'p90', 'max'], [
        ['up 误差 °', up.get('n'), fmt_num(up.get('mean'), 2), fmt_num(up.get('p50'), 2),
         fmt_num(up.get('p90'), 2), fmt_num(up.get('max'), 2)],
        ['front 误差 °（全部）', fr.get('n'), fmt_num(fr.get('mean'), 2), fmt_num(fr.get('p50'), 2),
         fmt_num(fr.get('p90'), 2), fmt_num(fr.get('max'), 2)],
        ['front 误差 °（front_conf>0.15）', e['front_err_cos_gt015_deg'].get('n'),
         fmt_num(e['front_err_cos_gt015_deg'].get('mean'), 2),
         fmt_num(e['front_err_cos_gt015_deg'].get('p50'), 2),
         fmt_num(e['front_err_cos_gt015_deg'].get('p90'), 2),
         fmt_num(e['front_err_cos_gt015_deg'].get('max'), 2)],
    ]))
    A('')
    A('### 3.2 按 front_conf 分箱（融合地图 front_conf）')
    A('')
    rows = []
    for name, lo, hi in FRONT_CONF_BINS:
        b = ov['front_conf_bins'].get(name) or {}
        fs = b.get('front_err_deg') or {}
        us = b.get('up_err_deg') or {}
        rows.append([name, b.get('n', 0), fmt_num(fs.get('mean'), 2), fmt_num(fs.get('p90'), 2),
                     _pct_s(b.get('front_err_le15_ratio')), _pct_s(b.get('front_err_le30_ratio')),
                     _pct_s(b.get('front_err_ge90_ratio')), fmt_num(us.get('mean'), 2),
                     _pct_s(b.get('n_pts_ge4_ratio'))])
    A(_md_table(['front_conf 分箱', 'n', 'front mean°', 'front p90°', '≤15° 比例', '≤30° 比例',
                 '≥90° 比例', 'up mean°', 'n_pts≥4'], rows))
    A('')
    A('说明：环境的 tracker 只在 `front_conf > 0.15` 时用新帧更新 front，`_held_onset` 也要求 `front_conf > 0.15` 才采用感知 front。'
      '低置信度分箱的 front 误差反映“无绿标/遮挡时感知 front 的可用性”，不能直接用于策略定向。')
    A('')
    # per-curriculum front_conf bins
    A('### 3.3 按 curriculum 的 front_conf 分箱（front 误差 mean° / n）')
    A('')
    rows = []
    for cur, blk in sorted(summary['by_curriculum'].items()):
        r = ['cur=%s' % cur]
        for name, _, _ in FRONT_CONF_BINS:
            b = blk['front_conf_bins'].get(name) or {}
            fs = b.get('front_err_deg') or {}
            r.append('%s / %d' % (fmt_num(fs.get('mean'), 1), b.get('n', 0)))
        rows.append(r)
    A(_md_table(['课程', 'low (<0.15)', 'mid (0.15-0.5)', 'high (>0.5)'], rows))
    A('')

    # ---------------------------------------------------------------- depth & fit
    A('## 4. raycast 深度与形状拟合质量')
    A('')
    A('### 4.1 腕部 raycast 深度（`env.last_depth_by_side`，64×48 单通道深度）')
    A('')
    rows = []
    for cur, blk in sorted(summary['by_curriculum'].items()):
        for s in SIDES:
            d = blk['depth'].get(s)
            if not d:
                continue
            rows.append(['cur=%s' % cur, s, d['n_episodes'], _pct_s(d['valid_ratio_mean']),
                         _pct_s(d['valid_ratio_p10']), _pct_s(d['valid_ratio_p90']),
                         fmt_num(d.get('d_min_mm'), 0), fmt_num(d.get('d_p50_mm'), 0),
                         fmt_num(d.get('d_p90_mm'), 0), fmt_num(d.get('d_max_mm'), 0),
                         fmt_num(d.get('raw_dets_mean'), 1), fmt_num(d.get('n_live_tracks_mean'), 2),
                         fmt_num(d.get('n_live_matched_mean'), 2), fmt_num(d.get('n_live_fp_mean'), 2)])
    A(_md_table(['课程', '腕', '局数', '有效像素比 mean', '有效比 p10', '有效比 p90',
                 'd_min mm', 'd_p50 mm', 'd_p90 mm', 'd_max mm', 'YOLO raw dets/帧',
                 'live tracks/帧', '其中匹配 GT', '其中 FP'], rows))
    A('')
    dn = summary.get('depth_near_gt') or {}
    if dn.get('n_objects_with_pts'):
        A('GT 中心投影附近（RGB 8 px 邻域）的有效 raycast 命中点数：有命中物体 %d / %d，点数 mean=%s，'
          '相机距离 mean=%s mm，世界 z mean=%s mm。'
          % (dn.get('n_objects_with_pts', 0), dn.get('n_objects_total', 0),
             fmt_num((dn.get('n_pts') or {}).get('mean'), 1),
             fmt_num((dn.get('dist_mm') or {}).get('mean'), 1),
             fmt_num((dn.get('z_mm') or {}).get('mean'), 1)))
        A('')
    A('### 4.2 形状拟合质量（匹配物体上的 front_conf / conf / n_pts / top_z）')
    A('')
    rows = []
    for label, q, nd in (('front_conf', e['front_conf'], 3), ('conf', e['conf'], 3),
                         ('n_pts', e['n_pts'], 1)):
        rows.append(_row_q(label, q, nd))
    A(_md_table(['字段', 'n', 'p10', 'p50', 'p90', 'max', 'mean'], rows))
    A('')
    A('- `n_pts≥4` 比例：%s（低于 4 点时 env 把检测置信度 ×0.6，视为拟合不可靠）'
      % _pct_s(e.get('n_pts_ge4_ratio')))
    A('- `top_z` 误差（mm，预测 - GT）：mean=%s，std=%s，p50=%s，p90=%s，max=%s'
      % (fmt_num((e['top_err_mm'] or {}).get('mean'), 1), fmt_num((e['top_err_mm'] or {}).get('std'), 1),
         fmt_num((e['top_err_mm'] or {}).get('p50'), 1), fmt_num((e['top_err_mm'] or {}).get('p90'), 1),
         fmt_num((e['top_err_mm'] or {}).get('max'), 1)))
    A('- `|top_z|` 误差（mm）：mean=%s，p90=%s，max=%s'
      % (fmt_num((e['abs_top_err_mm'] or {}).get('mean'), 1),
         fmt_num((e['abs_top_err_mm'] or {}).get('p90'), 1),
         fmt_num((e['abs_top_err_mm'] or {}).get('max'), 1)))
    A('')

    # ---------------------------------------------------------------- dual-camera fusion
    A('## 5. 双相机融合一致性')
    A('')
    A('### 5.1 单腕 live track vs 融合 obj_map')
    A('')
    sw = ov['single_wrist']
    rows = []
    for label, blk in (('融合 obj_map', {'recall': ov['counts']['recall'],
                                       'n_matched': ov['counts']['n_matched'],
                                       'n_fp': ov['counts']['n_fp'],
                                       'dxy_mm': e['dxy_mm'], 'd3_mm': e['d3_mm'],
                                       'dz_mm': e['dz_mm'], 'up_err_deg': e['up_err_deg'],
                                       'front_err_deg': e['front_err_deg'],
                                       'n_pts_ge4_ratio': e.get('n_pts_ge4_ratio')}),
                         ('右腕单帧 live', dict(sw['right'], recall=sw['right']['recall'],
                                             n_matched=sw['right']['n_matched'],
                                             n_fp=sw['right'].get('n_fp', 0))),
                         ('左腕单帧 live', dict(sw['left'], recall=sw['left']['recall'],
                                            n_matched=sw['left']['n_matched'],
                                            n_fp=sw['left'].get('n_fp', 0)))):
        rows.append([label, _pct_s(blk.get('recall')), blk.get('n_matched'), blk.get('n_fp'),
                     fmt_num((blk.get('dxy_mm') or {}).get('mean'), 1),
                     fmt_num((blk.get('dxy_mm') or {}).get('p50'), 1),
                     fmt_num((blk.get('dxy_mm') or {}).get('p90'), 1),
                     fmt_num((blk.get('d3_mm') or {}).get('mean'), 1),
                     fmt_num((blk.get('d3_mm') or {}).get('p50'), 1),
                     fmt_num((blk.get('d3_mm') or {}).get('p90'), 1),
                     fmt_num((blk.get('up_err_deg') or {}).get('mean'), 1),
                     fmt_num((blk.get('front_err_deg') or {}).get('mean'), 1),
                     _pct_s(blk.get('n_pts_ge4_ratio'))])
    A(_md_table(['来源', 'recall', '匹配 n', 'FP', 'dxy mean', 'dxy p50', 'dxy p90',
                 '3D mean', '3D p50', '3D p90', 'up° mean', 'front° mean', 'n_pts≥4'], rows))
    A('')
    A('### 5.2 同一 GT 上融合 vs 单腕（仅比较两者都匹配的 GT）')
    A('')
    rows = []
    for label, key in (('融合 vs 右腕', 'fusion_vs_right'), ('融合 vs 左腕', 'fusion_vs_left')):
        v = sw[key]
        rows.append([label, v['n_common'],
                     fmt_num((v['fusion_d3_mm'] or {}).get('mean'), 1), fmt_num((v['fusion_d3_mm'] or {}).get('p50'), 1),
                     fmt_num((v['side_d3_mm'] or {}).get('mean'), 1), fmt_num((v['side_d3_mm'] or {}).get('p50'), 1),
                     v['fusion_better_count'], v['side_better_count'], v['equal_count'],
                     fmt_num((v['d3_diff_mm'] or {}).get('mean'), 1)])
    A(_md_table(['比较', '共同 GT', '融合 3D mean', '融合 3D p50', '单腕 3D mean', '单腕 3D p50',
                 '融合更优', '单腕更优', '持平', '3D 差均值(融合-单腕)'], rows))
    A('')
    A('### 5.3 两腕同时看到同一 GT 的一致性（`perc_objects_by_side` right & left 各匹配同一 GT）')
    A('')
    iw = ov['inter_wrist']
    A(_md_table(['n_pairs', 'dxy mm（mean/p50/p90/max）', 'dz mm（mean/p50/p90/max）',
                 '3D mm（mean/p50/p90/max）'], [
        [iw['n_pairs'], _stats_triple(iw['dxy_mm']), _stats_triple(iw['dz_mm']), _stats_triple(iw['d3_mm'])] ]))
    A('')
    rows = []
    for cur, blk in sorted(summary['by_curriculum'].items()):
        iwc = blk['inter_wrist']
        rows.append(['cur=%s' % cur, iwc['n_pairs'],
                     fmt_num((iwc['dxy_mm'] or {}).get('mean'), 1),
                     fmt_num((iwc['dxy_mm'] or {}).get('p90'), 1),
                     fmt_num((iwc['d3_mm'] or {}).get('mean'), 1),
                     fmt_num((iwc['d3_mm'] or {}).get('p90'), 1)])
    if rows:
        A(_md_table(['课程', 'n_pairs', 'dxy mean', 'dxy p90', '3D mean', '3D p90'], rows))
        A('')
    A('### 5.4 seen_by 与重复条目')
    A('')
    sb = ov['seen_by']
    A(_md_table(['seen_by 字段（obj_map 最后更新侧）', '匹配数'], sorted(sb['fused_seen_by'].items()) or [['-', '-']]))
    A('')
    A(_md_table(['两腕 live track 同时命中', 'GT 数'], sorted(sb['tracks_seen_by'].items()) or [['-', '-']]))
    A('')
    A('融合重复条目率（未匹配条目中与某个已匹配条目 <35 mm 的数量 / 融合条目总数）：%d / %d = %s。'
      % (ov['n_dup_fused'], ov['n_pred'], _pct_s(ov['n_dup_fused'] / float(ov['n_pred'])) if ov['n_pred'] else '-'))
    A('')
    A('说明：`obj_map` 的 `seen_by` 字段记录的是“最近一次更新该条目的腕相机”，同一物体先后被两腕更新时只保留最后侧；'
      '真正的“双腕同时看到”用上表 `tracks_seen_by = both` 近似（同一快照里两腕 live track 都匹配到该 GT）。')
    A('')

    # ---------------------------------------------------------------- failures
    A('## 6. 失败样例')
    A('')
    A('共记录 %d 条失败/告警样例（完整列表见 `summary.json` 的 `failures` 与 `episodes.jsonl`）。'
      % summary.get('n_failures_total', len(summary.get('failures', []))))
    A('')
    fails = summary.get('failures', [])

    def _fail_rows(ftype, max_n=20):
        sub = [f for f in fails if f.get('type') == ftype]
        return sub[:max_n]

    miss = _fail_rows('miss')
    A('### 6.1 漏检（GT 未被融合地图匹配）')
    A('')
    if miss:
        A(_md_table(['cur', 'seed', '物体', 'kind', 'GT 位置 (x,y,z)', '备注'], [
            [f.get('curriculum'), f.get('seed'), f.get('obj'), f.get('kind'),
             '(%s)' % ', '.join(fmt_num(v, 3) for v in f.get('gt', [])),
             (('附近有异类条目: %s @ %s mm' if f.get('kind_mismatch') else
               '最近同类条目: %s @ %s mm（已被其他 GT 占用或超出阈值）')
              % (f.get('near_pred_kind'), fmt_num(f.get('near_pred_dist_mm'), 1)))
             if f.get('near_pred_kind') else ''] for f in miss]))
    else:
        A('- 无')
    A('')
    big = _fail_rows('large_pos_error')
    A('### 6.2 定位大误差（3D > 20 mm）')
    A('')
    if big:
        A(_md_table(['cur', 'seed', '物体', 'kind', 'GT', '感知', 'dxy mm', 'dz mm', '3D mm',
                     'conf', 'front_conf', 'n_pts'], [
            [f.get('curriculum'), f.get('seed'), f.get('obj'), f.get('kind'),
             '(%s)' % ', '.join(fmt_num(v, 3) for v in f.get('gt', [])),
             '(%s)' % ', '.join(fmt_num(v, 3) for v in (f.get('perceived') or [])),
             fmt_num(f.get('dxy_mm'), 1), fmt_num(f.get('dz_mm'), 1), fmt_num(f.get('d3_mm'), 1),
             fmt_num(f.get('conf'), 2), fmt_num(f.get('front_conf'), 2), f.get('n_pts')] for f in big]))
    else:
        A('- 无')
    A('')
    frf = _fail_rows('front_error_high_conf')
    A('### 6.3 高置信度 front 误差（front_conf>0.15 且误差>30°）')
    A('')
    if frf:
        A(_md_table(['cur', 'seed', '物体', 'kind', 'front 误差°', 'front_conf', '3D mm'], [
            [f.get('curriculum'), f.get('seed'), f.get('obj'), f.get('kind'),
             fmt_num(f.get('front_err_deg'), 1), fmt_num(f.get('front_conf'), 2),
             fmt_num(f.get('d3_mm'), 1)] for f in frf]))
    else:
        A('- 无')
    A('')
    fpf = _fail_rows('false_positive')
    A('### 6.4 误检（融合地图未匹配条目）')
    A('')
    if fpf:
        A(_md_table(['cur', 'seed', 'kind', '感知位置 (x,y,z)', 'conf', 'front_conf', 'n_pts',
                     'seen_by', 'hits', '疑似重复对象'], [
            [f.get('curriculum'), f.get('seed'), f.get('kind'),
             '(%s)' % ', '.join(fmt_num(v, 3) for v in (f.get('perceived') or [])),
             fmt_num(f.get('conf'), 2), fmt_num(f.get('front_conf'), 2), f.get('n_pts'),
             f.get('seen_by'), f.get('hits'), f.get('duplicate_of_gt')] for f in fpf]))
    else:
        A('- 无')
    A('')
    other = [f for f in fails if f.get('type') in ('up_error', 'top_z_error')]
    if other:
        A('### 6.5 up / top_z 超阈值样例（up>20°, |top_z|>8 mm）')
        A('')
        A(_md_table(['类型', 'cur', 'seed', '物体', 'kind', '数值'], [
            [f.get('type'), f.get('curriculum'), f.get('seed'), f.get('obj'), f.get('kind'),
             ('up %s°' % fmt_num(f.get('up_err_deg'), 1)) if f.get('type') == 'up_error'
             else ('top %s mm (n_pts=%s)' % (fmt_num(f.get('top_err_mm'), 1), f.get('n_pts')))]
            for f in other[:20]]))
        A('')

    # ---------------------------------------------------------------- conclusions
    A('## 7. 自动摘要与结论')
    A('')
    bullets = []
    bullets.append('融合地图 recall = %s（%d/%d），precision = %s，误检 %d 条（其中重复条目 %d 条）。'
                   % (_pct_s(ov['counts']['recall']), ov['counts']['n_matched'], ov['counts']['n_gt'],
                      _pct_s(ov['counts']['precision']), ov['counts']['n_fp'], ov['n_dup_fused']))
    if e['dxy_mm']['n']:
        bullets.append('融合定位 dxy 误差：mean %s mm / p50 %s mm / p90 %s mm / max %s mm；3D 误差 mean %s mm / p90 %s mm。'
                       % (fmt_num(e['dxy_mm']['mean'], 1), fmt_num(e['dxy_mm']['p50'], 1),
                          fmt_num(e['dxy_mm']['p90'], 1), fmt_num(e['dxy_mm']['max'], 1),
                          fmt_num(e['d3_mm']['mean'], 1), fmt_num(e['d3_mm']['p90'], 1)))
    if e['front_err_cos_gt015_deg']['n']:
        bullets.append('front_conf>0.15 时 front 误差 mean %s° / p90 %s°；低置信度（<0.15）样本 %d 个，'
                       '其 front 误差 mean %s°（仅作可用性参考）。'
                       % (fmt_num(e['front_err_cos_gt015_deg']['mean'], 1),
                          fmt_num(e['front_err_cos_gt015_deg']['p90'], 1),
                          (ov['front_conf_bins'].get('low (<0.15)') or {}).get('n', 0),
                          fmt_num(((ov['front_conf_bins'].get('low (<0.15)') or {}).get('front_err_deg') or {}).get('mean'), 1)))
    v_r = sw['fusion_vs_right']
    v_l = sw['fusion_vs_left']
    bullets.append('双腕融合 vs 单腕（共同 GT 子集）：对右腕 融合更优 %d / 单腕更优 %d / 持平 %d；'
                   '对左腕 融合更优 %d / 单腕更优 %d / 持平 %d。'
                   % (v_r['fusion_better_count'], v_r['side_better_count'], v_r['equal_count'],
                      v_l['fusion_better_count'], v_l['side_better_count'], v_l['equal_count']))
    bullets.append('两腕同时命中同一 GT 的 pair 数 %d，两腕 3D 定位差 mean %s mm / p90 %s mm。'
                   % (iw['n_pairs'], fmt_num((iw['d3_mm'] or {}).get('mean'), 1),
                      fmt_num((iw['d3_mm'] or {}).get('p90'), 1)))
    for b in bullets:
        A('- ' + b)
    A('')

    A('## 8. 口径、限制与风险')
    A('')
    A('- **静态快照**：每局只在 `env.reset(seed, curriculum)` 之后采集（reset 内部已调一次 `_perceive()`，'
      '随后按 `--settle-frames` 再调用 `env._perceive()` N 次，不推进物理），因此评估的是“观察位姿下、静止摆放”的精度，'
      '不覆盖抓取/搬运过程中的遮挡、运动模糊与夹爪附近误检。')
    A('- **深度分辨率**：腕部 raycast 深度为 64×48（fx=fy=50，cx=32，cy=24），单像素在 0.5–0.8 m 处约 10–16 mm，'
      '形状拟合（圆柱半径/长方体厚度偏移）与 top_z 精度受此限制；`n_pts` 为 bbox 内聚类后的有效点数。')
    A('- **字段依赖**：脚本读取 `env.gt / env.active / env.kind / env.half_h / env.obj_map / '
      'env.perc_objects_by_side / env.perc_raw_by_side / env.last_depth_by_side / env.perc[s]`；'
      '缺失字段会跳过并在 `summary.json.meta.missing_fields` 记录，不会编造数值。')
    A('- **seen_by 近似**：`obj_map["seen_by"]` 是最后更新侧，不代表双腕同时可见；“both” 用两腕 live track 同时匹配同一 GT 近似。')
    A('- **GT 朝向约定**：front_gt = -R[:,1]（与 perception_yolo/环境一致）；若场景 manifest 改变绿标方向需同步修改 `gt_front()`。')
    A('- **单帧 live track**：单腕对比使用 `miss==0` 的最新一帧 track；融合地图经过多帧中值（最多 5 帧）与同侧优先逻辑，'
      '两者帧龄不同，融合更优是“多帧+双腕”整体效果而非纯算法对比。')
    missing = meta.get('missing_fields') or []
    if missing:
        A('- **本次运行缺失字段**：`%s`（已容错跳过）' % '`, `'.join(missing))
    else:
        A('- 本次运行未发现缺失字段。')
    A('')
    return '\n'.join(L) + '\n'


# ====================================================================== runner
def _stamp_episode(rows, ep_rec, idx):
    ep_rec['episode'] = idx
    for r in rows:
        if r.get('episode') is None:
            r['episode'] = idx


def _missing_fields(env, rows):
    """Names of env attributes / entry keys the evaluator could not find (documented in meta)."""
    out = []
    for a in ('gt', 'active', 'kind', 'half_h', 'obj_map', 'perc_objects_by_side',
              'perc_raw_by_side', 'last_depth_by_side', 'last_rgb_by_side', 'bin_center',
              'floor_top', 'perc', 'model', 'data'):
        if env is None or not hasattr(env, a):
            out.append(a)
    # entry-level optional keys (checked on the snapshot rows we actually collected)
    entry_keys = set()
    for r in rows:
        if r.get('record') == 'gt' and r.get('matched'):
            for k in ('seen_by', 'top_z_pred', 'front_conf', 'conf', 'n_pts', 'hits'):
                if r.get(k) is None:
                    entry_keys.add(k)
    for k in sorted(entry_keys):
        out.append('obj_map.' + k)
    for s in SIDES:
        for r in rows:
            if r.get('record') == 'depth' and r.get('source') == s and r.get('depth') is None:
                out.append('last_depth_by_side.%s' % s)
                break
    return out


def _env_meta(env):
    meta = {}
    try:
        import platform
        meta['platform'] = platform.platform()
    except Exception:
        pass
    try:
        import importlib.metadata as im
        for pkg in ('motrixsim', 'numpy', 'onnxruntime'):
            try:
                meta.setdefault('versions', {})[pkg] = im.version(pkg)
            except Exception:
                pass
    except Exception:
        pass
    try:
        import perception_yolo as PY
        meta['det_onnx'] = PY.DET_ONNX
        meta['det_onnx_exists'] = bool(os.path.isfile(PY.DET_ONNX))
    except Exception:
        pass
    meta['yolo_gpu'] = os.environ.get('YOLO_GPU_ENDPOINT', '') or 'CPU (onnxruntime)'
    return meta


def _write_outputs(out_dir, rows, episodes, summary, meta, write_jsonl=True):
    os.makedirs(out_dir, exist_ok=True)
    if write_jsonl:
        with open(os.path.join(out_dir, 'episodes.jsonl'), 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, 'report.md'), 'w', encoding='utf-8') as f:
        f.write(render_report(summary, meta))


def _print_console_summary(summary, out_dir):
    ov = summary['overall']
    e = ov['error']
    print('\n===== perception accuracy summary =====')
    print('episodes=%d  GT=%d  matched=%d  recall=%s  precision=%s  FP=%d  dup=%d' % (
        summary['counts']['episodes'], ov['counts']['n_gt'], ov['counts']['n_matched'],
        _pct_s(ov['counts']['recall']), _pct_s(ov['counts']['precision']),
        ov['counts']['n_fp'], ov['n_dup_fused']))
    for k, blk in sorted(summary['by_curriculum_kind'].items()):
        e2 = blk['error']
        print('  %-8s GT=%d matched=%d (%s)  FP=%d  dxy mean/p90=%s/%s mm  3D mean/p90=%s/%s mm' % (
            k, blk['counts']['n_gt'], blk['counts']['n_matched'], _pct_s(blk['counts']['recall']),
            blk['counts']['n_fp'], fmt_num((e2['dxy_mm'] or {}).get('mean'), 1),
            fmt_num((e2['dxy_mm'] or {}).get('p90'), 1), fmt_num((e2['d3_mm'] or {}).get('mean'), 1),
            fmt_num((e2['d3_mm'] or {}).get('p90'), 1)))
    print('  up err mean/p90 = %s/%s deg  front err (fc>0.15) mean/p90 = %s/%s deg  n_pts>=4 = %s' % (
        fmt_num((e['up_err_deg'] or {}).get('mean'), 1), fmt_num((e['up_err_deg'] or {}).get('p90'), 1),
        fmt_num((e['front_err_cos_gt015_deg'] or {}).get('mean'), 1),
        fmt_num((e['front_err_cos_gt015_deg'] or {}).get('p90'), 1),
        _pct_s(e.get('n_pts_ge4_ratio'))))
    iw = ov['inter_wrist']
    print('  inter-wrist pairs=%d  3D mean/p90 = %s/%s mm' % (
        iw['n_pairs'], fmt_num((iw['d3_mm'] or {}).get('mean'), 1),
        fmt_num((iw['d3_mm'] or {}).get('p90'), 1)))
    v = ov['single_wrist']
    print('  fusion vs right: better=%d side=%d equal=%d | vs left: better=%d side=%d equal=%d' % (
        v['fusion_vs_right']['fusion_better_count'], v['fusion_vs_right']['side_better_count'],
        v['fusion_vs_right']['equal_count'], v['fusion_vs_left']['fusion_better_count'],
        v['fusion_vs_left']['side_better_count'], v['fusion_vs_left']['equal_count']))
    print('  failures recorded: %d' % summary.get('n_failures_total', 0))
    print('  out_dir: %s' % out_dir)
    print('=======================================\n')


def run_real(args):
    out_dir = args.out_dir or os.path.join(
        PROJ, 'logs', 'perception_eval_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out_dir, exist_ok=True)
    try:
        import clutter_env as CE
    except Exception as exc:
        print('[eval] ERROR: cannot import clutter_env (motrixsim): %r' % (exc,), flush=True)
        print('[eval] Run this script with the motrixsim venv python (see 01_文档/00_环境配置说明.md). '
              'On a plain Python use `--self-test`.', flush=True)
        return 2
    curriculums = [int(x) for x in str(args.curriculums).split(',') if x.strip() != '']
    if not curriculums:
        curriculums = [0, 1, 2]
    gpu_worker = None
    if args.yolo_endpoint:
        os.environ['YOLO_GPU_ENDPOINT'] = args.yolo_endpoint
    elif args.gpu_yolo:
        try:
            import train_clutter_rl as T
            gpu_worker = T.start_yolo_gpu(
                os.path.join(CE.PROJ, 'models', 'yolo', 'med4_det.torchscript'),
                args.yolo_port, args.yolo_py or None)
        except Exception as exc:
            print('[eval] gpu yolo worker not started: %r -> CPU onnxruntime fallback' % (exc,), flush=True)
            gpu_worker = None

    rows_all, episodes = [], []
    t0 = time.time()
    env = None
    jl_path = os.path.join(out_dir, 'episodes.jsonl')
    jl = open(jl_path, 'w', encoding='utf-8')
    try:
        for cur in curriculums:
            for k in range(int(args.episodes)):
                seed = int(args.seed_base) + int(cur) * 100 + k
                ep_idx = len(episodes)
                try:
                    if args.fresh_env or env is None:
                        if env is not None:
                            env.close()
                            env = None
                        env = CE.ClutterEnv(seed=seed, curriculum=cur, use_perception=True,
                                            perception_every=args.perception_every,
                                            max_steps=args.max_steps,
                                            render_gui=bool(args.gui and not args.no_gui))
                    ep_rows, ep_rec = evaluate_episode(
                        env, seed, cur, settle_frames=args.settle_frames,
                        xy_thr=args.match_xy, z_thr=args.match_z, thr3d=args.match_3d,
                        depth_diag=not args.no_depth_diag)
                    _stamp_episode(ep_rows, ep_rec, ep_idx)
                    rows_all.extend(ep_rows)
                    episodes.append(ep_rec)
                    for r in ep_rows:
                        jl.write(json.dumps(r, ensure_ascii=False) + '\n')
                    jl.flush()
                    print('[eval] ep=%d cur=%d seed=%d GT=%d matched=%d FP=%d miss=%d interwrist=%d (%.1fs)' % (
                        ep_idx, cur, seed, ep_rec['n_gt'], ep_rec['n_matched'], ep_rec['n_fp'],
                        ep_rec['n_miss'], ep_rec['n_interwrist'], ep_rec['t_total_s']), flush=True)
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    episodes.append({'episode': ep_idx, 'seed': seed, 'curriculum': cur,
                                     'error': repr(exc)})
                    print('[eval] ep=%d cur=%d seed=%d FAILED: %r (continuing)' % (
                        ep_idx, cur, seed, exc), flush=True)
    finally:
        try:
            jl.close()
        except Exception:
            pass
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        if gpu_worker is not None:
            try:
                gpu_worker.kill()
            except Exception:
                pass

    meta = {
        'tool': 'eval_perception_accuracy.py (T-03)',
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'run_cmd': ' '.join(sys.argv),
        'out_dir': out_dir,
        'seed_base': int(args.seed_base),
        'curriculums': curriculums,
        'episodes': int(args.episodes),
        'perception_every': int(args.perception_every),
        'settle_frames': int(args.settle_frames),
        'max_steps': int(args.max_steps),
        'gui': bool(args.gui and not args.no_gui),
        'match_xy_m': float(args.match_xy),
        'match_z_m': float(args.match_z),
        'match_3d_m': float(args.match_3d),
        'depth_valid_below': float(DEPTH_INVALID_BELOW),
        'n_pts_min': int(N_PTS_MIN),
        'python': sys.version.split()[0],
        'numpy': getattr(np, '__version__', '?'),
        'elapsed_s': round(time.time() - t0, 1),
        'missing_fields': _missing_fields(env, rows_all),
    }
    meta.update(_env_meta(env))
    try:
        import motrixsim as _mx
        meta['motrixsim'] = str(getattr(_mx, '__version__', '1.x'))
    except Exception:
        meta['motrixsim'] = '-'
    summary = summarize(rows_all, episodes, meta)
    _write_outputs(out_dir, rows_all, episodes, summary, meta, write_jsonl=False)
    _print_console_summary(summary, out_dir)
    return 0


# ====================================================================== self-test
class _FakeEnv:
    """Synthetic stand-in for ClutterEnv: same attributes the evaluator reads, no simulator."""

    def __init__(self):
        self.kind_map = {'b1': 'box', 'b2': 'box', 'b3': 'box', 'b4': 'box',
                         'p1': 'bottle', 'p2': 'bottle'}
        self.kind = dict(self.kind_map)
        self.half_h = {'b1': 0.025, 'b2': 0.025, 'b3': 0.025, 'b4': 0.025,
                       'p1': 0.05, 'p2': 0.05}
        self.floor_top = 0.754
        self.bin_center = np.array([1.25, 2.60, 0.0])
        self.active, self.gt, self.obj_map = [], {}, []
        self.perc_objects_by_side = {'right': [], 'left': []}
        self.perc_raw_by_side = {'right': 0, 'left': 0}
        self.last_depth_by_side = {'right': None, 'left': None}
        self.last_rgb_by_side = {'right': None, 'left': None}
        self.perceive_calls = 0

    def reset(self, seed=None, curriculum=None):
        rng = np.random.default_rng(seed)
        cur = int(curriculum or 0)
        names = ['b1', 'b2'] if cur <= 0 else (['b1', 'b2', 'b3', 'b4'] if cur == 1
                                               else ['b1', 'b2', 'b3', 'b4', 'p1', 'p2'])
        self.active = list(names)
        self.gt, self.obj_map = {}, []
        self.perc_objects_by_side = {'right': [], 'left': []}
        self.perc_raw_by_side = {'right': 0, 'left': 0}
        self.last_depth_by_side = {'right': None, 'left': None}
        self.last_rgb_by_side = {'right': None, 'left': None}
        for k, n in enumerate(names):
            col = k % 2
            row = k // 2
            pos = np.array([1.09 + 0.32 * col, 2.54 + 0.06 * row,
                            self.floor_top + self.half_h[n] + 0.002])
            yaw = float(rng.uniform(-0.25, 0.25))
            R = np.array([[math.cos(yaw), -math.sin(yaw), 0.0],
                          [math.sin(yaw), math.cos(yaw), 0.0],
                          [0.0, 0.0, 1.0]])
            self.gt[n] = (pos, R)
            kind = self.kind_map[n]
            # fused estimate: noise ~3 mm, front_conf varies, one deliberate miss + one FP
            c = pos + rng.normal(0.0, 0.003, 3)
            fr = -R[:, 1]                      # front_gt = (sin(yaw), -cos(yaw), 0)
            fc = float(rng.choice([0.05, 0.3, 0.8]))
            if fc < 0.15:
                ang = float(rng.uniform(-math.pi, math.pi))
                fr_p = np.array([math.cos(ang), math.sin(ang), 0.0])
            else:
                ang = math.radians(float(rng.uniform(-12, 12)))
                fr_p = np.array([math.sin(yaw + ang), -math.cos(yaw + ang), 0.0])
            entry = {'kind': kind, 'center': c, 'up': np.array([0.0, 0.0, 1.0]),
                     'front': fr_p, 'front_conf': fc, 'conf': float(rng.uniform(0.3, 0.9)),
                     'n_pts': int(rng.integers(1, 30)), 'top_z': float(c[2] + self.half_h[n]),
                     'last_seen': 0, 'seen_by': 'right' if col == 0 else 'left',
                     'samples': [c.copy()], 'hits': 2}
            if n == 'b4' and cur >= 1:
                continue  # deliberate miss
            self.obj_map.append(entry)
            # per-wrist live tracks: both wrists see the object in the middle half of the bin,
            # right wrist has extra noise for the fusion comparison
            for side in SIDES:
                if rng.random() < (0.25 if n in ('b1', 'b4') else 0.05):
                    continue
                sc = pos + rng.normal(0.0, 0.009 if side == 'right' else 0.005, 3)
                self.perc_objects_by_side[side].append({
                    'kind': kind, 'center': sc, 'up': np.array([0.0, 0.0, 1.0]),
                    'front': fr, 'front_conf': fc, 'conf': 0.5,
                    'n_pts': int(rng.integers(1, 20)), 'miss': 0, 'age': 2,
                    'top_z': float(sc[2] + self.half_h[n])})
            k += 1
        # one false positive + one duplicate of the first matched entry
        self.obj_map.append({'kind': 'box', 'center': np.array([1.25, 2.62, 0.79]),
                             'up': np.array([0.0, 0.0, 1.0]), 'front': np.array([0.0, -1.0, 0.0]),
                             'front_conf': 0.0, 'conf': 0.3, 'n_pts': 3, 'top_z': 0.82,
                             'last_seen': 0, 'seen_by': 'left', 'samples': [], 'hits': 1})
        if self.obj_map:
            dup = dict(self.obj_map[0])
            dup['center'] = np.asarray(self.obj_map[0]['center'], dtype=float) + \
                np.array([0.005, -0.004, 0.002])
            self.obj_map.append(dup)
        self.perc_objects_by_side['right'].append({
            'kind': 'box', 'center': np.array([1.30, 2.63, 0.78]),
            'up': np.array([0.0, 0.0, 1.0]), 'front': np.array([0.0, -1.0, 0.0]),
            'front_conf': 0.0, 'conf': 0.25, 'n_pts': 2, 'miss': 0, 'age': 1, 'top_z': 0.81})
        self.perc_raw_by_side = {'right': int(rng.integers(0, 5)), 'left': int(rng.integers(0, 5))}
        for s in SIDES:
            d = np.full((48, 64), 2.5, dtype=float)
            d[10:38, 8:56] = rng.uniform(0.45, 0.75, size=(28, 48))
            d[0:6, :] = 0.0
            self.last_depth_by_side[s] = d
        return np.zeros(1), {}

    def _perceive(self):
        self.perceive_calls += 1


def run_self_test(out_dir=''):
    """End-to-end test of matching / stats / report writing on synthetic data (no motrixsim)."""
    import tempfile
    out_dir = out_dir or tempfile.mkdtemp(prefix='perception_eval_selftest_')
    # --- unit tests on match_greedy
    gts = [{'name': 'a', 'kind': 'box', 'pos': np.array([0.0, 0.0, 0.0]), 'up_gt': np.array([0.0, 0.0, 1.0]),
            'front_gt': np.array([0.0, -1.0, 0.0]), 'top_gt': 0.05, 'half_h': 0.025},
           {'name': 'b', 'kind': 'bottle', 'pos': np.array([0.3, 0.0, 0.0]), 'up_gt': np.array([0.0, 0.0, 1.0]),
            'front_gt': np.array([0.0, -1.0, 0.0]), 'top_gt': 0.10, 'half_h': 0.05},
           {'name': 'c', 'kind': 'box', 'pos': np.array([0.0, 0.3, 0.0]), 'up_gt': np.array([0.0, 0.0, 1.0]),
            'front_gt': np.array([0.0, -1.0, 0.0]), 'top_gt': 0.05, 'half_h': 0.025}]
    preds = [{'kind': 'box', 'center': np.array([0.005, 0.0, 0.002])},      # matches a
             {'kind': 'bottle', 'center': np.array([0.3, 0.0, 0.0])},     # matches b
             {'kind': 'box', 'center': np.array([0.3, 0.0, 0.0])},        # wrong kind for b
             {'kind': 'bottle', 'center': np.array([0.0, 0.3, 0.0])}]     # wrong kind for c
    m, mg, fp = match_greedy(gts, preds)
    assert [gi for gi, _, _ in m] == [0, 1], m
    assert mg == [2], mg
    assert sorted(fp) == [2, 3], fp
    assert abs(m[0][2]['d3'] - math.sqrt(0.005 ** 2 + 0.002 ** 2)) < 1e-9
    # stacking: same xy different z must not match if |dz| > z_thr
    g2 = [{'name': 'x', 'kind': 'box', 'pos': np.array([0.0, 0.0, 0.0]), 'up_gt': None, 'front_gt': None,
           'top_gt': None, 'half_h': None}]
    p2 = [{'kind': 'box', 'center': np.array([0.0, 0.0, 0.05])}]
    m2, mg2, fp2 = match_greedy(g2, p2)
    assert not m2 and mg2 == [0] and fp2 == [0]
    # angle helpers
    assert abs(angle_deg([0, 0, 1], [0, 0, 1])) < 1e-6
    assert abs(angle_deg([0, 0, 1], [1, 0, 0]) - 90.0) < 1e-6
    assert abs(azimuth_err_deg([1, 0, 0], [1, 0, 0])) < 1e-6
    assert abs(azimuth_err_deg([0, 1, 0], [1, 0, 0]) - 90.0) < 1e-6
    assert abs(signed_azimuth_deg([0, 1, 0], [1, 0, 0]) - 90.0) < 1e-6
    assert abs(signed_azimuth_deg([1, 0, 0], [0, 1, 0]) + 90.0) < 1e-6
    # depth stats
    d = np.full((48, 64), 0.5)
    d[:10, :] = 0.0
    ds = depth_stats(d)
    assert ds['n_valid'] == 38 * 64 and abs(ds['valid_ratio'] - 38.0 / 48.0) < 1e-9
    # --- end-to-end through evaluate_episode + summarize + report
    env = _FakeEnv()
    rows, episodes = [], []
    for cur in (0, 1, 2):
        for k in range(3):
            seed = 70000 + cur * 100 + k
            ep_rows, ep_rec = evaluate_episode(env, seed, cur, settle_frames=1, depth_diag=False)
            _stamp_episode(ep_rows, ep_rec, len(episodes))
            rows.extend(ep_rows)
            episodes.append(ep_rec)
    assert env.perceive_calls == 9
    meta = {'tool': 'self-test', 'timestamp': 'selftest', 'run_cmd': ' '.join(sys.argv),
            'seed_base': 70000, 'curriculums': [0, 1, 2], 'episodes': 3,
            'perception_every': 5, 'settle_frames': 1, 'python': sys.version.split()[0],
            'numpy': np.__version__, 'motrixsim': '-', 'det_onnx': '(self-test)',
            'yolo_gpu': '-', 'match_xy_m': DEFAULT_MATCH_XY, 'match_z_m': DEFAULT_MATCH_Z,
            'match_3d_m': DEFAULT_MATCH_3D, 'depth_valid_below': DEPTH_INVALID_BELOW,
            'missing_fields': [], 'out_dir': out_dir}
    summary = summarize(rows, episodes, meta)
    meta['missing_fields'] = _missing_fields(env, rows)
    _write_outputs(out_dir, rows, episodes, summary, meta)
    # assertions on the aggregate
    ov = summary['overall']
    assert summary['counts']['episodes'] == 9
    assert ov['counts']['n_gt'] == 3 * (2 + 4 + 6)
    assert ov['counts']['n_matched'] > 0 and ov['counts']['n_fp'] >= 9
    assert 'by_curriculum_kind' in summary and '2/bottle' in summary['by_curriculum_kind']
    assert (summary['by_curriculum_kind']['0/box']['error']['dxy_mm'] or {}).get('n', 0) > 0
    assert summary['depth_near_gt']['n_objects_total'] == ov['counts']['n_gt']
    for fn in ('episodes.jsonl', 'summary.json', 'report.md'):
        assert os.path.isfile(os.path.join(out_dir, fn)), fn
        assert os.path.getsize(os.path.join(out_dir, fn)) > 0, fn
    with open(os.path.join(out_dir, 'episodes.jsonl'), encoding='utf-8') as f:
        n_lines = sum(1 for ln in f if ln.strip())
    assert n_lines == len(rows)
    with open(os.path.join(out_dir, 'report.md'), encoding='utf-8') as f:
        rep = f.read()
    for needed in ('## 1. 总览', '## 2. 按 curriculum × kind', '## 3. 朝向误差', '## 4. raycast 深度',
                   '## 5. 双相机融合一致性', '## 6. 失败样例', '## 7. 自动摘要'):
        assert needed in rep, needed
    print('[self-test] PASS  rows=%d episodes=%d  GT=%d matched=%d FP=%d' % (
        len(rows), len(episodes), ov['counts']['n_gt'], ov['counts']['n_matched'], ov['counts']['n_fp']))
    print('[self-test] outputs written to: %s' % out_dir)
    return 0


# ====================================================================== main
def build_arg_parser():
    ap = argparse.ArgumentParser(
        prog='eval_perception_accuracy.py',
        description='T-03 感知精度评估：raycast 深度+形状拟合 3D 定位误差 / 朝向 / 双腕融合一致性 vs env.gt。'
                    ' 使用 motrixsim venv python 运行；--self-test 可在任意 Python+numpy 下验证逻辑。')
    ap.add_argument('--episodes', type=int, default=8,
                    help='每个 curriculum 的局数（默认 8）')
    ap.add_argument('--curriculums', type=str, default='0,1,2',
                    help='逗号分隔的 curriculum 列表（默认 0,1,2）')
    ap.add_argument('--seed-base', type=int, default=70000,
                    help='基础种子（默认 70000；每局 seed = seed_base + curriculum*100 + 局序号）')
    ap.add_argument('--perception-every', type=int, default=5,
                    help='传给 ClutterEnv 的 perception_every（默认 5，仅影响 obj_map TTL/age 语义）')
    ap.add_argument('--settle-frames', type=int, default=2,
                    help='reset（内部已调用一次 _perceive）之后额外调用 env._perceive() 的帧数（默认 2；0=只用 reset 帧）')
    ap.add_argument('--out-dir', type=str, default='',
                    help='输出目录（默认 PROJ/logs/perception_eval_<timestamp>/，logs 不进 git）')
    ap.add_argument('--max-steps', type=int, default=1600,
                    help='传给 ClutterEnv 的 max_steps（评估不推进物理，仅构造参数）')
    ap.add_argument('--match-xy', type=float, default=DEFAULT_MATCH_XY,
                    help='GT 匹配水平阈值 m（默认 0.08）')
    ap.add_argument('--match-z', type=float, default=DEFAULT_MATCH_Z,
                    help='GT 匹配竖直阈值 m（默认 0.03）')
    ap.add_argument('--match-3d', type=float, default=DEFAULT_MATCH_3D,
                    help='GT 匹配 3D 距离阈值 m（默认 0.10）')
    ap.add_argument('--gpu-yolo', action='store_true',
                    help='启动 yolo venv 的 CUDA worker（train_clutter_rl.start_yolo_gpu），失败回退 CPU onnxruntime')
    ap.add_argument('--yolo-py', type=str, default='',
                    help='CUDA YOLO venv 的 python.exe（配合 --gpu-yolo；也读 YOLO_PY / YOLO_VENV）')
    ap.add_argument('--yolo-port', type=int, default=47811,
                    help='GPU worker TCP 端口（默认 47811）')
    ap.add_argument('--yolo-endpoint', type=str, default='',
                    help='直接指定 host:port（写入 YOLO_GPU_ENDPOINT；使用已启动的 worker）')
    ap.add_argument('--gui', action='store_true', help='带 GUI 渲染（默认 headless，无窗口）')
    ap.add_argument('--no-gui', action='store_true', help='显式关闭 GUI（默认即关闭）')
    ap.add_argument('--fresh-env', action='store_true',
                    help='每局重建并 close ClutterEnv（更慢但释放显存/内存；默认跨局复用）')
    ap.add_argument('--no-depth-diag', action='store_true',
                    help='跳过 GT 中心附近的 raycast 命中点诊断（默认开启）')
    ap.add_argument('--self-test', action='store_true',
                    help='用合成假数据验证匹配/统计/报告写出逻辑（不需要 motrixsim）')
    return ap


def main(argv=None):
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test(args.out_dir)
    return run_real(args)


if __name__ == '__main__':
    sys.exit(main())

