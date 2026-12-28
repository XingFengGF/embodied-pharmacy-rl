# -*- coding: utf-8 -*-
"""Phase B: interaction-trajectory recorder for the clutter grasping task (JEPA / world-model data).

Records successful and failed episodes from ClutterEnv as npz shards + an index.jsonl manifest:
  * dual wrist RGB-D downsampled frames (default 160x120, --img-size WxH)
  * actor-available proprio (34 dims) and full actor observation (254 dims, env.obs)
  * prev_action / action (14 dims), reward, done
  * per-step event labels (grasp/lift/orient/place/drop/disturb/crush/overforce/fell/contact)
  * evaluation-side GT (object poses / held / placed) stored in SEPARATE arrays: never model input

Policies: `expert` (ClutterExpert scripted expert) or `bc` (PPOAgent checkpoint saved by
train_clutter_rl.py / ppo_numpy.PPOAgent.save). Exploration noise can be added to the executed
action so that drop / disturb / crush / overforce events also appear in the data.

The recorder only READS existing ClutterEnv attributes (`last_rgb_by_side`, `last_depth_by_side`,
`tcp`, `Rtcp`, `grip_q`, `forces`, `tcp_vel`, `held_est`, `gt` via `_obj_pose`, `active`, `held`,
`placed`, `milestones`, `focus`, `F_safe`, `kind`, `obj_map`...). clutter_env.py is NOT modified.

Shard format (one npz per shard, all episodes concatenated along the time axis):
  ep_lens      int32  (n_ep,)          steps per episode, in order
  ep_meta      unicode (n_ep,)         JSON metadata per episode (seed/success/fail/return/...)
  obj_names    unicode (N_obj,)        object names indexing the gt_* arrays
  rgb_right/left   uint8   (T,H,W,3)   downsampled wrist RGB
  depth_right/left float16 (T,H,W)     downsampled wrist depth in meters, 0<d<=1.5, 1.5 = invalid
  proprio      float32 (T,34)          actor-available proprio, layout in index header
  obs          float32 (T,254)         full actor observation (env.obs, sensor-based only)
  prev_action  float32 (T,14)
  action       float32 (T,14)          action executed at step t (leads to step t+1)
  reward       float32 (T,)
  done         uint8   (T,)            env terminal flag after action t
  events       uint8   (T,K)           event labels caused by action t (K = len(event_names))
  frame_step   int32   (T,)            env.step index at which the wrist RGB-D was last captured
  gt_pos       float32 (T,N_obj,3)     EVAL-SIDE ONLY object world positions
  gt_rot       float32 (T,N_obj,3,3)   EVAL-SIDE ONLY object world rotations
  gt_active    uint8   (T,N_obj)       EVAL-SIDE ONLY object active-in-bin mask
  gt_held      uint8   (T,N_obj)       EVAL-SIDE ONLY object is being held (GT focus)
  gt_placed    uint8   (T,N_obj)       EVAL-SIDE ONLY object has been placed (GT)

Index (`index.jsonl`, one JSON object per line): header / shard / episode / footer records.

Reading API (numpy only): load_index(out_dir), iter_shards(out_dir), iter_episodes(out_dir).

Self-test (no motrixsim needed):
  python scripts/traj_recorder.py --self-test

Real collection (motrixsim venv python):
  & '<SIM_PY>' scripts/traj_recorder.py --policy expert --episodes 30 --noise 0.05 ^
      --out logs/jepa/traj_expert --img-size 160x120 --max-gb 20
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)

SCHEMA = 'traj_recorder/v1'
SCHEMA_VERSION = 1

SIDES = ('right', 'left')
ACT_DIM = 14
OBS_DIM_DEFAULT = 254          # ClutterEnv.OBS_DIM (100 + 2*6*8 + 2 + 2*28)
PROPRIO_DIM = 34
DEPTH_MAX = 1.5                # meters; matches env obs saturation (cell value / 0.6 clipped to 1.5)
DEPTH_INVALID = 1.5
IMG_W_DEFAULT, IMG_H_DEFAULT = 160, 120

# Actor-available proprio layout (mirrors the sensor-based fields of env._build_obs):
#   per arm: tcp base frame (3) + approach axis (3) + closing axis (3) + gripper q norm (1)
#            + finger contact forces / 15 clipped (2)   -> 12 per arm, 24 total
#   tcp velocity / 0.5 clipped (3 per arm) -> 6        (24..30)
#   contact flag per arm (force > 0.5 N) -> 2          (30..32)
#   lift flag per arm (held_est active & lifted) -> 2  (32..34)
PROPRIO_LAYOUT = (
    {'name': 'right.tcp_base', 'start': 0, 'stop': 3},
    {'name': 'right.approach_axis', 'start': 3, 'stop': 6},
    {'name': 'right.closing_axis', 'start': 6, 'stop': 9},
    {'name': 'right.grip_q', 'start': 9, 'stop': 10},
    {'name': 'right.forces', 'start': 10, 'stop': 12},
    {'name': 'left.tcp_base', 'start': 12, 'stop': 15},
    {'name': 'left.approach_axis', 'start': 15, 'stop': 18},
    {'name': 'left.closing_axis', 'start': 18, 'stop': 21},
    {'name': 'left.grip_q', 'start': 21, 'stop': 22},
    {'name': 'left.forces', 'start': 22, 'stop': 24},
    {'name': 'right.tcp_vel', 'start': 24, 'stop': 27},
    {'name': 'left.tcp_vel', 'start': 27, 'stop': 30},
    {'name': 'right.contact', 'start': 30, 'stop': 31},
    {'name': 'left.contact', 'start': 31, 'stop': 32},
    {'name': 'right.lift_flag', 'start': 32, 'stop': 33},
    {'name': 'left.lift_flag', 'start': 33, 'stop': 34},
)

# Event vocabulary (labels only; derived from env milestones / fail / forces).
EVENTS = ('grasp', 'lift', 'orient', 'place', 'drop', 'disturb', 'crush', 'overforce', 'fell', 'contact')

EP_KEYS = (
    'rgb_right', 'rgb_left', 'depth_right', 'depth_left',
    'proprio', 'obs', 'prev_action', 'action', 'reward', 'done', 'events', 'frame_step',
    'gt_pos', 'gt_rot', 'gt_active', 'gt_held', 'gt_placed',
)


# ---------------------------------------------------------------------- helpers
def parse_img_size(text):
    """'160x120' -> (img_h=120, img_w=160); a bare int W -> (round(W*3/4), W)."""
    t = str(text).strip().lower().replace(' ', '')
    if 'x' in t:
        w, h = t.split('x', 1)
        w, h = int(w), int(h)
    else:
        w = int(t)
        h = int(round(w * 3.0 / 4.0))
    if w <= 0 or h <= 0:
        raise ValueError('invalid --img-size %r' % (text,))
    return h, w


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _resize_rgb(rgb, img_h, img_w):
    """Nearest-neighbour downsample of an (H,W,3) uint8 wrist frame."""
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError('unexpected rgb shape %r' % (a.shape,))
    H, W = a.shape[:2]
    rows = np.minimum(((np.arange(img_h) + 0.5) * H / img_h).astype(np.int32), H - 1)
    cols = np.minimum(((np.arange(img_w) + 0.5) * W / img_w).astype(np.int32), W - 1)
    return np.ascontiguousarray(a[rows][:, cols, :3], dtype=np.uint8)


def _resize_depth(depth, img_h, img_w):
    """Cell-mean downsample of an (H,W) depth map (meters). Invalid (<=0 / nan) is ignored in
    the mean; all-invalid cells become DEPTH_INVALID. Result float16 clipped to [0, 1.5]."""
    d = np.asarray(depth, dtype=np.float32)
    if d.ndim > 2:
        d = d[..., 0]
    H, W = d.shape[:2]
    by = int(math.ceil(H / float(img_h)))
    bx = int(math.ceil(W / float(img_w)))
    Hp, Wp = by * img_h, bx * img_w
    if (Hp, Wp) != (H, W):
        pad = np.zeros((Hp, Wp), dtype=np.float32)
        pad[:H, :W] = d
        d = pad
    d = d.reshape(img_h, by, img_w, bx)
    valid = np.isfinite(d) & (d > 0.0)
    dd = np.where(valid, np.clip(d, 0.0, DEPTH_MAX), 0.0)
    cnt = valid.sum(axis=(1, 3)).astype(np.float32)
    s = dd.sum(axis=(1, 3))
    out = np.where(cnt > 0, s / np.maximum(cnt, 1.0), DEPTH_INVALID)
    return np.clip(out, 0.0, DEPTH_INVALID).astype(np.float16)


def proprio_from_env(env):
    """Actor-available proprio vector (PROPRIO_DIM=34) computed from a ClutterEnv."""
    v = []
    for s in SIDES:
        R = env.Rtcp[s]
        a_w = R @ env.ik.arm[s]['B_l'][:, 0]
        c_w = R @ env.ik.arm[s]['B_l'][:, 1]
        v.extend(np.asarray(env._base_frame(env.tcp[s]), dtype=float).reshape(3))
        v.extend(np.asarray(a_w, dtype=float).reshape(3))
        v.extend(np.asarray(c_w, dtype=float).reshape(3))
        gmax = float(env.grip_q[s])
        # env obs divides by GRIPPER_CMD_MAX (1.703); keep the same normalization without importing
        v.append(gmax / 1.703)
        v.extend(np.clip(np.asarray(env.forces[s], dtype=float) / 15.0, 0.0, 1.5).reshape(2))
    for s in SIDES:
        v.extend(np.clip(np.asarray(env.tcp_vel[s], dtype=float) / 0.5, -2.0, 2.0).reshape(3))
    for s in SIDES:
        v.append(1.0 if float(np.max(env.forces[s])) > 0.5 else 0.0)
    for s in SIDES:
        he = env.held_est[s]
        v.append(1.0 if (he.get('active') and he.get('lifted')) else 0.0)
    arr = np.asarray(v, dtype=np.float32)
    assert arr.shape == (PROPRIO_DIM,), 'proprio dim mismatch %r' % (arr.shape,)
    return arr


def derive_events(env, prev_milestones, info, event_names=EVENTS):
    """Per-step event labels caused by the step that just ran (uint8 vector, len(event_names)).

    grasp/lift/orient/place/drop/disturb: newly added env milestones (info['milestones'] delta)
    crush/fell: terminal fail reason (info['fail'])
    overforce: any arm whose max finger force exceeds the safe force of its focus object
    contact: any arm with max finger force > 0.5 N
    """
    idx = {n: i for i, n in enumerate(event_names)}
    ev = np.zeros(len(event_names), dtype=np.uint8)

    def mark(name):
        if name in idx:
            ev[idx[name]] = 1

    ms = set(info.get('milestones') or ())
    new = ms - set(prev_milestones or ())
    for name in ('grasp', 'lift', 'orient', 'place', 'drop', 'disturb'):
        if name in new:
            mark(name)
    fail = info.get('fail')
    if fail == 'crush':
        mark('crush')
    elif fail == 'fell':
        mark('fell')
    try:
        for s in SIDES:
            fn = env.focus.get(s)
            f_safe = float(env.F_safe[env.kind[fn]]) if fn is not None else float(env.F_safe['box'])
            fmax = float(np.max(env.forces[s]))
            if fmax > f_safe:
                mark('overforce')
            if fmax > 0.5:
                mark('contact')
    except Exception:
        pass
    return ev


def gt_from_env(env, obj_names):
    """Evaluation-side GT snapshot (never used as model input)."""
    n = len(obj_names)
    pos = np.zeros((n, 3), dtype=np.float32)
    rot = np.zeros((n, 3, 3), dtype=np.float32)
    active = np.zeros(n, dtype=np.uint8)
    held = np.zeros(n, dtype=np.uint8)
    placed = np.zeros(n, dtype=np.uint8)
    active_set = set(env.active)
    for j, name in enumerate(obj_names):
        try:
            p, R = env._obj_pose(name)
            pos[j] = np.asarray(p, dtype=np.float32).reshape(3)
            rot[j] = np.asarray(R, dtype=np.float32).reshape(3, 3)
        except Exception:
            pass
        active[j] = 1 if name in active_set else 0
        held[j] = 1 if name in env.held else 0
        placed[j] = 1 if name in env.placed else 0
    return pos, rot, active, held, placed


def grab_frames(env, img_h, img_w):
    """Downsampled wrist RGB-D from the env's last captured frames (last_rgb/depth_by_side)."""
    out = {}
    for s in SIDES:
        rgb = env.last_rgb_by_side.get(s) if hasattr(env, 'last_rgb_by_side') else None
        dep = env.last_depth_by_side.get(s) if hasattr(env, 'last_depth_by_side') else None
        if rgb is None:
            rgb = np.zeros((img_h * 4, img_w * 4, 3), dtype=np.uint8)
        if dep is None:
            dep = np.zeros(np.asarray(rgb).shape[:2], dtype=np.float32)
        out['rgb_' + s] = _resize_rgb(rgb, img_h, img_w)
        out['depth_' + s] = _resize_depth(dep, img_h, img_w)
    return out


# ---------------------------------------------------------------------- synthetic data
def make_synthetic_episode(rng, steps=24, img_h=24, img_w=32, obj_names=('obj0', 'obj1'),
                           event_names=EVENTS, obs_dim=OBS_DIM_DEFAULT, act_dim=ACT_DIM,
                           structured=False, meta_overrides=None):
    """Build one synthetic episode dict (arrays + meta) in the exact recorder schema.

    structured=True: a hidden 6-dim state drives RGB/depth/proprio/GT and is updated by the
    action, and events are deterministic functions of (hidden state, action). Used by the
    Phase C self-test so that dynamics/training is meaningful without motusim."""
    n_obj = len(obj_names)
    K = len(event_names)
    eidx = {n: i for i, n in enumerate(event_names)}
    act = rng.uniform(-1.0, 1.0, size=(steps, act_dim)).astype(np.float32)
    events = np.zeros((steps, K), dtype=np.uint8)
    rgb_r = np.zeros((steps, img_h, img_w, 3), dtype=np.uint8)
    rgb_l = np.zeros((steps, img_h, img_w, 3), dtype=np.uint8)
    dep_r = np.zeros((steps, img_h, img_w), dtype=np.float16)
    dep_l = np.zeros((steps, img_h, img_w), dtype=np.float16)
    prop = np.zeros((steps, PROPRIO_DIM), dtype=np.float32)
    obs = np.zeros((steps, obs_dim), dtype=np.float32)
    gt_pos = np.zeros((steps, n_obj, 3), dtype=np.float32)
    gt_rot = np.zeros((steps, n_obj, 3, 3), dtype=np.float32)
    gt_rot[:] = np.eye(3, dtype=np.float32)
    gt_active = np.ones((steps, n_obj), dtype=np.uint8)
    gt_held = np.zeros((steps, n_obj), dtype=np.uint8)
    gt_placed = np.zeros((steps, n_obj), dtype=np.uint8)

    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, img_h, dtype=np.float32),
                         np.linspace(0.0, 1.0, img_w, dtype=np.float32), indexing='ij')
    h = rng.uniform(-1.0, 1.0, size=6).astype(np.float32) if structured else None
    # fixed observation maps for the structured variant so dynamics are shared across episodes
    drng = np.random.default_rng(20261228)
    Hmap = drng.normal(0.0, 1.0, size=(6, 34)).astype(np.float32) if structured else None
    Gmap = drng.normal(0.0, 0.2, size=(6, max(1, n_obj * 3))).astype(np.float32) if structured else None

    for t in range(steps):
        a = act[t]
        if structured:
            # events caused by (h, a)
            g = a[6]
            gl = a[13]
            if g > 0.5 and h[0] > 0.0 and 'grasp' in eidx:
                events[t, eidx['grasp']] = 1
            if g < -0.5 and h[1] > 0.0 and 'drop' in eidx:
                events[t, eidx['drop']] = 1
            if abs(g) > 0.9 and h[2] > 0.2 and 'crush' in eidx:
                events[t, eidx['crush']] = 1
            if (g > 0.5 or gl > 0.5) and 'contact' in eidx:
                events[t, eidx['contact']] = 1
            if g > 0.7 and h[3] > 0.0 and 'lift' in eidx:
                events[t, eidx['lift']] = 1
            # images/depth encode h (uniform offset survives spatial pooling; gradient adds spatial cue)
            r = np.clip(0.5 + 0.12 * h[0] + 0.15 * h[3] * (xx - 0.5), 0.0, 1.0)
            gch = np.clip(0.5 + 0.12 * h[1] + 0.15 * h[2] * (yy - 0.5), 0.0, 1.0)
            b = np.full((img_h, img_w), float(np.clip(0.5 + 0.12 * h[4], 0.0, 1.0)), dtype=np.float32)
            rgb_r[t] = np.stack([r, gch, b], axis=-1) * 255.0 + rng.normal(0, 3, (img_h, img_w, 3))
            r2 = np.clip(0.5 + 0.12 * h[2] + 0.15 * h[0] * (xx - 0.5), 0.0, 1.0)
            rgb_l[t] = np.stack([r2, gch[::-1], b], axis=-1) * 255.0 + rng.normal(0, 3, (img_h, img_w, 3))
            rgb_r[t] = np.clip(rgb_r[t], 0, 255).astype(np.uint8)
            rgb_l[t] = np.clip(rgb_l[t], 0, 255).astype(np.uint8)
            d0 = np.clip(0.75 + 0.25 * h[1] + 0.2 * h[5] * (yy - 0.5), 0.05, 1.45)
            d1 = np.clip(0.75 + 0.25 * h[4] + 0.2 * h[0] * (xx - 0.5), 0.05, 1.45)
            dep_r[t] = (d0 + rng.normal(0, 0.01, d0.shape)).astype(np.float16)
            dep_l[t] = (d1 + rng.normal(0, 0.01, d1.shape)).astype(np.float16)
            prop[t] = h @ Hmap + rng.normal(0, 0.02, PROPRIO_DIM).astype(np.float32)
            gp = (h @ Gmap).reshape(n_obj, 3)
            gt_pos[t] = gp + rng.normal(0, 0.005, (n_obj, 3)).astype(np.float32)
            gt_held[t, 0] = 1 if (g > 0.5) else 0
            # next hidden state driven by the action
            h = 0.85 * h + 0.45 * a[:6].astype(np.float32)
            h = np.clip(h, -2.0, 2.0)
        else:
            rgb_r[t] = rng.integers(40, 220, size=(img_h, img_w, 3), dtype=np.uint8)
            rgb_l[t] = rng.integers(40, 220, size=(img_h, img_w, 3), dtype=np.uint8)
            dep_r[t] = rng.uniform(0.1, 1.4, size=(img_h, img_w)).astype(np.float16)
            dep_l[t] = rng.uniform(0.1, 1.4, size=(img_h, img_w)).astype(np.float16)
            prop[t] = rng.normal(0.0, 1.0, PROPRIO_DIM).astype(np.float32)
            gt_pos[t] = rng.uniform(0.8, 1.6, size=(n_obj, 3)).astype(np.float32)
            for j in range(K):
                if rng.random() < 0.05 / (j + 1.0):
                    events[t, j] = 1
        obs[t] = rng.normal(0.0, 1.0, obs_dim).astype(np.float32)

    done = np.zeros(steps, dtype=np.uint8)
    done[-1] = 1
    reward = rng.normal(0.0, 0.1, size=steps).astype(np.float32)
    frame_step = np.arange(steps, dtype=np.int32)
    prev_action = np.concatenate([np.zeros((1, act_dim), dtype=np.float32), act[:-1]], axis=0)
    meta = {
        'seed': int(rng.integers(0, 100000)),
        'curriculum': 0,
        'policy': 'synthetic',
        'success': bool(rng.random() < 0.6),
        'fail': 'timeout' if rng.random() < 0.3 else None,
        'steps': int(steps),
        'return': float(reward.sum()),
        'phi': float(rng.uniform(0, 1)),
        'milestones': sorted({event_names[j] for j in range(K) if events[:, j].any()}),
        'placed': [],
        'truncated': False,
    }
    if meta_overrides:
        meta.update(meta_overrides)
    return {
        'rgb_right': rgb_r, 'rgb_left': rgb_l, 'depth_right': dep_r, 'depth_left': dep_l,
        'proprio': prop, 'obs': obs, 'prev_action': prev_action.astype(np.float32),
        'action': act, 'reward': reward, 'done': done, 'events': events,
        'frame_step': frame_step, 'gt_pos': gt_pos, 'gt_rot': gt_rot,
        'gt_active': gt_active, 'gt_held': gt_held, 'gt_placed': gt_placed,
        'meta': meta,
    }


# ---------------------------------------------------------------------- shard writer
class ShardWriter:
    """Writes npz shards + index.jsonl into out_dir and enforces a total-size budget."""

    def __init__(self, out_dir, img_h, img_w, event_names=EVENTS, proprio_layout=PROPRIO_LAYOUT,
                 act_dim=ACT_DIM, obs_dim=OBS_DIM_DEFAULT, obj_names=(), shard_episodes=5,
                 shard_steps=3000, max_gb=20.0, compress=False):
        self.out_dir = os.path.abspath(out_dir)
        os.makedirs(self.out_dir, exist_ok=True)
        self.index_path = os.path.join(self.out_dir, 'index.jsonl')
        if os.path.exists(self.index_path) and os.path.getsize(self.index_path) > 0:
            raise RuntimeError('output dir already has a non-empty index.jsonl: %s '
                               '(choose a new --out)' % self.out_dir)
        self.img_h, self.img_w = int(img_h), int(img_w)
        self.event_names = list(event_names)
        self.proprio_layout = [dict(e) for e in proprio_layout]
        self.act_dim = int(act_dim)
        self.obs_dim = int(obs_dim)
        self.obj_names = [str(n) for n in obj_names]
        self.shard_episodes = max(1, int(shard_episodes))
        self.shard_steps = max(1, int(shard_steps))
        self.max_bytes = float(max_gb) * (1024.0 ** 3) if max_gb and max_gb > 0 else float('inf')
        self.compress = bool(compress)
        self.buffer = []
        self.buffer_steps = 0
        self.n_shards = 0
        self.n_episodes = 0
        self.n_steps = 0
        self.total_bytes = 0
        self._index = open(self.index_path, 'w', encoding='utf-8')
        self._write_line({
            'kind': 'header', 'schema': SCHEMA, 'version': SCHEMA_VERSION,
            'created': time.strftime('%Y-%m-%d %H:%M:%S'),
            'img_h': self.img_h, 'img_w': self.img_w, 'act_dim': self.act_dim,
            'obs_dim': self.obs_dim, 'proprio_dim': PROPRIO_DIM,
            'proprio_layout': self.proprio_layout, 'event_names': self.event_names,
            'obj_names': self.obj_names, 'depth_max': DEPTH_MAX, 'depth_invalid': DEPTH_INVALID,
            'frame_note': 'frame_step = env.step index at which the wrist RGB-D was last captured',
            'gt_note': 'gt_* arrays are evaluation-side only and must never be used as model input',
        })

    def _write_line(self, rec):
        self._index.write(json.dumps(_jsonable(rec), ensure_ascii=False) + '\n')
        self._index.flush()

    def buffered_bytes(self):
        """Rough size in bytes of the not-yet-flushed episodes (frames dominate)."""
        est = 0
        for e in self.buffer:
            T = int(e['action'].shape[0])
            est += T * (self.img_h * self.img_w * (2 * 3 + 2 * 2) + self.obs_dim * 4 + 256)
        return est

    def used_bytes(self):
        return self.total_bytes + self.buffered_bytes()

    def over_budget(self):
        return self.used_bytes() >= self.max_bytes

    def add_episode(self, ep):
        # normalize / validate shapes and dtypes
        T = int(ep['action'].shape[0])
        if T <= 0:
            raise ValueError('empty episode')
        for k in EP_KEYS:
            if k not in ep:
                raise ValueError('episode missing key %r' % (k,))
            if ep[k].shape[0] != T:
                raise ValueError('episode key %r has %d rows, expected %d' % (k, ep[k].shape[0], T))
        meta = dict(ep.get('meta') or {})
        meta.setdefault('steps', T)
        ep = dict(ep)
        ep['meta'] = meta
        self.buffer.append(ep)
        self.buffer_steps += T
        if len(self.buffer) >= self.shard_episodes or self.buffer_steps >= self.shard_steps:
            self.flush_shard()

    def flush_shard(self):
        if not self.buffer:
            return None
        eps = self.buffer
        fname = 'shard_%04d.npz' % self.n_shards
        path = os.path.join(self.out_dir, fname)
        data = {}
        for k in EP_KEYS:
            data[k] = np.concatenate([np.asarray(e[k]) for e in eps], axis=0)
        lens = np.asarray([int(e['action'].shape[0]) for e in eps], dtype=np.int32)
        data['ep_lens'] = lens
        data['ep_meta'] = np.asarray([json.dumps(_jsonable(e['meta']), ensure_ascii=False) for e in eps])
        data['obj_names'] = np.asarray(self.obj_names)
        if self.compress:
            np.savez_compressed(path, **data)
        else:
            np.savez(path, **data)
        nbytes = int(os.path.getsize(path))
        shard_index = self.n_shards
        shard_line = {
            'kind': 'shard', 'file': fname, 'shard_index': shard_index,
            'episodes': len(eps), 'steps': int(lens.sum()), 'bytes': nbytes,
        }
        self._write_line(shard_line)
        for i, e in enumerate(eps):
            rec = dict(e['meta'])
            rec.update({'kind': 'episode', 'shard': fname, 'shard_index': shard_index,
                        'ep_in_shard': i, 'global_ep': self.n_episodes + i,
                        'n_objects': len(self.obj_names)})
            self._write_line(rec)
        self.n_shards += 1
        self.n_episodes += len(eps)
        self.n_steps += int(lens.sum())
        self.total_bytes += nbytes
        self.buffer = []
        self.buffer_steps = 0
        return shard_line

    def close(self):
        last = self.flush_shard()
        if self._index is not None and not self._index.closed:
            self._write_line({'kind': 'footer', 'shards': self.n_shards, 'episodes': self.n_episodes,
                              'steps': self.n_steps, 'bytes': self.total_bytes})
            self._index.close()
        return {'shards': self.n_shards, 'episodes': self.n_episodes, 'steps': self.n_steps,
                'bytes': self.total_bytes, 'last_shard': last}


# ---------------------------------------------------------------------- reader API (numpy only)
def _index_path(out_dir_or_index):
    if os.path.isdir(out_dir_or_index):
        return os.path.join(out_dir_or_index, 'index.jsonl')
    return out_dir_or_index


def load_index(out_dir_or_index):
    """Parse index.jsonl -> {'header', 'episodes', 'shards', 'footer', 'dir'}."""
    path = _index_path(out_dir_or_index)
    if not os.path.isfile(path):
        raise FileNotFoundError('index.jsonl not found: %s' % path)
    header = None
    episodes, shards, footer = [], [], None
    with open(path, 'r', encoding='utf-8') as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            rec = json.loads(ln)
            kind = rec.get('kind')
            if kind == 'header':
                header = rec
            elif kind == 'episode':
                episodes.append(rec)
            elif kind == 'shard':
                shards.append(rec)
            elif kind == 'footer':
                footer = rec
    if header is None:
        raise ValueError('index has no header line: %s' % path)
    return {'header': header, 'episodes': episodes, 'shards': shards, 'footer': footer,
            'dir': os.path.dirname(path)}


def iter_shards(out_dir_or_index, only_files=None):
    """Yield (shard_info, data) per shard. `data` holds the concatenated arrays plus
    ep_lens (int32), ep_meta (list of dicts), obj_names (list of str)."""
    idx = load_index(out_dir_or_index)
    base = idx['dir']
    wanted = set(only_files) if only_files else None
    info_by_file = {s['file']: s for s in idx['shards']}
    for sinfo in idx['shards']:
        fname = sinfo['file']
        if wanted is not None and fname not in wanted:
            continue
        p = os.path.join(base, fname)
        if not os.path.isfile(p):
            raise FileNotFoundError('shard missing: %s' % p)
        with np.load(p, allow_pickle=False) as z:
            data = {k: np.asarray(z[k]) for k in z.files}
        data['ep_meta'] = [json.loads(str(x)) for x in data.get('ep_meta', [])]
        data['obj_names'] = [str(x) for x in data.get('obj_names', [])]
        yield info_by_file.get(fname, dict(sinfo)), data


def iter_episodes(out_dir_or_index, only_success=None, max_episodes=0):
    """Yield per-episode dicts {'meta', 'obj_names', <EP_KEYS arrays>} (slices of each shard)."""
    idx = load_index(out_dir_or_index)
    ep_by_shard = {}
    for rec in idx['episodes']:
        ep_by_shard.setdefault(rec['shard'], []).append(rec)
    count = 0
    for sinfo, sd in iter_shards(idx['dir']):
        lens = np.asarray(sd['ep_lens'], dtype=np.int64)
        offs = np.concatenate([[0], np.cumsum(lens)])
        recs = sorted(ep_by_shard.get(sinfo['file'], []), key=lambda r: int(r['ep_in_shard']))
        for rec in recs:
            i = int(rec['ep_in_shard'])
            if i < 0 or i >= len(lens):
                continue
            if only_success is not None and bool(rec.get('success')) != bool(only_success):
                continue
            ep = {}
            for k in EP_KEYS:
                if k in sd:
                    ep[k] = sd[k][int(offs[i]):int(offs[i + 1])]
            ep['meta'] = dict(rec)
            ep['obj_names'] = list(sd.get('obj_names', []))
            yield ep
            count += 1
            if max_episodes and count >= max_episodes:
                return


# ---------------------------------------------------------------------- real collection
def _collect_real_episode(env, expert, agent, mode, seed, curriculum, args, rng,
                          img_h, img_w, event_names, obj_names):
    """One ClutterEnv episode recorded step by step (s_t is stored before action a_t)."""
    obs, info = env.reset(seed=seed, curriculum=curriculum)
    if expert is not None and hasattr(expert, 'reset'):
        expert.reset()
    prev_ms = set()
    buf = {k: [] for k in EP_KEYS}
    total_r = 0.0
    act_dim = int(args.act_dim)
    while not env.done and len(buf['action']) < int(args.max_steps):
        frames = grab_frames(env, img_h, img_w)
        buf['rgb_right'].append(frames['rgb_right'])
        buf['rgb_left'].append(frames['rgb_left'])
        buf['depth_right'].append(frames['depth_right'])
        buf['depth_left'].append(frames['depth_left'])
        buf['proprio'].append(proprio_from_env(env))
        buf['obs'].append(np.asarray(env.obs, dtype=np.float32).copy())
        buf['prev_action'].append(np.asarray(env.prev_action, dtype=np.float32).copy())
        buf['frame_step'].append(int(getattr(env, 'last_perc_step', 0)))
        gpos, grot, gact, gheld, gplaced = gt_from_env(env, obj_names)
        buf['gt_pos'].append(gpos)
        buf['gt_rot'].append(grot)
        buf['gt_active'].append(gact)
        buf['gt_held'].append(gheld)
        buf['gt_placed'].append(gplaced)

        if mode == 'expert':
            a_raw = expert.act(env)
        else:
            a_raw, _, _ = agent.act(obs, deterministic=bool(args.deterministic), rng=rng,
                                    critic_obs=env.critic_obs)
        a_exec = np.asarray(a_raw, dtype=float).reshape(act_dim)
        if args.noise > 0.0:
            a_exec = a_exec + rng.normal(0.0, float(args.noise), act_dim)
        a_exec = np.clip(a_exec, -1.0, 1.0)

        obs, r, done, info = env.step(a_exec)
        ev = derive_events(env, prev_ms, info, event_names)
        prev_ms = set(info.get('milestones') or ())
        buf['action'].append(a_exec.astype(np.float32))
        buf['reward'].append(float(r))
        buf['done'].append(1 if done else 0)
        buf['events'].append(ev)
        total_r += float(r)
        # expert sequence finished: cut a failure short, let a placement finish its hold
        if mode == 'expert' and expert.phase == 'done' and (expert.failed or expert.t_phase > 25):
            break

    if not buf['action']:
        raise RuntimeError('episode recorded zero steps (seed=%s)' % (seed,))
    ep = {}
    for k in EP_KEYS:
        arr = buf[k]
        if k == 'events':
            ep[k] = np.stack(arr).astype(np.uint8)
        else:
            ep[k] = np.stack(arr)
    ep['action'] = ep['action'].astype(np.float32)
    ep['prev_action'] = ep['prev_action'].astype(np.float32)
    ep['proprio'] = ep['proprio'].astype(np.float32)
    ep['reward'] = ep['reward'].astype(np.float32)
    ep['done'] = ep['done'].astype(np.uint8)
    ep['frame_step'] = ep['frame_step'].astype(np.int32)
    steps = int(ep['action'].shape[0])
    truncated = not bool(env.done)
    ev_names = [event_names[j] for j in range(len(event_names)) if ep['events'][:, j].any()]
    meta = {
        'seed': int(seed), 'curriculum': int(curriculum), 'policy': str(args.policy),
        'noise': float(args.noise),
        'success': bool(info.get('success')), 'fail': info.get('fail'),
        'steps': steps, 'return': round(float(total_r), 4),
        'phi': round(float(info.get('phi', 0.0) or 0.0), 4),
        'milestones': list(info.get('milestones') or []),
        'placed': list(info.get('placed') or []),
        'truncated': bool(truncated),
        'events_present': ev_names,
    }
    ep['meta'] = meta
    return ep


def _load_bc_controller(ckpt, act_dim):
    """Load a PPOAgent checkpoint (numpy PPO). Imports lazily so --self-test needs no env."""
    from ppo_numpy import PPOAgent
    z = np.load(ckpt)
    if 'a_W0' not in z.files:
        raise ValueError('checkpoint %s has no a_W0 (not a PPOAgent/B C checkpoint)' % ckpt)
    hidden = int(z['a_W0'].shape[1])
    obs_dim = int(z['a_W0'].shape[0])
    cobs_dim = int(z['c_W0'].shape[0]) if 'c_W0' in z.files else obs_dim
    n_layers = sum(1 for k in z.files if k.startswith('a_W'))
    agent = PPOAgent(obs_dim, act_dim, hidden=hidden, critic_obs_dim=cobs_dim)
    agent.load(ckpt)
    return agent, hidden, obs_dim, cobs_dim, n_layers


def record_real(args):
    from datetime import datetime
    import clutter_env as CE
    from clutter_expert import ClutterExpert

    img_h, img_w = parse_img_size(args.img_size)
    out_dir = args.out or os.path.join(PROJ, 'logs', 'jepa', 'traj_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    courses = [int(x) for x in str(args.curriculum).split(',') if str(x).strip() != '']
    if not courses:
        courses = [2]
    if args.policy == 'bc' and not args.ckpt:
        raise SystemExit('--policy bc requires --ckpt <checkpoint.npz>')
    if args.policy not in ('expert', 'bc'):
        raise SystemExit('--policy must be expert or bc')

    gpu_worker = None
    env = None
    try:
        if not args.no_gpu_yolo:
            try:
                import train_clutter_rl as TCR
                gpu_worker = TCR.start_yolo_gpu(
                    os.path.join(PROJ, 'models', 'yolo', 'med4_det.torchscript'),
                    args.yolo_port, args.yolo_py or None)
            except Exception as exc:
                print('[recorder] GPU YOLO worker not started (%r); using whatever perception '
                      'is configured' % (exc,), flush=True)
        env = CE.ClutterEnv(seed=args.seed, curriculum=courses[0], use_perception=True,
                            perception_every=args.perception_every, max_steps=args.max_steps)
        obj_names = [o['name'] for o in env.objs]
        writer = ShardWriter(
            out_dir, img_h=img_h, img_w=img_w, event_names=EVENTS, proprio_layout=PROPRIO_LAYOUT,
            act_dim=CE.ACT_DIM, obs_dim=CE.OBS_DIM, obj_names=obj_names,
            shard_episodes=args.shard_episodes, shard_steps=args.shard_steps,
            max_gb=args.max_gb, compress=args.compress)
        print('[recorder] out=%s  img=%dx%d (WxH)  policy=%s  shard_episodes=%d  max_gb=%.2f' % (
            out_dir, img_w, img_h, args.policy, args.shard_episodes, args.max_gb), flush=True)

        expert = None
        agent = None
        if args.policy == 'expert':
            expert = ClutterExpert(env)
        else:
            agent, hidden, obs_dim, cobs_dim, n_layers = _load_bc_controller(args.ckpt, CE.ACT_DIM)
            print('[recorder] loaded BC ckpt %s  hidden=%d obs_dim=%d critic_dim=%d layers=%d' % (
                args.ckpt, hidden, obs_dim, cobs_dim, n_layers), flush=True)
            if obs_dim != CE.OBS_DIM:
                print('[recorder] WARNING ckpt obs_dim=%d != env OBS_DIM=%d' % (obs_dim, CE.OBS_DIM),
                      flush=True)

        rng = np.random.default_rng(int(args.seed) + 4242)
        max_ep_eff = int(args.max_episodes) if args.max_episodes > 0 else max(int(args.episodes),
                                                                              int(args.episodes) * 3)
        i = 0
        n_ok = 0
        n_fail = 0
        t0 = time.time()
        while i < max_ep_eff and (i < int(args.episodes) or n_ok < int(args.min_success)):
            if writer.over_budget():
                print('[recorder] size budget reached (%.2f GB used of %.2f GB): stop' % (
                    writer.used_bytes() / (1024.0 ** 3), args.max_gb), flush=True)
                break
            seed = int(args.seed) + i
            cur = courses[i % len(courses)]
            ep = _collect_real_episode(env, expert, agent, args.policy, seed, cur, args, rng,
                                       img_h, img_w, EVENTS, obj_names)
            m = ep['meta']
            writer.add_episode(ep)
            i += 1
            n_ok += int(bool(m['success']))
            n_fail += int(not bool(m['success']))
            ev_counts = {EVENTS[j]: int(ep['events'][:, j].sum())
                         for j in range(len(EVENTS)) if ep['events'][:, j].any()}
            print('[ep %2d seed=%d cu=%d] %s steps=%d ret=%.1f phi=%.2f fail=%s events=%s' % (
                i, seed, cur, 'SUCCESS' if m['success'] else 'fail', m['steps'], m['return'],
                m['phi'], m['fail'], ev_counts), flush=True)
            if args.stop_on_fail and not m['success']:
                print('[recorder] --stop-on-fail: stopping', flush=True)
                break
        summary = writer.close()
        print('[recorder] done: episodes=%d success=%d fail=%d steps=%d shards=%d bytes=%.1f MB '
              'elapsed=%.1fs out=%s' % (
                  summary['episodes'], n_ok, n_fail, summary['steps'], summary['shards'],
                  summary['bytes'] / (1024.0 ** 2), time.time() - t0, out_dir), flush=True)
        return summary
    finally:
        try:
            if env is not None:
                env.close()
        except Exception:
            pass
        try:
            if gpu_worker is not None:
                gpu_worker.kill()
        except Exception:
            pass


# ---------------------------------------------------------------------- synthetic dataset + self-test
def write_synthetic_dataset(out_dir, n_episodes=6, steps=24, img_h=24, img_w=32, seed=0,
                            structured=False, shard_episodes=2, shard_steps=100000,
                            obj_names=('obj0', 'obj1'), event_names=EVENTS, max_gb=20.0):
    rng = np.random.default_rng(int(seed))
    writer = ShardWriter(out_dir, img_h=img_h, img_w=img_w, event_names=event_names,
                         proprio_layout=PROPRIO_LAYOUT, act_dim=ACT_DIM, obs_dim=OBS_DIM_DEFAULT,
                         obj_names=obj_names, shard_episodes=shard_episodes,
                         shard_steps=shard_steps, max_gb=max_gb)
    for k in range(int(n_episodes)):
        ep = make_synthetic_episode(rng, steps=steps, img_h=img_h, img_w=img_w,
                                    obj_names=obj_names, event_names=event_names,
                                    structured=structured,
                                    meta_overrides={'seed': int(seed) * 1000 + k})
        writer.add_episode(ep)
        if writer.over_budget():
            writer.close()
            return out_dir
    writer.close()
    return out_dir


def _self_test():
    tmp = tempfile.mkdtemp(prefix='traj_recorder_selftest_')
    try:
        out = os.path.join(tmp, 'traj')
        write_synthetic_dataset(out, n_episodes=5, steps=12, img_h=20, img_w=28, seed=1,
                                shard_episodes=2)
        idx = load_index(out)
        hdr = idx['header']
        assert hdr['schema'] == SCHEMA and hdr['version'] == SCHEMA_VERSION
        assert hdr['event_names'] == list(EVENTS)
        assert hdr['proprio_dim'] == PROPRIO_DIM
        assert len(idx['episodes']) == 5 and len(idx['shards']) == 3, (len(idx['episodes']), len(idx['shards']))
        assert idx['footer']['episodes'] == 5
        total_steps = 0
        n_eps = 0
        for sinfo, sd in iter_shards(out):
            lens = sd['ep_lens']
            assert int(lens.sum()) == sd['action'].shape[0] == sd['proprio'].shape[0]
            assert sd['rgb_right'].shape[1:] == (20, 28, 3) and sd['rgb_right'].dtype == np.uint8
            assert sd['depth_left'].shape[1:] == (20, 28) and sd['depth_left'].dtype == np.float16
            assert sd['proprio'].shape[1] == PROPRIO_DIM
            assert sd['obs'].shape[1] == OBS_DIM_DEFAULT
            assert sd['action'].shape[1] == ACT_DIM
            assert sd['events'].shape[1] == len(EVENTS) and sd['events'].dtype == np.uint8
            assert sd['gt_pos'].shape[1:] == (2, 3) and sd['gt_rot'].shape[1:] == (2, 3, 3)
            assert len(sd['ep_meta']) == len(lens)
            assert sum(int(x) for x in lens) == sinfo['steps']
            total_steps += int(lens.sum())
            n_eps += len(lens)
        assert n_eps == 5 and total_steps == 60
        eps = list(iter_episodes(out))
        assert len(eps) == 5 and eps[0]['action'].shape[0] == 12
        assert 'success' in eps[0]['meta']
        ok_only = list(iter_episodes(out, only_success=True))
        assert all(bool(e['meta']['success']) for e in ok_only)
        # structured variant produces at least the grasp event
        out2 = os.path.join(tmp, 'traj_struct')
        write_synthetic_dataset(out2, n_episodes=2, steps=16, img_h=16, img_w=20, seed=3,
                                structured=True, shard_episodes=2)
        ev_total = np.sum([e['events'].sum(axis=0) for e in iter_episodes(out2)], axis=0)
        assert int(ev_total[list(EVENTS).index('grasp')]) > 0
        print('[traj_recorder --self-test] OK  episodes=%d steps=%d shards=%d '
              'event_names=%d proprio_dim=%d img=28x20' % (
                  n_eps, total_steps, len(idx['shards']), len(EVENTS), PROPRIO_DIM), flush=True)
        return True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------- CLI
def build_arg_parser():
    ap = argparse.ArgumentParser(
        description='Phase B trajectory recorder (ClutterEnv -> npz shards + index.jsonl)')
    ap.add_argument('--out', type=str, default='', help='output directory (default logs/jepa/traj_<ts>)')
    ap.add_argument('--policy', type=str, default='expert', choices=['expert', 'bc'])
    ap.add_argument('--ckpt', type=str, default='', help='PPOAgent ckpt npz (required for --policy bc)')
    ap.add_argument('--deterministic', action='store_true', help='deterministic BC action')
    ap.add_argument('--episodes', type=int, default=20, help='target number of episodes to collect')
    ap.add_argument('--min-success', type=int, default=0,
                    help='keep collecting past --episodes until this many successful episodes')
    ap.add_argument('--max-episodes', type=int, default=0,
                    help='hard cap when --min-success is set (0 = max(episodes, 3*episodes))')
    ap.add_argument('--stop-on-fail', action='store_true', help='stop collection on the first failed episode')
    ap.add_argument('--curriculum', type=str, default='2', help='int or comma list, e.g. 0,1,2')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--noise', type=float, default=0.05,
                    help='Gaussian std added to the executed action (0 = clean expert)')
    ap.add_argument('--max-steps', type=int, default=1600, help='per-episode step cap')
    ap.add_argument('--perception-every', type=int, default=5)
    ap.add_argument('--img-size', type=str, default='%dx%d' % (IMG_W_DEFAULT, IMG_H_DEFAULT),
                    help='wrist RGB-D downsample size WxH (default 160x120)')
    ap.add_argument('--shard-episodes', type=int, default=5)
    ap.add_argument('--shard-steps', type=int, default=3000,
                    help='flush a shard when buffered steps reach this (bounds RAM)')
    ap.add_argument('--max-gb', type=float, default=20.0,
                    help='stop when written+buffered data reaches this many GiB (0 = unlimited)')
    ap.add_argument('--compress', action='store_true', help='savez_compressed shards (slower, smaller)')
    ap.add_argument('--no-gpu-yolo', action='store_true', help='do not launch the CUDA YOLO worker')
    ap.add_argument('--yolo-py', type=str, default='', help='python.exe of the CUDA YOLO venv')
    ap.add_argument('--yolo-port', type=int, default=47811)
    ap.add_argument('--act-dim', type=int, default=ACT_DIM, help=argparse.SUPPRESS)
    ap.add_argument('--self-test', action='store_true',
                    help='validate shard/index/reader round-trip on synthetic data (no motrixsim/torch)')
    return ap


def main(argv=None):
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        ok = _self_test()
        sys.exit(0 if ok else 1)
    record_real(args)


if __name__ == '__main__':
    main()
