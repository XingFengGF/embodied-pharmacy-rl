# -*- coding: utf-8 -*-
"""Phase C: minimal action-conditioned latent dynamics MVP (JEPA-style) for the clutter task.

Inputs  : dual wrist RGB-D (HxW from the recorded shards) + actor-available proprio (34) + action (14)
Model   : shared small CNN wrist encoder + proprio MLP -> latent z (64..128)
          predictor MLP (2-3 layers) -> latent increment dz, next key state, event logits
Training: multi-step rollout loss (latent increment vs EMA target encoder + normalized key state
          + event BCE with pos_weight) + VICReg-style variance hinge (anti-collapse);
          augmentation = brightness / occlusion / noise with pure torch tensor ops;
          temporal split train/val (earlier episodes train, later episodes val).
Eval    : JSON report aligned with 07_JEPA与MPC引入评估 §4 Phase C:
          a) action sensitivity (fixed state, different actions -> latent/state variation)
          b) multi-step rollout error at horizons 1/2/4/8 vs "copy the last frame" baseline
             (latent-space MSE from the online encoder + normalized key-state MSE + raw RMSE)
          c) event prediction F1 (per class, support-aware; pos_weight in loss, threshold 0.5
             primary + best-threshold reference; classes with zero val support are reported
             but excluded from macro/micro F1)
          d) candidate action ranking consistency with the real next state/event vs random
             candidate baseline (offline proxy for CEM/MPC action scoring)
GT arrays (gt_pos/gt_rot/...) are NEVER used as model input; --state-gt-objects optionally adds
GT object positions to the predicted key-state TARGET only (off by default).

Self-test (numpy-only works; if torch is available also runs a tiny CPU train+eval round trip):
  python scripts/jepa_latent_mvp.py --self-test

Train + evaluate (torch env, e.g. the YOLO venv python on LAPTOP):
  & '<TORCH_PY>' scripts/jepa_latent_mvp.py --data logs/jepa/traj_expert ^
      --out logs/jepa/run_mvp --device cuda --epochs 20 --batch-size 16 --latent-dim 96
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)

from traj_recorder import (  # noqa: E402
    load_index, iter_shards, iter_episodes, write_synthetic_dataset, make_synthetic_episode,
    PROPRIO_LAYOUT, PROPRIO_DIM, ACT_DIM, EVENTS as REC_EVENTS, DEPTH_INVALID, DEPTH_MAX,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_OK = True
    TORCH_ERR = ''
except Exception as _exc:  # --help and numpy-only --self-test must work without torch
    torch = None
    nn = None
    F = None
    TORCH_OK = False
    TORCH_ERR = repr(_exc)

DEFAULT_STATE_PROPRIO_NAMES = (
    'right.tcp_base', 'left.tcp_base', 'right.grip_q', 'left.grip_q',
    'right.forces', 'left.forces', 'right.tcp_vel', 'left.tcp_vel',
)
EP_ARRAY_KEYS = (
    'rgb_right', 'rgb_left', 'depth_right', 'depth_left', 'proprio', 'action', 'prev_action',
    'reward', 'done', 'events', 'gt_pos', 'gt_rot', 'gt_active', 'gt_held', 'gt_placed',
)
TARGET_EVENT_CLASSES = ('grasp', 'drop', 'crush')


# ====================================================================== numpy-only utilities
def precision_recall_f1_from_counts(tp, fp, fn):
    tp, fp, fn = float(tp), float(fp), float(fn)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def precision_recall_f1(pred, true):
    pred = np.asarray(pred).astype(bool)
    true = np.asarray(true).astype(bool)
    tp = int(np.sum(pred & true))
    fp = int(np.sum(pred & ~true))
    fn = int(np.sum(~pred & true))
    p, r, f1 = precision_recall_f1_from_counts(tp, fp, fn)
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': p, 'recall': r, 'f1': f1}


def event_f1_metrics(probs, labels, event_names, train_support=None, threshold=0.5):
    """Per-class F1 on event predictions (probabilities (N,K), binary labels (N,K)).

    Imbalance-aware reporting: per-class precision/recall/F1/support at the fixed threshold
    (0.5), plus best-threshold F1 as a reference upper bound; macro/micro F1 only over classes
    that have at least one positive label in the evaluation set (zero-support classes are
    reported with status 'no_val_support' and excluded from aggregates)."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64) > 0
    thresholds = np.arange(0.05, 0.96, 0.05)
    per_class = {}
    tp_t = fp_t = fn_t = 0
    f1_present = []
    present = []
    for j, name in enumerate(event_names):
        y = labels[:, j]
        p = probs[:, j]
        support = int(y.sum())
        entry = {
            'support': support,
            'n': int(y.shape[0]),
            'train_support': (int(train_support[j]) if train_support is not None and j < len(train_support)
                              else None),
        }
        if support == 0:
            entry.update({'status': 'no_val_support', 'precision': None, 'recall': None, 'f1': None,
                          'best_f1': None, 'best_threshold': None})
        else:
            pr = precision_recall_f1(p >= threshold, y)
            best_f1, best_thr = -1.0, float(threshold)
            for thr in thresholds:
                f1v = precision_recall_f1(p >= thr, y)['f1']
                if f1v > best_f1 + 1e-12:
                    best_f1, best_thr = float(f1v), float(thr)
            entry.update({
                'status': 'evaluated', 'precision': pr['precision'], 'recall': pr['recall'],
                'f1': pr['f1'], 'tp': pr['tp'], 'fp': pr['fp'], 'fn': pr['fn'],
                'pred_pos': int(np.sum(p >= threshold)),
                'best_f1': best_f1, 'best_threshold': best_thr,
            })
            tp_t += pr['tp']
            fp_t += pr['fp']
            fn_t += pr['fn']
            f1_present.append(pr['f1'])
            present.append(name)
        per_class[name] = entry
    mp, mr, mf1 = precision_recall_f1_from_counts(tp_t, fp_t, fn_t)
    return {
        'threshold': float(threshold),
        'n_samples': int(labels.shape[0]),
        'per_class': per_class,
        'present_classes': present,
        'micro_precision': mp, 'micro_recall': mr, 'micro_f1': mf1,
        'macro_f1': float(np.mean(f1_present)) if f1_present else None,
        'notes': ('per-class F1 at fixed threshold %.2f; best_f1 is a best-threshold reference; '
                  'macro/micro F1 aggregate only classes with val support > 0; loss uses '
                  'pos_weight computed from train support' % threshold),
    }


def ranking_metrics(ranks):
    """ranks: 1-based rank of the true candidate per anchor (array-like)."""
    r = np.asarray(ranks, dtype=np.float64)
    if r.size == 0:
        return {'n': 0, 'top1': None, 'mrr': None, 'mean_rank': None}
    return {
        'n': int(r.size),
        'top1': float(np.mean(r == 1.0)),
        'mrr': float(np.mean(1.0 / r)),
        'mean_rank': float(np.mean(r)),
    }


def random_ranking_baseline(n_candidates):
    m = int(n_candidates)
    r = np.arange(1, m + 1, dtype=np.float64)
    return {
        'n_candidates': m,
        'top1': 1.0 / m,
        'mrr': float(np.mean(1.0 / r)),
        'mean_rank': float(np.mean(r)),
    }


def build_state_spec(header, episodes, include_gt_objects=False, gt_object_count=2):
    """Select the predicted key-state dimensions from actor-available proprio (+ optional GT
    object positions, TARGET only). Missing fields are skipped and listed."""
    layout = {e['name']: (int(e['start']), int(e['stop']))
              for e in (header.get('proprio_layout') or PROPRIO_LAYOUT)}
    prop_idx, names, skipped = [], [], []
    for nm in DEFAULT_STATE_PROPRIO_NAMES:
        if nm in layout:
            s, e = layout[nm]
            prop_idx.extend(range(s, e))
            names.extend(['proprio.%s.%d' % (nm, j) for j in range(e - s)])
        else:
            skipped.append(nm)
    gt_obj_idx = None
    if include_gt_objects:
        has_gt = len(episodes) > 0 and all('gt_pos' in ep for ep in episodes)
        n_obj = int(episodes[0]['gt_pos'].shape[1]) if has_gt else 0
        n_use = min(int(gt_object_count), n_obj)
        if has_gt and n_use > 0:
            gt_obj_idx = list(range(n_use))
            for j in range(n_use):
                names.extend(['gt.obj%d.pos.%d' % (j, c) for c in range(3)])
        else:
            skipped.append('gt_pos')
    if not prop_idx and not gt_obj_idx:
        raise ValueError('no usable key-state fields found')
    return {'proprio_indices': prop_idx, 'gt_object_indices': gt_obj_idx,
            'state_names': names, 'skipped': skipped}


def state_raw_slice(ep, start, end, spec):
    """Raw (unnormalized) key-state rows [start:end) for one episode."""
    parts = []
    pidx = spec.get('proprio_indices') or []
    gidx = spec.get('gt_object_indices')
    if pidx:
        parts.append(np.asarray(ep['proprio'][start:end][:, pidx], dtype=np.float32))
    if gidx:
        gp = np.asarray(ep['gt_pos'][start:end][:, gidx, :], dtype=np.float32)
        parts.append(gp.reshape(end - start, -1))
    if not parts:
        raise ValueError('empty state spec')
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)


def load_dataset(data_dir, max_shards=0, max_episodes=0, only_success=None):
    """Load recorded shards via traj_recorder's reader -> (header, episodes)."""
    idx = load_index(data_dir)
    shard_files = [s['file'] for s in idx['shards']]
    if max_shards and int(max_shards) > 0:
        shard_files = shard_files[:int(max_shards)]
    ep_rec = {}
    for rec in idx['episodes']:
        ep_rec[(rec.get('shard'), int(rec.get('ep_in_shard', -1)))] = rec
    episodes = []
    for sinfo, sd in iter_shards(data_dir, only_files=set(shard_files)):
        lens = np.asarray(sd['ep_lens'], dtype=np.int64)
        offs = np.concatenate([[0], np.cumsum(lens)])
        metas = sd.get('ep_meta', [])
        for i in range(len(lens)):
            rec = ep_rec.get((sinfo.get('file'), i))
            meta = dict(metas[i]) if i < len(metas) else (dict(rec) if rec else {})
            if rec is not None:
                meta.update(rec)
            if only_success is not None and bool(meta.get('success')) != bool(only_success):
                continue
            ep = {'meta': meta}
            a, b = int(offs[i]), int(offs[i + 1])
            for k in EP_ARRAY_KEYS:
                if k in sd:
                    ep[k] = sd[k][a:b]
            episodes.append(ep)
            if max_episodes and int(max_episodes) > 0 and len(episodes) >= int(max_episodes):
                return idx['header'], episodes
    return idx['header'], episodes


def temporal_split(episodes, val_frac):
    n = len(episodes)
    if n < 2:
        raise ValueError('need at least 2 episodes for a temporal train/val split (got %d)' % n)
    n_val = max(1, int(round(n * float(val_frac))))
    if n_val >= n:
        n_val = n - 1
    return episodes[:n - n_val], episodes[n - n_val:]


def event_support(episodes, event_names):
    k = len(event_names)
    counts = np.zeros(k, dtype=np.int64)
    for e in episodes:
        counts += np.asarray(e['events'], dtype=np.int64).sum(axis=0)
    return counts


def gather_batch(episodes, items, length, spec):
    """Gather fixed-length windows for items [(episode_idx, start_step), ...].

    Returns numpy arrays: rgb (N,L,2,H,W,3) uint8, depth (N,L,2,H,W) float32, proprio
    (N,L,34), action (N,L-1,14), events (N,L-1,K), state (N,L,S) raw."""
    n = len(items)
    e0 = episodes[items[0][0]]
    H, W = int(e0['rgb_right'].shape[1]), int(e0['rgb_right'].shape[2])
    p_dim = int(e0['proprio'].shape[1])
    a_dim = int(e0['action'].shape[1])
    k_dim = int(e0['events'].shape[1])
    rgb = np.empty((n, length, 2, H, W, 3), dtype=np.uint8)
    depth = np.empty((n, length, 2, H, W), dtype=np.float32)
    prop = np.empty((n, length, p_dim), dtype=np.float32)
    act = np.empty((n, length - 1, a_dim), dtype=np.float32)
    ev = np.empty((n, length - 1, k_dim), dtype=np.float32)
    states = []
    for bi, (ei, s) in enumerate(items):
        e = episodes[ei]
        sl = slice(s, s + length)
        rgb[bi, :, 0] = e['rgb_right'][sl]
        rgb[bi, :, 1] = e['rgb_left'][sl]
        dr = np.asarray(e['depth_right'][sl], dtype=np.float32)
        dl = np.asarray(e['depth_left'][sl], dtype=np.float32)
        depth[bi, :, 0] = np.where((dr > 0) & np.isfinite(dr), np.clip(dr, 0.0, DEPTH_MAX), DEPTH_INVALID)
        depth[bi, :, 1] = np.where((dl > 0) & np.isfinite(dl), np.clip(dl, 0.0, DEPTH_MAX), DEPTH_INVALID)
        prop[bi] = e['proprio'][sl]
        act[bi] = e['action'][s:s + length - 1]
        ev[bi] = e['events'][s:s + length - 1].astype(np.float32)
        states.append(state_raw_slice(e, s, s + length, spec))
    state = np.stack(states, axis=0).astype(np.float32)
    return {'rgb': rgb, 'depth': depth, 'proprio': prop, 'action': act, 'events': ev, 'state': state}


def sample_items(episodes, rng, batch_size, rollout_steps):
    """Sample random windows of rollout_steps+1 steps that fit inside a single episode."""
    valid = [i for i, e in enumerate(episodes) if int(e['action'].shape[0]) >= rollout_steps + 1]
    if not valid:
        return []
    items = []
    for _ in range(int(batch_size)):
        ei = valid[int(rng.integers(0, len(valid)))]
        T = int(episodes[ei]['action'].shape[0])
        s = int(rng.integers(0, T - rollout_steps))
        items.append((ei, s))
    return items


def sample_anchor_items(episodes, rng, n, min_future=0):
    """Sample up to n (episode_idx, start) pairs having at least min_future future steps."""
    pairs = []
    for ei, e in enumerate(episodes):
        T = int(e['action'].shape[0])
        last = T - 1 - int(min_future)
        for s in range(0, last + 1):
            pairs.append((ei, s))
    if not pairs:
        return []
    if len(pairs) > int(n):
        sel = rng.choice(len(pairs), size=int(n), replace=False)
        pairs = [pairs[int(i)] for i in sel]
    return pairs


def compute_norm_stats(episodes, spec, max_rows=20000, seed=0):
    rng = np.random.default_rng(int(seed))
    prop = np.concatenate([e['proprio'] for e in episodes], axis=0).astype(np.float32)
    if prop.shape[0] > max_rows:
        prop = prop[np.sort(rng.choice(prop.shape[0], size=max_rows, replace=False))]
    states = np.concatenate([state_raw_slice(e, 0, int(e['action'].shape[0]), spec)
                             for e in episodes], axis=0).astype(np.float32)
    if states.shape[0] > max_rows:
        states = states[np.sort(rng.choice(states.shape[0], size=max_rows, replace=False))]
    return {
        'prop_mean': prop.mean(axis=0).astype(np.float32),
        'prop_std': np.maximum(prop.std(axis=0), 1e-3).astype(np.float32),
        'state_mean': states.mean(axis=0).astype(np.float32),
        'state_std': np.maximum(states.std(axis=0), 1e-3).astype(np.float32),
    }


# ====================================================================== torch model / train / eval
if TORCH_OK:

    class WristEncoder(nn.Module):
        """Small CNN for one wrist RGB-D frame (4 channels), shared between both wrists."""

        def __init__(self, feat_dim=64):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(4, 16, kernel_size=5, stride=2, padding=2),
                nn.GroupNorm(4, 16), nn.ReLU(inplace=True),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4, 32), nn.ReLU(inplace=True),
                nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4, 48), nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((3, 4)),
            )
            self.fc = nn.Sequential(nn.Flatten(), nn.Linear(48 * 3 * 4, feat_dim), nn.ReLU(inplace=True))

        def forward(self, x):
            return self.fc(self.conv(x))

    class Encoder(nn.Module):
        def __init__(self, proprio_dim, latent_dim, feat_dim=64, prop_hidden=64):
            super().__init__()
            self.wrist = WristEncoder(feat_dim)
            self.prop = nn.Sequential(
                nn.Linear(proprio_dim, prop_hidden), nn.ReLU(inplace=True),
                nn.Linear(prop_hidden, 32), nn.ReLU(inplace=True),
            )
            self.fuse = nn.Linear(2 * feat_dim + 32, latent_dim)

        def forward(self, rgb, depth, proprio):
            # rgb (N,2,3,H,W); depth (N,2,H,W); proprio (N,P) normalized
            n = proprio.shape[0]
            x = torch.cat([
                rgb.reshape(n * 2, 3, rgb.shape[-2], rgb.shape[-1]),
                depth.reshape(n * 2, 1, depth.shape[-2], depth.shape[-1]),
            ], dim=1)
            wf = self.wrist(x).reshape(n, -1)
            pf = self.prop(proprio)
            return self.fuse(torch.cat([wf, pf], dim=1))

    class Predictor(nn.Module):
        def __init__(self, latent_dim, act_dim, state_dim, event_dim, hidden=192, n_layers=2):
            super().__init__()
            layers = []
            in_dim = latent_dim + act_dim
            for _ in range(int(n_layers)):
                layers += [nn.Linear(in_dim, hidden), nn.ReLU(inplace=True)]
                in_dim = hidden
            self.mlp = nn.Sequential(*layers)
            self.delta_head = nn.Linear(hidden, latent_dim)
            self.state_head = nn.Linear(hidden, state_dim)
            self.event_head = nn.Linear(hidden, event_dim)

        def forward(self, z, action):
            h = self.mlp(torch.cat([z, action], dim=-1))
            return self.delta_head(h), self.state_head(h), self.event_head(h)

    def count_params(module):
        return int(sum(p.numel() for p in module.parameters()))

    def make_target_encoder(encoder):
        t = copy.deepcopy(encoder)
        for p in t.parameters():
            p.requires_grad_(False)
        t.eval()
        return t

    @torch.no_grad()
    def ema_update(target, online, decay):
        for pt, po in zip(target.parameters(), online.parameters()):
            pt.data.mul_(decay).add_(po.data, alpha=1.0 - decay)

    def stats_to_torch(stats_np, device):
        return {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in stats_np.items()}

    def batch_to_torch(nb, stats, device):
        rgb = torch.from_numpy(np.ascontiguousarray(nb['rgb'])).to(device).float().div_(255.0)
        rgb = rgb.permute(0, 1, 2, 5, 3, 4).contiguous()      # (N,L,2,3,H,W)
        depth = torch.from_numpy(np.ascontiguousarray(nb['depth'])).to(device).float()   # (N,L,2,H,W)
        prop = torch.from_numpy(np.ascontiguousarray(nb['proprio'])).to(device).float()
        prop_n = (prop - stats['prop_mean']) / stats['prop_std']
        act = torch.from_numpy(np.ascontiguousarray(nb['action'])).to(device).float()
        ev = torch.from_numpy(np.ascontiguousarray(nb['events'])).to(device).float()
        state = torch.from_numpy(np.ascontiguousarray(nb['state'])).to(device).float()
        state_n = (state - stats['state_mean']) / stats['state_std']
        return {'rgb': rgb, 'depth': depth, 'prop_n': prop_n, 'action': act, 'events': ev,
                'state_raw': state, 'state_n': state_n}

    def augment_obs(rgb, depth, prop_n, cfg):
        """Pure-torch augmentation: brightness, Gaussian noise, random occlusion rectangle."""
        if cfg['no_aug']:
            return rgb, depth, prop_n
        B = rgb.shape[0]
        H, W = int(rgb.shape[-2]), int(rgb.shape[-1])
        if cfg['aug_bright'] > 0:
            scale = 1.0 + (torch.rand(B, 1, 1, 1, 1, 1, device=rgb.device) * 2.0 - 1.0) * cfg['aug_bright']
            shift = (torch.rand(B, 1, 1, 1, 1, 1, device=rgb.device) * 2.0 - 1.0) * (cfg['aug_bright'] * 0.5)
            rgb = (rgb * scale + shift).clamp_(0.0, 1.0)
        if cfg['aug_noise'] > 0:
            rgb = (rgb + torch.randn_like(rgb) * cfg['aug_noise']).clamp_(0.0, 1.0)
            depth = (depth + torch.randn_like(depth) * (cfg['aug_noise'] * 0.2)).clamp_(0.0, DEPTH_INVALID)
            prop_n = prop_n + torch.randn_like(prop_n) * (cfg['aug_noise'] * 0.5)
        if cfg['aug_occ_prob'] > 0 and cfg['aug_occ_size'] > 0:
            oh = max(1, int(round(H * cfg['aug_occ_size'])))
            ow = max(1, int(round(W * cfg['aug_occ_size'])))
            mask = torch.rand(B, device=rgb.device) < cfg['aug_occ_prob']
            for b in torch.nonzero(mask).flatten().tolist():
                r0 = int(torch.randint(0, max(1, H - oh + 1), (1,)).item())
                c0 = int(torch.randint(0, max(1, W - ow + 1), (1,)).item())
                rgb[b, :, :, :, r0:r0 + oh, c0:c0 + ow] = 0.0
                depth[b, :, :, r0:r0 + oh, c0:c0 + ow] = DEPTH_INVALID
        return rgb, depth, prop_n

    def compute_losses(encoder, target_encoder, predictor, batch, cfg, pos_weight):
        rgb, depth, prop_n = batch['rgb'], batch['depth'], batch['prop_n']
        action, state_n, events = batch['action'], batch['state_n'], batch['events']
        B, T = int(rgb.shape[0]), int(rgb.shape[1])
        L = T - 1
        with torch.no_grad():
            zt = target_encoder(
                rgb.reshape(B * T, *rgb.shape[2:]),
                depth.reshape(B * T, *depth.shape[2:]),
                prop_n.reshape(B * T, -1),
            ).reshape(B, T, -1)
        z0 = encoder(rgb[:, 0], depth[:, 0], prop_n[:, 0])
        z = z0
        lat = z0.new_zeros(())
        st = z0.new_zeros(())
        ev = z0.new_zeros(())
        for k in range(L):
            delta, st_pred, ev_logits = predictor(z, action[:, k])
            z = z + delta
            lat = lat + F.mse_loss(z, zt[:, k + 1])
            st = st + F.mse_loss(st_pred, state_n[:, k + 1])
            ev = ev + F.binary_cross_entropy_with_logits(ev_logits, events[:, k], pos_weight=pos_weight)
        lat = lat / L
        st = st / L
        ev = ev / L
        # anti-collapse: VICReg-style variance hinge on the online latent
        std = torch.sqrt(z0.var(dim=0, unbiased=False) + 1e-4)
        var = torch.relu(1.0 - std).mean()
        total = (cfg['latent_weight'] * lat + cfg['state_weight'] * st +
                 cfg['event_weight'] * ev + cfg['var_coef'] * var)
        return total, {'latent': float(lat.item()), 'state': float(st.item()),
                       'event': float(ev.item()), 'var': float(var.item())}

    def train_model(cfg, header, train_eps, val_eps, spec, stats_np, pos_weight_np, device):
        prop_dim = int(train_eps[0]['proprio'].shape[1])
        state_dim = len(spec['state_names'])
        act_dim = int(cfg['act_dim'])
        event_dim = len(cfg['event_names'])
        L = int(cfg['rollout_steps'])
        encoder = Encoder(prop_dim, cfg['latent_dim'], feat_dim=cfg['feat_dim'],
                          prop_hidden=cfg['prop_hidden']).to(device)
        predictor = Predictor(cfg['latent_dim'], act_dim, state_dim, event_dim,
                              hidden=cfg['hidden'], n_layers=cfg['predictor_layers']).to(device)
        n_params_enc = count_params(encoder)
        n_params_pred = count_params(predictor)
        n_params = n_params_enc + n_params_pred
        print('[model] encoder params=%d predictor params=%d total=%d (latent_dim=%d state_dim=%d '
              'event_dim=%d)' % (n_params_enc, n_params_pred, n_params, cfg['latent_dim'],
                                 state_dim, event_dim), flush=True)
        if n_params >= 1_000_000:
            print('[model] WARNING: parameter count %d >= 1M (Phase C target is <1M)' % n_params,
                  flush=True)
        stats = stats_to_torch(stats_np, device)
        pos_weight = torch.as_tensor(pos_weight_np, dtype=torch.float32, device=device)
        target_encoder = make_target_encoder(encoder)
        opt = torch.optim.Adam(list(encoder.parameters()) + list(predictor.parameters()),
                               lr=float(cfg['lr']))
        rng = np.random.default_rng(int(cfg['seed']))
        total_windows = sum(max(0, int(e['action'].shape[0]) - L) for e in train_eps)
        per_epoch = int(cfg['windows_per_epoch']) if int(cfg['windows_per_epoch']) > 0 else total_windows
        n_batches = max(1, per_epoch // max(1, int(cfg['batch_size'])))
        val_windows = sum(max(0, int(e['action'].shape[0]) - L) for e in val_eps)
        n_val_batches = max(1, min(int(cfg['val_batches']),
                                   max(1, val_windows // max(1, int(cfg['batch_size'])))))
        val_rng = np.random.default_rng(int(cfg['seed']) + 12345)
        val_items_list = [sample_items(val_eps, val_rng, cfg['batch_size'], L)
                          for _ in range(n_val_batches)]
        val_items_list = [it for it in val_items_list if it]
        if not val_items_list:
            raise RuntimeError('no validation windows available (rollout_steps=%d)' % L)
        best_val = float('inf')
        best_epoch = -1
        best_state = None
        t_start = time.time()
        for epoch in range(int(cfg['epochs'])):
            encoder.train()
            predictor.train()
            target_encoder.eval()
            agg = {'loss': 0.0, 'latent': 0.0, 'state': 0.0, 'event': 0.0, 'var': 0.0}
            nb = 0
            t0 = time.time()
            for _ in range(n_batches):
                items = sample_items(train_eps, rng, cfg['batch_size'], L)
                if not items:
                    continue
                batch = batch_to_torch(gather_batch(train_eps, items, L + 1, spec), stats, device)
                rgb, depth, prop_n = augment_obs(batch['rgb'], batch['depth'], batch['prop_n'], cfg)
                batch['rgb'], batch['depth'], batch['prop_n'] = rgb, depth, prop_n
                loss, parts = compute_losses(encoder, target_encoder, predictor, batch, cfg, pos_weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(predictor.parameters()), 5.0)
                opt.step()
                ema_update(target_encoder, encoder, float(cfg['ema']))
                agg['loss'] += float(loss.item())
                for k in parts:
                    agg[k] += parts[k]
                nb += 1
            if nb == 0:
                raise RuntimeError('no training windows available (check episode lengths vs rollout_steps)')
            for k in agg:
                agg[k] /= nb
            # validation loss on fixed windows (no augmentation)
            encoder.eval()
            predictor.eval()
            vagg = {'loss': 0.0, 'latent': 0.0, 'state': 0.0, 'event': 0.0, 'var': 0.0}
            vnb = 0
            with torch.no_grad():
                for vitems in val_items_list:
                    vb = batch_to_torch(gather_batch(val_eps, vitems, L + 1, spec), stats, device)
                    vloss, vparts = compute_losses(encoder, target_encoder, predictor, vb, cfg, pos_weight)
                    vagg['loss'] += float(vloss.item())
                    for k in vparts:
                        vagg[k] += vparts[k]
                    vnb += 1
            for k in vagg:
                vagg[k] /= max(1, vnb)
            improved = vagg['loss'] < best_val
            if improved:
                best_val = vagg['loss']
                best_epoch = epoch
                best_state = {
                    'encoder': {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
                    'predictor': {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()},
                }
            print('[epoch %02d/%02d] train loss=%.4f (lat=%.4f state=%.4f ev=%.4f var=%.3f) | '
                  'val loss=%.4f (lat=%.4f state=%.4f ev=%.4f) %s  %.1fs' % (
                      epoch + 1, int(cfg['epochs']), agg['loss'], agg['latent'], agg['state'],
                      agg['event'], agg['var'], vagg['loss'], vagg['latent'], vagg['state'],
                      vagg['event'], '*' if improved else '', time.time() - t0), flush=True)
        if best_state is not None:
            encoder.load_state_dict(best_state['encoder'])
            predictor.load_state_dict(best_state['predictor'])
        encoder.eval()
        predictor.eval()
        info = {'best_val_loss': best_val, 'best_epoch': best_epoch, 'encoder_params': n_params_enc,
                'predictor_params': n_params_pred, 'total_params': n_params,
                'n_train_windows': total_windows, 'n_batches_per_epoch': n_batches,
                'elapsed_s': round(time.time() - t_start, 1)}
        return encoder, predictor, target_encoder, stats, pos_weight, info

    # ------------------------------------------------------------------ eval helpers
    @torch.no_grad()
    def _encode_obs_frames(encoder, nb, stats, device):
        """Encode every frame of gathered windows -> z (N,L,D), prop_n (N,L,P)."""
        rgb = torch.from_numpy(np.ascontiguousarray(nb['rgb'])).to(device).float().div_(255.0)
        rgb = rgb.permute(0, 1, 2, 5, 3, 4).contiguous()
        depth = torch.from_numpy(np.ascontiguousarray(nb['depth'])).to(device).float()
        prop = torch.from_numpy(np.ascontiguousarray(nb['proprio'])).to(device).float()
        prop_n = (prop - stats['prop_mean']) / stats['prop_std']
        N, T = int(rgb.shape[0]), int(rgb.shape[1])
        z = encoder(rgb.reshape(N * T, *rgb.shape[2:]),
                    depth.reshape(N * T, *depth.shape[2:]),
                    prop_n.reshape(N * T, -1)).reshape(N, T, -1)
        return z, prop_n

    @torch.no_grad()
    def eval_action_sensitivity(encoder, predictor, val_eps, spec, stats, cfg, device):
        rng = np.random.default_rng(int(cfg['seed']) + 31)
        items = sample_anchor_items(val_eps, rng, int(cfg['sens_samples']), min_future=0)
        if not items:
            return {'status': 'no_data', 'pass': False}
        nb = gather_batch(val_eps, items, 1, spec)
        z_all, _ = _encode_obs_frames(encoder, nb, stats, device)
        z0 = z_all[:, 0]
        N = int(z0.shape[0])
        M = max(2, int(cfg['sens_actions']))
        acts = torch.rand(N, M, int(cfg['act_dim']), device=device) * 2.0 - 1.0
        z_rep = z0.unsqueeze(1).expand(N, M, -1).reshape(N * M, -1)
        delta, st_pred, _ = predictor(z_rep, acts.reshape(N * M, -1))
        z_next = (z_rep + delta).reshape(N, M, -1)
        st_next = st_pred.reshape(N, M, -1)
        z_pair = torch.cdist(z_next, z_next).mean(dim=(1, 2))           # (N,) mean pairwise L2
        z_dev = (z_next - z_next.mean(dim=1, keepdim=True)).norm(dim=-1)  # (N,M)
        st_centered = st_next - st_next.mean(dim=1, keepdim=True)
        st_std_norm = st_centered.std(dim=1, unbiased=False).mean()     # scalar (normalized state)
        st_dev_norm = st_centered.norm(dim=-1).mean()
        st_raw = st_next * stats['state_std'] + stats['state_mean']
        st_dev_raw = (st_raw - st_raw.mean(dim=1, keepdim=True)).norm(dim=-1).mean()
        delta_norm = delta.reshape(N, M, -1).norm(dim=-1).mean()
        out = {
            'n_states': N, 'n_actions': M,
            'latent_pairwise_dist_mean': float(z_pair.mean().item()),
            'latent_dev_from_mean': float(z_dev.mean().item()),
            'latent_delta_norm_mean': float(delta_norm.item()),
            'state_std_norm_mean': float(st_std_norm.item()),
            'state_dev_norm_mean': float(st_dev_norm.item()),
            'state_dev_raw_mean': float(st_dev_raw.item()),
            'thresholds': {'sens_latent_min': float(cfg['sens_latent_min']),
                           'sens_state_min': float(cfg['sens_state_min'])},
        }
        out['pass'] = bool(out['latent_pairwise_dist_mean'] >= cfg['sens_latent_min'] and
                           out['state_std_norm_mean'] >= cfg['sens_state_min'])
        return out

    @torch.no_grad()
    def eval_rollout(encoder, predictor, val_eps, spec, stats, cfg, device, horizons):
        rng = np.random.default_rng(int(cfg['seed']) + 77)
        D = int(cfg['latent_dim'])
        state_dim = len(spec['state_names'])
        st_mean = stats['state_mean'].view(1, -1)
        st_std = stats['state_std'].view(1, -1)
        out = {}
        for h in horizons:
            h = int(h)
            items = sample_anchor_items(val_eps, rng, int(cfg['eval_samples']), min_future=h)
            if not items:
                out[str(h)] = {'skipped': True, 'reason': 'no val episode has %d future steps' % h}
                continue
            nb = gather_batch(val_eps, items, h + 1, spec)
            z_all, _ = _encode_obs_frames(encoder, nb, stats, device)          # (N,h+1,D)
            act = torch.from_numpy(np.ascontiguousarray(nb['action'])).to(device).float()  # (N,h,14)
            state = torch.from_numpy(np.ascontiguousarray(nb['state'])).to(device).float()
            state_n = (state - st_mean) / st_std                              # (N,h+1,S)
            ev = torch.from_numpy(np.ascontiguousarray(nb['events'])).to(device).float()
            N = int(z_all.shape[0])
            z = z_all[:, 0]
            lat_m = z.new_zeros(N)
            lat_c = z.new_zeros(N)
            st_m = z.new_zeros(N)
            st_c = z.new_zeros(N)
            raw_m = z.new_zeros(N)
            raw_c = z.new_zeros(N)
            ev_logits_all = []
            for k in range(h):
                delta, st_pred, ev_logits = predictor(z, act[:, k])
                z = z + delta
                lat_m += ((z - z_all[:, k + 1]) ** 2).sum(dim=-1)
                lat_c += ((z_all[:, 0] - z_all[:, k + 1]) ** 2).sum(dim=-1)
                st_m += ((st_pred - state_n[:, k + 1]) ** 2).sum(dim=-1)
                st_c += ((state_n[:, 0] - state_n[:, k + 1]) ** 2).sum(dim=-1)
                pred_raw = st_pred * st_std + st_mean
                true_raw = state_n[:, k + 1] * st_std + st_mean
                base_raw = state_n[:, 0] * st_std + st_mean
                raw_m += ((pred_raw - true_raw) ** 2).sum(dim=-1)
                raw_c += ((base_raw - true_raw) ** 2).sum(dim=-1)
                ev_logits_all.append(ev_logits)
            n_pairs = N * h
            lat_mse_m = float(lat_m.sum().item() / (n_pairs * D))
            lat_mse_c = float(lat_c.sum().item() / (n_pairs * D))
            st_mse_m = float(st_m.sum().item() / (n_pairs * state_dim))
            st_mse_c = float(st_c.sum().item() / (n_pairs * state_dim))
            n_raw = N * h * state_dim
            raw_rmse_m = float(math.sqrt(raw_m.sum().item() / n_raw))
            raw_rmse_c = float(math.sqrt(raw_c.sum().item() / n_raw))
            beats = bool(lat_mse_m < lat_mse_c and st_mse_m < st_mse_c)
            entry = {
                'n_samples': N,
                'latent_mse_model': lat_mse_m,
                'latent_mse_copy': lat_mse_c,
                'latent_improvement': (lat_mse_c / lat_mse_m) if lat_mse_m > 0 else None,
                'state_mse_norm_model': st_mse_m,
                'state_mse_norm_copy': st_mse_c,
                'state_improvement_norm': (st_mse_c / st_mse_m) if st_mse_m > 0 else None,
                'state_rmse_raw_model': raw_rmse_m,
                'state_rmse_raw_copy': raw_rmse_c,
                'state_improvement_raw': (raw_rmse_c / raw_rmse_m) if raw_rmse_m > 0 else None,
                'beats_baseline': beats,
            }
            out[str(h)] = entry
        return out

    @torch.no_grad()
    def eval_events(encoder, predictor, val_eps, spec, stats, cfg, device, event_names):
        rng = np.random.default_rng(int(cfg['seed']) + 131)
        items = sample_anchor_items(val_eps, rng, int(cfg['eval_samples']), min_future=1)
        if not items:
            return {'status': 'no_data', 'per_class': {}, 'present_classes': []}
        nb = gather_batch(val_eps, items, 2, spec)
        z_all, _ = _encode_obs_frames(encoder, nb, stats, device)
        act = torch.from_numpy(np.ascontiguousarray(nb['action'])).to(device).float()
        ev = torch.from_numpy(np.ascontiguousarray(nb['events'])).to(device).float()
        _, _, logits = predictor(z_all[:, 0], act[:, 0])
        probs = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
        labels = ev[:, 0].cpu().numpy().astype(np.int64)
        res = event_f1_metrics(probs, labels, event_names,
                               train_support=cfg.get('train_event_counts'),
                               threshold=float(cfg.get('f1_threshold', 0.5)))
        res['horizon'] = 1
        return res

    @torch.no_grad()
    def eval_candidate_ranking(encoder, predictor, val_eps, spec, stats, cfg, device, event_names):
        rng = np.random.default_rng(int(cfg['seed']) + 211)
        items = sample_anchor_items(val_eps, rng, int(cfg['eval_samples']), min_future=1)
        if not items:
            return {'status': 'no_data'}
        M = max(2, int(cfg['n_candidates']))
        act_dim = int(cfg['act_dim'])
        nb = gather_batch(val_eps, items, 2, spec)
        z_all, _ = _encode_obs_frames(encoder, nb, stats, device)
        state = torch.from_numpy(np.ascontiguousarray(nb['state'])).to(device).float()
        state_n = (state - stats['state_mean']) / stats['state_std']
        act_true = torch.from_numpy(np.ascontiguousarray(nb['action'][:, 0])).to(device).float()
        ev_true = torch.from_numpy(np.ascontiguousarray(nb['events'][:, 0])).to(device).float()
        N = int(z_all.shape[0])
        J = M - 1
        cand = torch.empty(N, M, act_dim, device=device)
        cand[:, 0] = act_true
        if J > 0:
            n_unif = J // 2
            n_pert = J - n_unif
            if n_unif > 0:
                cand[:, 1:1 + n_unif] = torch.rand(N, n_unif, act_dim, device=device) * 2.0 - 1.0
            if n_pert > 0:
                cand[:, 1 + n_unif:] = (act_true.unsqueeze(1) +
                                        0.35 * torch.randn(N, n_pert, act_dim, device=device)).clamp(-1.0, 1.0)
        z0 = z_all[:, 0]
        z_true = z_all[:, 1]
        st_true = state_n[:, 1]
        z_rep = z0.unsqueeze(1).expand(N, M, -1).reshape(N * M, -1)
        delta, st_pred, ev_logits = predictor(z_rep, cand.reshape(N * M, act_dim))
        z_pred = (z_rep + delta).reshape(N, M, -1)
        st_pred = st_pred.reshape(N, M, -1)
        ev_probs = torch.sigmoid(ev_logits).reshape(N, M, -1)
        z_dist = ((z_pred - z_true.unsqueeze(1)) ** 2).sum(dim=-1)
        st_dist = ((st_pred - st_true.unsqueeze(1)) ** 2).sum(dim=-1)
        dist = z_dist + st_dist
        r_combo = (dist < dist[:, 0:1]).sum(dim=1).cpu().numpy() + 1
        r_lat = (z_dist < z_dist[:, 0:1]).sum(dim=1).cpu().numpy() + 1
        r_st = (st_dist < st_dist[:, 0:1]).sum(dim=1).cpu().numpy() + 1
        base = random_ranking_baseline(M)
        combo = ranking_metrics(r_combo)
        combo['random_baseline'] = base
        combo['n_candidates'] = M
        combo['pass'] = bool(combo['n'] >= int(cfg['rank_min_anchors']) and
                             combo['top1'] > base['top1'] and
                             combo['mrr'] > base['mrr'])
        lat_m = ranking_metrics(r_lat)
        lat_m['random_baseline'] = base
        st_m = ranking_metrics(r_st)
        st_m['random_baseline'] = base

        ev_np = ev_probs.cpu().numpy()
        ev_lab = ev_true.cpu().numpy()
        per_class = {}
        pooled = []
        for j, name in enumerate(event_names):
            mask = ev_lab[:, j] > 0.5
            npos = int(mask.sum())
            if npos == 0:
                per_class[name] = {'status': 'no_val_support', 'n_pos': 0}
                continue
            sc = ev_np[mask, :, j]
            ranks = (sc > sc[:, 0:1]).sum(axis=1) + 1
            m = ranking_metrics(ranks)
            m['random_baseline'] = base
            m['n_pos'] = npos
            per_class[name] = m
            pooled.extend(ranks.tolist())
        if pooled:
            pooled_m = ranking_metrics(np.asarray(pooled))
            pooled_m['random_baseline'] = base
            pooled_m['n_pos'] = len(pooled)
        else:
            pooled_m = {'status': 'no_val_support', 'n_pos': 0, 'random_baseline': base}
        return {
            'n_anchors': N,
            'n_candidates': M,
            'score_definition': ('candidates scored by negative squared distance between predicted '
                                 'next (latent, normalized key state) and the real next (latent, state)'),
            'state_consistency': combo,
            'latent_consistency': lat_m,
            'proprio_state_consistency': st_m,
            'event_consistency': {'pooled': pooled_m, 'per_class': per_class},
        }

    @torch.no_grad()
    def evaluate_model(encoder, predictor, val_eps, spec, stats_np, cfg, device):
        encoder.eval()
        predictor.eval()
        stats = stats_to_torch(stats_np, device)
        horizons = [int(h) for h in cfg['eval_horizons']]
        return {
            'action_sensitivity': eval_action_sensitivity(encoder, predictor, val_eps, spec, stats, cfg, device),
            'rollout': eval_rollout(encoder, predictor, val_eps, spec, stats, cfg, device, horizons),
            'events_f1': eval_events(encoder, predictor, val_eps, spec, stats, cfg, device, cfg['event_names']),
            'candidate_ranking': eval_candidate_ranking(encoder, predictor, val_eps, spec, stats, cfg,
                                                         device, cfg['event_names']),
        }


# ====================================================================== acceptance / report
def build_acceptance(metrics, cfg):
    a = metrics.get('action_sensitivity', {})
    a_pass = bool(a.get('pass', False))

    roll = metrics.get('rollout', {})
    evaluated = {h: r for h, r in roll.items() if isinstance(r, dict) and not r.get('skipped')}
    b_pass = bool(evaluated) and all(bool(r.get('beats_baseline')) for r in evaluated.values())

    ev = metrics.get('events_f1', {})
    per = ev.get('per_class', {}) or {}
    targets = [n for n in TARGET_EVENT_CLASSES if n in per]
    c_classes = {}
    c_pass = bool(targets)
    for name in targets:
        e = per[name]
        sup = int(e.get('support', 0) or 0)
        if sup <= 0:
            c_classes[name] = {'status': e.get('status', 'no_val_support'), 'support': sup, 'pass': False}
            c_pass = False
            continue
        if sup < int(cfg['f1_min_support']):
            c_classes[name] = {'status': 'insufficient_val_support', 'support': sup,
                               'f1': e.get('f1'), 'best_f1': e.get('best_f1'),
                               'min_support': int(cfg['f1_min_support']), 'pass': False}
            c_pass = False
            continue
        f1 = float(e.get('f1') or 0.0)
        ok = f1 >= float(cfg['f1_min'])
        c_classes[name] = {'status': 'evaluated', 'support': sup, 'f1': f1,
                           'precision': e.get('precision'), 'recall': e.get('recall'),
                           'best_f1': e.get('best_f1'), 'pass': ok}
        c_pass = c_pass and ok

    cr = metrics.get('candidate_ranking', {})
    sc = cr.get('state_consistency') if isinstance(cr, dict) else None
    if not sc or sc.get('n', 0) < int(cfg['rank_min_anchors']):
        d_pass = False
        d_status = 'insufficient_anchors'
    else:
        d_pass = bool(sc.get('pass', False))
        d_status = 'evaluated'
    ec = (cr.get('event_consistency') or {}) if isinstance(cr, dict) else {}
    pooled = ec.get('pooled') or {}
    d_event_ok = bool(pooled.get('n_pos', 0) >= int(cfg['rank_min_anchors']) and
                      pooled.get('top1') is not None and pooled.get('random_baseline') and
                      pooled['top1'] > pooled['random_baseline']['top1'] and
                      pooled['mrr'] > pooled['random_baseline']['mrr'])
    overall = bool(a_pass and b_pass and c_pass and d_pass)
    return {
        'a_action_sensitivity': {
            'pass': a_pass,
            'latent_pairwise_dist_mean': a.get('latent_pairwise_dist_mean'),
            'state_std_norm_mean': a.get('state_std_norm_mean'),
            'thresholds': {'sens_latent_min': cfg['sens_latent_min'],
                           'sens_state_min': cfg['sens_state_min']},
        },
        'b_rollout_vs_copy': {
            'pass': b_pass,
            'horizons_evaluated': sorted(evaluated.keys(), key=lambda x: int(x)),
            'per_horizon_beats': {h: bool(r.get('beats_baseline')) for h, r in evaluated.items()},
        },
        'c_event_f1': {
            'pass': c_pass,
            'target_classes': targets,
            'target_classes_detail': c_classes,
            'f1_min': float(cfg['f1_min']), 'min_support': int(cfg['f1_min_support']),
            'macro_f1': ev.get('macro_f1'), 'micro_f1': ev.get('micro_f1'),
        },
        'd_candidate_ranking': {
            'pass': d_pass, 'status': d_status,
            'state_consistency_top1': sc.get('top1') if sc else None,
            'state_consistency_mrr': sc.get('mrr') if sc else None,
            'random_top1': (sc.get('random_baseline') or {}).get('top1') if sc else None,
            'random_mrr': (sc.get('random_baseline') or {}).get('mrr') if sc else None,
            'n_anchors': sc.get('n') if sc else None,
            'event_ranking_pass_reference': d_event_ok,
            'event_ranking_pooled': pooled or None,
            'min_anchors': int(cfg['rank_min_anchors']),
        },
        'overall_pass': overall,
        'pass_definition': ('a: latent & state action sensitivity above thresholds; '
                            'b: model latent MSE and normalized state MSE below the copy-last-frame '
                            'baseline on every evaluated horizon; c: every grasp/drop/crush class '
                            'present in the schema has val support >= min_support and F1@threshold '
                            '>= f1_min; d: candidate state-consistency top1 & MRR above the random '
                            'candidate baseline'),
    }


def _cfg_report(cfg):
    out = {}
    for k, v in cfg.items():
        if isinstance(v, (np.integer,)):
            v = int(v)
        elif isinstance(v, (np.floating,)):
            v = float(v)
        elif isinstance(v, (np.bool_,)):
            v = bool(v)
        out[k] = v
    return out


# ====================================================================== pipeline
def run_pipeline(data_dir, cfg, device, out_dir):
    header, episodes = load_dataset(data_dir, max_shards=cfg.get('max_shards', 0),
                                    max_episodes=cfg.get('max_episodes', 0))
    if not episodes:
        raise RuntimeError('no episodes loaded from %s' % data_dir)
    event_names = list(header.get('event_names') or REC_EVENTS)
    cfg = dict(cfg)
    cfg['event_names'] = event_names
    cfg['act_dim'] = int(header.get('act_dim', episodes[0]['action'].shape[1]))
    train_eps, val_eps = temporal_split(episodes, cfg['val_frac'])
    spec = build_state_spec(header, episodes, include_gt_objects=bool(cfg.get('include_gt_objects')),
                            gt_object_count=int(cfg.get('gt_object_count', 2)))
    train_counts = event_support(train_eps, event_names)
    total_counts = event_support(episodes, event_names)
    cfg['train_event_counts'] = [int(x) for x in train_counts]
    prop_dim = int(episodes[0]['proprio'].shape[1])
    total_steps = int(sum(int(e['action'].shape[0]) for e in episodes))
    print('[data] dir=%s episodes=%d (train=%d val=%d) steps=%d img=%dx%d event_names=%s' % (
        data_dir, len(episodes), len(train_eps), len(val_eps), total_steps,
        int(header.get('img_w', 0)), int(header.get('img_h', 0)), event_names), flush=True)
    print('[data] event support (total)=%s' % dict(zip(event_names, total_counts.tolist())), flush=True)
    print('[state] dims=%d names=%s skipped=%s' % (len(spec['state_names']),
                                                 spec['state_names'][:6], spec['skipped']), flush=True)

    stats_np = compute_norm_stats(train_eps, spec, seed=cfg['seed'])
    # pos_weight = negatives / positives per class on the train split, clipped to [1, 100];
    # 1.0 for classes with no positive train example
    train_steps_total = int(sum(int(e['action'].shape[0]) for e in train_eps))
    pos_weight_np = np.ones(len(event_names), dtype=np.float32)
    for j in range(len(event_names)):
        pos = int(train_counts[j])
        if pos > 0:
            neg_j = max(train_steps_total - pos, 0)
            pos_weight_np[j] = float(np.clip(neg_j / float(pos), 1.0, 100.0))

    t0 = time.time()
    encoder, predictor, target_encoder, stats, pos_weight, train_info = train_model(
        cfg, header, train_eps, val_eps, spec, stats_np, pos_weight_np, device)
    metrics = evaluate_model(encoder, predictor, val_eps, spec, stats_np, cfg, device)
    acceptance = build_acceptance(metrics, cfg)

    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = cfg.get('ckpt_out') or os.path.join(out_dir, 'ckpt_jepa_mvp.pt')
    report_path = cfg.get('report') or os.path.join(out_dir, 'report.json')
    os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)

    ckpt = {
        'format': 'jepa_latent_mvp/v1',
        'cfg': _cfg_report({k: v for k, v in cfg.items() if k != 'train_event_counts'}),
        'state_spec': spec,
        'encoder_state': encoder.state_dict(),
        'predictor_state': predictor.state_dict(),
        'proprio_dim': prop_dim,
        'latent_dim': int(cfg['latent_dim']),
        'state_dim': len(spec['state_names']),
        'event_names': event_names,
        'prop_mean': stats_np['prop_mean'], 'prop_std': stats_np['prop_std'],
        'state_mean': stats_np['state_mean'], 'state_std': stats_np['state_std'],
        'pos_weight': pos_weight_np,
        'train_info': train_info,
        'torch_version': getattr(torch, '__version__', ''),
        'saved_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    torch.save(ckpt, ckpt_path)

    report = {
        'meta': {
            'created': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'data_dir': os.path.abspath(data_dir),
            'header': {k: header.get(k) for k in ('schema', 'version', 'img_h', 'img_w', 'act_dim',
                                                  'obs_dim', 'proprio_dim', 'event_names', 'obj_names')},
            'n_episodes': len(episodes), 'n_train_episodes': len(train_eps),
            'n_val_episodes': len(val_eps), 'total_steps': total_steps,
            'train_steps': int(sum(int(e['action'].shape[0]) for e in train_eps)),
            'val_steps': int(sum(int(e['action'].shape[0]) for e in val_eps)),
            'event_support_total': dict(zip(event_names, total_counts.tolist())),
            'event_support_train': dict(zip(event_names, train_counts.tolist())),
            'train_event_pos_weight': dict(zip(event_names, [round(float(x), 3) for x in pos_weight_np])),
            'state_spec': spec,
            'train_info': train_info,
            'cfg': _cfg_report(cfg),
            'device': str(device),
            'torch_version': getattr(torch, '__version__', ''),
            'ckpt': os.path.abspath(ckpt_path),
            'metric_definitions': {
                'latent_space': 'online encoder embedding z (eval mode, no grad); copy baseline is z_t repeated',
                'state_space': 'normalized key state (train mean/std) MSE; raw RMSE converts back to physical units',
                'event_f1': '1-step sigmoid probabilities; per-class P/R/F1 at threshold 0.5, '
                            'best-threshold F1 reported as reference; macro/micro over val-present classes',
                'candidate_ranking': 'true action + random/perturbed distractors; score = -squared '
                                     'distance between predicted next (latent, state) and the real next '
                                     '(latent, state); random baseline is uniform ranks 1..M',
            },
            'eval_elapsed_s': round(time.time() - t0 - float(train_info.get('elapsed_s', 0.0)), 1),
        },
        'metrics': metrics,
        'acceptance': acceptance,
    }
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print('[report] %s' % report_path, flush=True)
    print('[ckpt]   %s' % ckpt_path, flush=True)
    acc = acceptance
    print('[acceptance] a=%s b=%s c=%s d=%s overall=%s' % (
        acc['a_action_sensitivity']['pass'], acc['b_rollout_vs_copy']['pass'],
        acc['c_event_f1']['pass'], acc['d_candidate_ranking']['pass'], acc['overall_pass']),
        flush=True)
    return report


# ====================================================================== self-test
def _self_test():
    tmp = tempfile.mkdtemp(prefix='jepa_mvp_selftest_')
    try:
        # ---------- numpy-only checks (metrics functions + synthetic data pipeline) ----------
        pr = precision_recall_f1([1, 1, 0, 0], [1, 0, 0, 1])
        assert abs(pr['precision'] - 0.5) < 1e-9 and abs(pr['recall'] - 0.5) < 1e-9
        assert abs(pr['f1'] - 0.5) < 1e-9
        rm = ranking_metrics([1, 2, 4])
        assert abs(rm['top1'] - 1.0 / 3.0) < 1e-9
        assert abs(rm['mrr'] - (1.0 + 0.5 + 0.25) / 3.0) < 1e-9
        assert abs(rm['mean_rank'] - 7.0 / 3.0) < 1e-9
        rb = random_ranking_baseline(4)
        assert abs(rb['top1'] - 0.25) < 1e-9 and abs(rb['mean_rank'] - 2.5) < 1e-9
        evm = event_f1_metrics(np.array([[0.9, 0.1], [0.2, 0.8], [0.1, 0.1]]),
                               np.array([[1, 0], [0, 1], [0, 0]]), ['grasp', 'drop'])
        assert evm['per_class']['grasp']['f1'] == 1.0 and evm['per_class']['drop']['f1'] == 1.0
        assert abs(evm['micro_f1'] - 1.0) < 1e-9
        evm2 = event_f1_metrics(np.array([[0.9, 0.1], [0.6, 0.8], [0.1, 0.1]]),
                                np.array([[1, 0], [0, 1], [0, 0]]), ['grasp', 'drop'])
        assert evm2['per_class']['grasp']['f1'] < 1.0

        data_dir = os.path.join(tmp, 'data')
        write_synthetic_dataset(data_dir, n_episodes=8, steps=20, img_h=24, img_w=32, seed=5,
                                structured=True, shard_episodes=3, obj_names=('obj0', 'obj1'))
        header, episodes = load_dataset(data_dir)
        assert len(episodes) == 8 and len(episodes[0]['action']) == 20
        assert len(header['event_names']) == len(REC_EVENTS)
        ev_names = list(header['event_names'])
        spec = build_state_spec(header, episodes, include_gt_objects=False)
        assert len(spec['state_names']) > 0 and not spec['skipped']
        train_eps, val_eps = temporal_split(episodes, 0.25)
        assert len(train_eps) == 6 and len(val_eps) == 2
        # copy-baseline sanity in numpy: state copy error is finite and > 0
        e0 = episodes[0]
        st = state_raw_slice(e0, 0, int(e0['action'].shape[0]), spec)
        copy_mse = float(np.mean((st[:-1] - st[1:]) ** 2))
        assert math.isfinite(copy_mse) and copy_mse > 0.0
        # batch gather sanity
        nb = gather_batch(episodes, [(0, 0), (1, 3)], 5, spec)
        assert nb['rgb'].shape == (2, 5, 2, 24, 32, 3)
        assert nb['depth'].shape == (2, 5, 2, 24, 32)
        assert nb['action'].shape == (2, 4, 14) and nb['events'].shape == (2, 4, len(ev_names))
        assert nb['state'].shape[0] == 2 and nb['proprio'].shape == (2, 5, PROPRIO_DIM)
        print('[jepa_latent_mvp --self-test] numpy pipeline/metrics OK', flush=True)

        if not TORCH_OK:
            print('[jepa_latent_mvp --self-test] OK (numpy-only; torch not available: %s)' %
                  TORCH_ERR, flush=True)
            return True

        # ---------- tiny torch CPU train + eval round trip ----------
        cfg = default_cfg()
        cfg.update({
            'latent_dim': 64, 'feat_dim': 16, 'prop_hidden': 16, 'hidden': 64,
            'predictor_layers': 2, 'epochs': 2, 'batch_size': 8, 'lr': 3e-3,
            'rollout_steps': 2, 'windows_per_epoch': 48, 'val_batches': 4,
            'eval_samples': 48, 'sens_samples': 32, 'sens_actions': 8, 'n_candidates': 4,
            'eval_horizons': [1, 2, 4, 8], 'rank_min_anchors': 4, 'f1_min_support': 1,
            'seed': 0, 'device': 'cpu', 'val_frac': 0.25,
        })
        out_dir = os.path.join(tmp, 'run')
        cfg['ckpt_out'] = os.path.join(out_dir, 'ckpt.pt')
        cfg['report'] = os.path.join(out_dir, 'report.json')
        dev = torch.device('cpu')
        report = run_pipeline(data_dir, cfg, dev, out_dir)
        # structural checks
        for key in ('meta', 'metrics', 'acceptance'):
            assert key in report
        m = report['metrics']
        for key in ('action_sensitivity', 'rollout', 'events_f1', 'candidate_ranking'):
            assert key in m, key
        # all scalar metrics finite
        def _check_finite(obj, path=''):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    _check_finite(v, path + '/' + str(k))
            elif isinstance(obj, list):
                for i, v in enumerate(obj):
                    _check_finite(v, path + '/%d' % i)
            elif isinstance(obj, float):
                assert math.isfinite(obj), 'non-finite metric at %s' % path
        _check_finite(report)
        assert os.path.isfile(cfg['ckpt_out']) and os.path.isfile(cfg['report'])
        assert m['action_sensitivity'].get('latent_pairwise_dist_mean', 0.0) > 0.0
        assert m['action_sensitivity'].get('pass') is True
        rolled = {h: r for h, r in m['rollout'].items() if not r.get('skipped')}
        assert rolled, 'no horizon evaluated in self-test'
        assert 'candidate_ranking' in m and m['candidate_ranking'].get('n_anchors', 0) > 0
        print('[jepa_latent_mvp --self-test] OK (torch %s cpu: train+eval+report round trip) '
              'rollout_horizons=%s sens_latent=%.4g sens_state=%.4g overall_pass=%s' % (
                  torch.__version__, sorted(rolled.keys(), key=int),
                  m['action_sensitivity']['latent_pairwise_dist_mean'],
                  m['action_sensitivity']['state_std_norm_mean'],
                  report['acceptance']['overall_pass']), flush=True)
        return True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ====================================================================== config / CLI
def default_cfg():
    """Default hyper-parameters (also the on-disk ckpt/report config schema)."""
    return {
        'latent_dim': 96, 'feat_dim': 64, 'prop_hidden': 64, 'hidden': 192,
        'predictor_layers': 2,
        'epochs': 20, 'batch_size': 16, 'lr': 1e-3,
        'rollout_steps': 4, 'windows_per_epoch': 0, 'val_batches': 8,
        'ema': 0.99,
        'latent_weight': 1.0, 'state_weight': 1.0, 'event_weight': 1.0, 'var_coef': 0.1,
        'aug_bright': 0.15, 'aug_noise': 0.01, 'aug_occ_prob': 0.3, 'aug_occ_size': 0.25,
        'no_aug': False,
        'val_frac': 0.2, 'max_shards': 0, 'max_episodes': 0,
        'include_gt_objects': False, 'gt_object_count': 2,
        'eval_horizons': [1, 2, 4, 8],
        'eval_samples': 256, 'n_candidates': 8, 'sens_samples': 64, 'sens_actions': 16,
        'sens_latent_min': 1e-3, 'sens_state_min': 1e-4,
        'f1_threshold': 0.5, 'f1_min': 0.5, 'f1_min_support': 5,
        'rank_min_anchors': 8,
        'seed': 0, 'device': 'auto',
    }


def resolve_device(text):
    if not TORCH_OK:
        raise RuntimeError('torch is not available: %s' % TORCH_ERR)
    t = str(text or 'auto').lower()
    if t == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if t.startswith('cuda') and not torch.cuda.is_available():
        print('[device] CUDA requested but not available -> falling back to cpu', flush=True)
        return torch.device('cpu')
    return torch.device(t)


def build_arg_parser():
    ap = argparse.ArgumentParser(
        description='Phase C minimal action-conditioned latent dynamics MVP (JEPA-style)')
    ap.add_argument('--data', type=str, default='', help='trajectory dataset dir (index.jsonl)')
    ap.add_argument('--out', type=str, default='', help='output dir (default logs/jepa/run_mvp_<ts>)')
    ap.add_argument('--ckpt-out', type=str, default='', help='checkpoint path (default <out>/ckpt_jepa_mvp.pt)')
    ap.add_argument('--report', type=str, default='', help='JSON report path (default <out>/report.json)')
    ap.add_argument('--latent-dim', type=int, default=96, help='latent z dimension (64..128 recommended)')
    ap.add_argument('--feat-dim', type=int, default=64, help='per-wrist CNN feature dim')
    ap.add_argument('--prop-hidden', type=int, default=64)
    ap.add_argument('--hidden', type=int, default=192, help='predictor hidden width')
    ap.add_argument('--predictor-layers', type=int, default=2, choices=[2, 3])
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--rollout-steps', type=int, default=4, help='multi-step rollout length L')
    ap.add_argument('--windows-per-epoch', type=int, default=0,
                    help='cap training windows per epoch (0 = all available windows)')
    ap.add_argument('--val-batches', type=int, default=8,
                    help='number of fixed validation batches used for model selection')
    ap.add_argument('--ema', type=float, default=0.99, help='target encoder EMA decay')
    ap.add_argument('--latent-weight', type=float, default=1.0)
    ap.add_argument('--state-weight', type=float, default=1.0)
    ap.add_argument('--event-weight', type=float, default=1.0)
    ap.add_argument('--var-coef', type=float, default=0.1, help='VICReg-style variance hinge weight')
    ap.add_argument('--no-aug', action='store_true', help='disable train-time augmentation')
    ap.add_argument('--aug-bright', type=float, default=0.15)
    ap.add_argument('--aug-noise', type=float, default=0.01)
    ap.add_argument('--aug-occ-prob', type=float, default=0.3)
    ap.add_argument('--aug-occ-size', type=float, default=0.25)
    ap.add_argument('--val-frac', type=float, default=0.2, help='last fraction of episodes (time order) = val')
    ap.add_argument('--max-shards', type=int, default=0, help='load at most N shards (0 = all)')
    ap.add_argument('--max-episodes', type=int, default=0, help='load at most N episodes (0 = all)')
    ap.add_argument('--state-gt-objects', action='store_true',
                    help='append GT object positions (TARGET ONLY, never input) to the key state')
    ap.add_argument('--gt-object-count', type=int, default=2)
    ap.add_argument('--device', type=str, default='auto', help='auto | cpu | cuda | cuda:0')
    ap.add_argument('--seed', type=int, default=0)
    # evaluation
    ap.add_argument('--eval-horizons', type=str, default='1,2,4,8')
    ap.add_argument('--eval-samples', type=int, default=256)
    ap.add_argument('--n-candidates', type=int, default=8)
    ap.add_argument('--sens-samples', type=int, default=64)
    ap.add_argument('--sens-actions', type=int, default=16)
    ap.add_argument('--sens-latent-min', type=float, default=1e-3)
    ap.add_argument('--sens-state-min', type=float, default=1e-4)
    ap.add_argument('--f1-threshold', type=float, default=0.5)
    ap.add_argument('--f1-min', type=float, default=0.5)
    ap.add_argument('--f1-min-support', type=int, default=5)
    ap.add_argument('--rank-min-anchors', type=int, default=8)
    ap.add_argument('--self-test', action='store_true',
                    help='validate data pipeline/metrics (numpy) and a tiny CPU train+eval round trip '
                         'if torch is available (no motusim needed)')
    return ap


def main(argv=None):
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        ok = _self_test()
        sys.exit(0 if ok else 1)
    if not args.data:
        ap.error('--data is required unless --self-test')
    if not TORCH_OK:
        print('ERROR: torch is required for training/evaluation (torch import failed: %s). '
              'Run --self-test for the numpy-only pipeline check.' % TORCH_ERR, flush=True)
        sys.exit(2)

    cfg = default_cfg()
    cfg.update({
        'latent_dim': int(args.latent_dim), 'feat_dim': int(args.feat_dim),
        'prop_hidden': int(args.prop_hidden), 'hidden': int(args.hidden),
        'predictor_layers': int(args.predictor_layers),
        'epochs': int(args.epochs), 'batch_size': int(args.batch_size), 'lr': float(args.lr),
        'rollout_steps': int(args.rollout_steps), 'windows_per_epoch': int(args.windows_per_epoch),
        'val_batches': int(args.val_batches), 'ema': float(args.ema),
        'latent_weight': float(args.latent_weight), 'state_weight': float(args.state_weight),
        'event_weight': float(args.event_weight), 'var_coef': float(args.var_coef),
        'no_aug': bool(args.no_aug), 'aug_bright': float(args.aug_bright),
        'aug_noise': float(args.aug_noise), 'aug_occ_prob': float(args.aug_occ_prob),
        'aug_occ_size': float(args.aug_occ_size),
        'val_frac': float(args.val_frac), 'max_shards': int(args.max_shards),
        'max_episodes': int(args.max_episodes),
        'include_gt_objects': bool(args.state_gt_objects), 'gt_object_count': int(args.gt_object_count),
        'eval_horizons': [int(x) for x in str(args.eval_horizons).split(',') if str(x).strip() != ''],
        'eval_samples': int(args.eval_samples), 'n_candidates': int(args.n_candidates),
        'sens_samples': int(args.sens_samples), 'sens_actions': int(args.sens_actions),
        'sens_latent_min': float(args.sens_latent_min), 'sens_state_min': float(args.sens_state_min),
        'f1_threshold': float(args.f1_threshold), 'f1_min': float(args.f1_min),
        'f1_min_support': int(args.f1_min_support), 'rank_min_anchors': int(args.rank_min_anchors),
        'seed': int(args.seed), 'device': str(args.device),
    })
    if not (16 <= cfg['latent_dim'] <= 512):
        print('[warn] latent_dim=%d outside the recommended 64..128 range' % cfg['latent_dim'], flush=True)
    device = resolve_device(args.device)
    cfg['device'] = str(device)
    out_dir = args.out or os.path.join(PROJ, 'logs', 'jepa', 'run_mvp_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    cfg['ckpt_out'] = args.ckpt_out or os.path.join(out_dir, 'ckpt_jepa_mvp.pt')
    cfg['report'] = args.report or os.path.join(out_dir, 'report.json')
    print('[run] data=%s out=%s device=%s torch=%s' % (args.data, out_dir, device,
                                                         torch.__version__), flush=True)
    run_pipeline(args.data, cfg, device, out_dir)


if __name__ == '__main__':
    main()
