# -*- coding: utf-8 -*-
"""Hybrid fallback (prepared early, decision date 2027-01-08): expert flow
with a learned residual model making real decisions at key nodes.

Contest rule: the model must participate in grasp/transport/place decision
or control; detection/position-only scores 0 on the model item. This module
is that participation, in its smallest honest form:

  nodes (expert phase -> model decision, bounded residual):
    pregrasp/descend : grasp offset (dx, dy in metres, dyaw in rad)
    lift/air         : lift-height delta (dz) + carry lateral correction
    carry/lower      : place correction (dx, dy) on the slot approach
  model input : state feature vector (target pose up/front, TCP-object
                relative position, finger forces, gripper closure, phase
                one-hot) -- see featurize()
  model output: 5 bounded residuals, tanh-scaled to physical limits below;
                applied to the expert's target pose / action, never a
                free-form action, so the expert's force servo stays in charge
  training    : BC on expert-vs-perturbed rollouts (perturb the expert's
                grasp/place targets, label = correction that recovers the
                expert trajectory) or DAgger in the skill envs; data source
                and records go to model/records like any skill line
  ablation    : enabled=False zeroes every residual (pure expert). The
                participation proof is success(enabled) > success(disabled)
                on perturbed/hidden scenes; if disabling changes nothing,
                the model is decoration and must not be submitted as such.

Pure NumPy, no simulator import: unit-testable anywhere.
"""
from __future__ import annotations

import numpy as np

# physical residual bounds (metres / radians); small on purpose: the model
# corrects, the expert carries the safety case
RESIDUAL_LIMITS = np.array([0.02, 0.02, 0.15, 0.03, 0.02])  # dx dy dyaw dz dplace
RESIDUAL_NAMES = ('grasp_dx', 'grasp_dy', 'grasp_dyaw', 'lift_dz', 'place_dxy')
PHASES = ('pregrasp', 'descend', 'close', 'lift', 'air', 'reorient',
          'carry', 'lower')
FEAT_DIM = 3 + 3 + 2 + 1 + len(PHASES)   # rel pos, up/front cos, forces, grip, phase


def featurize(state, phase):
    """state: SkillEnv._state()-style dict plus optional rel_pos/forces/grip."""
    rel = np.asarray(state.get('rel_pos', np.zeros(3)), dtype=float)[:3]
    forces = np.asarray(state.get('forces', np.zeros(2)), dtype=float)[:2]
    onehot = np.zeros(len(PHASES))
    if phase in PHASES:
        onehot[PHASES.index(phase)] = 1.0
    return np.concatenate([
        np.clip(rel / 0.20, -1.5, 1.5),
        [float(state.get('up_z', 1.0)), float(state.get('cos_front', 1.0)),
         float(state.get('peak_force', 0.0)) / 18.0],
        np.clip(forces / 15.0, 0.0, 1.5),
        [float(state.get('grip_frac', 0.0))],
        onehot,
    ]).astype(float)


class ResidualPolicy:
    """Tiny MLP: featurize(state, phase) -> bounded residual vector."""

    def __init__(self, hidden=64, seed=0, enabled=True):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / FEAT_DIM), (FEAT_DIM, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 0.01, (hidden, len(RESIDUAL_LIMITS)))
        self.b2 = np.zeros(len(RESIDUAL_LIMITS))
        self.enabled = bool(enabled)

    def raw(self, feat):
        h = np.tanh(feat @ self.W1 + self.b1)
        return np.tanh(h @ self.W2 + self.b2)

    def act(self, state, phase):
        """Residual dict for this node; all zeros when disabled (ablation)."""
        if not self.enabled:
            return {k: 0.0 for k in RESIDUAL_NAMES}
        r = self.raw(featurize(state, phase)) * RESIDUAL_LIMITS
        # only the residuals belonging to this node are live
        live = {'pregrasp': (0, 1, 2), 'descend': (0, 1, 2), 'close': (),
                'lift': (3,), 'air': (3, 4), 'reorient': (),
                'carry': (4,), 'lower': (4,)}.get(phase, ())
        return {k: (float(r[i]) if i in live else 0.0)
                for i, k in enumerate(RESIDUAL_NAMES)}

    def apply_to_action(self, action, state, phase):
        """Fold the residual into an expert 14-dim action (right arm block;
        call per arm with that arm's state/phase and slice offset)."""
        a = np.asarray(action, dtype=float).copy()
        res = self.act(state, phase)
        # action pos dims are ACT_POS=0.015 m/step increments: a one-step
        # offset correction is residual/0.015, clipped to the action range.
        # Callers applying it every step should divide by their horizon.
        a[0] = np.clip(a[0] + res['grasp_dx'] / 0.015, -1.0, 1.0)
        a[1] = np.clip(a[1] + res['grasp_dy'] / 0.015, -1.0, 1.0)
        a[2] = np.clip(a[2] + res['lift_dz'] / 0.015, -1.0, 1.0)
        a[5] = np.clip(a[5] + res['grasp_dyaw'] / 0.06, -1.0, 1.0)
        return a, res

    # ------------------------------------------------------------ training
    def fit_bc(self, feats, targets, epochs=200, lr=3e-3, seed=0):
        """BC on normalized residual targets in [-1, 1] (targets/limits)."""
        X = np.asarray(feats, dtype=float)
        Y = np.clip(np.asarray(targets, dtype=float) / RESIDUAL_LIMITS, -1, 1)
        rng = np.random.default_rng(seed)
        losses = []
        for _ in range(int(epochs)):
            idx = rng.permutation(len(X))
            tot = 0.0
            for i in idx:
                x, y = X[i], Y[i]
                h = np.tanh(x @ self.W1 + self.b1)
                out = np.tanh(h @ self.W2 + self.b2)
                err = out - y
                tot += float(np.mean(err ** 2))
                d_out = 2 * err / len(y) * (1 - out ** 2)
                dW2 = np.outer(h, d_out)
                dh = (self.W2 @ d_out) * (1 - h ** 2)
                self.W2 -= lr * dW2
                self.b2 -= lr * d_out
                self.W1 -= lr * np.outer(x, dh)
                self.b1 -= lr * dh
            losses.append(tot / max(1, len(X)))
        return losses

    def save(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def load(self, path):
        z = np.load(path)
        self.W1, self.b1, self.W2, self.b2 = z['W1'], z['b1'], z['W2'], z['b2']
        return self


def ablation_report(enabled_stats, disabled_stats):
    """Participation proof summary: model-on vs model-off success/crush."""
    def agg(stats):
        return {'episodes': len(stats),
                'success': round(float(np.mean(
                    [s['success'] for s in stats])), 3) if stats else None,
                'crush': round(float(np.mean(
                    [s['fail'] == 'crush' for s in stats])), 3) if stats else None}
    on, off = agg(enabled_stats), agg(disabled_stats)
    return {'model_on': on, 'model_off': off,
            'participation_delta': (None if on['success'] is None or
                                    off['success'] is None else
                                    round(on['success'] - off['success'], 3))}
