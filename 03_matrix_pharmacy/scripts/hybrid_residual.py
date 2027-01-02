# -*- coding: utf-8 -*-
"""Hybrid (v38, decision 2027-01-02: model_only sprint abandoned, safety-
constrained hybrid adopted): expert flow
with a learned residual model making real decisions at key nodes.

Contest rule: the model must participate in grasp/transport/place decision
or control; detection/position-only scores 0 on the model item. This module
is that participation, in its smallest honest form:

  decision nodes (expert phase -> model decision, bounded residual):
    pregrasp/descend : grasp offset (dx, dy in metres, dyaw in rad)
    lift/air         : lift-height delta (dz)
    carry/lower      : place correction (place_dxy, see below)
  v38 scope: active_nodes defaults to ('grasp', 'lift') -- every position
  channel is bounded by 2 cm (lift_dz was 3 cm in the skeleton, tightened);
  place_dxy stays wired but OFF unless active_nodes includes 'place'.
  hold phases (no new decision; the node's applied offset is HELD so the
  decision is not undone at the moment it matters):
    close   holds the grasp offset (else the expert's unshifted grasp_pos
            servo drags the TCP back while the fingers are closing)
    reorient holds lift_dz (the air-point height the model chose)
    release holds place_dxy (else the box is dragged across the pad while
            the gripper opens)
  every other phase (select/retreat/hold/done/...): no residual, applied
  offset bookkeeping reset to zero WITHOUT an unwind action -- the expert's
  next servo target absorbs the physical position, so unwinding in action
  space would double-correct and fight the expert.

  Why air carries lift_dz only, not place_dxy: air servos to the air point
  above the bin front edge, before reorient; the pad is not yet the target.
  A place correction there would fight the air-point/reorient geometry and
  then be applied a second time in carry/lower. Place correction starts in
  carry, the first phase whose expert target is the pad (place_high).

  place_dxy is the skeleton's single scalar place channel: it shifts the
  place target along the (+x, +y) diagonal, each axis bounded by the same
  2 cm limit. It cannot express an x-only or y-only correction; splitting
  it into place_dx/place_dy changes the model I/O dimension and is a
  separate decision (retrain), not silently done here.

Residual semantics -- target offset, NOT a per-step velocity:
  The expert servo emits a = (pos_des - tgt_pos) / pos_step (norm-clipped),
  and the env integrates tgt_pos += a * ACT_POS. Shifting the expert's
  target by an offset `off` is therefore exactly a += off / pos_step,
  sustained: as tgt_pos approaches pos_des + off the expert term shrinks
  and the equilibrium displacement is `off`, bounded. The old code added
  off / ACT_POS every step, which is the same formula with the wrong
  denominator: in descend (pos_step=0.10) the equilibrium offset was
  0.10/0.015 = 6.7x the intended residual, so the 2 cm cap was void.
  Here the applied offset is integrated toward the model's desired offset
  with a bounded per-step increment (MAX_OFFSET_STEP), clamped to
  RESIDUAL_LIMITS at all times, and the action add-on is
  applied / servo_step with its norm capped at 1.0. The norm cap matters:
  the expert clips its own action, so an add-on above 1.0 could outvote a
  saturated expert servo and push tgt_pos past the offset without bound.
  Consequence (honest limit of action-space addition): in deadbeat phases
  (servo_step == ACT_POS) the reachable offset saturates near ACT_POS
  (1.5 cm; less on a diagonal) and dyaw near ACT_ROT (0.06 rad), below the
  2 cm / 0.15 rad caps; the full caps are reachable in the low-gain phases
  (descend pos_step=0.10, lower pos_step=0.06). The caps are upper bounds,
  never exceeded -- see test_hybrid_residual.py closed-loop servo sims.

  Known integration caveat (needs sim verification, not fixable here
  without touching clutter_expert): expert phase transitions test
  _pos_err against the UNSHIFTED target (e.g. descend < 5 mm), so a large
  applied offset delays the transition until the phase timeout. Timeouts
  exist on every node phase, so this is slow, not a deadlock.

  model input : state feature vector (target pose up/front, TCP-object
                relative position, finger forces, gripper closure, phase
                one-hot) -- see featurize()
  model output: 5 bounded residuals, tanh-scaled to physical limits below
  training    : scripts/train_hybrid_residual.py -- weak-spot mining on
                expert rollouts (large |target yaw| / descend force /
                failure), then per-arm candidate-offset search on the same
                seed; the best-scoring bounded offset is the BC label for
                the grasp/lift node-entry features. --synthetic-smoke
                exercises collect-free fit without the simulator.
  ablation    : judgment set A-F plus attribution extras G/H/R
                (make_ablation_policy / scripts/eval_hybrid.py,
                paired seeds, current + extended distributions):
                  A expert    enabled=False, expert action bit-for-bit
                  B trained   loaded residual weights (grasp+lift)
                  C zero      wiring live, residual forced to zero
                  D untrained fresh random-init net, same architecture
                  E fixed     constant bounded offset (per-arm allowed)
                  F shuffled  trained weights, fixed feature permutation
                  G grasp-only / H lift-only  trained, one node only
                  R random    seeded random bounded residual
                Judgment (100 paired seeds, curriculum 1, per
                distribution): B force-caliber success (placed AND peak
                force <= 18 N) >= 50%, B strictly above max(C, D, E, F)
                on the same seeds (participation proof), extended
                B > A and current B >= A - 5 episodes; B vs A is also
                reported paired (win/loss counts), not hidden inside
                the 50% line -- the expert alone can clear 50% on easy
                cells, so B>=50% alone proves nothing about the model.
                G/H/R are attribution only and never substitute for a
                missing A-F mode. If B does not beat the controls, the
                model is decoration and must not be submitted as such.
  safety      : force guard -- while an arm's peak finger force is at/above
                FORCE_GUARD_N the desired residual is forced to zero and
                the applied offset decays back to the expert target at the
                bounded ramp rate (the residual never pushes into a
                loaded contact); non-finite features/outputs also zero
                the residual. Bounds above hold in every mode.

Wiring (wrapper; clutter_expert is not modified):

    from clutter_expert import ClutterExpert
    from hybrid_residual import ResidualPolicy, HybridExpert

    expert = ClutterExpert(env)
    policy = ResidualPolicy(enabled=True)
    policy.load(weights_path)          # optional; omit for a fresh net
    hybrid = HybridExpert(expert, policy)
    hybrid.reset()
    while not env.done:
        action = hybrid.act(env)       # 14-dim, residual folded in per arm
        obs, r, done, info = env.step(action)
    # ablation run: ResidualPolicy(enabled=False) or hybrid.set_enabled(False)
    # per-step records: hybrid.last_residuals / hybrid.last_applied (per side)

Pure NumPy, no simulator import: unit-testable anywhere.
"""
from __future__ import annotations

import numpy as np

# physical residual bounds (metres / radians); small on purpose: the model
# corrects, the expert carries the safety case
RESIDUAL_LIMITS = np.array([0.02, 0.02, 0.15, 0.02, 0.02])  # dx dy dyaw dz dplace (all pos <= 2 cm)
RESIDUAL_NAMES = ('grasp_dx', 'grasp_dy', 'grasp_dyaw', 'lift_dz', 'place_dxy')
PHASES = ('pregrasp', 'descend', 'close', 'lift', 'air', 'reorient',
          'carry', 'lower')
FEAT_DIM = 3 + 3 + 2 + 2 + 1 + len(PHASES)  # rel pos, up/front cos+peakF, sin/cos target yaw, forces, grip, phase
FORCE_GUARD_N = 12.0   # residual decays to expert target at/above this finger force
DEFAULT_ACTIVE_NODES = ('grasp', 'lift')

# action-space constants mirrored from clutter_env (importing it would pull
# in the simulator; keep in sync if they ever change)
ACT_POS = 0.015          # m per control step at action 1.0
ACT_ROT = 0.06           # rad per control step at action 1.0
SIDES = ('right', 'left')  # 14-dim action: right arm 0:7, left arm 7:14

# decision nodes: phase -> (node name, live residual indices). Single source
# of truth for act() scoping and the offset servo; keep in sync with the
# module docstring / design doc node table.
NODE_OF_PHASE = {
    'pregrasp': 'grasp', 'descend': 'grasp',
    'lift': 'lift', 'air': 'lift',
    'carry': 'place', 'lower': 'place',
}
NODE_RESIDUALS = {
    'grasp': (0, 1, 2),   # grasp_dx, grasp_dy, grasp_dyaw
    'lift': (3,),         # lift_dz
    'place': (4,),        # place_dxy
}
# phases that hold (do not update) the preceding node's applied offset
HOLD_NODE_OF_PHASE = {'close': 'grasp', 'reorient': 'lift', 'release': 'place'}

# effective expert servo pos_step per phase: clutter_expert._servo clamps
# pos_step to >= ACT_POS, so values below ACT_POS in the expert (lift 0.004,
# air/reorient 0.006, carry 0.008, close/release 0.006/0.003) all behave as
# ACT_POS. descend stage 1 (hover) uses 0.020, stage 2 uses 0.10; the
# wrapper passes the stage-correct value, the table default is stage 2
# (under-offsets during hover, the safe direction).
PHASE_SERVO_STEP = {
    'pregrasp': ACT_POS, 'descend': 0.10, 'close': ACT_POS,
    'lift': ACT_POS, 'air': ACT_POS, 'reorient': ACT_POS,
    'carry': ACT_POS, 'lower': 0.06, 'release': ACT_POS,
}
DESCEND_HOVER_SERVO_STEP = 0.020

# max change of the applied offset per control step (50 Hz): full 2 cm in
# ~7 steps, dyaw 0.15 rad in 15. Bounds how fast the
# shifted target can move, independent of how fast the model output flips.
MAX_OFFSET_STEP = np.array([0.003, 0.003, 0.01, 0.003, 0.003])


def featurize(state, phase):
    """state: SkillEnv._state()-style dict plus optional rel_pos/forces/grip."""
    rel = np.asarray(state.get('rel_pos', np.zeros(3)), dtype=float)[:3]
    forces = np.asarray(state.get('forces', np.zeros(2)), dtype=float)[:2]
    onehot = np.zeros(len(PHASES))
    if phase in PHASES:
        onehot[PHASES.index(phase)] = 1.0
    # signed target yaw: cos_front alone cannot tell +yaw from -yaw, which
    # is exactly the expert's large-yaw weak spot; sin/cos pair can.
    yaw = float(state.get('target_yaw', 0.0) or 0.0)
    return np.concatenate([
        np.clip(rel / 0.20, -1.5, 1.5),
        [float(state.get('up_z', 1.0)), float(state.get('cos_front', 1.0)),
         float(state.get('peak_force', 0.0)) / 18.0],
        [float(np.sin(yaw)), float(np.cos(yaw))],
        np.clip(forces / 15.0, 0.0, 1.5),
        [float(state.get('grip_frac', 0.0))],
        onehot,
    ]).astype(float)


class OffsetServo:
    """Per-arm applied-offset integrator (target-offset / position-servo).

    Holds the currently applied residual offset (physical units, one entry
    per residual channel). Each decision step it moves the applied offset
    toward the model's desired offset by at most MAX_OFFSET_STEP, clamped
    to RESIDUAL_LIMITS; hold phases freeze it; leaving the node (or jumping
    to another node / a non-node phase) resets the bookkeeping to zero with
    no unwind action (see module docstring).
    """

    def __init__(self):
        self.applied = np.zeros(len(RESIDUAL_LIMITS))
        self.node = None
        self.phase = None

    def reset(self):
        self.applied[:] = 0.0
        self.node = None
        self.phase = None

    def snapshot(self):
        return {'applied': self.applied.copy(), 'node': self.node,
                'phase': self.phase}

    def restore(self, snap):
        self.applied = np.asarray(snap['applied'], dtype=float).copy()
        self.node = snap.get('node')
        self.phase = snap.get('phase')

    def update(self, desired, phase):
        """Advance one step. desired: residual dict (or array) for this phase.
        Returns the applied offset array (copy)."""
        self.phase = phase
        node = NODE_OF_PHASE.get(phase)
        if node is None:
            hold = HOLD_NODE_OF_PHASE.get(phase)
            if hold is not None and self.node == hold:
                return self.applied.copy()      # hold: freeze applied offset
            self.reset()
            self.phase = phase
            return self.applied.copy()
        if node != self.node:
            # new node: previous node's offset does not carry over; start
            # this node's channels from zero and ramp (smooth entry)
            self.applied[:] = 0.0
            self.node = node
        if isinstance(desired, dict):
            want = np.array([float(desired.get(k, 0.0))
                             for k in RESIDUAL_NAMES], dtype=float)
        else:
            want = np.asarray(desired, dtype=float).copy()
        want = np.clip(want, -RESIDUAL_LIMITS, RESIDUAL_LIMITS)
        live = NODE_RESIDUALS[node]
        for i in range(len(RESIDUAL_LIMITS)):
            if i in live:
                delta = float(np.clip(want[i] - self.applied[i],
                                      -MAX_OFFSET_STEP[i], MAX_OFFSET_STEP[i]))
                self.applied[i] += delta
            else:
                self.applied[i] = 0.0
        self.applied[:] = np.clip(self.applied, -RESIDUAL_LIMITS,
                                  RESIDUAL_LIMITS)
        return self.applied.copy()

    def action_add(self, servo_step):
        """Action-space add-on for the applied offset: (pos_add[3], yaw_add).

        pos_add = applied_pos / servo_step (target-shift identity, see
        module docstring), norm-capped at 1.0 so it can never outvote a
        saturated expert servo; yaw_add likewise capped at 1.0.
        place_dxy feeds both x and y (diagonal place correction).
        """
        ps = max(float(servo_step), ACT_POS)
        pos = np.array([self.applied[0] + self.applied[4],
                        self.applied[1] + self.applied[4],
                        self.applied[3]], dtype=float) / ps
        n = float(np.linalg.norm(pos))
        if n > 1.0:
            pos = pos / n
        yaw = float(np.clip(self.applied[2] / ACT_ROT, -1.0, 1.0))
        return pos, yaw

    def applied_dict(self):
        return {k: float(self.applied[i])
                for i, k in enumerate(RESIDUAL_NAMES)}


class ResidualPolicy:
    """Tiny MLP: featurize(state, phase) -> bounded residual vector.

    Owns one OffsetServo per arm key ('right'/'left' by default), so the
    two arms' applied offsets integrate independently even though they
    share the network.
    """

    MODES = ('trained', 'zero', 'untrained', 'fixed', 'shuffled', 'random')

    def __init__(self, hidden=64, seed=0, enabled=True, mode='trained',
                 active_nodes=DEFAULT_ACTIVE_NODES, fixed_residual=None,
                 shuffle_seed=12345, force_guard_n=FORCE_GUARD_N):
        if mode not in self.MODES:
            raise ValueError('unknown residual mode %r (want %s)'
                             % (mode, '/'.join(self.MODES)))
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / FEAT_DIM), (FEAT_DIM, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 0.01, (hidden, len(RESIDUAL_LIMITS)))
        self.b2 = np.zeros(len(RESIDUAL_LIMITS))
        self.enabled = bool(enabled)
        self.mode = mode
        self.active_nodes = tuple(active_nodes)
        # fixed mode: one residual dict, or {side: residual dict} per arm
        self.fixed_residual = fixed_residual or {}
        self.force_guard_n = float(force_guard_n)
        # shuffled mode: one fixed permutation for the whole run, so the
        # control destroys feature identity without adding per-step noise
        self._perm = np.random.default_rng(shuffle_seed).permutation(FEAT_DIM)
        self._rng = np.random.default_rng(seed + 777)  # random-mode stream
        self.fit_history = {}
        self._servos = {}

    def _live_indices(self, phase):
        node = NODE_OF_PHASE.get(phase)
        if node is None or node not in self.active_nodes:
            return ()
        return NODE_RESIDUALS[node]

    def _fixed_for(self, arm):
        f = self.fixed_residual
        if f and all(isinstance(v, dict) for v in f.values()):
            return f.get(arm) or {}
        return f

    # ------------------------------------------------------------ servo state
    def _servo(self, arm):
        if arm not in self._servos:
            self._servos[arm] = OffsetServo()
        return self._servos[arm]

    def reset(self, arm=None):
        """Clear applied-offset state (one arm, or all). Call at episode
        reset; phase transitions also reset automatically per node."""
        if arm is None:
            for s in self._servos.values():
                s.reset()
        else:
            self._servo(arm).reset()

    def set_enabled(self, flag):
        self.enabled = bool(flag)
        if not self.enabled:
            self.reset()   # ablation: no residual state may leak through

    def applied_offset(self, arm='right'):
        """Currently applied offset dict for an arm (zeros if untouched)."""
        return self._servo(arm).applied_dict()

    def snapshot(self):
        return {arm: s.snapshot() for arm, s in self._servos.items()}

    def restore(self, snap):
        self._servos = {}
        for arm, s in (snap or {}).items():
            servo = OffsetServo()
            servo.restore(s)
            self._servos[arm] = servo

    # ------------------------------------------------------------ inference
    def raw(self, feat):
        h = np.tanh(feat @ self.W1 + self.b1)
        return np.tanh(h @ self.W2 + self.b2)

    def act(self, state, phase, arm='right'):
        """Desired residual dict for this node; all zeros when disabled
        (ablation A), in zero mode (C), and for channels outside the
        phase's active decision node. This is the DESIRED offset;
        apply_to_action integrates the applied offset toward it with
        bounded steps."""
        zero = {k: 0.0 for k in RESIDUAL_NAMES}
        if not self.enabled or self.mode == 'zero':
            return zero
        live = self._live_indices(phase)
        if not live:
            return zero
        if self.mode == 'random':
            r = self._rng.uniform(-1, 1, len(RESIDUAL_LIMITS)) * RESIDUAL_LIMITS
            return {k: (float(r[i]) if i in live else 0.0)
                    for i, k in enumerate(RESIDUAL_NAMES)}
        if self.mode == 'fixed':
            f = self._fixed_for(arm)
            return {k: (float(np.clip(f.get(k, 0.0), -RESIDUAL_LIMITS[i],
                                      RESIDUAL_LIMITS[i])) if i in live
                        else 0.0)
                    for i, k in enumerate(RESIDUAL_NAMES)}
        feat = featurize(state, phase)
        if not np.all(np.isfinite(feat)):
            return zero
        if self.mode == 'shuffled':
            feat = feat[self._perm]
        r = self.raw(feat) * RESIDUAL_LIMITS
        if not np.all(np.isfinite(r)):
            return zero
        return {k: (float(r[i]) if i in live else 0.0)
                for i, k in enumerate(RESIDUAL_NAMES)}

    def apply_to_action(self, action, state, phase, arm='right', offset=0,
                        servo_step=None):
        """Fold the residual into an expert action, one arm at a time.

        action: 7-dim arm block (offset=0) or the full 14-dim action with
        offset=0 (right) / 7 (left). Only pos dims [0:3] and yaw dim [5] of
        that arm's block are touched; roll/pitch/gripper pass through.
        servo_step: the expert servo pos_step in effect this phase
        (default PHASE_SERVO_STEP[phase]); the wrapper passes the
        stage-correct descend value. Returns (action, desired_residual).
        Disabled: returns the action unchanged (values bit-for-bit) and
        clears the arm's applied offset.
        """
        a = np.asarray(action, dtype=float).copy()
        offset = int(offset)
        if a.ndim != 1 or len(a) < offset + 7:
            raise ValueError('action too short for offset %d: shape %r'
                             % (offset, a.shape))
        if not self.enabled:
            self._servo(arm).reset()
            return a, {k: 0.0 for k in RESIDUAL_NAMES}
        res = self.act(state, phase, arm=arm)
        # safety: never push a residual into a loaded contact; decay the
        # applied offset back to the expert target instead (bounded ramp)
        try:
            peak_f = float(state.get('peak_force', 0.0))
        except Exception:
            peak_f = float('nan')
        if not np.isfinite(peak_f) or peak_f >= self.force_guard_n:
            res = {k: 0.0 for k in RESIDUAL_NAMES}
        servo = self._servo(arm)
        servo.update(res, phase)
        if servo_step is None:
            servo_step = PHASE_SERVO_STEP.get(phase, ACT_POS)
        pos_add, yaw_add = servo.action_add(servo_step)
        a[offset:offset + 3] = np.clip(a[offset:offset + 3] + pos_add,
                                       -1.0, 1.0)
        a[offset + 5] = float(np.clip(a[offset + 5] + yaw_add, -1.0, 1.0))
        return a, res

    # ------------------------------------------------------------ training
    def fit_bc(self, feats, targets, epochs=200, lr=3e-3, seed=0,
               weights=None, val_frac=0.2, batch=64, l2=1e-4):
        """BC on residual targets (physical units; normalized by limits).

        Vectorized minibatch Adam with per-sample weights (weak-spot /
        improvement samples weigh more than expert-success zero labels)
        and a held-out val split; returns train losses, full history in
        self.fit_history. Deterministic given seed."""
        X = np.asarray(feats, dtype=float)
        Y = np.clip(np.asarray(targets, dtype=float) / RESIDUAL_LIMITS, -1, 1)
        if X.ndim != 2 or X.shape[1] != FEAT_DIM or Y.shape != (len(X), len(RESIDUAL_LIMITS)):
            raise ValueError('fit_bc shapes: X %r Y %r' % (X.shape, Y.shape))
        w = (np.ones(len(X)) if weights is None
             else np.asarray(weights, dtype=float).copy())
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(X))
        n_val = int(round(val_frac * len(X))) if len(X) >= 10 else 0
        val_idx, tr_idx = idx[:n_val], idx[n_val:]
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(q) for q in params]
        v = [np.zeros_like(q) for q in params]
        step = 0
        losses, val_losses = [], []

        def mse(idxs):
            if len(idxs) == 0:
                return float('nan')
            out = np.tanh(np.tanh(X[idxs] @ self.W1 + self.b1) @ self.W2 + self.b2)
            return float(np.average(np.mean((out - Y[idxs]) ** 2, axis=1),
                                    weights=w[idxs]))

        for _ in range(int(epochs)):
            rng.shuffle(tr_idx)
            for i in range(0, len(tr_idx), batch):
                b = tr_idx[i:i + batch]
                xb, yb, wb = X[b], Y[b], w[b]
                wb = wb / max(wb.sum(), 1e-12)
                h = np.tanh(xb @ self.W1 + self.b1)
                out = np.tanh(h @ self.W2 + self.b2)
                d_out = (2.0 * (out - yb) / len(RESIDUAL_LIMITS)
                         * (1 - out ** 2) * wb[:, None])
                grads = [xb.T @ ((d_out @ self.W2.T) * (1 - h ** 2))
                         + l2 * self.W1,
                         ((d_out @ self.W2.T) * (1 - h ** 2)).sum(axis=0),
                         h.T @ d_out + l2 * self.W2,
                         d_out.sum(axis=0)]
                step += 1
                for j in range(4):
                    m[j] = 0.9 * m[j] + 0.1 * grads[j]
                    v[j] = 0.999 * v[j] + 0.001 * grads[j] ** 2
                    params[j] -= (lr * (m[j] / (1 - 0.9 ** step))
                                  / (np.sqrt(v[j] / (1 - 0.999 ** step)) + 1e-8))
                self.W1, self.b1, self.W2, self.b2 = params
            losses.append(mse(tr_idx))
            val_losses.append(mse(val_idx))
        self.fit_history = {'train': losses, 'val': val_losses,
                            'n': int(len(X)), 'n_val': int(n_val)}
        return losses

    def save(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                 feat_dim=np.array([FEAT_DIM]),
                 limits=RESIDUAL_LIMITS,
                 active_nodes=np.array(list(self.active_nodes)))

    def load(self, path):
        z = np.load(path)
        if 'feat_dim' in z and int(z['feat_dim'][0]) != FEAT_DIM:
            raise ValueError('weights feat_dim %s != current %d; retrain'
                             % (z['feat_dim'], FEAT_DIM))
        self.W1, self.b1, self.W2, self.b2 = z['W1'], z['b1'], z['W2'], z['b2']
        if 'active_nodes' in z:
            self.active_nodes = tuple(str(x) for x in z['active_nodes'])
        return self


def expert_arm_state(env, arm):
    """Featurize-ready state dict for one expert arm, sensor-side only:
    expert target estimate / slot, env TCP, finger forces, gripper encoder,
    held-object estimate. No simulator ground truth. Defensive getattr so
    partial fakes (tests) and env variants degrade to neutral features."""
    side = getattr(arm, 'side', 'right')
    phase = getattr(arm, 'phase', 'select')
    tcp = np.asarray(getattr(env, 'tcp', {}).get(side, np.zeros(3)),
                     dtype=float)[:3]
    forces = np.asarray(getattr(env, 'forces', {}).get(side, np.zeros(2)),
                        dtype=float)[:2]
    grip_q = float(getattr(env, 'grip_q', {}).get(side, 0.0))
    up_z, cos_front, target_yaw = 1.0, 1.0, 0.0
    target = getattr(arm, 'target', None)
    if isinstance(target, dict):
        if target.get('up') is not None:
            up_z = float(np.asarray(target['up'], dtype=float)[2])
        if target.get('front') is not None:
            # front = -R[:,1], so cos_front = R[1,1] = -front[1];
            # upright R=rot_z(yaw) gives front=(sin yaw, -cos yaw, 0)
            front = np.asarray(target['front'], dtype=float)
            cos_front = float(-front[1])
            target_yaw = float(np.arctan2(front[0], -front[1]))
    held = getattr(env, 'held_est', {}).get(side) or {}
    if held.get('active') and held.get('R') is not None:
        R = np.asarray(held['R'], dtype=float)
        up_z, cos_front = float(R[2, 2]), float(R[1, 1])
        target_yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    rel_pos = np.zeros(3)
    slot = getattr(arm, 'slot', None)
    if phase in ('carry', 'lower', 'release') and isinstance(slot, dict) \
            and slot.get('xy') is not None:
        rel_pos = np.array([float(slot['xy'][0]) - tcp[0],
                            float(slot['xy'][1]) - tcp[1],
                            float(slot.get('z', tcp[2])) - tcp[2]])
    elif isinstance(target, dict) and target.get('center') is not None:
        rel_pos = np.asarray(target['center'], dtype=float)[:3] - tcp
    return {
        'rel_pos': rel_pos,
        'up_z': up_z,
        'cos_front': cos_front,
        'target_yaw': target_yaw,
        'peak_force': float(forces.max()) if len(forces) else 0.0,
        'forces': forces,
        # same normalisation the env obs uses for gripper closure
        'grip_frac': float(np.clip((grip_q - 0.05) / 0.45, 0.0, 1.0)),
    }


class HybridExpert:
    """Wrapper: ClutterExpert + ResidualPolicy, clutter_expert unmodified.

    act(env) captures each arm's phase/state BEFORE the expert step (the
    expert may _goto the next phase while computing this step's action;
    the residual must match the phase the action was computed under), then
    folds each arm's residual into its 7-dim block of the 14-dim action.
    advance=False returns the pure expert action and does not advance the
    residual servos (DAgger labelling: state machines move only on steps
    whose action is actually executed). enabled=False (ablation) returns
    the expert action bit-for-bit. Unknown attributes delegate to the
    wrapped expert (phase, failed, arms, log, ...).
    """

    def __init__(self, expert, policy=None, enabled=None):
        self.expert = expert
        self.policy = policy if policy is not None else ResidualPolicy()
        if enabled is not None:
            self.policy.set_enabled(enabled)
        self.last_residuals = {s: {k: 0.0 for k in RESIDUAL_NAMES}
                               for s in SIDES}
        self.last_applied = {s: {k: 0.0 for k in RESIDUAL_NAMES}
                             for s in SIDES}

    def __getattr__(self, name):
        # only called for attributes not found on the wrapper itself
        expert = self.__dict__.get('expert')
        if expert is None:
            raise AttributeError(name)
        return getattr(expert, name)

    @property
    def enabled(self):
        return self.policy.enabled

    def set_enabled(self, flag):
        self.policy.set_enabled(flag)

    def reset(self):
        self.expert.reset()
        self.policy.reset()
        self.last_residuals = {s: {k: 0.0 for k in RESIDUAL_NAMES}
                               for s in SIDES}
        self.last_applied = {s: {k: 0.0 for k in RESIDUAL_NAMES}
                             for s in SIDES}

    def snapshot(self):
        return {'expert': self.expert.snapshot(),
                'policy': self.policy.snapshot()}

    def restore(self, snap):
        self.expert.restore(snap['expert'])
        self.policy.restore(snap.get('policy'))

    def act(self, env, advance=True):
        if not advance or not self.policy.enabled:
            return self.expert.act(env, advance=advance)
        # capture phase/state/servo_step before the expert mutates phases
        pre = {}
        for side in SIDES:
            arm = self.expert.arms[side]
            phase = arm.phase
            servo_step = PHASE_SERVO_STEP.get(phase, ACT_POS)
            if phase == 'descend' and getattr(arm, 'desc_stage', 1) == 0:
                servo_step = DESCEND_HOVER_SERVO_STEP
            pre[side] = (phase, expert_arm_state(env, arm), servo_step)
        action = np.asarray(self.expert.act(env, advance=True),
                            dtype=float).copy()
        for i, side in enumerate(SIDES):
            phase, state, servo_step = pre[side]
            action, res = self.policy.apply_to_action(
                action, state, phase, arm=side, offset=i * 7,
                servo_step=servo_step)
            self.last_residuals[side] = res
            self.last_applied[side] = self.policy.applied_offset(side)
        return action


ABLATION_MODES = {
    'A': 'expert (residual disabled, bit-for-bit expert action)',
    'B': 'trained residual weights',
    'C': 'zero residual (wiring live, output forced to zero)',
    'D': 'untrained residual (fresh random init, same architecture)',
    'E': 'fixed constant bounded residual',
    'F': 'shuffled-observation trained residual (fixed feature permutation)',
    # attribution extras beyond the A-F judgment set
    'G': 'trained residual, grasp node only',
    'H': 'trained residual, lift node only',
    'R': 'random bounded residual (seeded stream, same limits/ramp)',
}
# mode E default: half-limit positive offset on every live channel; a real
# constant the trained net must beat, not a strawman zero
DEFAULT_FIXED_RESIDUAL = {'grasp_dx': 0.01, 'grasp_dy': 0.01,
                          'grasp_dyaw': 0.05, 'lift_dz': 0.01,
                          'place_dxy': 0.01}


def make_ablation_policy(letter, weights=None, seed=0, fixed_residual=None,
                         active_nodes=DEFAULT_ACTIVE_NODES):
    """ResidualPolicy for an ablation letter (see ABLATION_MODES:
    judgment set A-F, attribution extras G/H/R).

    B/F require weights (path); D deliberately ignores weights and uses a
    fresh init at the same seed the trained net started from, so B vs D
    isolates training, not architecture or init luck."""
    letter = str(letter).upper()
    if letter not in ABLATION_MODES:
        raise ValueError('unknown ablation %r (want A-F/G/H/R)' % letter)
    if letter == 'R':
        return ResidualPolicy(seed=seed, mode='random',
                              active_nodes=active_nodes)
    if letter in ('G', 'H'):
        if not weights:
            raise ValueError('ablation %s needs trained weights path' % letter)
        pol = ResidualPolicy(seed=seed, mode='trained',
                             active_nodes=('grasp',) if letter == 'G'
                             else ('lift',))
        pol.load(weights)
        pol.active_nodes = ('grasp',) if letter == 'G' else ('lift',)
        return pol
    if letter == 'A':
        return ResidualPolicy(seed=seed, enabled=False,
                              active_nodes=active_nodes)
    if letter == 'C':
        return ResidualPolicy(seed=seed, mode='zero',
                              active_nodes=active_nodes)
    if letter == 'D':
        return ResidualPolicy(seed=seed, mode='untrained',
                              active_nodes=active_nodes)
    if letter == 'E':
        return ResidualPolicy(seed=seed, mode='fixed',
                              fixed_residual=fixed_residual
                              or dict(DEFAULT_FIXED_RESIDUAL),
                              active_nodes=active_nodes)
    if not weights:
        raise ValueError('ablation %s needs trained weights path' % letter)
    pol = ResidualPolicy(seed=seed,
                         mode='trained' if letter == 'B' else 'shuffled',
                         active_nodes=active_nodes)
    pol.load(weights)
    return pol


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
