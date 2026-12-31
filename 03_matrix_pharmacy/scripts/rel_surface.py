# -*- coding: utf-8 -*-
"""Relative-surface contact coordinates (v14, FastWhirl-inspired diagnostic).

FastWhirl (arXiv:2612.39492, feed summary 2026-12-30) recomputes finger
position/velocity relative to the object surface every step. We do NOT
adopt its differentiable world model or in-hand reorientation policy
(preliminary is MotrixSim with pose reading; orient is deferred). The
borrowed part is only the measurable quantity: where on the box surface
the pinch point sits, in the box's own frame, and how it slips between
samples. That turns the v13 descend force guard from "a finger pressed
something, retry with a blind lateral offset table" into "the contact
was +14 mm along the box lateral axis, so shift the retry pinch line
the other way by a bounded amount".

Pure numpy, no simulator import; synthetic-tested in test_v14.py.
Box frame convention matches the object map: `up` = box local +Z,
`front` = box local -Y direction in world (front marker faces -Y when
upright, psi = atan2(front_x, -front_y)); lateral = up x front.
"""
from __future__ import annotations

import numpy as np


def _unit(v, fallback):
    v = np.asarray(v, dtype=float).reshape(3)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return np.asarray(fallback, dtype=float)
    return v / n


def box_frame(center, up, front):
    """Return (center, axes) with axes rows = (lateral, front_back, up).

    front_back points from box centre toward the front face. Degenerate
    up/front (parallel) falls back to world axes instead of NaN, because
    a diagnostic must never crash the expert loop.
    """
    c = np.asarray(center, dtype=float).reshape(3)
    z = _unit(up, (0.0, 0.0, 1.0))
    f = _unit(front, (0.0, -1.0, 0.0))
    lat = np.cross(z, f)
    if float(np.linalg.norm(lat)) < 1e-6:
        lat = np.cross(z, (1.0, 0.0, 0.0))
    lat = _unit(lat, (1.0, 0.0, 0.0))
    fb = _unit(np.cross(lat, z), (0.0, -1.0, 0.0))
    # keep fb pointing roughly toward the perceived front face
    if float(fb @ f) < 0.0:
        fb = -fb
        lat = -lat
    return c, np.vstack([lat, fb, z])


def surface_coords(point, center, up, front):
    """Contact/pinch point in box frame: (lateral, front_back, up) metres
    relative to box centre. Lateral sign says which side of the pinch
    line the contact landed on -- the descend single-finger signature."""
    c, axes = box_frame(center, up, front)
    p = np.asarray(point, dtype=float).reshape(3)
    return axes @ (p - c)


def slip(prev_coords, cur_coords):
    """Slip vector (box frame, metres) between two surface samples and
    its magnitude. Positive lateral slip = contact migrating toward
    +lateral side of the box."""
    d = (np.asarray(cur_coords, dtype=float).reshape(3)
         - np.asarray(prev_coords, dtype=float).reshape(3))
    return d, float(np.linalg.norm(d))


def suggested_retry_offset(coords, min_off=0.004, max_off=0.016):
    """Bounded lateral retry offset (metres, box-lateral axis) opposing
    the observed contact side. Contact at +14 mm lateral -> shift pinch
    line -14 mm (clamped to the v13 search table range 4..16 mm so the
    retry stays inside the measured bin-wall clearance). Near-centre
    contact (<min_off) returns 0.0: no directional evidence, caller
    falls back to the blind offset table."""
    lat = float(np.asarray(coords, dtype=float).reshape(3)[0])
    if abs(lat) < min_off:
        return 0.0
    return float(-np.sign(lat) * min(abs(lat), max_off))


# ------------------------------------------------ v15 per-finger force side
# v14 small sample: lat sign from the pinch-point position estimate was
# mixed ~2:1 across sides -- position cannot tell which finger touched.
# Industry practice (tactile parallel grippers) decides the contact side
# from per-finger force: the loaded finger IS the contact side, first
# contact pauses that finger, and the retry/centre correction opposes
# the loaded side with magnitude scaled by the force difference
# (admittance-style). lat stays as a log-only cross-check.

def contact_side(f0, f1, ratio=0.35):
    """Index (0/1) of the single loaded finger, or None when both pads
    are loaded comparably (a real pinch) or neither is loaded."""
    f = [float(f0), float(f1)]
    i = 0 if f[0] >= f[1] else 1
    if f[i] <= 0.0 or f[1 - i] >= ratio * f[i]:
        return None
    return i


def force_directed_offset(f0, f1, finger_lat_signs,
                          min_off=0.003, max_off=0.008, diff_full=30.0):
    """Retry lateral offset (metres, box-lateral axis) opposing the
    force-loaded finger. Magnitude scales with the force difference:
    diff 0 -> min_off, diff >= diff_full -> max_off. v16: clamp cut
    16 -> 8 mm. The v15 gate-B regression (placed .96->.82, force
    .77->.64) traced to systematic overshoot: the guard fires only
    after fmax > 6/12 N sustained 3 steps under servo pressure, so
    diff >= 20 N (v15 full scale) was the common case and nearly
    every directed retry jumped the full 16 mm -- past the ~9 mm
    lateral slack the open finger links have before clipping the
    box end (see clutter_expert._refresh_grasp), guaranteeing a
    fresh single-finger contact on the other side. 8 mm matches the
    first step of the blind search table that gate B tolerated.
    finger_lat_signs[i] = sign of
    finger i's position along the box lateral axis (+1/-1), measured
    from finger geometry when available. No clear single-finger side
    -> 0.0, caller falls back to the blind offset table."""
    i = contact_side(f0, f1)
    if i is None:
        return 0.0
    sign = float(np.sign(float(finger_lat_signs[i]))) or 1.0
    diff = abs(float(f0) - float(f1))
    mag = min_off + (max_off - min_off) * min(diff / diff_full, 1.0)
    return float(-sign * mag)


def first_contact_pause(f0, f1, f_contact=1.0, ratio=0.35):
    """Close phase: one finger in contact, the other still free ->
    pause closing so the free finger can arrive instead of the loaded
    finger pushing the box off-centre (first-contact pause)."""
    i = contact_side(f0, f1, ratio=ratio)
    return i is not None and max(float(f0), float(f1)) > f_contact
