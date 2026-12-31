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
