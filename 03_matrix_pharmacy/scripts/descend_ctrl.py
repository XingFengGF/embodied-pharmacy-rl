# -*- coding: utf-8 -*-
"""v20 descend contact-spike prevention (pure functions).

55号回传: 11 spike events ALL in descend, single-step 0 -> 57 N,
cmd=0 (gripper not closing). The spike is the ARM pressing a finger
into the box top / rigid contact during descend, not the pinch.
Close-side curves (v17-v19) structurally cannot touch it.

Three levers, each independently ablatable in the expert:
  speed   -- staged hard cap on TCP step magnitude (m/step). v19
             final gain still allowed ~3.3 mm/step and one step
             jumped 50 N+; the final 10 mm now caps at 0.4 mm/step
             (an order of magnitude down), so one-step penetration
             -- and with linear contact stiffness the force jump --
             shrinks proportionally.
  contact -- immediate stop/retreat at fmax > 1.5 N (any pad load
             with the gripper open is a collision), instead of the
             v13 guard's 3 sustained steps above 6/12 N, by which
             time the peak is already recorded and repeat spikes
             (4 events in one episode, 55号) have fired.
  height  -- grasp-z floor from the top-face estimate: the TCP
             target never sits more than 3 mm below the upright
             top-derived pinch height, so a biased-low centre
             estimate cannot drive the finger that much deeper
             into the box top. Raise is capped at +8 mm so the
             pinch stays on the side face.
"""

# staged TCP step caps by distance to the grasp point (m -> m/step)
CAP_BANDS = ((0.040, 0.0075), (0.025, 0.003), (0.010, 0.001),
             (0.0, 0.0004))
HOVER_CAP = 0.003          # stage-0 transit cap (m/step)
CONTACT_STOP_N = 1.5       # immediate stop threshold (N)
HEIGHT_TOL = 0.003         # allowed below top-derived pinch z (m)
HEIGHT_MAX_RAISE = 0.008   # cap on the floor correction (m)
DESCEND_TIMEOUT_V20 = 240  # was 140; slow final approach budget
DESCEND_TIMEOUT_V19 = 140


def step_cap(err_m):
    """Hard cap on TCP step magnitude for stage-2 final descent."""
    err = abs(float(err_m))
    for lo, cap in CAP_BANDS:
        if err > lo:
            return cap
    return CAP_BANDS[-1][1]


def contact_stop(fmax, thresh=CONTACT_STOP_N):
    """True -> stop descend now (retreat + directed-offset retry)."""
    return float(fmax) > float(thresh)


def grasp_z_floor(z, top_z, half_h, z_off, up_z):
    """Floor the grasp TCP z at the top-derived pinch height.

    Only for reasonably upright boxes (up_z >= 0.30; side-lying has
    its own +6 mm rule in the expert). top_z None -> unchanged."""
    z = float(z)
    if top_z is None or float(up_z) < 0.30:
        return z
    floor = float(top_z) - float(half_h) + float(z_off) - HEIGHT_TOL
    if z >= floor:
        return z
    return min(floor, z + HEIGHT_MAX_RAISE)


def descend_timeout(speed_on):
    return DESCEND_TIMEOUT_V20 if speed_on else DESCEND_TIMEOUT_V19


def approach_steps_estimate(dist_m=0.070):
    """Rough stage-2 step count from hover distance under the caps
    (cap-limited, ignoring gain decay): budget sanity for docs."""
    steps, d = 0, float(dist_m)
    bands = [(0.040, 0.0075), (0.025, 0.003), (0.010, 0.001),
             (0.005, 0.0004)]
    for lo, cap in bands:
        if d > lo:
            steps += (d - lo) / cap
            d = lo
    return steps
