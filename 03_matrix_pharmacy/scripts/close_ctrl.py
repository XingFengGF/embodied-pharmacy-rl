# -*- coding: utf-8 -*-
"""v17 close-phase gripper force-control curve (pure, no simulator import).

Why: grasp gate B (v16) placed 0.96 but force caliber only 0.76,
24/100 episodes over 18 N, peak phase close 76 / descend 24,
peak-force p95 59 N. The v12-v16 close loop is reactive: it ramps
the command first, then backs off 0.03 when fmax > f_hi (8 N) with
a free second finger, 0.04 when fmax > f_safe (10 N), and aborts
the attempt at f_abort = min(0.85*18, 1.25*10) = 12.5 N. A p95 of
59 N means the force jumps past every one of those thresholds
within one or two steps -- by the time a backoff is computed the
spike has already happened. Reaction cannot fix a one-step spike;
the approach to contact has to be slower where a spike is
predictable. This module is that preventive curve:

  * No contact (fmax <= 2 N, or <= 1 N when |rel_yaw| >= 10 deg
    predicts a corner-first contact): ramp unchanged from v12-v16
    (0.015/step, 0.008 side-lying, scaled by rel_yaw with the same
    0.35 floor). Gate A (yaw ~ 0, no contact until the pinch) is
    bit-identical on this segment.
  * Contact (any finger past the contact threshold): ramp scaled
    down by force asymmetry (fmax-fmin)/fmax and by |rel_yaw|.
    A balanced pinch (fmin ~ fmax, the gate-A path) keeps
    scale ~ 1 at yaw ~ 0, so the normal close is unchanged; a
    single loaded finger creeps at a floor rate instead of driving
    the corner in, giving the box steps to pivot/slide and the
    free pad steps to arrive.
  * Corner contact early intervention: fmax > 5 N with
    fmin < 0.35*fmax (v12 waited for fmax > f_hi = 8 N) freezes
    the ramp and backs the command off a small step (0.01; the
    v12 0.03 backoff still applies above f_hi, 0.04 above
    f_safe). Intervening at 5 N leaves 13 N of headroom to the
    18 N crush line instead of 10 N, and -- more importantly --
    the creep above means the command velocity at intervention
    is far lower than the v16 ramp.
  * Force-rise-rate freeze: dfmax/dt > 3 N/step while in contact
    freezes the ramp for that step (no backoff: a fast rise that
    is balanced is the pinch seating, it just must not be fed
    another ramp step until it settles).

The caller keeps the f_abort retry and the reached/hold logic
unchanged. Ablation: EPR_CLOSE_V17=0 in clutter_expert restores
the exact v16 close path. Synthetic-tested in test_v17.py.
"""
from __future__ import annotations

import math

# contact thresholds (N)
CONTACT_F = 2.0            # any finger above this = contact segment
CONTACT_F_YAW = 1.0        # earlier when rel_yaw predicts corner contact
YAW_PREDICT_RAD = math.radians(10.0)
# corner early intervention (v12: fmax > f_hi=8 N; v17: 5 N)
CORNER_F = 5.0
CORNER_RATIO = 0.35        # fmin < ratio * fmax = free second finger
CORNER_BACKOFF = 0.01      # small backoff in the 5..f_hi band
CORNER_BACKOFF_HI = 0.03   # v12 backoff above f_hi (unchanged)
SAFE_BACKOFF = 0.04        # v12 backoff above f_safe (unchanged)
# force-rise-rate freeze (N/step, contact segment only)
DF_FREEZE_N = 3.0
# contact-segment ramp scaling
ASYM_SLOW = 0.85           # scale -= ASYM_SLOW * asymmetry (0..1)
YAW_SLOW = 0.5             # scale *= 1 - YAW_SLOW*min(|yaw|/0.30, 1)
YAW_SLOW_REF = 0.30        # rad; gate-B yaw_range
RAMP_FLOOR = 0.0012        # creep floor: never fully stall in contact
# v19: v18 gate B showed the curve intervening (mean 10.92 steps/ep,
# corner 49, df 6) with ZERO summary change vs v16 and over_safe never
# hit in 100 episodes while 24 exceeded 18 N. Forces are sampled once
# per 50 Hz control step after 5 physics substeps, and the expert
# decides on the PREVIOUS sample: a corner spike crosses contact ->
# corner -> safe -> crush inside one 20 ms sample interval, so every
# reactive threshold is evaluated only after the peak is recorded.
# over_safe=0 with peak phase close 76/100 is the signature: balanced
# force never sits in the (10,18] band at a decision sample; spikes
# are corner-type one-sample jumps. v19 therefore moves prevention
# BEFORE contact (predictive ramp cap by rel_yaw), lowers thresholds
# so the sample before the jump is more likely already intervening,
# and hard-caps cmd rate where a jump is predictable. Each piece has
# its own ablation flag; defaults in close_ramp keep v17 behaviour.
CORNER_F_V19 = 3.5
CONTACT_F_V19 = 1.2
CONTACT_F_YAW_V19 = 0.6
DF_FREEZE_N_V19 = 1.5
RAMP_FLOOR_V19 = 0.0006
CORNER_BACKOFF_V19 = 0.02
PREDICT_YAW_RAD = math.radians(8.0)   # corner-first contact likely
PREDICT_RAMP_CAP = 0.003              # free-segment cap when predicted
RATE_CAP_YAW = 0.0035                 # cmd/step cap, |rel_yaw|>=8 deg
# v28 (80号 extended退化19-20pp, timeout12/50, close_steps
# 105.1 vs current75.7, 尖峰0): extended yaw+-0.45rad, hand
# clamp +-8deg -> rel_yaw up to 17.8deg, P(rel>=8deg)=38%
# (current yaw+-0.30: 7%). At rel>=8deg the v19 predict cap
# 0.003 governs the WHOLE free close segment: cmd 0->~0.29
# (contact, projected width 25cos+100sin mm) takes ~97 steps
# before any contact, vs ~30 at base ramp. The cap bought
# spike insurance that extended never claimed (尖峰0/50,
# p95 9.77N) and paid in horizon: retries no longer fit
# 780 -> timeout. v28: two-segment predict (fast while cmd
# far from any plausible contact, capped near it), rate cap
# raised to match in the pre-contact segment only (contact
# keeps 0.0035), corner-backoff budget gated to rel>=8deg
# (repeated 0.02 backoff resets
# the box pivot it is waiting for; after budget, creep with
# small backoff, f_abort unchanged), close-missed bound
# extended for loaded-corner closes (160 abort -> full
# retry cycle ~300 steps vs letting the creep finish).
PREDICT_CMD_FAST_END = 0.12   # analytic assumption, NOT a
# geometric fact: cmd below this is ASSUMED pre-contact from
# the projected-width estimate; unmeasured in sim, so the
# fast segment is a hypothesis the 82号 ablation must check
# (spike rise in far segment = assumption wrong, lower it)
PREDICT_RAMP_CAP_V28 = 0.0045  # near-contact cap (v19: 0.003)
RATE_CAP_YAW_V28 = 0.005
CORNER_BUDGET = 6             # full-backoff corner hits/close
CORNER_BACKOFF_LATE = 0.005   # backoff after budget spent
CLOSE_MISSED_LIMIT = 160
CLOSE_MISSED_LIMIT_V28 = 240  # |rel_yaw|>=8deg + corner seen
# v32 (94号回传 extended 50: force/placed 0.74, timeout 11/50,
# close_steps mean 131.46 vs current 67.04, max 389): the
# close-missed abort only fires when fmin<0.8N. A loaded corner
# with 0.8<=fmin<2.5N (below the lift threshold) and not
# reached has NO exit until t_phase>380 -- half the 780 grasp
# horizon in one close. v32: large-rel closes still unresolved
# at the v28 missed bound (240) abort to fast retry instead of
# burning the remaining ~140 steps; creep floor in contact
# raised back to the v17 floor when rel>=8deg and fmax<=f_hi
# (v19 halved it to 0.0006; extended spikes stayed ~0 while
# close time doubled). f_abort/backoff tiers unchanged.
CLOSE_STALL_LIMIT_V32 = 240
CLOSE_STALL_FMIN = 2.5        # lift threshold in clutter_expert
RAMP_FLOOR_V32 = 0.0012       # = v17 RAMP_FLOOR


def close_stall_abort(t_phase, fmin, reached, rel_yaw, v32=False):
    """True when a large-rel close is loaded but unresolved past
    the stall bound: retrying (fast, in-place) beats creeping
    to the 380 close timeout. Small rel (current tier) and
    reached closes never abort here."""
    return bool(v32) and not reached \
        and abs(float(rel_yaw)) >= PREDICT_YAW_RAD \
        and int(t_phase) > CLOSE_STALL_LIMIT_V32 \
        and float(fmin) < CLOSE_STALL_FMIN


def close_missed_limit(rel_yaw, corner_cnt, v28=False):
    """t_phase bound for the loaded-corner close-missed abort.
    Large rel_yaw closes legitimately creep past 160 (corner
    pivot); aborting there buys a ~300-step retry cycle."""
    if v28 and abs(float(rel_yaw)) >= PREDICT_YAW_RAD \
            and int(corner_cnt) > 0:
        return CLOSE_MISSED_LIMIT_V28
    return CLOSE_MISSED_LIMIT


def base_ramp(rel_yaw, side_lying=False):
    """v12-v16 ramp, unchanged: 0.015/step (0.008 side-lying),
    scaled down with |rel_yaw|, floor 0.35 of nominal."""
    ramp = 0.008 if side_lying else 0.015
    return ramp * max(0.35, 1.0 - abs(float(rel_yaw)) / math.radians(25.0))


def close_ramp(f0, f1, rel_yaw, side_lying=False, prev_fmax=None,
               f_hi=8.0, f_safe=10.0, v19_thresh=False,
               v19_predict=False, v19_rate=False,
               cmd=0.0, corner_cnt=0,
               v28_predict=False, v28_corner=False, v32_creep=False):
    """One close-step decision from the two finger forces.

    Returns dict(ramp, backoff, freeze, reason, contact, corner,
    df): apply cmd = clamp(cmd + ramp - backoff). Exactly one of
    ramp/backoff is non-zero; freeze=True means ramp was forced
    to 0 by the corner / df rules (backoff may still apply).
    Monotone: ramp is non-increasing in force asymmetry, force
    difference and |rel_yaw| within the contact segment."""
    f0, f1 = float(f0), float(f1)
    fmax, fmin = max(f0, f1), min(f0, f1)
    yaw = abs(float(rel_yaw))
    df = 0.0 if prev_fmax is None else fmax - float(prev_fmax)
    if v19_thresh:
        contact_f = (CONTACT_F_YAW_V19 if yaw >= YAW_PREDICT_RAD
                     else CONTACT_F_V19)
        corner_f, df_lim = CORNER_F_V19, DF_FREEZE_N_V19
    else:
        contact_f = CONTACT_F_YAW if yaw >= YAW_PREDICT_RAD else CONTACT_F
        corner_f, df_lim = CORNER_F, DF_FREEZE_N
    contact = fmax > contact_f
    corner = fmax > corner_f and fmin < CORNER_RATIO * fmax
    out = {'ramp': 0.0, 'backoff': 0.0, 'freeze': False,
           'reason': 'free', 'contact': contact, 'corner': corner,
           'df': df, 'capped': False}
    if corner:
        # early intervention, before f_hi/f_safe/f_abort: freeze +
        # backoff tiered by severity (v12 tiers kept above f_hi)
        backoff = (SAFE_BACKOFF if fmax > f_safe
                   else CORNER_BACKOFF_HI if fmax > f_hi
                   else (CORNER_BACKOFF_V19 if v19_thresh
                         else CORNER_BACKOFF))
        if v28_corner and yaw >= PREDICT_YAW_RAD \
                and int(corner_cnt) >= CORNER_BUDGET \
                and fmax <= f_hi:
            # v28: budget spent -- repeated full backoff resets
            # the pivot; creep instead (f_abort still guards)
            backoff = min(backoff, CORNER_BACKOFF_LATE)
        out.update(freeze=True, reason='corner', backoff=backoff)
        return out
    if fmax > f_safe:
        # balanced but past the safe window: v12 backoff, and no
        # ramp step is added first (v16 netted +ramp-0.04)
        out.update(freeze=True, reason='over_safe',
                   backoff=SAFE_BACKOFF)
        return out
    if contact and df > df_lim:
        out.update(freeze=True, reason='df_freeze')
        return out
    ramp = base_ramp(rel_yaw, side_lying)
    if contact:
        asym = (fmax - fmin) / fmax if fmax > 0.0 else 0.0
        diff = fmax - fmin
        scale = (1.0 - ASYM_SLOW * asym) \
            * (1.0 - YAW_SLOW * min(yaw / YAW_SLOW_REF, 1.0)) \
            / (1.0 + diff / 8.0)
        floor = RAMP_FLOOR_V19 if v19_thresh else RAMP_FLOOR
        if v32_creep and yaw >= PREDICT_YAW_RAD and fmax <= f_hi:
            floor = max(floor, RAMP_FLOOR_V32)
        ramp = max(ramp * scale, floor)
        out['reason'] = 'contact'
    elif v19_predict and yaw >= PREDICT_YAW_RAD:
        # pre-contact: corner-first hit predictable from rel_yaw alone;
        # arrive slowly so the one-sample force jump starts from a
        # lower cmd velocity (the only lever that acts before the
        # sample that records the peak). v28: cap only near
        # plausible contact cmd; far segment keeps base ramp
        # (contact there is geometrically implausible, the cap
        # only burned horizon -- 80号 extended timeout).
        cap = PREDICT_RAMP_CAP
        if v28_predict:
            cap = (None if float(cmd) < PREDICT_CMD_FAST_END
                   else PREDICT_RAMP_CAP_V28)
        if cap is not None and ramp > cap:
            ramp = cap
            out['reason'] = 'predict'
    # v28 rate-cap raise is pre-contact/predict only: once in
    # contact the v19 cap 0.0035 stays (contact ramp feeding
    # a corner spike is exactly what it guards)
    rate_cap = (RATE_CAP_YAW_V28
                if v28_predict and not contact else RATE_CAP_YAW)
    if v19_rate and yaw >= PREDICT_YAW_RAD and ramp > rate_cap:
        ramp = rate_cap
        out['capped'] = True
    out['ramp'] = ramp
    return out
