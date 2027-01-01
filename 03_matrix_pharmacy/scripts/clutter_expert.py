# -*- coding: utf-8 -*-
"""Scripted dual-arm expert for the clutter task (sensor-only: wrist RGB-D + YOLO + encoders + forces).

Both arms work at the same time, each with its own wrist camera / perception and its own target
pads (division of labour):
  left arm  : objects that start in the left half of the bin -> orange pads left of the bin
  right arm : objects that start in the right half of the bin -> blue pads right of the bin
Every object gets its own pad: per arm the objects are sorted by bin y (row 0, 1, 2 from the
front) and mapped to the arm's pads in canonical order (deepest first), the same deterministic
rule as the env's `_assign_slots`, so the front-row object picked first is placed on the
deepest pad and the placement order is always deep -> front (collision-free).

Per-arm state machine:
  select   : take the next pending object of this arm (visible, corridor clear)
  pregrasp : move the TCP 9 cm behind the object along the approach axis, gripper open
  descend  : advance to the calibrated grasp point (TCP = centre - pinch_ahead*approach + z_off)
  close    : ramp the gripper command until the finger force reaches the target window (5..8 N),
             never exceeding F_safe
  lift     : servo the TCP up 10 cm (no joint teleport)
  air      : carry to the air point above the bin front edge
  reorient : rotate the wrist so the held object's up -> +Z and front -> -Y (proprioceptive
             held-object estimate captured at grasp time from perception)
  carry    : move above this object's target pad
  lower    : set the object down on the pad
  release  : open the gripper, retreat, mark the object done, select the next one

Outputs the same 14-dim incremental action as the RL policy (right 7 dims, then left 7 dims).
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)

from g1_dual_arm_ik import axis_angle, rot_err, rot_z
from clutter_env import ClutterEnv, ACT_DIM, ACT_POS, ACT_ROT, GRIPPER_CMD_MAX, SIDES
from skill_cfg import grasp_z as _grasp_z
from skill_cfg import (arrival_err as _arrival_err,
                       lead_gate_action as _lead_gate_action,
                       lead_limits as _lead_limits,
                       servo_stall_update as _servo_stall_update)
import identity as _identity  # v10 pluggable drug-identity source
import rel_surface as _rel  # v14 relative-surface descend diagnostic
import close_ctrl as _close  # v17 close force-control curve (pure)
import descend_ctrl as _desc  # v20 descend contact-spike prevention (pure)


def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def wrap_half_pi(a):
    return (a + 0.5 * math.pi) % math.pi - 0.5 * math.pi


def _ablation(name, default):
    """v16 ablation switches (env vars, inherited by spawn workers):
    EPR_DIRECTED_OFFSET=0/1, EPR_FIRST_CONTACT_PAUSE=0/1. Read per
    call so diagnose_skills flags can set them before pools spawn."""
    v = os.environ.get(name)
    if v is None:
        return bool(default)
    return v.strip().lower() not in ('0', 'false', 'no', 'off', '')


class _ArmExpert:
    """State machine of one arm (sensor-only: uses this arm's wrist perception)."""

    def __init__(self, env, side, allow_abnormal=False):
        self.env = env
        self.side = side
        self.peer = None
        # v6: orient-skill demos need the expert to grasp inverted/side boxes.
        # Default off: whole-task behaviour is unchanged (up_z<0.80 rejected).
        self.allow_abnormal = bool(allow_abnormal)
        self.reset()

    def reset(self):
        self.phase = 'select'
        self.t_phase = 0
        self.total = 0
        self.tasks = None          # [{'kind', 'center', 'slot', 'done'}] assigned to this arm
        self.task = None
        self.target = None
        self.target_kind = None
        self.slot = None
        self.grasp_yaw = 0.0
        self.grasp_pos = None
        self.pregrasp_pos = None
        self.R_grasp = None
        self.R_final = None
        self.cmd = 0.0
        self.hold_cnt = 0
        self.lift_goal = None
        self.air_point = None
        self.place_pos = None
        self.place_high = None
        self.retreat_pos = None
        self.last_perc = -1
        self.stuck_cnt = 0
        self.last_rot_err = None
        self.log = []
        self.failed = False
        self.fail_reason = None
        self.phases_seen = []
        self.wait_cnt = 0
        self.attempts = 0          # failed grasp attempts on the current task
        self.done_pads = set()     # names of this arm's pads whose object has been placed
        self.retreat_wait = False  # aborted inside the bin: open the gripper before pulling back
        self._moved_cnt = 0
        self.rescan_cycles = 0   # v4: select timeouts survived by rescanning
        self.drop_cnt = 0        # v4: consecutive low-force steps while carrying
        # v12 orient: segmented large-angle reorient state + grasp cmd floor
        self.reorient_stage = 0      # 0 = to midpoint, 1 = to final
        self.reorient_angle = 0.0    # total wrist rotation this reorient (rad)
        self.reorient_extra = 0      # timeout extension for large angles
        self.R_mid = None            # halfway orientation target
        self.cmd_grasp = 0.0         # gripper cmd achieved at close (floor)
        self.target_up_z = 1.0       # target up_z at setup (side pinch)
        self.rel_yaw = 0.0           # box yaw minus hand yaw at setup (rad)
        self.desc_contact_cnt = 0    # v13: sustained single-finger contact in descend
        # v14: relative-surface descend diagnostic (FastWhirl-inspired
        # quantity only): last contact coords in box frame, slip since
        # previous sample, and the directed retry offset they imply.
        self.desc_surf_prev = None   # np array (lat, front_back, up) m
        self.desc_surf_last = None
        self.desc_slip_last = None
        self.retry_lat_off = 0.0     # directed offset for next retry
        # v15: per-finger force contact side (lat position estimate was
        # mixed 2:1 in the v14 small sample and cannot name the finger)
        self.contact_side_last = None   # finger index 0/1 or None
        self.contact_fdiff_last = 0.0   # |f0-f1| at guard trigger (N)
        self.close_pause_cnt = 0        # first-contact pause steps
        # v16: directed offset is ONE-SHOT. v14/v15 left retry_lat_off
        # set forever, so _refresh_grasp never advanced the blind table
        # again: a wrong/overshooting offset repeated identically on
        # every retry until attempts/horizon ran out (gate-B v15:
        # fail phase select 45/100, timeout 18/100). active_lat_off is
        # the offset consumed by the current setup; directed_tried_sign
        # remembers the last directed sign so a repeat guard trigger on
        # the same side falls back to the blind table instead of
        # re-applying the offset that just failed.
        self.active_lat_off = 0.0
        self.directed_tried_sign = 0.0
        self.close_pause_total = 0      # pause steps this close (no flicker reset)
        # v17: close force-control state + episode contact statistics
        # (diagnose_skills aggregates these via train_skills stat;
        # doc 43 asked for guard/directed distributions and the gate
        # json could not answer without them)
        self.close_prev_fmax = None     # last close-step fmax (df/dt)
        self.guard_trigger_count = 0    # descend guard triggers, episode
        self.directed_offs = []         # applied directed offsets (m)
        self.close_corner_freezes = 0   # v17 corner interventions (steps)
        self.close_df_freezes = 0       # v17 df/dt freezes (steps)
        # v18: full close-reason accounting. v17 counted only
        # corner/df_freeze; over_safe (fmax>f_safe freeze+backoff)
        # and contact (scaled creep) interventions were invisible,
        # so gate-B ablation freeze-mean 0.0 could not distinguish
        # "curve not running" from "curve intervening via the
        # uncounted branches" (doc 48). Count every close step.
        self.close_reason_counts = {'free': 0, 'contact': 0,
                                    'corner': 0, 'over_safe': 0,
                                    'df_freeze': 0, 'predict': 0}
        self.close_steps = 0            # close steps decided (v17 on)
        self.close_cmd_hash = 0         # rolling hash of cmd, close phase
        # v19 spike-frame trace: ring of recent descend/close steps;
        # on fmax>18 the window (5 before .. 5 after) is frozen into
        # spike_events so the return data shows the force jump itself
        # (prev sample -> peak sample -> reaction), which summary
        # rates cannot. Cap 8 events/episode/arm.
        self.desc_contact_stop_count = 0  # v20 immediate contact stops
        self.adm_lift = 0.0           # v21 admittance z lift (m)
        self.adm_events = 0           # v21 admittance lift steps
        self.spike_trace = []
        self.spike_events = []
        self.spike_pending = 0
        self.skipped_slots = set()  # v26: attempts-exhausted tasks
        self.hover_raise = 0.0      # v26: corridor raise after scrape
        self.skips_used = 0         # v27: task-skip budget counter
        self.contact_retries = 0    # v27: stage-2 contact z-lift
        self.close_corner_cnt = 0   # v28: corner hits this close
        self.rel_yaw_max_deg = 0.0  # v28: episode max |rel_yaw|
        self.hand_yaw_max_deg = 0.0  # v29: episode max |hand yaw|
        self.fast_retry_cnt = 0     # v29: consecutive in-place retries (cap logic, resets)
        self.fast_retry_total = 0   # v29: episode cumulative fast retries (stats, never resets mid-episode)
        # v36 servo stall / lead state (108号)
        self.servo_stall_streak = 0
        self.servo_stall_events = 0
        self.servo_prev_lead = None

    # state that is rolled back during DAgger policy steps so the state machine only advances
    # on steps where its own action was actually executed (see ClutterExpert.act(advance=False))
    _STATE_KEYS = (
        'phase', 't_phase', 'total', 'tasks', 'task', 'target', 'target_kind', 'slot', 'grasp_yaw',
        'grasp_pos', 'pregrasp_pos', 'R_grasp', 'R_final', 'cmd', 'hold_cnt', 'lift_goal',
        'air_point', 'place_pos', 'place_high', 'retreat_pos', 'last_perc', 'stuck_cnt',
        'last_rot_err', 'log', 'failed', 'fail_reason', 'phases_seen', 'wait_cnt', 'attempts',
        'done_pads', 'grasp_center', 'moved_abort', 'desc_stage', 'place_retries',
        'retreat_wait', '_moved_cnt', 'rescan_cycles', 'drop_cnt',
        'reorient_stage', 'reorient_angle', 'reorient_extra', 'R_mid',
        'cmd_grasp', 'target_up_z', 'rel_yaw', 'desc_contact_cnt',
        'desc_surf_prev', 'desc_surf_last', 'desc_slip_last', 'retry_lat_off',
        'contact_side_last', 'contact_fdiff_last', 'close_pause_cnt',
        'active_lat_off', 'directed_tried_sign', 'close_pause_total',
        'close_prev_fmax', 'guard_trigger_count', 'directed_offs',
        'close_corner_freezes', 'close_df_freezes',
        'close_reason_counts', 'close_steps', 'close_cmd_hash',
        'spike_trace', 'spike_events', 'spike_pending',
        'desc_contact_stop_count', 'adm_lift', 'adm_events',
        'skipped_slots', 'hover_raise', 'skips_used',
        'contact_retries', 'close_corner_cnt', 'rel_yaw_max_deg',
        'hand_yaw_max_deg', 'fast_retry_cnt', 'fast_retry_total',
    )

    def snapshot(self):
        return {k: copy.deepcopy(getattr(self, k)) for k in self._STATE_KEYS if hasattr(self, k)}

    def restore(self, snap):
        for k, v in snap.items():
            setattr(self, k, v)

    # ------------------------------------------------------------------ helpers
    def _note(self, msg):
        self.log.append('[%s %s] %s' % (self.side, self.phase, msg))

    def _max_attempts(self, env):
        return int(getattr(env, 'expert_cfg', {}).get('max_attempts', 5))

    def _clamp_hand_yaw(self, env, th, center):
        # v29 (83号): conditional hand-yaw clamp. Favourable sign
        # (knuckle away from own wall) may yaw to 16deg, cutting
        # rel_yaw 14-17deg to ~0-9; unfavourable limited by wall
        # clearance, floored at v28 8deg. EPR_V29_HAND_YAW=0
        # restores the symmetric +-8deg clamp.
        clearance = None
        try:
            clearance = (float(center[0]) - env.ix0) \
                if self.side == 'left' else \
                (env.ix1 - float(center[0]))
        except Exception:
            clearance = None
        return _desc.clamp_hand_yaw(
            th, self.side, clearance,
            v29_on=_ablation('EPR_V29_HAND_YAW', True),
            v30_cap12=_ablation('EPR_V30_YAW_CAP12', True))

    def _retry_or_select(self, env, reason):
        # v29 fast retry: attempts already incremented by caller.
        # Re-setup the SAME target and re-enter descend stage 0
        # (segmented lift/translate/vertical) instead of the
        # select + observe-pose round trip (~200-300 step cycle
        # is what extended large-rel_yaw timeouts burn). Cap 2
        # consecutive, then select rescan. Returns True when the
        # caller should servo-hold this tick.
        if self.attempts > self._max_attempts(env):
            self.task = None
            self.target = None
            self._fail_or_skip(env, reason)
            return True
        if self.task is not None and self.target is not None and \
                _desc.fast_retry_allowed(
                    self.fast_retry_cnt, self.attempts,
                    self._max_attempts(env),
                    v29_on=_ablation('EPR_V29_FAST_RETRY', True),
                    v32_on=_ablation('EPR_V32_FAST_RETRY4', True)):
            t = self.target
            psi = math.atan2(float(t['front'][0]),
                             -float(t['front'][1]))
            self.fast_retry_cnt += 1
            self.fast_retry_total += 1
            self._note('%s -> fast retry %d (in-place, %d/%d)'
                       % (reason, self.attempts,
                          self.fast_retry_cnt,
                          _desc.FAST_RETRY_MAX))
            self._setup_grasp(env, t, psi)
            self._goto('descend')
            return True
        self.task = None
        self.target = None
        self.retreat_wait = True
        self._goto('select')
        return True

    def _finger_lat_signs(self, env):
        """Sign of each finger along the box lateral axis, measured from
        finger-link geometry when the env exposes it; fallback assumes
        finger order [r, l] sits at (+lat, -lat). The source is logged
        at guard trigger so the small sample can validate the mapping
        (same-sign rate of directed_off)."""
        try:
            _, axes = _rel.box_frame(
                self.target['center'], self.target.get('up', [0, 0, 1]),
                self.target.get('front', [0, -1, 0]))
            lat_axis = axes[0]
            signs = []
            for tag in ('r', 'l'):
                link = env.model.get_link(
                    '%s_gripper_%s_finger_link' % (self.side, tag))
                try:
                    pos = np.asarray(link.get_position(env.data),
                                     dtype=float)[:3]
                except Exception:
                    pos = np.asarray(link.get_pose(env.data),
                                     dtype=float)[:3]
                signs.append(1.0 if float(
                    (pos - np.asarray(self.grasp_pos, dtype=float))
                    @ lat_axis) >= 0.0 else -1.0)
            if signs[0] != signs[1]:
                return tuple(signs), 'geom'
        except Exception:
            pass
        return (1.0, -1.0), 'fallback'

    def _recover_to_select(self, env, reason):
        """v4 failure recovery: slip/drop/empty grasp returns to select for a re-grasp
        (bounded by max_attempts) instead of failing the whole episode."""
        self.attempts += 1
        self.cmd = 0.0
        self.drop_cnt = 0
        self.task = None
        self.target = None
        self.place_pos = None
        self.place_high = None
        self._note('%s -> recover retry %d' % (reason, self.attempts))
        if self.attempts <= self._max_attempts(env):
            self.retreat_wait = True
            self._goto('select')
        else:
            self._fail_or_skip(env, reason)

    def _fail_or_skip(self, env, reason):
        """v26: attempts exhausted on one task. If another task is
        neither done nor skipped, mark this slot skipped, reset
        attempts and work the next row (grasp success is any held
        box; whole-task score is per box) instead of terminal-
        failing the arm in done while graspable boxes remain.
        Ablation EPR_V26_TASK_SKIP=0 restores v25 done-fail."""
        cur_slot = self.slot['name'] if self.slot else None
        slots = [t['slot']['name'] for t in (self.tasks or [])]
        if _ablation('EPR_V26_TASK_SKIP', True) and \
                _desc.skip_allowed(
                    slots, self.done_pads, self.skipped_slots,
                    cur_slot,
                    self.skips_used if _ablation(
                        'EPR_V27_SKIP_GUARD', True) else 0):
            if cur_slot is not None:
                self.skipped_slots.add(cur_slot)
            self.skips_used += 1
            self._note('%s attempts exhausted on %s -> skip task, '
                       'work next row' % (reason, cur_slot))
            self.attempts = 0
            self.retry_lat_off = 0.0
            self.directed_tried_sign = 0.0
            self.hover_raise = 0.0
            self.task = None
            self.target = None
            self.retreat_wait = True
            self._goto('select')
            return
        self.failed = True
        self.fail_reason = reason
        self._goto('done')

    def _goto(self, phase, **kw):
        self._note('done after %d steps' % self.t_phase)
        self.phase = phase
        self.t_phase = 0
        self.phases_seen.append(phase)
        for k, v in kw.items():
            setattr(self, k, v)

    def _servo(self, env, pos_des, R_des, cmd, pos_step=ACT_POS, rot_step=ACT_ROT, rot_scale=1.0, pos_cap=None):
        s = self.side
        a = np.zeros(7)
        tgt_p = env.tgt_pos[s]
        tgt_R = env.tgt_R[s]
        if R_des is None:
            R_des = tgt_R
        # pos_step is the error that maps to a full action, so the loop gain is ACT_POS/pos_step.
        # A pos_step below ACT_POS makes the gain > 1: the arm then bounces across the target at
        # full 15 mm steps every tick (a +/-7.5 mm limit cycle around the grasp point that
        # slammed deep-row fingers into the bin wall). Clamp the gain to <= 1 (deadbeat).
        ps = max(float(pos_step), ACT_POS)
        rs = max(float(rot_step), ACT_ROT)
        dp = (np.asarray(pos_des, dtype=float) - tgt_p) / ps
        n = float(np.linalg.norm(dp))
        if n > 1.0:
            dp = dp / n
        if pos_cap is not None:
            # v20: hard cap on TCP step magnitude (m/step); dp is in
            # units of ACT_POS, so |dp|*ACT_POS is the step length
            step = float(np.linalg.norm(dp)) * ACT_POS
            if step > float(pos_cap):
                dp = dp * (float(pos_cap) / step)
        # v36 expert lead gate + stall backoff (108号): the servo
        # judged arrival on tgt and kept pushing when tcp was stuck
        # (tgt-tcp separation = penetration, expert outliers
        # 27356/5542 N). If tgt already leads tcp past the expert
        # contact-graded limit, drop the lead-increasing component;
        # if separation persists >12 mm without tcp catching up for
        # 15 steps while pushing, back off along -lead one step.
        # EPR_V36_EXPERT_LEAD=0 / EPR_V36_SERVO_STALL=0 ablate.
        try:
            lead_vec = np.asarray(tgt_p, dtype=float) - \
                np.asarray(env.tcp[s], dtype=float)
            lead_norm = float(np.linalg.norm(lead_vec))
            fmax_s = float(np.max(np.asarray(env.forces[s], dtype=float)))
            kind_s = env.kind[env.focus[s]] if env.focus.get(s) else 'box'
            if _ablation('EPR_V36_EXPERT_LEAD', True):
                pos_lim, _rot_lim = _lead_limits(
                    fmax_s, float(env.F_crush[kind_s]), expert=True)
                dp = _lead_gate_action(dp, lead_vec, pos_lim)
            pushing = bool(lead_norm > 1e-9 and
                           float(dp @ (lead_vec / lead_norm)) > 0.05)
            if _ablation('EPR_V36_SERVO_STALL', True):
                self.servo_stall_streak = _servo_stall_update(
                    lead_norm, self.servo_prev_lead, pushing,
                    self.servo_stall_streak)
                if self.servo_stall_streak >= 15 and lead_norm > 1e-9:
                    self.servo_stall_streak = 0
                    self.servo_stall_events += 1
                    self._note('servo stall lead=%.1fmm fmax=%.1fN '
                               '-> backoff' % (lead_norm * 1000.0,
                                               fmax_s))
                    dp = -0.3 * (lead_vec / lead_norm)
            self.servo_prev_lead = lead_norm
        except Exception:
            pass   # synthetic envs without tcp/forces: servo unchanged
        a[0:3] = np.clip(dp, -1.0, 1.0)
        er = rot_err(R_des, tgt_R)
        B_l = env.ik.arm[s]['B_l']
        a_w = tgt_R @ B_l[:, 0]
        c_w = tgt_R @ B_l[:, 1]
        d = np.array([float(er @ a_w), float(er @ c_w), float(er[2])]) / rs
        a[3:6] = np.clip(d, -1.0, 1.0) * float(rot_scale)
        a[6] = 2.0 * float(np.clip(cmd, 0.0, 1.0)) - 1.0
        return a

    def _pos_err(self, env, pos_des):
        # v36: arrival cannot be faked by tgt alone -- tcp must also
        # be within lead_allow of the goal (skill_cfg.arrival_err).
        # EPR_V36_SERVO_TCP_ERR=0 restores tgt-only judgement.
        tgt_err = float(np.linalg.norm(
            env.tgt_pos[self.side] - np.asarray(pos_des, dtype=float)))
        if not _ablation('EPR_V36_SERVO_TCP_ERR', True):
            return tgt_err
        try:
            tcp_err = float(np.linalg.norm(
                np.asarray(env.tcp[self.side], dtype=float)
                - np.asarray(pos_des, dtype=float)))
        except Exception:
            return tgt_err
        return _arrival_err(tgt_err, tcp_err)

    def _rot_err(self, env, R_des):
        tgt_err = float(np.linalg.norm(rot_err(R_des, env.tgt_R[self.side])))
        if not _ablation('EPR_V36_SERVO_TCP_ERR', True):
            return tgt_err
        try:
            tcp_err = float(np.linalg.norm(rot_err(
                R_des, np.asarray(env.Rtcp[self.side], dtype=float))))
        except Exception:
            return tgt_err
        return _arrival_err(tgt_err, tcp_err, lead_allow=0.06)

    def _perc(self, env):
        return env.perc_objects_by_side[self.side]

    def _live(self, env, max_age=None):
        """Fresh entries of the fused object map (seen within the last couple of perception ticks)."""
        if max_age is None:
            max_age = 2 * int(getattr(env, 'perception_every', 8))
        return [t for t in env.obj_map if (env.steps - t.get('last_seen', -10 ** 9)) <= max_age]

    def _in_bin(self, c, pad=0.02):
        return (env_ix(self, env) - pad <= c[0] <= env_ix(self, env, 1) + pad and
                env_iy(self, env) - pad <= c[1] <= env_iy(self, env, 1) + pad)

    # ------------------------------------------------------------------ target selection
    def _candidates(self, env):
        """Detected objects of this arm's half of the bin that are free to grasp: upright, inside
        the bin, and with no other object blocking the horizontal approach corridor in front."""
        s = self.side
        live = self._live(env)
        all_objs = env.obj_map
        cx = 0.5 * (env.ix0 + env.ix1)
        out = []
        for t in live:
            c = t['center']
            if not (env.ix0 - 0.02 <= c[0] <= env.ix1 + 0.02 and env.iy0 - 0.02 <= c[1] <= env.iy1 + 0.02):
                continue
            if (c[0] < cx) != (s == 'left'):
                continue
            # side-lying box centre is only ~12.5 mm above the floor; the old
            # +0.01 lower bound nearly filtered it out before up_z even ran
            z_lo = env.floor_top + (0.004 if self.allow_abnormal else 0.01)
            if c[2] > env.floor_top + 0.12 or c[2] < z_lo:
                continue
            up_z = float(t['up'][2])
            if up_z < 0.80 and not self.allow_abnormal:
                continue
            kind = t['kind']
            # v7: same continuous-in-up_z height as _refresh_grasp, so the
            # corridor check and the actual grasp point cannot disagree on
            # tilted boxes (up_z ~0.88 used the upright height in both)
            z_grasp = _grasp_z(c[2], t.get('top_z'), env.obj_half_h[kind],
                               env.grasp_z_off[kind], up_z)
            # corridor check: the open gripper (finger pads at +-0.0685 +- 0.012, base 0.16 behind
            # the TCP) sweeps a 0.165 m wide, 0.20 m long volume at the grasp height; any other
            # object inside that volume blocks the approach
            blocked = False
            for t2 in all_objs:
                if t2 is t:
                    continue
                if int(t2.get('hits', 1)) < 2:
                    continue          # unconfirmed single-frame detection (ghost), not a real blocker
                c2 = t2['center']
                r2x = 0.05 if t2['kind'] == 'box' else 0.02
                r2y = 0.035 if t2['kind'] == 'box' else 0.02
                if abs(c2[0] - c[0]) > 0.050 + r2x:
                    continue
                dy = c[1] - c2[1]
                if not (-0.02 - r2y < dy < 0.18 + r2y):
                    continue
                top2 = t2.get('top_z')
                top2 = float(top2) if top2 is not None else float(c2[2]) + 0.03
                if top2 > z_grasp - 0.020:
                    blocked = True
                    break
            psi = math.atan2(float(t['front'][0]), -float(t['front'][1]))
            # v4: unseen medicines have no front marker; a confident geometry
            # classification with an inferred front is feasible enough to attempt.
            # v6 abnormal mode: inverted psi~=180deg / side psi~=+-90deg by
            # construction, so the azimuth window must not reject them (this
            # plus the up_z filter made orient demos exactly 0%).
            conf_ok = (t['front_conf'] >= 0.35 or float(t.get('geom_conf', 0.0)) >= 0.6)
            feas = conf_ok and (self.allow_abnormal or
                                -math.radians(55.0) <= psi <= math.radians(32.0))
            score = 2.0 * (1.0 if feas else 0.0) + 1.0 * t['front_conf'] + 0.4 * up_z + 0.3 * t['conf'] \
                - 0.5 * abs(psi) + 0.6 * min(1.0, max(0.0, (c[2] - env.floor_top - 0.025) / 0.025)) \
                - (3.0 if blocked else 0.0)
            out.append((score, t, psi, feas, blocked))
        out.sort(key=lambda x: -x[0])
        return out

    def _rows_y(self, env):
        """Bin row y coordinates (row 0 = front) from the scene grid (same as env._place_objects)."""
        return [env.iy0 + 0.030, float(env.bin_center[1]), env.iy1 - 0.030]

    def _n_rows(self, env):
        cur = int(getattr(env, 'curriculum', 2))
        return 1 if cur <= 0 else (2 if cur == 1 else 3)

    def _all_done(self, env):
        """Done when every pad this arm's curriculum uses has been filled."""
        pads = env.pads_by_arm[self.side][:self._n_rows(env)]
        return all(sl['name'] in self.done_pads for sl in pads)

    def _sync_done_pads(self, env):
        """done_pads from env.placed via the FIXED slot assignment
        (v35, 105号 C): retreat used to mark done_pads unconditionally,
        so expert bookkeeping and the placed caliber split -- a box
        knocked off its pad was 'done' for the expert, unplaced for
        the scorer, and never revisited."""
        slot_of = getattr(env, 'slot_of', {}) or {}
        for n in getattr(env, 'placed', ()) or ():
            sl = slot_of.get(n)
            if sl is not None:
                self.done_pads.add(sl['name'])
        for t in self.tasks or ():
            if t.get('slot') is not None and \
                    t['slot']['name'] in self.done_pads:
                t['done'] = True
        return self.done_pads

    def _sync_tasks(self, env):
        """Task list for this arm from the fused object map. Assignment is deterministic and
        identical to the env's `_assign_slots`: a task's bin row (0, 1, 2 from the front,
        from its y against the known grid rows) selects the arm's pad with the same index
        (canonical order = deepest first). No sticky pads, so a row that was occluded at
        first refresh still lands on the right pad once it appears."""
        s = self.side
        cx = 0.5 * (env.ix0 + env.ix1)
        pads = env.pads_by_arm[s]
        # v10: identity-based assignment when configured. Object-map
        # entries may carry name/drug_name/ocr_text (pose-oracle / scene
        # naming / OCR pipeline fills them 2027-01-01); unresolved entries
        # are skipped with a log, never silently row-assigned, because a
        # wrong-slot placement scores 0 however good the motion is.
        _src, _id_map = _identity.identity_config(
            getattr(env, 'man_data', None),
            override_source=getattr(env, 'identity_source', None),
            override_map=getattr(env, 'identity_map', None))
        if _src != 'position':
            tasks = []
            for t in env.obj_map:
                c = np.asarray(t['center'], dtype=float)
                if not (env.ix0 - 0.02 <= c[0] <= env.ix1 + 0.02
                        and env.iy0 - 0.02 <= c[1] <= env.iy1 + 0.02):
                    continue
                pad = _identity.resolve_pad(
                    t, env.slots, _src, _id_map,
                    getattr(env, 'ocr_labels', None))
                if pad is None:
                    self._note('identity unresolved for %r, skipping task'
                               % (t.get('name') or t.get('kind'),))
                    continue
                if pad.get('arm', 'right') != s:
                    continue
                tasks.append({'kind': t['kind'], 'center': c, 'slot': pad,
                              'done': pad['name'] in self.done_pads,
                              'row': 0, 'name': t.get('name')})
            self.tasks = tasks
            return tasks
        # v35 fixed assignment (105号 C): entries carrying a name keep
        # env.slot_of/arm_of (assigned once at reset) instead of being
        # re-rowed by CURRENT position -- a dropped/moved box used to
        # steal another row's pad and orphan its own. Unnamed
        # (perception) entries keep the row rule below.
        slot_of = getattr(env, 'slot_of', {}) or {}
        arm_of = getattr(env, 'arm_of', {}) or {}
        named_tasks = []
        named_pads = set()
        if _ablation('EPR_V35_FIXED_SLOT', True):
            for t in env.obj_map:
                name = t.get('name')
                if not name or name not in slot_of:
                    continue
                if arm_of.get(name, s) != s:
                    continue
                sl = slot_of[name]
                if sl['name'] in named_pads:
                    continue
                named_pads.add(sl['name'])
                named_tasks.append({
                    'kind': t['kind'],
                    'center': np.asarray(t['center'], dtype=float),
                    'slot': sl, 'done': sl['name'] in self.done_pads
                    or name in (getattr(env, 'placed', ()) or ()),
                    'row': 0, 'name': name})
        rows = self._rows_y(env)
        best_by_row = {}
        for t in env.obj_map:
            if t.get('name') in slot_of and named_tasks:
                continue      # fixed-assigned above, never re-rowed
            c = np.asarray(t['center'], dtype=float)
            if not (env.ix0 - 0.02 <= c[0] <= env.ix1 + 0.02 and env.iy0 - 0.02 <= c[1] <= env.iy1 + 0.02):
                continue
            if (c[0] < cx) != (s == 'left'):
                continue
            r = int(np.argmin([abs(float(c[1]) - ry) for ry in rows]))
            if r >= len(pads):
                continue
            dy = abs(float(c[1]) - rows[r])
            if r not in best_by_row or dy < best_by_row[r][0]:
                best_by_row[r] = (dy, t, c)
        tasks = []
        for r in sorted(best_by_row):
            dy, t, c = best_by_row[r]
            sl = pads[r]
            tasks.append({'kind': t['kind'], 'center': c, 'slot': sl,
                          'done': sl['name'] in self.done_pads, 'row': r})
        tasks.sort(key=lambda x: (x['row'], float(x['center'][2])))
        # fixed-assigned tasks first (front rows first by center y),
        # row-rule tasks only for pads not already claimed
        named_tasks.sort(key=lambda x: float(x['center'][1]))
        tasks = named_tasks + [t for t in tasks
                               if t['slot']['name'] not in named_pads]
        self.tasks = tasks
        return tasks

    def _find_task_track(self, env, task, live):
        """Current live track of a task's object (matched by kind + position near its last pose)."""
        best = None
        for t in live:
            c = t['center']
            # v35: a fixed-assigned named task stays findable even if
            # the box was dropped outside the bin bounds (orphan fix)
            if t.get('name') is None or t.get('name') != task.get('name'):
                if not (env.ix0 - 0.03 <= c[0] <= env.ix1 + 0.03 and env.iy0 - 0.03 <= c[1] <= env.iy1 + 0.03):
                    continue
            if t['kind'] != task['kind']:
                continue
            dxy = math.hypot(float(c[0] - task['center'][0]), float(c[1] - task['center'][1]))
            dz = abs(float(c[2] - task['center'][2]))
            if dxy < 0.06 and dz < 0.035 and (best is None or dxy < best[0]):
                best = (dxy, t)
        return best[1] if best is not None else None

    def _setup_grasp(self, env, t, psi):
        s = self.side
        self.target = {k: (np.array(v, dtype=float) if isinstance(v, np.ndarray) else v) for k, v in t.items()}
        self.target_kind = t['kind']
        self.grasp_center = np.array(t['center'], dtype=float)
        self.moved_abort = False
        self._moved_cnt = 0
        self.desc_stage = 0
        self.place_retries = 0
        self.place_high = None
        # Keep the hand within +-8 deg of the bin axes: with a larger hand yaw the open
        # knuckle swings towards the side wall (reach 0.098 m at 17 deg vs 0.089 m at 0 deg)
        # and the only collision-free TCP window between wall and object end vanishes. A box
        # rotated 17 deg is still pinched reliably by pads yawed 8 deg (rel <= 9 deg).
        if t['kind'] == 'box':
            theta = wrap_half_pi(psi)
            theta = float(self._clamp_hand_yaw(env, theta,
                                               t['center']))
        else:
            theta = float(np.clip(psi, -math.radians(8.0), math.radians(8.0)))
        self.grasp_yaw = theta
        # v12: relative yaw the pads must absorb during close. Hand yaw is
        # clamped +-8 deg (bin-wall clearance, see above) while gate-B
        # boxes reach 22 deg total yaw: rel up to 14 deg, the 100 mm long
        # edge's corner meets one pad first and force spikes past 18 N
        # before the box can rotate/slide into the pinch.
        self.rel_yaw = float(wrap_half_pi(psi) - theta) \
            if t['kind'] == 'box' else float(psi - theta)
        self.target_up_z = float(np.asarray(
            t.get('up', [0, 0, 1]), dtype=float)[2])
        if self.attempts == 0:
            self.contact_retries = 0
            self.retry_lat_off = 0.0
            self.directed_tried_sign = 0.0
            self.desc_surf_prev = None
        # v16 one-shot: consume the pending directed offset into the
        # active slot for this setup only; the next retry without fresh
        # guard evidence returns to the blind table progression.
        self.active_lat_off = self.retry_lat_off
        self.retry_lat_off = 0.0
        self.close_pause_cnt = 0
        self.close_pause_total = 0
        self.close_corner_cnt = 0   # v28 corner budget per close
        self.rel_yaw_max_deg = max(
            self.rel_yaw_max_deg,
            abs(math.degrees(self.rel_yaw)))
        self.hand_yaw_max_deg = max(
            self.hand_yaw_max_deg,
            abs(math.degrees(self.grasp_yaw)))
        self.close_prev_fmax = None     # v17: df/dt restarts per close
        self._refresh_grasp(env)

    def _refresh_grasp(self, env):
        s = self.side
        t = self.target
        c = np.asarray(t['center'], dtype=float)
        # lateral search offset on retries: one-finger contact means the estimate is a bit off
        # v14: directed offset from the relative-surface contact side
        # wins over the blind search table when evidence exists
        off = self.active_lat_off or _desc.blind_lat_off(
            self.attempts,
            v26_on=_ablation('EPR_V26_BLIND_CLAMP', True))
        if off != 0.0:
            lat = np.cross(np.asarray(t['up'], dtype=float), np.asarray(t['front'], dtype=float))
            lat[2] = 0.0
            n = float(np.linalg.norm(lat))
            if n > 1e-6:
                c = c + lat / n * off
        R_des = env.ik.R_des_yaw(s, self.grasp_yaw)
        a_w = R_des @ env.ik.arm[s]['B_l'][:, 0]
        kind = self.target_kind
        zoff = env.grasp_z_off[kind]
        # grasp height: blend of top-face estimate (top - half_h + z_off,
        # robust to centre-z bias when upright) and centre height, weighted
        # continuously by up_z (skill_cfg.grasp_z). v6 used the upright
        # formula for all up_z >= 0.80, so a box tilted to up_z ~0.88 was
        # pinched up to ~2 cm above centre (extent_z > half_h), and the
        # height jumped discontinuously at up_z = 0.80.
        up_z = float(np.asarray(t.get('up', [0, 0, 1]), dtype=float)[2])
        self.target_up_z = up_z
        z = _grasp_z(c[2], t.get('top_z'), env.obj_half_h[kind], zoff, up_z)
        if kind == 'box' and up_z < 0.30:
            # v12 side-lying box: only 25 mm tall, centre 15 mm off the
            # floor, centre-height pinch puts the finger links at floor
            # level where they jam ground/bin wall (gate p95 force 215 N).
            # Pinch 6 mm above centre -- still on the 25 mm side face
            # (top edge at centre+12.5 mm) -- for floor clearance.
            z += 0.006
        if kind == 'bottle':
            # bottles stand in the back row, ~10 mm from the bin's 50 mm tall back wall
            # (top z = 0.804); a grip at the bottle's mid-height (z ~ 0.802) puts the finger
            # links level with the wall top and they ram it at q ~ 0.8 while closing
            # (20-40 N). Pinch 26 mm above mid-height instead (pads land ~0.81-0.85, still on
            # the 0.10 m body): with the ~4 mm PD sag the finger bottoms stay ~20 mm above the
            # wall top for the whole close.
            z += 0.032
        if kind == 'box' and _ablation('EPR_DESCEND_V20_HEIGHT', True):
            # v20: grasp-z floor from top-face estimate; a biased-low
            # centre estimate must not drive the finger deeper into
            # the box top (55号: arm pressing rigid contact, 0->57 N)
            z = _desc.grasp_z_floor(z, t.get('top_z'),
                                    env.obj_half_h[kind], zoff, up_z)
        if kind == 'box' and _ablation('EPR_DESCEND_V22_ZFLOOR', True):
            # v22 hard z floor (61号): pinch target never more than
            # 12 mm below the box top (6 mm side-lying), so a finger
            # bottom on the top face is pressed toward a target
            # 12 mm inside the box instead of 20 mm. Literal
            # top+margin would leave ~3 mm pad overlap (tip pinch).
            # v23 cluster B (64号 stage2 aligned 18-25 N): floor
            # top-12 -> top-8 mm, PD depth 12 -> 8 mm
            z = _desc.hard_z_floor(
                z, t.get('top_z'), env.obj_half_h[kind], up_z,
                below_top=(_desc.contact_below_top(
                               self.contact_retries)
                           if _ablation('EPR_V27_CONTACT_Z', True)
                           else _desc.HARD_BELOW_TOP_V23
                           if _ablation('EPR_DESCEND_V23_ZFLOOR8', True)
                           else None))
        self.grasp_pos = np.array([c[0] - env.pinch_ahead * a_w[0], c[1] - env.pinch_ahead * a_w[1], z])
        # keep the fully open gripper off the bin's side walls: objects sit only ~7 mm from
        # the inner wall face and the hand envelope (measured over all gripper geom AABBs at
        # q=0) reaches 0.0887 m along the closing axis at yaw 0, growing by 0.033*sin(yaw)
        # (the yawed knuckle swings towards the wall; hand yaw is capped at +-8 deg so the
        # reach stays <= 0.0933 m). 2 mm control margin on top. The pinch sits at most
        # ~7 mm off the object's centre: the open finger links only leave ~9 mm of lateral
        # slack before they clip the object's end during descent (a larger offset jammed
        # a box end with >100 N in testing); the object slides those ~7 mm between the pads
        # while closing.
        th_yaw = float(self.grasp_yaw)
        if s == 'left':
            reach = 0.0887 - 0.033 * math.sin(th_yaw) + 0.002
            self.grasp_pos[0] = max(self.grasp_pos[0], env.ix0 + reach)
        else:
            reach = 0.0887 + 0.033 * math.sin(th_yaw) + 0.002
            self.grasp_pos[0] = min(self.grasp_pos[0], env.ix1 - reach)
        # v23 cluster A (64号 stage0 t=3 xy90): raise approach
        # corridor, pregrasp z offset 35 -> 55 mm
        self.pregrasp_pos = self.grasp_pos - 0.09 * a_w + np.array(
            [0.0, 0.0, _desc.pregrasp_z_off(
                _ablation('EPR_DESCEND_V23_HOVER', True))])
        self.R_grasp = R_des

    def _refresh_target(self, env):
        """Update the target estimate from fresh perception (before it is occluded by the gripper)."""
        if self.target is None or self.phase in ('lift', 'air', 'reorient', 'carry', 'lower',
                                                 'release', 'retreat', 'hold', 'done'):
            return
        if env.last_perc_step == self.last_perc:
            return
        self.last_perc = env.last_perc_step
        best = None
        for t in self._live(env, max_age=int(getattr(env, 'perception_every', 8))):
            if t['kind'] != self.target_kind:
                continue
            d = float(np.linalg.norm(t['center'] - self.target['center']))
            if d < 0.06 and (best is None or d < best[0]):
                best = (d, t)
        if best is None:
            return
        t = best[1]
        psi = math.atan2(float(t['front'][0]), -float(t['front'][1]))
        if self.phase == 'close':
            # own fingers occlude the object here: detections jump by 1-2cm, so do not trust
            # them. Only while no pinch force is established yet (fingers just sweeping in)
            # does a repeated large displacement with a clear front view count as "pushed
            # away"; once the pinch carries force the grasp is real and perception noise
            # must not abort it (a healthy 9.6 N pinch was aborted this way in testing)
            if float(env.forces[self.side].min()) >= 0.8:
                self._moved_cnt = 0
                return
            far = float(np.linalg.norm(np.asarray(t['center'], dtype=float) - self.grasp_center)) > 0.045
            if t.get('front_conf', 0.0) >= 0.5 and far:
                self._moved_cnt += 1
                if self._moved_cnt >= 2:
                    self.moved_abort = True
            else:
                self._moved_cnt = 0
            return
        old_c = np.asarray(self.target['center'], dtype=float).copy()
        self.target = {k: (np.array(v, dtype=float) if isinstance(v, np.ndarray) else v) for k, v in t.items()}
        if self.phase == 'descend':
            # only refine laterally while descending (keep the current height profile smooth)
            self.target['center'][2] = old_c[2]
        if self.phase == 'pregrasp' and t['front_conf'] >= 0.5:
            # the closer pre-grasp view sees the front marker clearly: refine the grasp yaw
            if t['kind'] == 'box':
                th = wrap_half_pi(psi)
            else:
                th = psi
            self.grasp_yaw = float(self._clamp_hand_yaw(
                env, th, t['center'])) if t['kind'] == 'box' else \
                float(np.clip(th, -math.radians(8.0),
                              math.radians(8.0)))
            self.rel_yaw = float(th - self.grasp_yaw)
            self.hand_yaw_max_deg = max(
                self.hand_yaw_max_deg,
                abs(math.degrees(self.grasp_yaw)))
        self._refresh_grasp(env)
        self.grasp_center = np.array(t['center'], dtype=float)
        if self.task is not None and self.phase in ('pregrasp', 'descend'):
            self.task['center'] = np.array(t['center'], dtype=float)

    def _trace_spike(self, phase, f0, f1, reason='', xy_err_m=None):
        # v22: desc_stage + xy error in every window row (61号 gap:
        # window could not say which descend stage / how far xy was
        # off when the spike fired)
        row = {'phase': phase, 't': int(self.t_phase),
               'f0': round(float(f0), 2), 'f1': round(float(f1), 2),
               'cmd': round(float(self.cmd), 4), 'reason': reason,
               'rel_yaw_deg': round(math.degrees(self.rel_yaw), 1),
               'hand_yaw_deg': round(math.degrees(self.grasp_yaw), 1),
               'desc_stage': int(getattr(self, 'desc_stage', -1)),
               'xy_err_mm': (None if xy_err_m is None else
                             round(float(xy_err_m) * 1e3, 1))}
        self.spike_trace.append(row)
        del self.spike_trace[:-12]
        fmax = max(float(f0), float(f1))
        if self.spike_pending > 0 and self.spike_events:
            ev = self.spike_events[-1]
            ev['window'].append(row)
            # peak sampling fix: the trigger sample is not always the
            # peak; later window rows may exceed it, and attribution
            # (phase/hand_yaw) must follow the true peak sample
            if fmax > ev['peak_fmax']:
                ev.update(peak_fmax=round(fmax, 2), peak_phase=phase,
                          hand_yaw_deg=row['hand_yaw_deg'],
                          rel_yaw_deg=row['rel_yaw_deg'],
                          desc_stage=row['desc_stage'])
            self.spike_pending -= 1
        elif fmax > 18.0 and len(self.spike_events) < 8:
            self.spike_events.append(
                {'phase': phase, 'peak_phase': phase,
                 'peak_fmax': round(fmax, 2),
                 'hand_yaw_deg': row['hand_yaw_deg'],
                 'rel_yaw_deg': row['rel_yaw_deg'],
                 'desc_stage': row['desc_stage'],
                 'window': list(self.spike_trace[-6:])})
            self.spike_pending = 5

    # ------------------------------------------------------------------ main step
    def act(self, env):
        s = self.side
        self.t_phase += 1
        self.total += 1
        cur = env.tgt_pos[s]
        # grip force servo while carrying: each medicine has its own mass, so keep the pinch
        # force near 0.8*F_safe (enough friction for heavy objects, below the crush limit)
        if self.phase in ('lift', 'air', 'reorient', 'carry', 'lower') and self.task is not None:
            f_safe = env.F_safe[self.task['kind']]
            f_now = float(env.forces[s].min())
            f_max = float(env.forces[s].max())
            if f_now < 0.62 * f_safe and f_max < 0.80 * f_safe:
                self.cmd = min(0.80, self.cmd + 0.012)
            elif f_max > 0.80 * f_safe:
                # v12: never loosen below the cmd that achieved the grasp
                # window unless force approaches crush. During a 180 deg
                # reorient the load shifts across the pads and f_max > 8 N
                # is normal; loosening 0.03/step there lets the box shift,
                # then re-grip spikes -- a crush mechanism, not protection.
                floor = self.cmd_grasp if f_max <= 0.85 * env.F_crush[
                    self.task['kind']] else 0.15
                self.cmd = max(floor, self.cmd - 0.03)
        cmd_hold = min(self.cmd, 0.85)

        if self.phase == 'select':
            self._sync_done_pads(env)
            self._refresh_target(env)
            if self.retreat_wait:
                # aborted with the fingers still around/in the object: open fully at the
                # current pose before retracting, otherwise the half-closed fingers drag it
                if env.grip_q[s] > 0.12 and self.t_phase < 45:
                    return self._servo(env, cur, env.tgt_R[s], 0.0)
                self.retreat_wait = False
            if self.t_phase < 2:
                self._sync_tasks(env)
            # bring the wrist camera back over the bin so the arm can see its next target
            obs_p, obs_R = env.tcp_obs[s], env.R_obs[s]
            at_obs = (self._pos_err(env, obs_p) < 0.030 and self._rot_err(env, obs_R) < 0.15)
            if not at_obs:
                return self._servo(env, obs_p, obs_R, 0.0, pos_step=0.010)
            self._sync_tasks(env)
            if self._all_done(env) or (self.tasks and all(task['done'] for task in self.tasks)):
                self._goto('done')
                return self._servo(env, cur, env.tgt_R[s], 0.0)
            live = self._live(env)
            cands = self._candidates(env)
            pick = None
            for task in self.tasks:
                if task['done']:
                    continue
                if _ablation('EPR_V26_TASK_SKIP', True) and \
                        task['slot']['name'] in self.skipped_slots:
                    continue
                t = self._find_task_track(env, task, live)
                if t is None:
                    continue
                good = None
                for c in cands:
                    if c[1] is t:
                        good = c
                        break
                if good is None or good[4] or not good[3]:
                    continue          # blocked / not feasible (front marker hidden): try another task
                pick = (task, good)
                break
            if pick is None and self.skipped_slots and \
                    _ablation('EPR_V26_TASK_SKIP', True) and \
                    any(not t['done'] for t in self.tasks):
                # v26: only skipped tasks remain -- fresh round on
                # them (bounded by horizon) beats no_target death
                self._note('only skipped tasks remain -> unskip all')
                self.skipped_slots = set()
                if not _ablation('EPR_V27_SKIP_GUARD', True):
                    self.attempts = 0  # v26 behaviour (ablation)
            if pick is None:
                if self.t_phase > 160:
                    # v4: classification/occlusion uncertainty -> rescan from the observe
                    # pose for a few cycles before giving up (new-environment objects may
                    # need several perception ticks to confirm in the object map)
                    max_rescan = int(getattr(env, 'expert_cfg', {}).get(
                        'select_rescan_cycles', 3))
                    if self.rescan_cycles < max_rescan:
                        self.rescan_cycles += 1
                        self._note('no feasible target -> rescan cycle %d/%d'
                                   % (self.rescan_cycles, max_rescan))
                        self._goto('select')
                    else:
                        self.failed = True
                        self.fail_reason = 'no_target'
                        self._goto('done')
                return self._servo(env, cur, env.tgt_R[s], 0.0)
            task, (score, t, psi, feas, blocked) = pick
            self.fast_retry_cnt = 0
            self.task = task
            self.slot = task['slot']
            self._setup_grasp(env, t, psi)
            self._note('target %s center=%s slot=(%.3f,%.3f) psi=%.0fdeg theta=%.0fdeg front_conf=%.2f' % (
                t['kind'], np.round(t['center'], 3), task['slot']['xy'][0], task['slot']['xy'][1],
                math.degrees(psi), math.degrees(self.grasp_yaw), t['front_conf']))
            self.last_perc = env.last_perc_step
            self.rescan_cycles = 0
            self._goto('pregrasp')
            return self._servo(env, self.pregrasp_pos, self.R_grasp, 0.0)

        if self.phase == 'pregrasp':
            self._refresh_target(env)
            a = self._servo(env, self.pregrasp_pos, self.R_grasp, 0.0)
            ok = (self._pos_err(env, self.pregrasp_pos) < 0.010 and self._rot_err(env, self.R_grasp) < 0.06)
            # row lock: never dive into the bin on the same row as the other arm
            peer_busy = False
            if self.peer is not None and self.peer.phase in ('pregrasp', 'descend', 'close') \
                    and self.peer.target is not None:
                if abs(float(self.peer.target['center'][1]) - float(self.target['center'][1])) < 0.09:
                    # same-row picks are serialised: left arm has priority
                    if self.peer.phase in ('descend', 'close') or (self.peer.phase == 'pregrasp' and self.side == 'right'):
                        peer_busy = True
            # v26: peer_busy used to override the phase timeout
            # with no exit; past the cap, skip to another row
            # (never override the row lock into descend).
            wait_act = _desc.pregrasp_wait_action(
                self.t_phase, peer_busy, ok) \
                if _ablation('EPR_V26_PHASE_EXITS', True) else \
                ('wait' if peer_busy else
                 'descend' if (ok or self.t_phase > 140) else 'wait')
            if wait_act == 'wait':
                if peer_busy:
                    self.wait_cnt += 1
            elif wait_act == 'skip':
                cur_slot = self.slot['name'] if self.slot else None
                slots = [t['slot']['name']
                         for t in (self.tasks or [])]
                if _ablation('EPR_V27_SKIP_GUARD', True) and not \
                        _desc.skip_allowed(
                            slots, self.done_pads,
                            self.skipped_slots, cur_slot,
                            self.skips_used):
                    # v27: single-task skill / budget exhausted --
                    # skipping only churns skip->unskip->attempts
                    # reset to the horizon (700000/700011). The
                    # peer will finish; keep waiting (row lock
                    # is never overridden into descend).
                    if peer_busy:
                        self.wait_cnt += 1
                else:
                    if cur_slot is not None:
                        self.skipped_slots.add(cur_slot)
                    self.skips_used += 1
                    self._note('pregrasp peer wait cap -> skip %s'
                               % cur_slot)
                    self.attempts = 0
                    self.task = None
                    self.target = None
                    self._goto('select')
            else:
                self.desc_stage = 0
                self._goto('descend')
            return a

        if self.phase == 'descend':
            # v29 fast retry from close: fingers may still be
            # half-closed around the box; open fully in place
            # before the stage-0 lift (mirror select retreat_wait,
            # else the lift drags the box).
            if self.fast_retry_cnt > 0 and env.grip_q[s] > 0.12 \
                    and self.t_phase < 45:
                return self._servo(env, cur, env.tgt_R[s], 0.0)
            self._refresh_target(env)
            # v13 descend force guard: gripper is OPEN here, so any pad
            # force is a collision, not a pinch. Side/tilted boxes
            # (footprint 50 mm wide / raised edge) put one finger ON TOP
            # of the box; without a guard the servo kept pressing to
            # pos_err<5 mm -- v12 side/tilted fmin median 0, fmax median
            # 27-33 N, crush_phase=descend 15/20, then retry loops ate
            # the horizon. Sustained single-finger load (or any hard
            # load) aborts to select; the retry lateral-search offset in
            # _refresh_grasp then shifts the pinch line. Upright boxes
            # (25 mm wide, pads straddle with >30 mm slack) never load
            # a pad in descend, so normal picks are unaffected.
            fmin_d = float(env.forces[s].min())
            fmax_d = float(env.forces[s].max())
            self._trace_spike(
                'descend', env.forces[s][0], env.forces[s][1],
                xy_err_m=float(np.linalg.norm(
                    env.tgt_pos[s][:2] - self.grasp_pos[:2])))
            # v14 relative-surface sample: pinch point (TCP advanced by
            # pinch_ahead along approach) in the box frame. Recorded on
            # any pad load >1 N so the guard trigger carries where on
            # the box surface the finger landed and how it slipped.
            if fmax_d > 1.0 and self.target is not None:
                try:
                    a_w = env.Rtcp[s] @ env.ik.arm[s]['B_l'][:, 0]
                    pinch = np.asarray(env.tcp[s], dtype=float) \
                        + env.pinch_ahead * a_w
                except Exception:
                    pinch = np.asarray(self.grasp_pos, dtype=float)
                coords = _rel.surface_coords(
                    pinch, self.target['center'],
                    self.target.get('up', [0, 0, 1]),
                    self.target.get('front', [0, -1, 0]))
                if self.desc_surf_prev is not None:
                    self.desc_slip_last, _ = _rel.slip(
                        self.desc_surf_prev, coords)
                self.desc_surf_prev = coords
                self.desc_surf_last = coords
            if (fmax_d > 6.0 and fmin_d < 0.35 * fmax_d) or fmax_d > 12.0:
                self.desc_contact_cnt += 1
            else:
                self.desc_contact_cnt = 0
            # v20 contact-immediate-stop: gripper is OPEN in descend,
            # any pad load >1.5 N is a collision. The v13 guard waits
            # 3 sustained steps >6/12 N; 55号 spikes complete in ONE
            # step (0->57 N) and repeat (4 events/episode), so waiting
            # only records more peaks. Stop now, retreat, and let the
            # directed-offset retry below shift the pinch line.
            contact_stop = _ablation('EPR_DESCEND_V20_CONTACT', False) \
                and _desc.contact_stop(fmax_d)
            if contact_stop:
                self.desc_contact_stop_count += 1
            if contact_stop or self.desc_contact_cnt >= 3:
                # v15: contact side from per-finger force (the loaded
                # finger), offset opposing it scaled by force diff.
                # v14 lat sign was mixed 2:1 -- log-only cross-check.
                f0_d, f1_d = float(env.forces[s][0]), float(env.forces[s][1])
                signs, sign_src = self._finger_lat_signs(env)
                directed = _rel.force_directed_offset(f0_d, f1_d, signs)
                self.contact_side_last = _rel.contact_side(f0_d, f1_d)
                self.contact_fdiff_last = abs(f0_d - f1_d)
                # v16: ablation switch + same-sign repeat suppression.
                # If the directed offset just tried already pointed this
                # way and the guard fired again, the offset is not
                # converging (wrong sign mapping or yaw-corner contact
                # that lateral shift cannot fix): fall back to the
                # blind table for the next retry instead of looping.
                if not _ablation('EPR_DIRECTED_OFFSET', True):
                    directed = 0.0
                elif directed != 0.0 and \
                        math.copysign(1.0, directed) == self.directed_tried_sign:
                    directed = 0.0
                self.guard_trigger_count += 1
                if directed != 0.0:
                    self.retry_lat_off = directed
                    self.directed_offs.append(float(directed))
                    self.directed_tried_sign = math.copysign(1.0, directed)
                self._note(
                    'descend contact side=%s f0=%.1f f1=%.1f fdiff=%.1f '
                    'directed_off=%.1fmm sign_src=%s lat_log=%.1fmm' % (
                        self.contact_side_last, f0_d, f1_d,
                        self.contact_fdiff_last,
                        self.retry_lat_off * 1e3, sign_src,
                        (self.desc_surf_last[0] * 1e3
                         if self.desc_surf_last is not None else float('nan'))))
                if _ablation('EPR_V26_HOVER_RAISE', True):
                    self.hover_raise = _desc.hover_raise_next(
                        self.hover_raise, self.desc_stage)
                if self.desc_stage >= 2:
                    # v27: lateral retries did not converge for
                    # stage-2 contact (77号 blind clamp, still
                    # descend_contact); raise floor next retry
                    self.contact_retries += 1
                self.attempts += 1
                self.cmd = 0.0
                self.desc_contact_cnt = 0
                self._note('descend single-finger contact fmin=%.1f fmax=%.1f'
                           ' -> retry %d' % (fmin_d, fmax_d, self.attempts))
                self._retry_or_select(env, 'descend_contact')
                return self._servo(env, cur, env.tgt_R[s], 0.0)
            # v21 segmented approach (58号: PD stiffness dominates,
            # spikes are one-step rigid-contact jumps; a finger
            # sweeping horizontally at box-top height is the
            # preventable geometry). Stage 0: lift to hover z with
            # xy held. Stage 1: translate xy at hover height.
            # Stage 2: pure vertical descent, xy frozen. No timeout
            # bypass into descent with xy unaligned (v20 stage-0
            # t>80 path). EPR_DESCEND_V21_SEGMENT=0 restores v20.
            # v26: stage 0/1 had no timeout exit (the t_phase check
            # lives in stage 2); align chase on a refreshed grasp
            # point could burn the whole horizon. Abort as a retry.
            if _ablation('EPR_V26_PHASE_EXITS', True) and \
                    _desc.descend_stage_timeout(
                        self.desc_stage, self.t_phase,
                        _desc.descend_timeout(
                            _ablation('EPR_DESCEND_V20_SPEED', True))):
                self.attempts += 1
                self.cmd = 0.0
                self._note('descend stage%d align timeout -> retry %d'
                           % (self.desc_stage, self.attempts))
                self.task = None
                self.target = None
                if self.attempts <= self._max_attempts(env):
                    self.retreat_wait = True
                    self._goto('select')
                else:
                    self._fail_or_skip(env, 'descend_align_timeout')
                return self._servo(env, cur, env.tgt_R[s], 0.0)
            top_z = self.target.get('top_z')
            # v23: hover top+40 -> top+60 mm; stage0/1 cap halved
            # and gain softened (cluster A lift scrape)
            hover_on = _ablation('EPR_DESCEND_V23_HOVER', True)
            hz = _desc.hover_z(self.grasp_pos[2], top_z, hover_on) \
                + (self.hover_raise if _ablation(
                    'EPR_V26_HOVER_RAISE', True) else 0.0)
            hover = np.array([self.grasp_pos[0], self.grasp_pos[1], hz])
            cap0 = _desc.stage01_cap(
                _ablation('EPR_DESCEND_V23_STAGE0', True),
                speed_on=_ablation('EPR_DESCEND_V20_SPEED', True))
            ps01 = _desc.stage01_pos_step(
                _ablation('EPR_DESCEND_V23_STAGE0', True))
            if _ablation('EPR_DESCEND_V21_SEGMENT', True) \
                    and self.desc_stage < 2:
                tgt = env.tgt_pos[s]
                xy_err = float(np.linalg.norm(
                    tgt[:2] - self.grasp_pos[:2]))
                # v24 timeout fix (68号): stage 1 is 90 mm of xy
                # transit at hover top+60 (finger bottom ~top+55,
                # >40 mm clear) -- the v23 1.5 mm/step cap there
                # costs ~58 steps/attempt and buys no safety; it
                # was cluster-A insurance for the stage-0 lift,
                # which stays slow. Fast stage 1 only with the
                # v23 corridor up; align tol 3 -> 5 mm (pad slack
                # >30 mm). Ablations EPR_DESCEND_V24_STAGE1 /
                # EPR_DESCEND_V24_ALIGN.
                v24_stage1 = _ablation('EPR_DESCEND_V24_STAGE1', True)
                self.desc_stage = _desc.descend_segment(
                    self.desc_stage, xy_err, hz - float(tgt[2]),
                    xy_tol=_desc.align_tol(
                        _ablation('EPR_DESCEND_V24_ALIGN', True)))
                if self.desc_stage == 0:
                    lift_tgt = np.array([tgt[0], tgt[1], hz])
                    return self._servo(env, lift_tgt, self.R_grasp,
                                       0.0, pos_step=ps01,
                                       pos_cap=cap0)
                if self.desc_stage == 1:
                    return self._servo(
                        env, hover, self.R_grasp, 0.0,
                        pos_step=_desc.stage1_pos_step(
                            v24_stage1, hover_on,
                            _ablation('EPR_DESCEND_V23_STAGE0', True)),
                        pos_cap=_desc.stage1_cap(
                            v24_stage1, hover_on,
                            _ablation('EPR_DESCEND_V23_STAGE0', True),
                            speed_on=_ablation(
                                'EPR_DESCEND_V20_SPEED', True)))
            elif self.desc_stage == 0:
                a = self._servo(env, hover, self.R_grasp, 0.0,
                                pos_step=ps01, pos_cap=cap0)
                if self._pos_err(env, hover) < 0.008 or \
                        self.t_phase > 80:
                    self.desc_stage = 1
                return a
            # stage 2: slow final descent (avoid pushing the object / neighbours). pos_step 0.10
            # caps the gain at ACT_POS/0.10: a 6 cm approach decays smoothly (~20-25 steps,
            # <= 7.5 mm/step) instead of slamming 15 mm/step and sagging into the object
            # v12: side-lying target descends gentler (gain ACT_POS/0.16):
            # finger bottoms work ~15 mm off the floor and a 7.5 mm/step
            # sag drives them into the floor/bin wall before close starts
            ps = 0.16 if self.target_up_z < 0.30 else 0.10
            # v19 descend-end speed limit (peak phase descend 24/100):
            # guard needs 3 sustained steps, but at <=7.5 mm/step the
            # finger can cross 18 N inside those 3 samples. Final
            # 25 mm (and any large rel_yaw approach) descends at gain
            # ACT_POS/0.22 resp. /0.16. Ablation EPR_DESCEND_V19_SLOW.
            if _ablation('EPR_DESCEND_V19_SLOW', True):
                if self._pos_err(env, self.grasp_pos) < 0.025:
                    ps = max(ps, 0.22)
                elif abs(self.rel_yaw) >= math.radians(8.0):
                    ps = max(ps, 0.16)
            # v30 (86号): hand_yaw>8deg stage2 slow (see
            # descend_ctrl.hand_yaw_stage2_ps)
            ps = _desc.hand_yaw_stage2_ps(
                ps, self.grasp_yaw,
                v30_on=_ablation('EPR_V30_STAGE2_SLOW', True))
            # v20 staged step cap (main lever): final 10 mm at
            # 0.4 mm/step, an order below v19's ~3.3 mm/step, so a
            # one-step rigid-contact penetration (and force jump)
            # shrinks proportionally. Timeout 140->240 with speed on
            # (approach estimate ~40 stage-2 steps + hover transit).
            speed_on = _ablation('EPR_DESCEND_V20_SPEED', True)
            cap = _desc.step_cap(self._pos_err(env, self.grasp_pos)) \
                if speed_on else None
            # v21 admittance force limit + soft gain: pad load in
            # descend raises the z target (PD target retreats above
            # the contact) instead of pressing on or full retry;
            # inverse gain grows near the grasp point. Both inert
            # with no pad load far above grasp (gate A unchanged).
            des = self.grasp_pos
            if _ablation('EPR_DESCEND_V22_ZFLOOR', True) \
                    and self.target_kind == 'box':
                # v22: enforce the hard floor on the stage-2 target
                # too (grasp_pos may predate a top_z refresh)
                fz = _desc.hard_floor_z(
                    self.target.get('top_z'),
                    env.obj_half_h[self.target_kind],
                    self.target_up_z,
                    below_top=(_desc.HARD_BELOW_TOP_V23
                               if _ablation(
                                   'EPR_DESCEND_V23_ZFLOOR8', True)
                               else None))
                if fz is not None and des[2] < fz:
                    des = np.array([des[0], des[1], fz])
            if _ablation('EPR_DESCEND_V21_ADMIT', True):
                new_lift = _desc.admittance_lift2(
                    fmax_d, self.adm_lift,
                    strong=_ablation('EPR_DESCEND_V22_ADMIT2', True))
                if new_lift > self.adm_lift:
                    self.adm_events += 1
                self.adm_lift = new_lift
                if self.adm_lift > 0.0:
                    des = des + np.array([0.0, 0.0, self.adm_lift])
            if _ablation('EPR_DESCEND_V21_SOFT', True):
                ps = _desc.soft_pos_step(
                    ps, float(env.tgt_pos[s][2] - self.grasp_pos[2]))
            a = self._servo(env, des, self.R_grasp, 0.0,
                            pos_step=ps, pos_cap=cap)
            if self._pos_err(env, self.grasp_pos) < 0.005 or \
                    self.t_phase > _desc.descend_timeout(speed_on):
                self.cmd = 0.0
                self.hold_cnt = 0
                self._goto('close')
            return a

        if self.phase == 'close':
            self._refresh_target(env)
            if self.moved_abort:
                self.attempts += 1
                self.cmd = 0.0
                self.moved_abort = False
                self.task = None
                self.target = None
                self._note('target moved during close -> retry %d' % self.attempts)
                if self.attempts <= self._max_attempts(env):
                    self.retreat_wait = True
                    self._goto('select')
                else:
                    self._fail_or_skip(env, 'close_failed')
                return self._servo(env, cur, env.tgt_R[s], 0.0)
            # keep the TCP at the grasp point, ramp the gripper command.
            # v12: side-lying pinch ramps at half rate -- low finger
            # clearance means a jam force rises faster than the abort
            # can react at full ramp (gate p95 215 N despite f_abort).
            # v12 grasp yaw spike: ramp also scales down with |rel_yaw|
            # (14 deg -> ~0.006/step) so a corner-first contact has time
            # to rotate/slide the box into alignment instead of the pad
            # driving the corner past 18 N. Relaxing the +-8 deg hand-yaw
            # clamp instead would swing the knuckle into the bin wall
            # (measured reach, see _setup_grasp), so it stays.
            # v17: forces are read BEFORE the ramp decision (env.forces
            # is last step's sample either way; the change is that the
            # ramp now reacts to it instead of being added first and
            # netted against a backoff after). EPR_CLOSE_V17=0 restores
            # the exact v16 path below for ablation.
            fmin = float(env.forces[s].min())
            fmax = float(env.forces[s].max())
            kind = self.target_kind or 'box'
            f_hi = env.F_tgt[1]
            f_lo = env.F_tgt[0]
            f_safe = env.F_safe[kind]
            f_abort = min(0.85 * env.F_crush[kind], 1.25 * f_safe)
            close_v17 = _ablation('EPR_CLOSE_V17', True)
            dec = _close.close_ramp(
                float(env.forces[s][0]), float(env.forces[s][1]),
                self.rel_yaw, side_lying=self.target_up_z < 0.30,
                prev_fmax=self.close_prev_fmax,
                f_hi=f_hi, f_safe=f_safe,
                v19_thresh=_ablation('EPR_CLOSE_V19_THRESH', True),
                v19_predict=_ablation('EPR_CLOSE_V19_PREDICT', True),
                v19_rate=_ablation('EPR_CLOSE_V19_RATE', True),
                cmd=self.cmd, corner_cnt=self.close_corner_cnt,
                v28_predict=_ablation('EPR_V28_PREDICT', True),
                v28_corner=_ablation('EPR_V28_CORNER', True),
                v32_creep=_ablation('EPR_V32_CREEP_FLOOR', True),
                ) if close_v17 else None
            self._trace_spike(
                'close', env.forces[s][0], env.forces[s][1],
                dec['reason'] if dec else 'v16',
                xy_err_m=float(np.linalg.norm(
                    env.tgt_pos[s][:2] - self.grasp_pos[:2])))
            if dec is not None:
                self.close_reason_counts[dec['reason']] = \
                    self.close_reason_counts.get(dec['reason'], 0) + 1
                self.close_steps += 1
            if self.t_phase > 2:
                ramp = 0.008 if self.target_up_z < 0.30 else 0.015
                ramp *= max(0.35, 1.0 - abs(self.rel_yaw)
                            / math.radians(25.0))
                # v15 first-contact pause, v16 DEFAULT OFF (ablation:
                # EPR_FIRST_CONTACT_PAUSE=1). The literature mechanism
                # pauses the LOADED finger of a 2-DoF gripper while the
                # free finger keeps closing; this gripper has ONE cmd
                # driving both fingers symmetrically, so holding cmd
                # pauses both -- the free pad can never arrive, the
                # loaded corner keeps taking servo pressure, and the
                # 40 dead steps (re-armable on force-ratio flicker,
                # since the counter reset whenever the condition
                # dropped) pushed close past the t_phase>55
                # close-missed abort and ate the 680-step grasp
                # horizon, which carries no retry cycle. Gate-B v15
                # fail phase close 19 + select 45 is that churn.
                # When enabled for ablation: 10-step TOTAL cap per
                # close, no flicker reset.
                if _ablation('EPR_FIRST_CONTACT_PAUSE', False) \
                        and _rel.first_contact_pause(
                            float(env.forces[s][0]),
                            float(env.forces[s][1])) \
                        and self.close_pause_total < 10:
                    self.close_pause_cnt += 1
                    self.close_pause_total += 1
                elif close_v17:
                    # v17 preventive curve (close_ctrl): contact-segment
                    # creep scaled by asymmetry/rel_yaw, corner freeze +
                    # backoff from 5 N, df/dt freeze. Balanced pinch at
                    # yaw~0 keeps the v16 ramp exactly (gate A path).
                    if dec['reason'] == 'corner':
                        self.close_corner_freezes += 1
                        self.close_corner_cnt += 1
                    elif dec['reason'] == 'df_freeze':
                        self.close_df_freezes += 1
                    self.cmd = min(1.0, max(
                        0.0, self.cmd + dec['ramp'] - dec['backoff']))
                else:
                    self.cmd = min(1.0, self.cmd + ramp)
            elif close_v17:
                # first 2 steps: no ramp (v16 parity), backoff only
                self.cmd = max(0.0, self.cmd - dec['backoff'])
            self.close_prev_fmax = fmax
            # v18: per-episode cmd trajectory hash (close phase).
            # Ablation on/off same-seed comparison: identical hash +
            # identical reason counts = curve truly inert; differing
            # hash = curve ran even if summary rates coincide.
            self.close_cmd_hash = (self.close_cmd_hash * 131
                                   + int(round(self.cmd * 10000.0))) \
                % 2147483647
            if fmax > f_abort and self.t_phase > 6:
                # one finger jammed against the object/neighbour: release immediately, do not crush
                self.attempts += 1
                self.cmd = 0.0
                self.task = None
                self.target = None
                self._note('over-force fmax=%.1f -> release, retry %d' % (fmax, self.attempts))
                if self.attempts <= self._max_attempts(env):
                    self.retreat_wait = True
                    self._goto('select')
                else:
                    self._fail_or_skip(env, 'over_force')
                return self._servo(env, cur, env.tgt_R[s], 0.0)
            if not close_v17:
                if fmax > f_hi and fmin < 0.35 * fmax:
                    # v12 corner contact: one pad loaded past the target
                    # window while the other is nearly free = box corner, not
                    # a pinch. Back the command off early (before f_safe /
                    # f_abort) so the box can pivot into the pads; continuing
                    # to ramp here is what crossed 18 N in gate B (19/100).
                    # v17 moves this intervention to 5 N (close_ctrl).
                    self.cmd = max(0.0, self.cmd - 0.03)
                elif fmax > f_safe:
                    self.cmd = max(0.0, self.cmd - 0.04)
            a = self._servo(env, self.grasp_pos, self.R_grasp, self.cmd, pos_step=0.006)
            reached = (fmin >= 0.8 * f_hi) or (fmin >= f_lo and self.cmd >= 0.85)
            if reached:
                self.hold_cnt += 1
            # closed on nothing / jammed: go back to the observe pose and retry the pick
            # v16: fmin<0.8 alone is also the corner-contact signature
            # (free pad ~0 while the loaded pad works the box into the
            # pinch under v12 backoff); aborting at 55 steps churned
            # recoverable corner contacts into select retries. Only
            # abort early when NOTHING is loaded (closed on air); a
            # loaded-but-unresolved corner gets until 160 steps.
            if not reached and fmin < 0.8 and (
                    (self.t_phase > 55 and fmax < 2.0)
                    or self.t_phase > _close.close_missed_limit(
                        self.rel_yaw, self.close_corner_cnt,
                        v28=_ablation('EPR_V28_MISSED', True))):
                self.attempts += 1
                self.cmd = 0.0
                self._note('close missed (fmin=%.1f fmax=%.1f) -> retry %d' % (fmin, fmax, self.attempts))
                self._retry_or_select(env, 'close_failed')
                return self._servo(env, cur, self.R_grasp, 0.0)
            if _close.close_stall_abort(
                    self.t_phase, fmin, reached, self.rel_yaw,
                    v32=_ablation('EPR_V32_CLOSE_STALL', True)):
                # v32: loaded-but-unresolved large-rel close;
                # fast retry instead of creeping to 380
                self.attempts += 1
                self.cmd = 0.0
                self._note('close stall fmin=%.1f fmax=%.1f t=%d'
                           ' -> retry %d'
                           % (fmin, fmax, self.t_phase,
                              self.attempts))
                self._retry_or_select(env, 'close_failed')
                return self._servo(env, cur, self.R_grasp, 0.0)
            if (reached and self.hold_cnt >= 8) or self.t_phase > 380:
                if fmin >= 2.5:
                    # keep the achieved command: boxes reach the window at cmd~0.4 while
                    # bottles (40 mm) need cmd~0.78-0.80; clamping to 0.50 opens the fingers
                    # off a bottle and it slips during lift
                    self.cmd_grasp = float(self.cmd)
                    self._note('grasp force fmin=%.1f fmax=%.1f cmd=%.2f' % (fmin, fmax, self.cmd))
                    self.lift_goal = env.tcp[s] + np.array([0.0, 0.0, 0.10])
                    air_x = env.bin_center[0] + (0.0 if s == 'right' else -0.15)
                    self.air_point = np.array([air_x, env.bin_center[1] - 0.10, env.floor_top + 0.21])
                    self.fast_retry_cnt = 0
                    self._goto('lift')
                else:
                    self._note('close failed fmin=%.2f fmax=%.2f cmd=%.2f' % (fmin, fmax, self.cmd))
                    self.attempts += 1
                    self.cmd = 0.0
                    self._retry_or_select(env, 'close_failed')
            return a

        if self.phase == 'lift':
            a = self._servo(env, self.lift_goal, self.R_grasp, cmd_hold, pos_step=0.004)
            if env.tcp[s][2] >= self.lift_goal[2] - 0.006 or self.t_phase > 80:
                if float(env.forces[s].min()) < 1.5:
                    self._recover_to_select(
                        env, 'slip_lift fmin=%.2f' % float(env.forces[s].min()))
                else:
                    self._goto('air')
            return a

        if self.phase in ('air', 'reorient', 'carry'):
            # v4: dropped object (pinch force gone for several steps) -> re-grasp
            if float(env.forces[s].min()) < 0.8:
                self.drop_cnt += 1
                if self.drop_cnt >= 6:
                    self._recover_to_select(env, 'dropped_%s' % self.phase)
                    return self._servo(env, cur, env.tgt_R[s], 0.0)
            else:
                self.drop_cnt = 0

        if self.phase == 'air':
            a = self._servo(env, self.air_point, self.R_grasp, cmd_hold, pos_step=0.006)
            if self._pos_err(env, self.air_point) < 0.012 or self.t_phase > 140:
                R_obj = env.held_est[s]['R']
                R_delta = R_obj.T                      # maps object frame -> world target frame
                self.R_final = R_delta @ env.tgt_R[s]
                # v12: large rotations (inverted box = 180 deg) go through
                # a halfway waypoint at reduced speed with an extended
                # timeout. One-shot 180 deg servoing saturated every rot
                # axis, the IK path swung the held box through the arm/bin
                # and crush was 86% (gate A inverted); grasp geometry was
                # proven identical to upright, so the damage is here.
                er = rot_err(self.R_final, env.tgt_R[s])
                self.reorient_angle = float(np.linalg.norm(er))
                self.reorient_stage = 0
                if self.reorient_angle > math.radians(60.0):
                    if self.reorient_angle > math.radians(170.0):
                        # rot_err axis extraction divides by sin(angle):
                        # at ~180 deg (inverted box) it is numerically
                        # garbage. Recover the axis from Re + I instead
                        # (largest column, sign fixed by the skew part).
                        Re = self.R_final @ env.tgt_R[s].T
                        M = Re + np.eye(3)
                        axis = M[:, int(np.argmax(
                            np.linalg.norm(M, axis=0)))]
                        axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
                        skew = np.array([Re[2, 1] - Re[1, 2],
                                         Re[0, 2] - Re[2, 0],
                                         Re[1, 0] - Re[0, 1]])
                        if float(axis @ skew) < 0:
                            axis = -axis
                    else:
                        axis = er / max(self.reorient_angle, 1e-9)
                    self.R_mid = axis_angle(axis, 0.5 * self.reorient_angle) \
                        @ env.tgt_R[s]
                    # extra steps ~ angle / (rot_scale*ACT_ROT) beyond the
                    # 160 base, capped so a stuck wrist still gives up
                    self.reorient_extra = int(min(220, max(0,
                        self.reorient_angle / (0.35 * ACT_ROT) - 160)))
                    # raise the rotation centre clear of bin walls/peer arm
                    self.air_point = self.air_point + np.array([0.0, 0.0, 0.05])
                else:
                    self.R_mid = None
                    self.reorient_extra = 0
                self.stuck_cnt = 0
                self.last_rot_err = None
                self._note('reorient start: up=%s front=%s  yaw=%.0fdeg angle=%.0fdeg' % (
                    np.round(R_obj[:, 2], 2), np.round(-R_obj[:, 1], 2),
                    math.degrees(math.atan2(R_delta[1, 0], R_delta[0, 0])),
                    math.degrees(self.reorient_angle)))
                self._goto('reorient')
            return a

        if self.phase == 'reorient':
            # rotate slower while holding in the air: fast wrist torque made the box slip out.
            # v12: large angles rotate slower still, via the midpoint, and
            # PAUSE rotation while finger force is high instead of pushing
            # through into crush (force settles as the box re-seats).
            target_R = self.R_mid if (self.R_mid is not None
                                      and self.reorient_stage == 0) \
                else self.R_final
            rot_scale = 0.35 if self.reorient_angle > math.radians(60.0) \
                else 0.55
            f_max_now = float(env.forces[s].max())
            kind_now = self.target_kind or 'box'
            if f_max_now > 0.70 * env.F_crush[kind_now]:
                rot_scale = 0.0
            a = self._servo(env, self.air_point, target_R, cmd_hold,
                            pos_step=0.006, rot_scale=rot_scale)
            re = self._rot_err(env, target_R)
            if self.R_mid is not None and self.reorient_stage == 0 \
                    and re < 0.06:
                self.reorient_stage = 1
                self.stuck_cnt = 0
                self.last_rot_err = None
                self._note('reorient midpoint reached, continuing')
                return a
            re_final = self._rot_err(env, self.R_final)
            if re_final < 0.04 or self.t_phase > 160 + self.reorient_extra:
                self._note('reorient done err=%.3f' % re_final)
                self.R_final = env.tgt_R[s].copy()
                self._goto('carry')
            else:
                if rot_scale > 0.0 and self.last_rot_err is not None \
                        and re > self.last_rot_err - 0.004:
                    self.stuck_cnt += 1
                elif rot_scale > 0.0:
                    self.stuck_cnt = 0
                self.last_rot_err = re
                if self.stuck_cnt > 40:
                    self._note('reorient stuck err=%.2f, keep current orientation' % re_final)
                    self.R_final = env.tgt_R[s].copy()
                    self._goto('carry')
            return a

        if self.phase == 'carry':
            if self.place_high is None:
                self._compute_place(env)
            a = self._servo(env, self.place_high, self.R_final, cmd_hold, pos_step=0.008)
            if self._pos_err(env, self.place_high) < 0.014 or self.t_phase > 180:
                self._goto('lower')
            return a

        if self.phase == 'lower':
            # gentle proportional descent: pos_step is the error that maps to a full action
            # (full action moves ACT_POS=15 mm), so 0.06 gives a 0.25 gain -> <=4 mm/step near
            # the pad instead of slamming the box 15 mm/step into the board (force spike -> crush)
            a = self._servo(env, self.place_pos, self.R_final, cmd_hold, pos_step=0.06)
            fmax = float(env.forces[s].max())
            # pad contact is kind-aware, 0.75 * F_crush (box 13.5, bottle 22.5): normal box
            # holding forces are 8-10.4 N here (a 10.0 threshold false-triggered mid-air),
            # while a wedged box spikes fast toward the 18 N crush limit
            kind_place = self.target_kind or 'box'
            f_contact = 0.75 * env.F_crush[kind_place]
            if env.tcp[s][2] <= self.place_pos[2] + 0.004 or fmax > f_contact:
                if fmax > f_contact:
                    self._note('pad contact at tcp z=%.3f fmax=%.1f' % (env.tcp[s][2], fmax))
                self._goto('release')
            elif self.t_phase > 45:
                # blocked / cannot reach the pad: never release in mid-air (it would drop the
                # object and knock over what is already placed). Lift back and retry the approach.
                if self.place_retries < 2:
                    self.place_retries += 1
                    self._note('lower stalled at tcp z=%.3f -> lift back and retry %d' % (
                        env.tcp[s][2], self.place_retries))
                    self.place_high = None
                    self._goto('carry')
                else:
                    self._note('place blocked, keep holding (tcp z=%.3f)' % env.tcp[s][2])
                    self.failed = True
                    self.fail_reason = 'place_blocked'
                    self._goto('done')
            return a

        if self.phase == 'release':
            self.cmd = max(0.0, self.cmd - 0.10)
            a = self._servo(env, self.place_pos, self.R_final, self.cmd, pos_step=0.003)
            fmax = float(env.forces[s].max())
            if (self.cmd <= 0.02 or fmax < 0.3) and self.t_phase >= 14:
                self.retreat_pos = env.tcp[s] + np.array([0.0, -0.045, 0.09])
                self._goto('retreat')
            return a

        if self.phase == 'retreat':
            if self.retreat_pos is None:
                self.retreat_pos = cur + np.array([0.0, -0.045, 0.09])
            a = self._servo(env, self.retreat_pos, self.R_final, 0.0, pos_step=0.006)
            if self._pos_err(env, self.retreat_pos) < 0.015 or self.t_phase > 60:
                # v35: done_pads only when the placed caliber agrees
                # (env.placed via fixed slot, or placement registering
                # ok_count>0); otherwise the task stays open and
                # select re-syncs -- no expert/scorer split (105号 C).
                self._sync_done_pads(env)
                if self.task is not None and self.slot is not None:
                    tname = self.task.get('name')
                    registering = bool(tname) and int(
                        getattr(env, 'ok_count', {}).get(tname, 0)) > 0
                    if self.slot['name'] in self.done_pads or registering:
                        self.task['done'] = True
                        self.done_pads.add(self.slot['name'])
                    else:
                        self._note('retreat: pad %s not confirmed placed, '
                                   'task stays open' % self.slot['name'])
                self.attempts = 0
                self.place_pos = None
                self.place_high = None
                # one object per arm: both arms work at the same time, each on its own pad;
                # hold still for a moment so the env's placement-hold window can elapse
                self._goto('hold')
            return a

        if self.phase == 'hold':
            self._sync_done_pads(env)
            a = self._servo(env, cur, env.tgt_R[s], 0.0)
            if self.t_phase > 15:
                if not self._all_done(env) and self.tasks is not None and \
                        any(not t['done'] for t in self.tasks):
                    # more medicines left on this arm's pads: select the next one
                    self.task = None
                    self.target = None
                    self._goto('select')
                elif not self._all_done(env):
                    # nothing visible yet for a remaining row (occluded): refresh from perception
                    self.task = None
                    self.target = None
                    self._goto('select')
                else:
                    self._goto('done')
            return a

        # done: hold pose, gripper open
        return self._servo(env, cur, env.tgt_R[s], 0.0)

    def _compute_place(self, env):
        s = self.side
        kind = self.target_kind or 'box'
        hh = env.obj_half_h[kind]
        zoff = env.grasp_z_off[kind]
        a_w = self.R_final @ env.ik.arm[s]['B_l'][:, 0]
        sl = self.slot
        base = np.array([sl['xy'][0], sl['xy'][1], sl['z'] + hh]) - env.pinch_ahead * a_w + \
            np.array([0.0, 0.0, zoff])
        self.place_pos = base + np.array([0.0, 0.0, 0.002])
        self.place_high = base + np.array([0.0, 0.0, 0.085])


def env_ix(ex, env, hi=0):
    return env.ix1 if hi else env.ix0


def env_iy(ex, env, hi=0):
    return env.iy1 if hi else env.iy0


class ClutterExpert:
    """Both arms at once: two independent per-arm state machines, one 14-dim action out."""

    def __init__(self, env, verbose=False, allow_abnormal=False):
        self.env = env
        self.verbose = verbose
        self.arms = {s: _ArmExpert(env, s, allow_abnormal=allow_abnormal)
                     for s in SIDES}
        self.arms['right'].peer = self.arms['left']
        self.arms['left'].peer = self.arms['right']
        self.reset()

    def reset(self):
        for a in self.arms.values():
            a.reset()

    @property
    def log(self):
        out = []
        for s in SIDES:
            out += self.arms[s].log
        return out

    @property
    def failed(self):
        return any(a.failed for a in self.arms.values())

    @property
    def t_phase(self):
        return max(a.t_phase for a in self.arms.values())

    def set_allow_abnormal(self, flag):
        for a in self.arms.values():
            a.allow_abnormal = bool(flag)

    @property
    def phases(self):
        return {s: a.phase for s, a in self.arms.items()}

    def snapshot(self):
        return {s: a.snapshot() for s, a in self.arms.items()}

    def restore(self, snap):
        for s, a in self.arms.items():
            if s in snap:
                a.restore(snap[s])

    @property
    def phase(self):
        if all(a.phase == 'done' for a in self.arms.values()):
            return 'done'
        return next((a.phase for a in self.arms.values() if a.phase != 'done'), 'select')


    def adopt(self, env, state=None, phase_hint=None):
        """Take over mid-box from the skill selector (v10 fallback fix).

        v7-v9 fallback was a second ClutterExpert reset() at episode start
        in 'select': select servos back to the observe pose with gripper
        cmd 0 (fully open), so switching to it while holding a box threw
        the box away -- the v5 pre-roll reset bug on the fallback path.
        adopt() instead synchronises each arm from CURRENT env state:
          held box  -> task/slot from env.slot_of, gripper cmd preserved
                       from current closure, phase lift (or carry/lower
                       when phase_hint says the box is already carried);
                       never select, never cmd 0 while holding.
          empty arm -> select (cmd 0 is correct empty-handed), done_pads
                       synced from env.placed so finished pads stay done.
        state: optional selector state dict (held_name/held_side/skill)
        used as a hint; env.held_by is authoritative when present.
        Returns {side: phase} after adoption."""
        state = state or {}
        hint = phase_hint or state.get('skill')
        placed_slots = {env.slot_of[n]['name'] for n in getattr(env, 'placed', ())
                        if n in getattr(env, 'slot_of', {})}
        for side in SIDES:
            arm = self.arms[side]
            arm.done_pads = set(placed_slots)
            arm.failed = False
            arm.fail_reason = None
            arm.attempts = 0
            arm.drop_cnt = 0
            arm.retreat_wait = False
            # v34: clear residual per-task counters from whatever this
            # expert instance did before adoption (previous box/episode).
            # Stale skipped_slots/skips_used made select skip live tasks,
            # stale rescan/fast-retry/contact/place counters tripped
            # their caps on the first adopted step.
            arm.skipped_slots = set()
            arm.rescan_cycles = 0
            arm.fast_retry_cnt = 0
            arm.contact_retries = 0
            arm.place_retries = 0
            arm.skips_used = 0
            held = [n for n in getattr(env, 'held_by', {}).get(side, ())
                    if n not in getattr(env, 'placed', ())]
            if not held and state.get('held_side') == side \
                    and state.get('held_name'):
                held = [state['held_name']]
            if not held:
                arm.task = None
                arm.target = None
                arm.slot = None
                arm.cmd = 0.0
                arm.cmd_grasp = 0.0
                # v35: empty but gripper still closed around/near a box
                # (failed grasp mid-close): open in place before the
                # select servo drags it (retreat_wait, 105号 C).
                arm.retreat_wait = bool(
                    float(getattr(env, 'grip_q', {}).get(side, 0.0)) > 0.12)
                arm._goto('done' if arm._all_done(env) else 'select')
                continue
            name = held[0]
            slot = getattr(env, 'slot_of', {}).get(name)
            kind = getattr(env, 'kind', {}).get(name, 'box')
            center = None
            if name in getattr(env, 'gt', {}):
                center = np.asarray(env.gt[name][0], dtype=float)
            else:  # sensor map fallback: nearest entry of the same kind
                cands = [t for t in getattr(env, 'obj_map', [])
                         if t.get('kind') == kind]
                if cands:
                    center = np.asarray(cands[0]['center'], dtype=float)
            if center is None:
                center = np.asarray(env.tcp[side], dtype=float)
            arm.task = {'kind': kind, 'center': center, 'slot': slot,
                        'done': False, 'name': name}
            arm.tasks = [arm.task]
            arm.target = {'kind': kind, 'center': center.copy()}
            arm.target_kind = kind
            arm.slot = slot
            arm.grasp_center = center.copy()
            # preserve gripper closure: cmd is 0..1 closure, grip_q is the
            # joint opening in actuator units (GRIPPER_CMD_MAX at cmd 1)
            closure = float(np.clip(
                float(env.grip_q[side]) / max(GRIPPER_CMD_MAX, 1e-6),
                0.0, 1.0))
            # v35: gripper truth from the selector's last executed
            # action (state['last_action'] grip dims 6/13). grip_q
            # alone under-reads the commanded closure on a box that
            # blocks the fingers, so adopt loosened the grip (105号 C).
            last_cmd = 0.0
            la = state.get('last_action')
            if la is not None and len(la) > (6 if side == 'right' else 13):
                last_cmd = 0.5 * (float(la[6 if side == 'right' else 13])
                                  + 1.0)
            arm.cmd = max(closure, last_cmd, 0.15)
            # v34: cmd_grasp is the close-achieved floor later phases
            # hold against; adopt never set it, so a stale/zero floor
            # let carry/lower relax the grip below the adopted closure.
            arm.cmd_grasp = float(arm.cmd)
            arm.R_grasp = np.asarray(env.tgt_R[side], dtype=float).copy()
            # v35: rebuild the final orientation from the held-object
            # estimate (same math as the air phase) instead of assuming
            # the current wrist pose is already place-ready -- adopt
            # after a model grasp otherwise carried the box in whatever
            # orientation the policy left it (105号 C).
            arm.R_final = arm.R_grasp.copy()
            he = getattr(env, 'held_est', {}).get(side) or {}
            if he.get('active') and he.get('R') is not None:
                try:
                    arm.R_final = np.asarray(he['R'], dtype=float).T @ \
                        arm.R_grasp
                except Exception:
                    arm.R_final = arm.R_grasp.copy()
            arm.lift_goal = np.asarray(env.tcp[side], dtype=float) + \
                np.array([0.0, 0.0, 0.10])
            arm.air_point = np.array(
                [env.bin_center[0] + (0.0 if side == 'right' else -0.15),
                 env.bin_center[1] - 0.10, env.floor_top + 0.21])
            arm.place_pos = None
            arm.place_high = None
            arm.retreat_pos = None
            arm.hold_cnt = 0
            # v35 hint vocabulary aligned with the selector's skill
            # names (grasp/orient/lift_carry/place) plus legacy expert
            # phase names. lift_carry only goes straight to carry when
            # the state says carry_ready; otherwise lift->air->
            # reorient rebuilds orientation first. place -> carry
            # (lower re-descends; never release from adopt height).
            if hint in ('carry', 'lower') and slot is not None:
                arm._compute_place(env)
                arm._goto('lower' if hint == 'lower' else 'carry')
            elif hint == 'place' and slot is not None:
                arm._compute_place(env)
                arm._goto('carry')
            elif hint == 'lift_carry' and slot is not None and \
                    state.get('carry_ready'):
                arm._compute_place(env)
                arm._goto('carry')
            elif hint in ('air', 'reorient', 'orient'):
                arm._goto('air')
            else:   # grasp / lift_carry-not-ready / lift / unknown
                arm._goto('lift')
            arm._note('adopt held %s phase=%s cmd=%.2f' % (name, arm.phase,
                                                           arm.cmd))
        return {s_: a.phase for s_, a in self.arms.items()}

    def act(self, env, advance=True):
        """advance=False: compute the expert action at the current state without mutating any
        arm state (used to label DAgger policy steps: the state machine must only move forward
        on steps where its own action is actually executed)."""
        a = np.zeros(ACT_DIM)
        if advance:
            # v36: next env step is expert-driven -> tighter lead
            # table in clutter_env anti-windup (consumed per step;
            # advance=False DAgger labels must not flag policy steps)
            try:
                env._v36_expert_lead = True
            except Exception:
                pass
        for i, s in enumerate(SIDES):
            arm = self.arms[s]
            if advance:
                a[i * 7:(i + 1) * 7] = arm.act(env)
            else:
                snap = arm.snapshot()
                a[i * 7:(i + 1) * 7] = arm.act(env)
                arm.restore(snap)
        return a


# ---------------------------------------------------------------------- runner
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=3)
    ap.add_argument('--curriculum', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--perception-every', type=int, default=5)
    ap.add_argument('--max-steps', type=int, default=1600)
    ap.add_argument('--no-perception', action='store_true')
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--vis-dir', type=str, default='')
    args = ap.parse_args()
    env = ClutterEnv(seed=args.seed, curriculum=args.curriculum, use_perception=not args.no_perception,
                     perception_every=args.perception_every, max_steps=args.max_steps)
    if args.vis_dir:
        os.makedirs(args.vis_dir, exist_ok=True)
    expert = ClutterExpert(env, verbose=args.verbose)
    n_ok = 0
    for ep in range(args.episodes):
        seed = args.seed + ep
        obs, info = env.reset(seed=seed)
        expert.reset()
        t0 = time.time()
        phases = []
        last_phase = None
        while not env.done:
            a = expert.act(env)
            obs, r, done, info = env.step(a)
            # expert finished its sequence: a failure can be cut short, a placement needs the
            # env's success-hold window to elapse
            if expert.phase == 'done' and (expert.failed or expert.t_phase > 25):
                break
            if expert.phase != last_phase:
                last_phase = expert.phase
                phases.append((expert.phase, info['steps'], round(info['phi'], 2)))
        ok = bool(info.get('success'))
        n_ok += int(ok)
        print('[ep %d seed=%d] %s steps=%d time=%.1fs phi=%.2f placed=%s fail=%s milestones=%s' % (
            ep, seed, 'SUCCESS' if ok else 'fail', info['steps'], time.time() - t0, info['phi'],
            info.get('placed'), info.get('fail'), info.get('milestones')), flush=True)
        print('    phases:', phases, flush=True)
        for line in expert.log:
            print('    ' + line, flush=True)
    print('=== expert success %d/%d ===' % (n_ok, args.episodes))
    env.close()


if __name__ == '__main__':
    main()
