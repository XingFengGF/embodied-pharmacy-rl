# -*- coding: utf-8 -*-
"""Pick-carry-place task: G1 grasps the bottle on shelf_group_03 with BOTH grippers, lifts it,
pulls it out of the bay, drives to the neighboring cabinet shelf_group_04, extends into the
free target slot, sets the bottle down upright with FRONT facing outward, releases and retracts.

Hard constraints (same as pick task): bottle stays upright (never inverted), front (-Y label)
faces outward; final placement on the orange pad (2.08, 2.64) must be upright + aligned + stable
with both grippers open and retracted.

Action (13-d, [-1, 1]):
  0:10  arms [dx, dy, dz, dyaw, gripper] x2 (same as DualArmBottleEnv)
  10:13 base target delta [dx_world, dy_world, dyaw] (ACT_BASE per step; wheels track target by PD)
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)
import layout as L
from dual_arm_bottle_env import (DualArmBottleEnv, BASE_POSE, BOTTLE_REST, BOTTLE_NAME, GRASP_OFFSET,
                                 YAW0, YAW_LIMITS, ACT_POS, ACT_YAW, ACT_GRIP, TOUCH_REF)
from robot_env import twist_to_wheels, wrap_angle, yaw_from_xyzw, quat_from_yaw

CARRY_XML = os.path.join(PROJ, 'mjcf', 'pharmacy_rl_carry.xml')
PLACE_POS = np.array([2.39, 2.64, 0.80], dtype=float)
BASE_TARGET = (2.39, 1.78, math.pi / 2.0)
ACT_BASE = 0.03          # m per control step for base target x/y (0.75 m/s at 25 Hz)
ACT_BASE_YAW = 0.04      # rad per control step
CARRY_WS_LO = np.array([0.55, 1.98, 0.60])
CARRY_WS_HI = np.array([2.95, 2.82, 1.12])


class DualArmCarryEnv(DualArmBottleEnv):
    def __init__(self, xml: str = CARRY_XML, seed: int = 0, control_substeps: int = 10,
                 max_steps: int = 260, randomize: bool = True,
                 bottle_yaw_range: float = math.radians(30.0), jitter: float = 0.005,
                 settle_steps: int = 40, hold_need: int = 6):
        super().__init__(xml=xml, seed=seed, control_substeps=control_substeps, max_steps=max_steps,
                         randomize=randomize, bottle_yaw_range=bottle_yaw_range, jitter=jitter,
                         settle_steps=settle_steps, hold_need=hold_need)
        # also reset the neighboring cabinet layer items (shelf_04_layer_01)
        extra = [it['name'] for it in L.medicine_layout() if it['shelf'] == 4 and it['layer'] == 1]
        for n in extra:
            try:
                fb = self.model.get_body(n).floatingbase
            except Exception:
                continue  # box removed in the carry scene
            self.item_fb[n] = fb
            self.item_rest[n] = (np.asarray(fb.get_translation(self.data), dtype=float).copy(),
                                 np.asarray(fb.get_rotation(self.data), dtype=float).copy())
            self.layer_items.append(n)
        self.obs_dim = 39
        self.action_dim = 13
        self._base_tgt = np.array([BASE_POSE[0], BASE_POSE[1], BASE_POSE[2]], dtype=float)
        self._prev_action = np.zeros(13, dtype=float)

    # ---------------- base tracking ----------------
    def _hold_base_step(self):
        """Wheel PD station-keeping / tracking toward self._base_tgt."""
        pos = np.asarray(self.fb.get_translation(self.data), dtype=float)
        quat = np.asarray(self.fb.get_rotation(self.data), dtype=float)
        yaw = yaw_from_xyzw(quat)
        ex = self._base_tgt[0] - float(pos[0])
        ey = self._base_tgt[1] - float(pos[1])
        eyaw = wrap_angle(self._base_tgt[2] - yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        ex_b = c * ex + s * ey
        ey_b = -s * ex + c * ey
        v_w = np.asarray(self.fb.get_global_linear_velocity(self.data), dtype=float)
        w_g = np.asarray(self.fb.get_global_angular_velocity(self.data), dtype=float)
        v_b = np.array([c * v_w[0] + s * v_w[1], -s * v_w[0] + c * v_w[1]])
        vx_b = float(np.clip(8.0 * ex_b - 0.5 * v_b[0], -0.9, 0.9))
        vy_b = float(np.clip(8.0 * ey_b - 0.5 * v_b[1], -0.9, 0.9))
        wz = float(np.clip(12.0 * eyaw - 0.5 * float(w_g[2]), -1.2, 1.2))
        ws = np.clip(twist_to_wheels(vx_b, vy_b, wz), -25.0, 25.0)
        for act, w in zip(self.wheel_acts, ws):
            act.set_ctrl(self.data, float(w))
        self.model.step(self.data)

    # ---------------- state / obs ----------------
    def _state(self):
        st = super()._state()
        pos = np.asarray(self.fb.get_translation(self.data), dtype=float)
        quat = np.asarray(self.fb.get_rotation(self.data), dtype=float)
        yaw = yaw_from_xyzw(quat)
        st['base'] = (float(pos[0]), float(pos[1]), float(yaw))
        st['base_err'] = (float(self._base_tgt[0] - pos[0]), float(self._base_tgt[1] - pos[1]),
                          float(wrap_angle(self._base_tgt[2] - yaw)))
        st['db'] = float(np.linalg.norm(st['bottle_pos'][:2] - PLACE_POS[:2]))
        return st

    def _obs_from_state(self, st):
        p_bot = st['bottle_pos']
        parts = []
        for side, ti in (('right', slice(0, 2)), ('left', slice(2, 4))):
            a = st[side]
            parts += [
                (a['tcp'] - a['goal']) / 0.10,
                (a['tcp'] - BOTTLE_REST) / 0.50,   # absolute hand pose: makes every phase observable
                np.array([math.sin(a['yaw']), math.cos(a['yaw'])]),
                np.array([a['closed']]),
                np.clip(st['touch'][ti] / TOUCH_REF, 0.0, 1.0),
            ]
        parts += [
            (p_bot - BOTTLE_REST) / 1.50,   # wide scale: bottle travels ~1.2 m across the aisle
            st['up'],
            st['front'][:2],
            np.array([st['right']['dist'] / 0.15, st['left']['dist'] / 0.15]),
        ]
        bx, by, byaw = st['base']
        parts += [
            np.array([(bx - self._base_tgt[0]) / 0.20, (by - self._base_tgt[1]) / 0.20,
                      math.sin(byaw - self._base_tgt[2]), math.cos(byaw - self._base_tgt[2])]),
            (p_bot - PLACE_POS) / 1.00,   # wide scale: up to ~1.2 m away at the pick cabinet
        ]
        return np.concatenate(parts).astype(np.float32)

    # ---------------- reset / step ----------------
    def reset(self, seed=None):
        self._base_tgt = np.array([BASE_POSE[0], BASE_POSE[1], BASE_POSE[2]], dtype=float)
        obs, info = super().reset(seed=seed)
        self._prev_action = np.zeros(13, dtype=float)
        return obs, info

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float).reshape(13), -1.0, 1.0)
        self._ik_sync()
        old = self._base_tgt.copy()
        self._base_tgt[0] = float(np.clip(old[0] + ACT_BASE * a[10], 0.95, 2.60))
        self._base_tgt[1] = float(np.clip(old[1] + ACT_BASE * a[11], 1.60, 1.96))
        self._base_tgt[2] = float(np.clip(old[2] + ACT_BASE_YAW * a[12],
                                          math.pi / 2 - 0.25, math.pi / 2 + 0.25))
        dxy = self._base_tgt[:2] - old[:2]
        dyaw = self._base_tgt[2] - old[2]
        for k, side in enumerate(('right', 'left')):
            aa = a[k * 5:(k + 1) * 5]
            delta = ACT_POS * aa[:3] + np.array([dxy[0], dxy[1], 0.0])
            self._target_pos[side] = np.clip(self._target_pos[side] + delta, CARRY_WS_LO, CARRY_WS_HI)
            lo, hi = YAW_LIMITS[side]
            self._target_yaw[side] = float(np.clip(self._target_yaw[side] + ACT_YAW * aa[3] + dyaw, lo, hi))
            self._grip_cmd[side] = float(np.clip(self._grip_cmd[side] + ACT_GRIP * aa[4], 0.0, 1.0))
            q_cur = self._arm_q(side)
            q_ik, pe, ae = self.ik.solve(side, self._target_pos[side], self._target_yaw[side],
                                         q_init=q_cur, iters=8)
            self._set_arm(side, q_ik, self._grip_cmd[side])
        for _ in range(self.control_substeps):
            self._hold_base_step()

        st = self._state()
        reward, done, info = self._reward_done(a, st)
        self.step_count += 1
        self.ep_return += reward
        self._prev_action = a.copy()
        if self.step_count >= self.max_steps:
            done = True
            info['timeout'] = True
        info['success'] = self.success
        info['steps'] = self.step_count
        info['ep_return'] = round(self.ep_return, 3)
        self.last_state = st
        return self._obs_from_state(st), float(reward), bool(done), info

    def _reward_done(self, a, st):
        tR, tL = st['touch'][0:2], st['touch'][2:4]
        contact_R = float(np.clip(min(tR) / TOUCH_REF, 0.0, 1.0))
        contact_L = float(np.clip(min(tL) / TOUCH_REF, 0.0, 1.0))
        dR = st['right']['dist']
        dL = st['left']['dist']
        closed_R = st['right']['closed']
        closed_L = st['left']['closed']
        lift = float(np.clip((st['bottle_pos'][2] - self.bottle_z0) / 0.09, 0.0, 1.0))
        up_z = st['up_z']
        cos_front = st['cos_front']
        db = st['db']

        both_hold = (contact_R > 0.30) and (contact_L > 0.30)
        upright = up_z > 0.97
        aligned = cos_front > 0.94
        on_target = db < 0.06
        lowered = abs(float(st['bottle_pos'][2]) - float(self.bottle_z0)) < 0.02
        released = (closed_R < 0.15) and (closed_L < 0.15)
        retracted = (dR > 0.085) and (dL > 0.085)
        placed = on_target and lowered and upright and aligned and released and retracted

        r = -0.10  # time cost
        # 1) reach / pinch (pick phase)
        r += 0.45 * (max(0.0, 1.0 - dR / 0.15) + max(0.0, 1.0 - dL / 0.15))
        r += 0.30 * (math.exp(-(dR / 0.03) ** 2) + math.exp(-(dL / 0.03) ** 2))
        r += 0.60 * (contact_R + contact_L)
        r += 0.25 * (contact_R * self._grip_cmd['right'] + contact_L * self._grip_cmd['left'])
        # 2) lift + orientation + carry progress, only while BOTH grippers firmly pinch
        if both_hold:
            r += 1.00 * lift
            r += lift * (0.50 * 0.5 * (1.0 + max(-1.0, min(1.0, cos_front))) + 0.30 * max(0.0, up_z) ** 2)
            r += 1.50 * max(0.0, 1.0 - db / 0.90) * min(1.0, lift / 0.8)
        # 3) placement shaping: over the pad, lowered, upright, aligned -> open & retract
        if db < 0.09 and lowered and upright and aligned:
            r += 0.80 * (1.0 - 0.5 * (closed_R + closed_L))
            r += 0.80 * min(1.0, (dR + dL) / 0.20)
        r -= 0.02 * float(np.sum((a - self._prev_action) ** 2))
        # keep the bottle on its pick spot before it is lifted away
        if db > 0.30 and lift < 0.30 and not both_hold:
            xy_err = float(np.linalg.norm(st['bottle_pos'][:2] - BOTTLE_REST[:2]))
            r -= 0.30 * min(1.0, xy_err / 0.06)
        if up_z < 0.90:
            r -= 0.40 * (0.90 - up_z)

        done = False
        if placed:
            self.hold_count += 1
            r += 1.0
            if self.hold_count >= self.hold_need:
                self.success = True
                done = True
                r += 120.0
        else:
            self.hold_count = 0

        if up_z < 0.35:
            done = True
            r -= 3.0
        if st['bottle_pos'][2] < 0.66:
            done = True
            r -= 3.0

        info = {
            'lift': round(lift, 3), 'cos_front': round(cos_front, 3), 'up_z': round(up_z, 3),
            'contact_R': round(contact_R, 3), 'contact_L': round(contact_L, 3),
            'both_hold': bool(both_hold), 'hold_count': self.hold_count,
            'dist_R': round(dR, 4), 'dist_L': round(dL, 4),
            'db': round(db, 4), 'base_err': round(float(np.linalg.norm(st['base_err'][:2])), 4),
            'closed_R': round(closed_R, 3), 'closed_L': round(closed_L, 3),
            'bottle_yaw_deg': round(math.degrees(math.atan2(st['front'][0], -st['front'][1])), 2),
        }
        return r, done, info


if __name__ == '__main__':
    env = DualArmCarryEnv(seed=0)
    print('obs_dim', env.obs_dim, 'action_dim', env.action_dim)
    obs, info = env.reset(seed=1)
    print('reset', obs.shape, info)
    for i in range(3):
        obs, r, done, info = env.step(np.zeros(13))
        print(i, round(r, 3), info['db'], info['base_err'])
