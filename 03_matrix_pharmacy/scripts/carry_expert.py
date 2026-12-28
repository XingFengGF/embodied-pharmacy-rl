# -*- coding: utf-8 -*-
"""Scripted dual-arm expert for the pick-carry-place task (used for BC/DAgger warm start).

The controller is state-feedback: every action is a proportional target update toward an
absolute arm/base target, and every phase switch is triggered by an OBSERVABLE condition
(bottle pose, gripper opening, contact, base error, arm-to-bottle distance).  This keeps
expert labels consistent as a function of the policy observation, which is what makes
behavior cloning work for a long-horizon task.
"""
from __future__ import annotations

import math

import numpy as np

import dual_arm_bottle_env as E
from dual_arm_carry_env import BASE_POSE, BASE_TARGET, PLACE_POS, ACT_BASE, ACT_BASE_YAW


class ExpertCarryController:
    def __init__(self, env):
        st = env.last_state
        self.goal = {s: st[s]['goal'].copy() for s in ('right', 'left')}
        self.yaw0_b = math.atan2(float(st['front'][0]), -float(st['front'][1]))
        self.yaw_base = {s: float(E.YAW0[s]) for s in ('right', 'left')}
        self.yaw_aligned = {s: self.yaw_base[s] - self.yaw0_b for s in ('right', 'left')}
        self.z0 = float(st['bottle_pos'][2])
        self.phase = 'approach'
        self.step = 0
        self.hold_ok = 0
        self.base_ok = 0

    def _goal_now(self, env, side):
        d = env._base_tgt[:2] - np.array(BASE_POSE[:2])
        return self.goal[side] + np.array([d[0], d[1], 0.0])

    def act(self, env, st):
        a = np.zeros(13, dtype=float)
        touch = st['touch']
        contact_R = float(np.clip(min(touch[0:2]) / E.TOUCH_REF, 0.0, 1.0))
        contact_L = float(np.clip(min(touch[2:4]) / E.TOUCH_REF, 0.0, 1.0))
        yaw_b = math.atan2(float(st['front'][0]), -float(st['front'][1]))
        p_bot = st['bottle_pos']
        z_rel = float(p_bot[2]) - self.z0
        closed_R = float(st['right']['closed'])
        closed_L = float(st['left']['closed'])
        dR = float(st['right']['dist'])
        dL = float(st['left']['dist'])
        new_tgt, new_yaw = {}, {}
        grip_a = 0.0
        base_a = np.zeros(3)

        if self.phase == 'approach':
            for s in ('right', 'left'):
                new_tgt[s] = self.goal[s].copy(); new_yaw[s] = self.yaw_base[s]
            if max(dR, dL) < 0.010 and self.step >= 6:
                self.phase = 'close'; self.step = 0; self.hold_ok = 0
        elif self.phase == 'close':
            for s in ('right', 'left'):
                new_tgt[s] = self.goal[s].copy(); new_yaw[s] = self.yaw_base[s]
            grip_a = 1.0
            if contact_R > 0.5 and contact_L > 0.5:
                self.hold_ok += 1
            else:
                self.hold_ok = 0
            if (self.hold_ok >= 2 and env._grip_cmd['right'] >= 1.0 and env._grip_cmd['left'] >= 1.0) or self.step >= 60:
                self.phase = 'lift'; self.step = 0
        elif self.phase == 'lift':
            for s in ('right', 'left'):
                new_tgt[s] = self.goal[s].copy(); new_tgt[s][2] = self.goal[s][2] + 0.10
                new_yaw[s] = self.yaw_base[s]
            if z_rel > 0.088 or self.step >= 45:
                self.phase = 'rotate'; self.step = 0
        elif self.phase == 'rotate':
            for s in ('right', 'left'):
                new_tgt[s] = self.goal[s].copy(); new_tgt[s][2] = self.goal[s][2] + 0.10
                new_yaw[s] = self.yaw_aligned[s]
            if abs(yaw_b) < 0.05 or self.step >= 45:
                self.phase = 'pull'; self.step = 0
        elif self.phase == 'pull':
            for s in ('right', 'left'):
                new_tgt[s] = self.goal[s].copy()
                new_tgt[s][1] = self.goal[s][1] - 0.27
                new_tgt[s][2] = self.goal[s][2] + 0.10
                new_yaw[s] = self.yaw_aligned[s]
            if float(p_bot[1]) < 2.40 or self.step >= 45:
                self.phase = 'carry'; self.step = 0; self.base_ok = 0
        elif self.phase == 'carry':
            for s in ('right', 'left'):
                new_tgt[s] = env._target_pos[s].copy()
                new_yaw[s] = env._target_yaw[s]
            # proportional base target ramp: lands exactly on BASE_TARGET and starts/stops smoothly
            base_a[0] = float(np.clip((BASE_TARGET[0] - env._base_tgt[0]) / ACT_BASE, 0.0, 0.75))
            base_a[1] = float(np.clip((BASE_TARGET[1] - env._base_tgt[1]) / ACT_BASE, -0.5, 0.5))
            base_a[2] = float(np.clip((BASE_TARGET[2] - env._base_tgt[2]) / ACT_BASE_YAW, -0.5, 0.5))
            berr = float(np.linalg.norm(st['base_err'][:2]))
            if berr < 0.012 and abs(st['base_err'][2]) < 0.02:
                self.base_ok += 1
            else:
                self.base_ok = 0
            if self.base_ok >= 4 and env._base_tgt[0] >= BASE_TARGET[0] - 1e-6:
                self.phase = 'extend'; self.step = 0
        elif self.phase == 'extend':
            for s in ('right', 'left'):
                gn = self._goal_now(env, s)
                new_tgt[s] = gn.copy()
                new_tgt[s][1] = gn[1]   # absolute: over the target slot
                new_tgt[s][2] = self.goal[s][2] + 0.10
                new_yaw[s] = self.yaw_aligned[s]
            if float(p_bot[1]) > 2.630 or self.step >= 45:
                self.phase = 'lower'; self.step = 0
        elif self.phase == 'lower':
            for s in ('right', 'left'):
                gn = self._goal_now(env, s)
                new_tgt[s] = gn.copy(); new_tgt[s][2] = self.goal[s][2]
                new_yaw[s] = self.yaw_aligned[s] - 0.8 * yaw_b
            if z_rel < 0.028:  # bottle nearly on the board: open slowly so it is not twisted
                grip_a = -0.5
            if z_rel < 0.012 or self.step >= 40:
                self.phase = 'open'; self.step = 0
        elif self.phase == 'open':
            for s in ('right', 'left'):
                gn = self._goal_now(env, s)
                new_tgt[s] = gn.copy(); new_tgt[s][2] = self.goal[s][2]
                new_yaw[s] = self.yaw_aligned[s] - 0.8 * yaw_b   # counter-rotate while fingers release
            if closed_R > 0.04 or closed_L > 0.04:
                grip_a = -0.5
            if (closed_R < 0.04 and closed_L < 0.04 and self.step >= 2) or self.step >= 60:
                self.phase = 'retract'; self.step = 0
        elif self.phase == 'retract':
            for s in ('right', 'left'):
                gn = self._goal_now(env, s)
                new_tgt[s] = gn.copy()
                new_tgt[s][1] = gn[1] - 0.13
                new_tgt[s][2] = self.goal[s][2]
                new_yaw[s] = self.yaw_aligned[s]
            if (dR > 0.115 and dL > 0.115) or self.step >= 30:
                self.phase = 'hold'; self.step = 0
        elif self.phase == 'hold':
            for s in ('right', 'left'):
                new_tgt[s] = env._target_pos[s].copy()
                new_yaw[s] = env._target_yaw[s]

        for k, s in enumerate(('right', 'left')):
            cur_tgt = np.asarray(env._target_pos[s], dtype=float)
            cur_yaw = float(env._target_yaw[s])
            a[k * 5 + 0:k * 5 + 3] = np.clip((new_tgt[s] - cur_tgt) / E.ACT_POS, -1.0, 1.0)
            a[k * 5 + 3] = float(np.clip((new_yaw[s] - cur_yaw) / E.ACT_YAW, -1.0, 1.0))
            a[k * 5 + 4] = grip_a
        a[10:13] = base_a
        self.step += 1
        return a
