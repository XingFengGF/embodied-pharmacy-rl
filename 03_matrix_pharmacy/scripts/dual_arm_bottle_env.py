# -*- coding: utf-8 -*-
"""Dual-arm cooperative RL environment: G1 picks up a medicine bottle from the shelf,
holds it with BOTH grippers, and presents it upright with the FRONT label facing outward.

Task / constraints
  * Bottle: medicine_bottle_012 on shelf_03_layer_01, robot base parked at (1.21, 1.78), yaw 90 deg.
  * Right gripper pinches the lower body (z=0.772), left gripper pinches the upper body (z=0.815).
  * Hard constraints: bottle must stay upright (never inverted) and the front face (-Y label,
    green FRONT marker) must face outward (-Y, toward the customer side).
  * Success: bottle lifted >= 8 cm, both grippers in contact, upright (up.z > 0.97),
    front alignment cos > 0.94, held for `hold_need` consecutive control steps.
  * Material handling: per-episode mass / friction randomization of the bottle body
    (runtime overrides), front/back textures + front marker + two-part collision in the RL MJCF.

Action (10-d, [-1, 1]): per arm [dx, dy, dz, dyaw, gripper] (right 0:5, left 5:10)
  dx/dy/dz -> TCP target delta (0.015 m per step), dyaw -> gripper yaw delta (0.06 rad per step),
  gripper -> 0 = open, 1 = closed (absolute).

Run smoke test:
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts\\dual_arm_bottle_env.py
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)
import layout as L
from g1_dual_arm_ik import DualArmIK, rot_z, ARM_JOINTS, XML
from robot_env import twist_to_wheels, wrap_angle, yaw_from_xyzw, quat_xyzw_to_mat, quat_from_yaw

import motrixsim as mx

BASE_POSE = (1.21, 1.78, math.pi / 2.0)
BOTTLE_NAME = 'medicine_bottle_012'
BOTTLE_REST = np.array([1.21, 2.64, 0.80], dtype=float)
BOTTLE_MASS = L.BOTTLE['mass']
BOTTLE_FRICTION = 0.90
GRASP_Z = {'right': 0.815, 'left': 0.842}
GRASP_OFFSET = {'right': np.array([0.0, 0.01, GRASP_Z['right'] - BOTTLE_REST[2]]),
                'left': np.array([0.0, 0.01, GRASP_Z['left'] - BOTTLE_REST[2]])}
YAW0 = {'right': math.radians(20.0), 'left': math.radians(-20.0)}
YAW_LIMITS = {'right': (math.radians(-14.0), math.radians(58.0)),
              'left': (math.radians(-58.0), math.radians(14.0))}
PRE_DIST = 0.11
ACT_POS = 0.015
ACT_YAW = 0.06
ACT_GRIP = 0.12
WORKSPACE_LO = np.array([0.55, 1.98, 0.60])
WORKSPACE_HI = np.array([1.85, 2.82, 1.12])
TOUCH_REF = 20.0
TOUCH_SENSORS = ('right_gripper_r_touch', 'right_gripper_l_touch',
                 'left_gripper_r_touch', 'left_gripper_l_touch')


class DualArmBottleEnv:
    def __init__(self, xml: str = XML, seed: int = 0, control_substeps: int = 10,
                 max_steps: int = 110, randomize: bool = True,
                 bottle_yaw_range: float = math.radians(30.0), jitter: float = 0.005,
                 settle_steps: int = 40, hold_need: int = 8):
        self.rng = np.random.default_rng(seed)
        self.hold_need = int(hold_need)
        self.model = mx.load_model(xml)
        self.model.reports.contact_forces = True
        self.data = mx.SceneData(self.model)
        self.finger_link_idx = [self.model.get_link(n).index for n in (
            'right_gripper_r_finger_link', 'right_gripper_l_finger_link',
            'left_gripper_r_finger_link', 'left_gripper_l_finger_link')]
        self.control_substeps = int(control_substeps)
        self.max_steps = int(max_steps)
        self.randomize = bool(randomize)
        self.bottle_yaw_range = float(bottle_yaw_range)
        self.jitter = float(jitter)
        self.settle_steps = int(settle_steps)

        self.fb = self.model.get_body('base_link').floatingbase
        self.wheel_joints = [self.model.get_joint('wheel%d_joint' % i) for i in range(1, 5)]
        self.wheel_acts = [self.model.get_actuator('wheel%d_joint' % i) for i in range(1, 5)]
        self.arm_acts = {s: [self.model.get_actuator(n) for n in ARM_JOINTS[s]] for s in ('left', 'right')}
        self.arm_joints = {s: [self.model.get_joint(n) for n in ARM_JOINTS[s]] for s in ('left', 'right')}
        self.grip_acts = {s: self.model.get_actuator('%s_gripper_joint' % s) for s in ('left', 'right')}
        self.grip_joints = {s: self.model.get_joint('%s_gripper_joint' % s) for s in ('left', 'right')}
        self.base_links = {s: self.model.get_link('%s_gripper_base_link' % s) for s in ('left', 'right')}

        # settle the scene once to capture rest state
        for _ in range(300):
            self.model.step(self.data)
        self.rest_base_z = float(np.asarray(self.fb.get_translation(self.data), dtype=float)[2])
        # rest pose of non-wheel joints (legs/head/arms/grippers): they must be held, otherwise
        # the unactuated torso column collapses and shifts both arms
        self.hold_joint_names = [n for n in self.model.actuator_names if not n.startswith('wheel')]
        self.hold_joints = [self.model.get_joint(n) for n in self.hold_joint_names]
        self.hold_acts = [self.model.get_actuator(n) for n in self.hold_joint_names]
        self.rest_joint_pos = [np.asarray(j.get_dof_pos(self.data), dtype=float).copy() for j in self.hold_joints]
        self._sync_names = [n for n in self.hold_joint_names if n.startswith('leg_') or n.startswith('head_')]
        self._sync_joints = [self.model.get_joint(n) for n in self._sync_names]

        # shelf_03_layer_01 items (5 slots) are reset every episode
        self.layer_items = [it['name'] for it in L.medicine_layout() if it['shelf'] == 3 and it['layer'] == 1]
        self.item_fb = {n: self.model.get_body(n).floatingbase for n in self.layer_items}
        self.item_rest = {}
        for n in self.layer_items:
            fb = self.item_fb[n]
            self.item_rest[n] = (np.asarray(fb.get_translation(self.data), dtype=float).copy(),
                                 np.asarray(fb.get_rotation(self.data), dtype=float).copy())
        self.bottle_fb = self.item_fb[BOTTLE_NAME]
        self.bottle_link = self.model.get_link(BOTTLE_NAME)
        self.bottle_geoms = [self.model.get_geom(BOTTLE_NAME + '_col_body'),
                             self.model.get_geom(BOTTLE_NAME + '_col_cap')]

        # IK + pre-grasp joint targets: offline branch planning picks a collision-free,
        # low-torque pair (no shelf/wrist-camera contact, no left-right arm contact)
        self.ik = DualArmIK(xml, BASE_POSE)
        self.q_pre, self.q_grasp, self.pre_tcp, self.grasp_tcp = self._plan_branches()
        self.obs_dim = 24
        self.action_dim = 10
        self._target_pos = {s: self.pre_tcp[s].copy() for s in ('right', 'left')}
        self._target_yaw = dict(YAW0)
        self._grip_cmd = {'right': 0.0, 'left': 0.0}
        self._prev_action = np.zeros(10, dtype=float)
        self.step_count = 0
        self.hold_count = 0
        self.success = False
        self.ep_return = 0.0
        self.bottle_z0 = float(BOTTLE_REST[2])
        self.bottle_xy0 = np.array(BOTTLE_REST[:2], dtype=float)
        self.last_state = None

    def _plan_branches(self):
        """Offline planning: pick a collision-free, low-gravity-torque IK branch pair for grasp/pre-grasp."""
        cands, pre_tcp, grasp_tcp = {}, {}, {}
        for side, seed in (('right', 11), ('left', 12)):
            grasp = BOTTLE_REST + GRASP_OFFSET[side]
            a_w = rot_z(YAW0[side]) @ np.array([0.0, 1.0, 0.0])
            pre = BOTTLE_REST + np.array([0.0, 0.0, GRASP_OFFSET[side][2]]) - PRE_DIST * a_w
            cl = self.ik.solve_candidates(side, grasp, YAW0[side], n=70, seed=seed)
            good = []
            for qg in cl:
                evg = self.ik.evaluate_pose({side: qg})
                if evg['shelf_contacts'] or evg['torque_ratio'] > 0.45:
                    continue
                qp, pe, ae = self.ik.solve(side, pre, YAW0[side], q_init=qg, iters=150)
                if pe > 0.002 or ae > 0.02:
                    continue
                evp = self.ik.evaluate_pose({side: qp})
                if evp['shelf_contacts'] or evp['torque_ratio'] > 0.45:
                    continue
                margin = float(np.minimum(qg - self.ik.arm[side]['lo'], self.ik.arm[side]['hi'] - qg).min())
                good.append((qg, qp, evg['torque_ratio'], evp['torque_ratio'], margin))
            cands[side] = good
            pre_tcp[side] = pre
            grasp_tcp[side] = grasp
        best = None
        for qgR, qpR, tRg, tRp, mR in cands['right']:
            for qgL, qpL, tLg, tLp, mL in cands['left']:
                evg = self.ik.evaluate_pose({'right': qgR, 'left': qgL})
                if evg['shelf_contacts'] or evg['arm_contacts']:
                    continue
                evp = self.ik.evaluate_pose({'right': qpR, 'left': qpL})
                if evp['shelf_contacts'] or evp['arm_contacts']:
                    continue
                cost = tRg + tLg + tRp + tLp - 0.15 * min(mR, mL)
                if best is None or cost < best[0]:
                    best = (cost, qgR, qgL, qpR, qpL)
        if best is None:
            raise RuntimeError('no collision-free dual-arm grasp branch pair found')
        _, qgR, qgL, qpR, qpL = best
        return {'right': qpR, 'left': qpL}, {'right': qgR, 'left': qgL}, pre_tcp, grasp_tcp

    # ---------------- low-level helpers ----------------
    def _hold_base_step(self):
        """Wheel velocity servos commanded to zero act as brakes and keep the parked base fixed."""
        for act in self.wheel_acts:
            act.set_ctrl(self.data, 0.0)
        self.model.step(self.data)

    def _set_arm(self, side, q, grip_cmd):
        for act, v in zip(self.arm_acts[side], q):
            act.set_ctrl(self.data, float(v))
        self.grip_acts[side].set_ctrl(self.data, float(np.clip(grip_cmd, 0.0, 1.0)) * 1.703)

    def _arm_q(self, side):
        return np.array([float(np.asarray(j.get_dof_pos(self.data)).reshape(-1)[0]) for j in self.arm_joints[side]])

    def _ik_sync(self):
        """Mirror actual base + torso/head joint deflection into the IK model."""
        pos = np.asarray(self.fb.get_translation(self.data), dtype=float)
        quat = np.asarray(self.fb.get_rotation(self.data), dtype=float)
        extra = {n: float(np.asarray(j.get_dof_pos(self.data)).reshape(-1)[0])
                 for n, j in zip(self._sync_names, self._sync_joints)}
        self.ik.sync(pos, quat, extra)

    def _gripper_closed_frac(self, side):
        return float(np.asarray(self.grip_joints[side].get_dof_pos(self.data)).reshape(-1)[0]) / 1.703

    def _tcp(self, side):
        pose = np.asarray(self.base_links[side].get_pose(self.data), dtype=float)
        p_b = pose[:3]
        R_b = quat_xyzw_to_mat(pose[3:7])
        a = self.ik.arm[side]
        a_w = R_b @ a['a_l']
        tcp = p_b + a_w * 0.14
        yaw = math.atan2(-float(a_w[0]), float(a_w[1]))
        return tcp, yaw, a_w

    def _bottle_pose(self):
        p = np.asarray(self.bottle_fb.get_translation(self.data), dtype=float)
        q = np.asarray(self.bottle_fb.get_rotation(self.data), dtype=float)
        return p, q

    def _touch(self):
        """Net contact force magnitude on the four finger links (site touch sensors read 0 here)."""
        forces = np.asarray(self.model.get_link_net_contact_forces(self.data), dtype=float)
        out = []
        for idx in self.finger_link_idx:
            out.append(float(np.linalg.norm(forces[idx, :3])))
        return np.array(out, dtype=float)  # [R_r, R_l, L_r, L_l]

    def _state(self):
        p_bot, q_bot = self._bottle_pose()
        R_bot = quat_xyzw_to_mat(q_bot)
        up = R_bot[:, 2]
        front = -R_bot[:, 1]
        st = {'bottle_pos': p_bot, 'bottle_R': R_bot, 'up': up, 'front': front,
              'cos_front': float(-front[1]), 'up_z': float(up[2])}
        for side in ('right', 'left'):
            tcp, yaw, a_w = self._tcp(side)
            goal = p_bot + GRASP_OFFSET[side]
            st[side] = {'tcp': tcp, 'yaw': yaw, 'goal': goal, 'dist': float(np.linalg.norm(tcp - goal)),
                        'closed': self._gripper_closed_frac(side)}
        st['touch'] = self._touch()
        return st

    def _obs_from_state(self, st):
        p_bot = st['bottle_pos']
        parts = []
        for side, ti in (('right', slice(0, 2)), ('left', slice(2, 4))):
            a = st[side]
            parts += [
                (a['tcp'] - a['goal']) / 0.10,
                np.array([math.sin(a['yaw']), math.cos(a['yaw'])]),
                np.array([a['closed']]),
                np.clip(st['touch'][ti] / TOUCH_REF, 0.0, 1.0),
            ]
        parts += [
            (p_bot - BOTTLE_REST) / 0.10,
            st['up'],
            st['front'][:2],
        ]
        return np.concatenate(parts).astype(np.float32)

    # ---------------- reset / step ----------------
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # base
        self.fb.set_translation(self.data, np.array([BASE_POSE[0], BASE_POSE[1], self.rest_base_z]))
        self.fb.set_rotation(self.data, quat_from_yaw(BASE_POSE[2]))
        self.fb.set_global_linear_velocity(self.data, np.zeros(3))
        self.fb.set_global_angular_velocity(self.data, np.zeros(3))
        for wj in self.wheel_joints:
            wj.set_dof_vel(self.data, np.zeros(1))
        for act in self.wheel_acts:
            act.set_ctrl(self.data, 0.0)
        # hold legs / head / all non-wheel joints at rest pose
        for j, act, q0 in zip(self.hold_joints, self.hold_acts, self.rest_joint_pos):
            j.set_dof_pos(self.data, q0)
            j.set_dof_vel(self.data, np.zeros_like(q0))
            act.set_ctrl(self.data, float(q0[0]))
        # arms to pre-grasp, grippers open
        for side in ('right', 'left'):
            q = self.q_pre[side]
            for j, v in zip(self.arm_joints[side], q):
                j.set_dof_pos(self.data, np.array([v]))
                j.set_dof_vel(self.data, np.array([0.0]))
            self._set_arm(side, q, 0.0)
            self.grip_joints[side].set_dof_pos(self.data, np.array([0.0]))
            self.grip_joints[side].set_dof_vel(self.data, np.array([0.0]))
        # layer items back to rest
        for n in self.layer_items:
            pos, quat = self.item_rest[n]
            fb = self.item_fb[n]
            fb.set_translation(self.data, pos.copy())
            fb.set_rotation(self.data, quat.copy())
            fb.set_global_linear_velocity(self.data, np.zeros(3))
            fb.set_global_angular_velocity(self.data, np.zeros(3))
        # target bottle: random yaw + small xy jitter
        yaw0 = float(self.rng.uniform(-self.bottle_yaw_range, self.bottle_yaw_range)) if self.bottle_yaw_range > 0 else 0.0
        jx = float(self.rng.uniform(-self.jitter, self.jitter)) if self.jitter > 0 else 0.0
        jy = float(self.rng.uniform(-self.jitter, self.jitter)) if self.jitter > 0 else 0.0
        self.bottle_fb.set_translation(self.data, np.array([BOTTLE_REST[0] + jx, BOTTLE_REST[1] + jy, BOTTLE_REST[2]]))
        self.bottle_fb.set_rotation(self.data, quat_from_yaw(yaw0))
        self.bottle_fb.set_global_linear_velocity(self.data, np.zeros(3))
        self.bottle_fb.set_global_angular_velocity(self.data, np.zeros(3))
        # material randomization (mass + friction)
        self.mass_scale = float(self.rng.uniform(0.85, 1.15)) if self.randomize else 1.0
        self.friction_scale = float(self.rng.uniform(0.85, 1.15)) if self.randomize else 1.0
        self.bottle_link.set_mass_override(self.data, float(BOTTLE_MASS * self.mass_scale))
        mu = float(BOTTLE_FRICTION * self.friction_scale)
        fr = np.array([mu, 0.01, 0.0001], dtype=np.float32)
        for g in self.bottle_geoms:
            g.set_friction_override(self.data, fr)
        # settle with base held and arms fixed
        for _ in range(self.settle_steps):
            self._hold_base_step()
        # targets start from the planned pre-grasp pose
        for side in ('right', 'left'):
            self._target_pos[side] = self.pre_tcp[side].copy()
            self._target_yaw[side] = float(YAW0[side])
            self._grip_cmd[side] = 0.0
        self._prev_action = np.zeros(10, dtype=float)
        self.step_count = 0
        self.hold_count = 0
        self.success = False
        self.ep_return = 0.0
        st = self._state()
        self.bottle_z0 = float(st['bottle_pos'][2])
        self.bottle_xy0 = np.array(st['bottle_pos'][:2], dtype=float)
        self.last_state = st
        obs = self._obs_from_state(st)
        info = {'yaw0_deg': round(math.degrees(yaw0), 2), 'mass_scale': round(self.mass_scale, 3),
                'friction_scale': round(self.friction_scale, 3)}
        return obs, info

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float).reshape(10), -1.0, 1.0)
        self._ik_sync()
        for k, side in enumerate(('right', 'left')):
            aa = a[k * 5:(k + 1) * 5]
            self._target_pos[side] = np.clip(self._target_pos[side] + ACT_POS * aa[:3], WORKSPACE_LO, WORKSPACE_HI)
            lo, hi = YAW_LIMITS[side]
            self._target_yaw[side] = float(np.clip(self._target_yaw[side] + ACT_YAW * aa[3], lo, hi))
            self._grip_cmd[side] = float(np.clip(self._grip_cmd[side] + ACT_GRIP * aa[4], 0.0, 1.0))
            q_cur = self._arm_q(side)
            q_ik, pe, ae = self.ik.solve(side, self._target_pos[side], self._target_yaw[side], q_init=q_cur, iters=8)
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
        lift = float(np.clip((st['bottle_pos'][2] - self.bottle_z0) / 0.09, 0.0, 1.0))
        up_z = st['up_z']
        cos_front = st['cos_front']

        both_hold = (contact_R > 0.30) and (contact_L > 0.30)
        upright = up_z > 0.97
        aligned = cos_front > 0.94
        present = (lift > 0.85) and both_hold and upright and aligned

        r = -0.10  # time cost: completing early beats lingering
        # 1) reach both grasp points: linear funnel + fine precision bonus
        r += 0.45 * (max(0.0, 1.0 - dR / 0.15) + max(0.0, 1.0 - dL / 0.15))
        r += 0.30 * (math.exp(-(dR / 0.03) ** 2) + math.exp(-(dL / 0.03) ** 2))
        # 2) pinch: both fingers of a gripper in contact with the bottle while commanding close
        r += 0.60 * (contact_R + contact_L)
        r += 0.25 * (contact_R * self._grip_cmd['right'] + contact_L * self._grip_cmd['left'])
        # 3) lift + orientation only paid while BOTH grippers firmly pinch (prevents reward farming
        #    by keeping the bottle lifted with one gripper slipping)
        if both_hold:
            r += 1.00 * lift
            r += lift * (0.50 * 0.5 * (1.0 + max(-1.0, min(1.0, cos_front))) + 0.30 * max(0.0, up_z) ** 2)
        r -= 0.02 * float(np.sum((a - self._prev_action) ** 2))      # smooth actions
        # 4) keep the bottle on its spot and upright
        xy_err = float(np.linalg.norm(st['bottle_pos'][:2] - self.bottle_xy0))
        r -= 0.30 * min(1.0, xy_err / 0.06)
        if up_z < 0.90:
            r -= 0.40 * (0.90 - up_z)

        done = False
        if present:
            self.hold_count += 1
            r += 1.0
            if self.hold_count >= self.hold_need:
                self.success = True
                done = True
                r += 120.0
        else:
            self.hold_count = 0

        # hard constraints: never let the bottle end up upside down / fall off the shelf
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
            'dist_R': round(st['right']['dist'], 4), 'dist_L': round(st['left']['dist'], 4),
            'bottle_yaw_deg': round(math.degrees(math.atan2(st['front'][0], -st['front'][1])), 2),
        }
        return r, done, info


if __name__ == '__main__':
    env = DualArmBottleEnv(seed=0)
    print('obs_dim', env.obs_dim, 'action_dim', env.action_dim, 'q_pre right', np.round(env.q_pre['right'], 3))
    t0 = time.time()
    obs, info = env.reset(seed=1)
    print('reset info', info, 'obs', obs.shape, np.round(obs, 2))
    rng = np.random.default_rng(0)
    for i in range(10):
        a = np.zeros(10)
        a[0] = 1.0; a[5] = 1.0
        obs, r, done, info = env.step(a)
        print(i, 'r=%.3f' % r, info)
        if done:
            break
    print('10 steps took %.3fs' % (time.time() - t0))
    # test closing grippers on the bottle with scripted approach to calibrate touch values
    env.reset(seed=2)
    for side in ('right', 'left'):
        env._target_pos[side] = env._state()[side]['goal'].copy()
        env._target_yaw[side] = YAW0[side]
        env._grip_cmd[side] = 0.0
        q_ik, pe, ae = env.ik.solve(side, env._target_pos[side], env._target_yaw[side], q_init=env._arm_q(side), iters=30)
        print('grasp IK', side, 'pe=%.4f ae=%.4f' % (pe, ae))
        env._set_arm(side, q_ik, 0.0)
    for _ in range(40):
        env._hold_base_step()
    print('after approach tcp dist:', {s: round(env._state()[s]['dist'], 4) for s in ('right', 'left')})
    for side in ('right', 'left'):
        env._grip_cmd[side] = 1.0
        q_ik = env._arm_q(side)
        env._set_arm(side, q_ik, 1.0)
    for _ in range(60):
        env._hold_base_step()
    st = env._state()
    print('after close touch:', np.round(st['touch'], 3), 'closed frac:', round(st['right']['closed'], 3), round(st['left']['closed'], 3))
    print('bottle pos', np.round(st['bottle_pos'], 4), 'up_z', round(st['up_z'], 4), 'cos_front', round(st['cos_front'], 4))
