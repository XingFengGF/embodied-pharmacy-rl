# -*- coding: utf-8 -*-
"""Scripted grasp baseline + reusable grasp task wrapper for G1 right arm.

Uses MuJoCo compat only for IK planning; execution is in MotrixSim.
Run with: & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe'
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "scripts"))
import layout as L
import test_robot_grasp as tg
from robot_env import twist_to_wheels, wrap_angle, yaw_from_xyzw, quat_from_yaw

import motrixsim as mx

XML = tg.XML
ARM_JOINTS = tg.ARM_JOINTS
GRIPPER_JOINT = "right_gripper_joint"
TCP_LINK = "right_gripper_tcp_link"
TARGET_ITEMS = ["medicine_box_022", "medicine_bottle_012", "medicine_box_023"]
RESET_ITEMS = ["medicine_bottle_011", "medicine_box_021", "medicine_box_022", "medicine_bottle_012", "medicine_box_023"]
BASE_POSE = (0.9, 1.78, math.pi / 2)


class GraspPlanner:
    """Plan pre/grasp/lift arm joint targets for a shelf item (front approach +Y, close along X)."""

    def __init__(self):
        import mujoco
        self._mujoco = mujoco
        mm = tg.load_mujoco_compat(XML)
        dd = mujoco.MjData(mm)
        dd.qpos[:] = mm.qpos0
        mujoco.mj_forward(mm, dd)
        self.mm, self.dd = mm, dd
        bid_tcp = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, TCP_LINK)
        bid_base = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, "right_gripper_base_link")
        bid_rf = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, "right_gripper_r_finger_link")
        bid_lf = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, "right_gripper_l_finger_link")
        R_base0 = dd.xmat[bid_base].reshape(3, 3)
        R_tcp0 = dd.xmat[bid_tcp].reshape(3, 3)
        appr_l = R_base0.T @ (dd.xpos[bid_tcp] - dd.xpos[bid_base])
        appr_l /= np.linalg.norm(appr_l)
        close_l = R_base0.T @ (dd.xpos[bid_rf] - dd.xpos[bid_lf])
        close_l /= np.linalg.norm(close_l)
        B_l = np.column_stack([appr_l, close_l, np.cross(appr_l, close_l)])
        a_w = np.array([0.0, 1.0, 0.0])
        c_w = np.array([1.0, 0.0, 0.0])
        B_w = np.column_stack([a_w, c_w, np.cross(a_w, c_w)])
        R_des_base = B_w @ B_l.T
        R_rel = R_base0.T @ R_tcp0
        self.R_des_tcp = R_des_base @ R_rel
        self.fk, self.solve = tg.make_ik((mm, dd))
        self._last = None

    def plan(self, target_pos, target_size=None, restarts_pre=40):
        target_pos = np.asarray(target_pos, dtype=float)
        if target_pos[1] > 2.30:
            pre = np.array([target_pos[0], 2.40, target_pos[2]])
        else:
            pre = np.array([target_pos[0], target_pos[1] - 0.22, target_pos[2]])
        grasp = np.array([target_pos[0], target_pos[1] + 0.01, target_pos[2]])
        lift = np.array([target_pos[0], target_pos[1] + 0.01, target_pos[2] + 0.12])
        q0 = np.zeros(7) if self._last is None else self._last[1]
        q_pre, ep1, er1 = tg.plan_reach(self.fk, self.solve, pre, self.R_des_tcp, np.zeros(7), restarts=restarts_pre)
        q_grasp, ep2, er2 = tg.plan_reach(self.fk, self.solve, grasp, self.R_des_tcp, q_pre, restarts=20,
                                         max_y=2.78, z_lo=max(0.55, target_pos[2] - 0.12), z_hi=target_pos[2] + 0.2)
        q_lift, ep3, er3 = tg.plan_reach(self.fk, self.solve, lift, self.R_des_tcp, q_grasp, restarts=20,
                                        max_y=2.78, z_lo=max(0.55, target_pos[2] - 0.12), z_hi=target_pos[2] + 0.32)
        self._last = (q_pre, q_grasp, q_lift)
        return {
            "q_pre": q_pre, "q_grasp": q_grasp, "q_lift": q_lift,
            "ik_err": {"pre": [ep1, er1], "grasp": [ep2, er2], "lift": [ep3, er3]},
        }


class GraspTaskSim:
    """MotrixSim wrapper for right-arm pick: reset target, control arm+gripper, read touch/target."""

    def __init__(self, xml: str = XML, settle_steps: int = 300):
        self.model = mx.load_model(xml)
        self.data = mx.SceneData(self.model)
        self.fb = self.model.get_body("base_link").floatingbase
        self.wheel_joints = [self.model.get_joint("wheel%d_joint" % i) for i in range(1, 5)]
        self.actuated = [n for n in self.model.actuator_names if not n.startswith("wheel")]
        for _ in range(settle_steps):
            self.model.step(self.data)
        self.rest_base_pos = np.asarray(self.fb.get_translation(self.data), dtype=float).copy()
        self.rest_joint_pos = {
            n: np.asarray(self.model.get_joint(n).get_dof_pos(self.data), dtype=float).copy()
            for n in self.actuated
        }
        self.items = {it["name"]: it for it in L.medicine_layout()}
        self.item_rest = {}
        self.item_fb = {}
        for name in RESET_ITEMS:
            fb = self.model.get_body(name).floatingbase
            self.item_fb[name] = fb
            self.item_rest[name] = (
                np.asarray(fb.get_translation(self.data), dtype=float).copy(),
                np.asarray(fb.get_rotation(self.data), dtype=float).copy(),
            )
        self.target_name = TARGET_ITEMS[0]
        self.target_init_z = 0.0
        self.cmd_q = np.zeros(7, dtype=float)
        self.cmd_g = 0.0
        self.base_target = (BASE_POSE[0], BASE_POSE[1], BASE_POSE[2])

    def reset(self, target_name=None, jitter_xy=(0.0, 0.0), settle_steps=60):
        target_name = target_name or self.target_name
        self.target_name = target_name
        # reset robot base + joints + wheels
        self.model.get_actuator(GRIPPER_JOINT).set_ctrl(self.data, 0.0)
        for i in range(1, 5):
            self.model.get_actuator("wheel%d_joint" % i).set_ctrl(self.data, 0.0)
        self.fb.set_translation(self.data, np.array([BASE_POSE[0], BASE_POSE[1], self.rest_base_pos[2]]))
        self.fb.set_rotation(self.data, np.array([0.0, 0.0, math.sin(BASE_POSE[2] / 2), math.cos(BASE_POSE[2] / 2)]))
        self.fb.set_global_linear_velocity(self.data, np.zeros(3))
        self.fb.set_global_angular_velocity(self.data, np.zeros(3))
        for wj in self.wheel_joints:
            wj.set_dof_vel(self.data, np.zeros(1))
        for n in self.actuated:
            j = self.model.get_joint(n)
            j.set_dof_pos(self.data, self.rest_joint_pos[n])
            j.set_dof_vel(self.data, np.zeros_like(self.rest_joint_pos[n]))
            self.model.get_actuator(n).set_ctrl(self.data, float(self.rest_joint_pos[n][0]))
        # reset all target-shelf items, then jitter chosen target
        for name in RESET_ITEMS:
            pos, quat = self.item_rest[name]
            fb = self.item_fb[name]
            fb.set_translation(self.data, pos.copy())
            fb.set_rotation(self.data, quat.copy())
            fb.set_global_linear_velocity(self.data, np.zeros(3))
            fb.set_global_angular_velocity(self.data, np.zeros(3))
        tpos = self.item_rest[target_name][0].copy()
        tpos[0] += float(jitter_xy[0])
        tpos[1] += float(jitter_xy[1])
        self.item_fb[target_name].set_translation(self.data, tpos)
        self.base_target = (BASE_POSE[0], BASE_POSE[1], BASE_POSE[2])
        for _ in range(int(settle_steps)):
            self._base_hold_step()
        self.cmd_q = self.arm_q()
        self.cmd_g = 0.0
        self.target_init_z = float(self.target_pos()[2])
        return self.get_obs()

    def _base_hold_step(self):
        """Wheel velocity feedback keeps the parked base near its target while the arm moves."""
        pos = np.asarray(self.fb.get_translation(self.data), dtype=float)
        quat = np.asarray(self.fb.get_rotation(self.data), dtype=float)
        yaw = yaw_from_xyzw(quat)
        ex = self.base_target[0] - float(pos[0])
        ey = self.base_target[1] - float(pos[1])
        eyaw = wrap_angle(self.base_target[2] - yaw)
        vx_w = float(np.clip(3.0 * ex, -0.25, 0.25))
        vy_w = float(np.clip(3.0 * ey, -0.25, 0.25))
        wz = float(np.clip(2.5 * eyaw, -0.6, 0.6))
        c, s = math.cos(yaw), math.sin(yaw)
        vx_b = c * vx_w + s * vy_w
        vy_b = -s * vx_w + c * vy_w
        ws = np.clip(twist_to_wheels(vx_b, vy_b, wz), -25.0, 25.0)
        for i, w in enumerate(ws, 1):
            self.model.get_actuator("wheel%d_joint" % i).set_ctrl(self.data, float(w))
        self.model.step(self.data)

    def step(self, n=1):
        for _ in range(int(n)):
            self._base_hold_step()

    def apply_command(self, q_target, g_target, n_substeps=20):
        """Smoothly interpolate actuator commands over n_substeps while wheels hold the base."""
        q0 = self.cmd_q.copy()
        g0 = float(self.cmd_g)
        q1 = np.asarray(q_target, dtype=float)
        g1 = float(np.clip(g_target, 0.0, 1.0))
        for i in range(1, int(n_substeps) + 1):
            a = i / float(n_substeps)
            a = a * a * (3.0 - 2.0 * a)
            self.set_arm_grip(q0 + (q1 - q0) * a, g0 + (g1 - g0) * a)
            self._base_hold_step()
        self.cmd_q = q1.copy()
        self.cmd_g = g1

    def target_pos(self):
        return np.asarray(self.item_fb[self.target_name].get_translation(self.data), dtype=float)

    def tcp_pos(self):
        return np.asarray(self.model.get_link(TCP_LINK).get_pose(self.data)[:3], dtype=float)

    def tcp_quat(self):
        return np.asarray(self.model.get_link(TCP_LINK).get_pose(self.data)[3:7], dtype=float)

    def arm_q(self):
        return np.array([float(self.model.get_joint(n).get_dof_pos(self.data)[0]) for n in ARM_JOINTS])

    def arm_qd(self):
        return np.array([float(self.model.get_joint(n).get_dof_vel(self.data)[0]) for n in ARM_JOINTS])

    def gripper_open(self):
        return float(self.model.get_joint(GRIPPER_JOINT).get_dof_pos(self.data)[0]) / 1.703

    def finger_link_axis(self):
        """World closing axis of the right gripper (unit r->l)."""
        r = np.asarray(self.model.get_link("right_gripper_r_finger_link").get_pose(self.data)[:3], dtype=float)
        l = np.asarray(self.model.get_link("right_gripper_l_finger_link").get_pose(self.data)[:3], dtype=float)
        v = l - r
        n = np.linalg.norm(v)
        return v / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])

    def set_arm_grip(self, q, grip):
        for n, v in zip(ARM_JOINTS, q):
            self.model.get_actuator(n).set_ctrl(self.data, float(v))
        # normalized gripper command: 0.0 = open, 1.0 = fully closed (actuator range 0..1.703 rad)
        self.model.get_actuator(GRIPPER_JOINT).set_ctrl(self.data, float(np.clip(grip, 0.0, 1.0) * 1.703))

    def touch(self):
        vals = []
        for n in ("right_gripper_r_touch", "right_gripper_l_touch"):
            vals.append(float(np.asarray(self.model.get_sensor_value(n, self.data)).reshape(-1)[0]))
        return np.array(vals, dtype=float)

    def get_obs(self):
        """21-d state: arm q(7), tcp-target(3), closing-axis error(3), gripper(1), size(3), class onehot(2), touch(2)."""
        item = self.items[self.target_name]
        tpos = self.target_pos()
        tcp = self.tcp_pos()
        axis_err = self.finger_link_axis() - np.array([1.0, 0.0, 0.0])
        cls = np.array([1.0, 0.0]) if item["cls"] == "medicine_bottle" else np.array([0.0, 1.0])
        obs = np.concatenate([
            self.arm_q(), tcp - tpos, axis_err, [self.gripper_open()],
            np.asarray(item["size"], dtype=float), cls, self.touch(),
        ]).astype(np.float32)
        return obs


def ramp_actions(q_from, q_to, g_from, g_to, n_ctrl, grip_hold=None):
    """Yield (q_cmd, g_cmd) for smooth minimum-jerk interpolation over n_ctrl control steps."""
    for i in range(n_ctrl):
        a = min(1.0, (i + 1) / max(1, n_ctrl * 0.6))
        a = a * a * (3 - 2 * a)
        q = q_from + (q_to - q_from) * a
        g = g_to if grip_hold is None else grip_hold
        yield q, g


def collect_demo(sim: GraspTaskSim, planner: GraspPlanner, target_name: str,
                 jitter_xy=(0.0, 0.0), ctrl_steps=20, record=True):
    """Run scripted IK expert, return success + (obs, action) samples."""
    sim.reset(target_name, jitter_xy)
    target0 = sim.target_pos().copy()
    plan = planner.plan(target0, sim.items[target_name]["size"])
    q_pre, q_grasp, q_lift = plan["q_pre"], plan["q_grasp"], plan["q_lift"]
    samples = []

    def run_segment(q_to, g_to, n_ctrl, hold_ctrl=0):
        q_start = sim.arm_q()
        g_start = sim.gripper_open()
        for q_cmd, g_cmd in ramp_actions(q_start, q_to, g_start, g_to, n_ctrl):
            if record:
                samples.append((sim.get_obs(), np.concatenate([q_cmd, [g_cmd]]).astype(np.float32)))
            sim.apply_command(q_cmd, g_cmd, ctrl_steps)
        sim.apply_command(q_to, g_to, ctrl_steps)
        for _ in range(hold_ctrl):
            if record:
                samples.append((sim.get_obs(), np.concatenate([q_to, [g_to]]).astype(np.float32)))
            sim.step(ctrl_steps)

    run_segment(q_pre, 0.0, 50, hold_ctrl=10)
    run_segment(q_grasp, 0.0, 30, hold_ctrl=10)
    run_segment(q_grasp, 1.0, 25, hold_ctrl=12)
    run_segment(q_lift, 1.0, 40, hold_ctrl=20)
    dz = float(sim.target_pos()[2] - target0[2])
    success = bool(dz > 0.03)
    return {"success": success, "dz": dz, "target": target_name,
            "jitter": list(jitter_xy), "samples": samples, "plan_err": plan["ik_err"]}


if __name__ == "__main__":
    sim = GraspTaskSim()
    planner = GraspPlanner()
    results = []
    for name in TARGET_ITEMS:
        r = collect_demo(sim, planner, name, record=False)
        results.append({k: v for k, v in r.items() if k != "samples"})
        print(name, "success=", r["success"], "dz=", round(r["dz"], 3), flush=True)
    out = PROJ / "logs" / "grasp_baseline.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
