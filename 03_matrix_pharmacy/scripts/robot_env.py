# -*- coding: utf-8 -*-
"""Reusable MotrixSim wrapper + Gym-style navigation env for Galbot G1 in the pharmacy.

Run with the MotrixSim venv:
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe'

`PharmacyRobotSim` exposes base twist control (omni wheels), sensors and arm targets.
`PharmacyNavEnv` exposes reset()/step(action) for RL (action = body vx, vy, yaw-rate).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import motrixsim as mx

PROJ = Path(__file__).resolve().parents[1]
XML = str(PROJ / "mjcf" / "pharmacy_with_g1.xml")

# Empirically calibrated omni-wheel gains (body m/s or rad/s per wheel rad/s).
WHEEL_GAIN_VX = 0.14233
WHEEL_GAIN_VY = 0.13717
WHEEL_GAIN_WZ = 0.33033
WHEEL_CTRL_LIMIT = 25.0

ULTRASONIC_NAMES = [
    "ultrasonic_front_left", "ultrasonic_front_right",
    "ultrasonic_left_left", "ultrasonic_left_right",
    "ultrasonic_back_left", "ultrasonic_back_right",
    "ultrasonic_right_left", "ultrasonic_right_right",
]


def quat_xyzw_to_mat(q) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


def yaw_from_xyzw(q) -> float:
    x, y, z, w = [float(v) for v in q]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_from_yaw(yaw: float) -> np.ndarray:
    return np.array([0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)], dtype=float)


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def twist_to_wheels(vx: float, vy: float, wz: float) -> np.ndarray:
    """Body-frame twist (m/s, m/s, rad/s) -> 4 omni-wheel velocity targets (rad/s)."""
    kvx, kvy, kwz = WHEEL_GAIN_VX, WHEEL_GAIN_VY, WHEEL_GAIN_WZ
    return np.array([
        -vx / kvx + vy / kvy + wz / kwz,
        -vx / kvx - vy / kvy + wz / kwz,
        +vx / kvx - vy / kvy + wz / kwz,
        +vx / kvx + vy / kvy + wz / kwz,
    ], dtype=float)


class PharmacyRobotSim:
    """Low-level MotrixSim wrapper for the pharmacy G1 scene."""

    def __init__(self, xml: str = XML, settle_steps: int = 300):
        self.model = mx.load_model(xml)
        self.data = mx.SceneData(self.model)
        self.fb = self.model.get_body("base_link").floatingbase
        self.wheel_joints = [self.model.get_joint("wheel%d_joint" % i) for i in range(1, 5)]
        self.actuated_joints = [n for n in self.model.actuator_names if not n.startswith("wheel")]
        self._wheels = [self.model.get_actuator("wheel%d_joint" % i) for i in range(1, 5)]
        self._lidar_site_local = np.array([0.235, 0.0, 0.2144])
        for _ in range(settle_steps):
            self.model.step(self.data)
        self.rest_base_pos = np.asarray(self.fb.get_translation(self.data), dtype=float).copy()
        self.rest_joint_pos = {
            n: np.asarray(self.model.get_joint(n).get_dof_pos(self.data), dtype=float).copy()
            for n in self.actuated_joints
        }
        self.rest_joint_vel = {
            n: np.asarray(self.model.get_joint(n).get_dof_vel(self.data), dtype=float).copy()
            for n in self.actuated_joints
        }
        self.rest_base_pose = (self.rest_base_pos.copy(), quat_from_yaw(yaw_from_xyzw(self.fb.get_rotation(self.data))))

    # ---------------- basic stepping / state ----------------
    def step(self, n: int = 1):
        for _ in range(int(n)):
            self.model.step(self.data)

    def base_pose(self):
        pos = np.asarray(self.fb.get_translation(self.data), dtype=float)
        quat = np.asarray(self.fb.get_rotation(self.data), dtype=float)
        return pos, quat

    def base_xy_yaw(self):
        pos, quat = self.base_pose()
        return float(pos[0]), float(pos[1]), yaw_from_xyzw(quat)

    def base_twist_body(self):
        vl = np.asarray(self.fb.get_global_linear_velocity(self.data), dtype=float)
        va = np.asarray(self.fb.get_global_angular_velocity(self.data), dtype=float)
        _, yaw = self.base_pose()[0][:2], self.base_xy_yaw()[2]
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([c * vl[0] + s * vl[1], -s * vl[0] + c * vl[1], va[2]], dtype=float)

    # ---------------- controls ----------------
    def set_wheels(self, wheel_speeds):
        ws = np.asarray(wheel_speeds, dtype=float)
        ws = np.clip(ws, -WHEEL_CTRL_LIMIT, WHEEL_CTRL_LIMIT)
        for act, v in zip(self._wheels, ws):
            act.set_ctrl(self.data, float(v))

    def set_base_twist(self, vx: float, vy: float, wz: float):
        self.set_wheels(twist_to_wheels(vx, vy, wz))

    def stop_base(self):
        for act in self._wheels:
            act.set_ctrl(self.data, 0.0)

    def set_arm_targets(self, targets: dict):
        for name, val in targets.items():
            self.model.get_actuator(name).set_ctrl(self.data, float(val))

    def get_joint_pos(self, name: str) -> float:
        return float(np.asarray(self.model.get_joint(name).get_dof_pos(self.data))[0])

    # ---------------- reset ----------------
    def reset_pose(self, x: float, y: float, yaw: float, settle_steps: int = 60, restore_joints: bool = True):
        self.stop_base()
        self.fb.set_translation(self.data, np.array([x, y, self.rest_base_pos[2]], dtype=float))
        self.fb.set_rotation(self.data, quat_from_yaw(yaw))
        self.fb.set_global_linear_velocity(self.data, np.zeros(3))
        self.fb.set_global_angular_velocity(self.data, np.zeros(3))
        for wj in self.wheel_joints:
            wj.set_dof_vel(self.data, np.zeros(1))
        if restore_joints:
            for n in self.actuated_joints:
                j = self.model.get_joint(n)
                j.set_dof_pos(self.data, self.rest_joint_pos[n])
                j.set_dof_vel(self.data, np.zeros_like(self.rest_joint_vel[n]))
                self.model.get_actuator(n).set_ctrl(self.data, float(self.rest_joint_pos[n][0]))
        self.step(settle_steps)

    # ---------------- sensors ----------------
    def lidar_raw(self) -> np.ndarray:
        return np.asarray(self.model.get_sensor_value("mid360_lidar", self.data), dtype=float).reshape(360, 32, 4)

    def lidar_origin_world(self) -> np.ndarray:
        pos, quat = self.base_pose()
        return pos + quat_xyzw_to_mat(quat) @ self._lidar_site_local

    def ultrasonic_raw(self) -> dict:
        out = {}
        for n in ULTRASONIC_NAMES:
            v = np.asarray(self.model.get_sensor_value(n, self.data), dtype=float).reshape(-1)
            out[n] = float(v[0]) if v.size else -1.0
        return out

    def ultrasonic_array(self, max_range: float = 3.0) -> np.ndarray:
        raw = self.ultrasonic_raw()
        vals = []
        for n in ULTRASONIC_NAMES:
            d = raw[n]
            vals.append(max_range if d < 0 else min(d, max_range))
        return np.asarray(vals, dtype=float)

    def lidar_sector_ranges(self, n_sectors: int = 36, max_range: float = 3.0) -> np.ndarray:
        """Min obstacle range per azimuth sector (filtered to obstacle heights)."""
        raw = self.lidar_raw()
        dist = raw[..., 0]
        pts = raw[..., 1:4]
        valid = (dist > 0) & (dist <= max_range)
        z = pts[..., 2]
        valid &= (z > 0.12) & (z < 2.2)
        per_az = np.full(360, max_range, dtype=float)
        for az in range(360):
            m = valid[az]
            if m.any():
                per_az[az] = min(max_range, float(dist[az][m].min()))
        step = 360 // int(n_sectors)
        sectors = per_az[: step * int(n_sectors)].reshape(int(n_sectors), step).min(axis=1)
        return sectors

    def imu(self) -> dict:
        def val(n):
            return np.asarray(self.model.get_sensor_value(n, self.data), dtype=float).reshape(-1)
        return {"accel": val("imu_accel"), "gyro": val("imu_gyro"), "vel": val("imu_velocimeter")}

    def get_contact_force_total(self) -> float:
        """Max net contact force magnitude among robot links (for collision feedback)."""
        try:
            forces = np.asarray(self.model.get_link_net_contact_forces(self.data), dtype=float)
            return float(np.max(np.linalg.norm(forces.reshape(-1, 3), axis=1)))
        except Exception:
            return 0.0


class PharmacyNavEnv:
    """Gym-style navigation env so RL layer can drive the robot base.

    Action: [-1, 1]^3 -> body-frame [vx, vy, wz] scaled by max_v, max_w.
    Observation: base twist (3), goal in body frame (3), 36 lidar sectors, 8 ultrasonic (50,).
    Reward: progress toward goal, collision/time penalty, success bonus.
    """

    def __init__(self, substeps: int = 20, max_steps: int = 300, max_v: float = 0.40,
                 max_w: float = 0.80, seed: int = 0, sim: PharmacyRobotSim | None = None):
        self.sim = sim or PharmacyRobotSim()
        self.substeps = int(substeps)
        self.max_steps = int(max_steps)
        self.max_v = float(max_v)
        self.max_w = float(max_w)
        self.rng = np.random.default_rng(seed)
        self.action_dim = 3
        self.obs_dim = 3 + 3 + 2 + 36 + 8
        self.bounds = dict(x=(-1.5, 3.2), y=(-2.0, 1.3))
        self.goal = np.zeros(2, dtype=float)
        self.steps = 0
        self.prev_dist = 0.0
        self.prev_action = np.zeros(3, dtype=float)
        self._crashed = False
        self._last_obs = np.zeros(self.obs_dim, dtype=np.float32)
        self._load_safe_areas()

    def _load_safe_areas(self):
        """Sample reset/goal only from observed free cells with robot-radius clearance."""
        self._safe_xy = None
        map_path = PROJ / "logs" / "scan_map" / "map.npz"
        if not map_path.is_file():
            return
        try:
            m = np.load(str(map_path))
            free = np.asarray(m["free_cells"], dtype=bool)
            occupied = np.asarray(m["occupied"], dtype=bool)
            unknown = np.asarray(m["unknown"], dtype=bool)
            res = float(m["resolution"])
            ox, oy = [float(v) for v in m["origin_xy"]]
            blocked = occupied | unknown
            # dilate blocked cells by ~0.75 m so the whole robot footprint clears walls/shelves
            rad = max(1, int(round(0.75 / res)))
            h, w = blocked.shape
            dil = blocked.copy()
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    if dr * dr + dc * dc > rad * rad:
                        continue
                    r0a, r0b = max(0, dr), min(h, h + dr)
                    c0a, c0b = max(0, dc), min(w, w + dc)
                    r1a, r1b = max(0, -dr), min(h, h - dr)
                    c1a, c1b = max(0, -dc), min(w, w - dc)
                    dil[r1a:r1b, c1a:c1b] |= blocked[r0a:r0b, c0a:c0b]
            safe = free & ~dil
            rows, cols = np.where(safe)
            xs = ox + (cols + 0.5) * res
            ys = oy + (rows + 0.5) * res
            keep = (xs > -3.6) & (xs < 3.9) & (ys > -2.3) & (ys < 1.55)
            if keep.any():
                self._safe_xy = np.stack([xs[keep], ys[keep]], axis=1)
        except Exception:
            self._safe_xy = None

    def _sample_xy(self):
        if self._safe_xy is not None and len(self._safe_xy) > 0:
            p = self._safe_xy[int(self.rng.integers(0, len(self._safe_xy)))]
            return np.array([p[0] + self.rng.uniform(-0.02, 0.02), p[1] + self.rng.uniform(-0.02, 0.02)])
        x = float(self.rng.uniform(*self.bounds["x"]))
        y = float(self.rng.uniform(*self.bounds["y"]))
        return np.array([x, y], dtype=float)

    def _dist(self):
        x, y, _ = self.sim.base_xy_yaw()
        return float(np.linalg.norm(self.goal - np.array([x, y])))

    def _obs(self):
        x, y, yaw = self.sim.base_xy_yaw()
        dist = self._dist()
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = self.goal[0] - x, self.goal[1] - y
        gx_body = c * dx + s * dy
        gy_body = -s * dx + c * dy
        goal_ang = math.atan2(gy_body, gx_body)
        lidar = self.sim.lidar_sector_ranges(36, 3.0) / 3.0
        ultra = self.sim.ultrasonic_array(3.0) / 3.0
        obs = np.concatenate([
            self.sim.base_twist_body() / np.array([self.max_v, self.max_v, self.max_w]),
            np.array([gx_body, gy_body, dist]),
            np.array([math.sin(goal_ang), math.cos(goal_ang)]),
            lidar,
            ultra,
        ]).astype(np.float32)
        return obs

    def _terminal_checks(self):
        x, y, _ = self.sim.base_xy_yaw()
        pos_err = self.sim.base_pose()[0]
        obstacle = self.sim.ultrasonic_array(3.0).min()
        collision = bool(obstacle < 0.08 or abs(pos_err[2] - self.sim.rest_base_pos[2]) > 0.25)
        out_of_bounds = bool(x < -4.15 or x > 4.15 or y < -2.65 or y > 2.0)
        return collision, out_of_bounds, obstacle

    def reset(self, seed: int | None = None, start=None, goal=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self._crashed:
            self.sim = PharmacyRobotSim()
            self._crashed = False
        if start is None:
            start_xy = self._sample_xy()
            yaw = float(self.rng.uniform(-math.pi, math.pi))
        else:
            start_xy = np.asarray(start[:2], dtype=float)
            yaw = float(start[2]) if len(start) > 2 else math.pi / 2
        if goal is None:
            for _ in range(50):
                g = self._sample_xy()
                if np.linalg.norm(g - start_xy) > 0.9:
                    break
            self.goal = g
        else:
            self.goal = np.asarray(goal[:2], dtype=float)
        for attempt in range(6):
            try:
                self.sim.reset_pose(float(start_xy[0]), float(start_xy[1]), yaw, settle_steps=40)
                ax, ay, ayaw = self.sim.base_xy_yaw()
                if math.hypot(ax - start_xy[0], ay - start_xy[1]) > 0.10 or abs(wrap_angle(ayaw - yaw)) > 0.25:
                    raise RuntimeError("reset pose drifted after settle")
                self._crashed = False
                break
            except RuntimeError:
                self.sim = PharmacyRobotSim()
                if start is None:
                    start_xy = self._sample_xy()
                    yaw = float(self.rng.uniform(-math.pi, math.pi))
                elif attempt >= 2:
                    start_xy = np.array([0.5, 0.5], dtype=float)
                    yaw = math.pi / 2
                else:
                    start_xy = self._sample_xy()
                    yaw = float(self.rng.uniform(-math.pi, math.pi))
        else:
            raise RuntimeError("failed to reset robot to a stable pose")
        self.steps = 0
        self.prev_dist = self._dist()
        self.prev_action[:] = 0.0
        self._last_obs = self._obs()
        return self._last_obs, {"goal": self.goal.copy(), "start": np.array([start_xy[0], start_xy[1], yaw])}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float).reshape(3), -1.0, 1.0)
        vx, vy, wz = float(a[0] * self.max_v), float(a[1] * self.max_v), float(a[2] * self.max_w)
        crashed = False
        # Low-level velocity feedback loop for accurate body twist.
        try:
            for k in range(self.substeps):
                if k % 4 == 0:
                    cur = self.sim.base_twist_body()
                    err = np.array([vx, vy, wz]) - cur
                    cmd = np.array([vx, vy, wz]) + 0.6 * err
                    self.sim.set_base_twist(float(cmd[0]), float(cmd[1]), float(cmd[2]))
                self.sim.step(1)
        except RuntimeError:
            crashed = True
        self.steps += 1
        if crashed:
            self._crashed = True
            info = {"dist": 999.0, "progress": 0.0, "success": False, "collision": True,
                    "out_of_bounds": True, "min_obstacle_m": 0.0, "goal": self.goal.copy(), "crashed": True}
            return self._last_obs.copy(), -5.0, True, False, info
        dist = self._dist()
        progress = self.prev_dist - dist
        self.prev_dist = dist
        collision, oob, obstacle = self._terminal_checks()
        yaw_rate_pen = 0.01 * float(np.abs(a - self.prev_action).sum())
        self.prev_action = a.copy()
        reward = 2.5 * progress - 0.02 - 0.15 * collision - yaw_rate_pen
        terminated = False
        success = bool(dist < 0.25 and not collision)
        if success:
            reward += 3.0
            terminated = True
        elif collision or oob:
            reward -= 1.0
            terminated = True
        truncated = bool(self.steps >= self.max_steps and not terminated)
        info = {
            "dist": round(dist, 3), "progress": round(progress, 4), "success": success,
            "collision": collision, "out_of_bounds": oob, "min_obstacle_m": round(float(obstacle), 3),
            "goal": self.goal.copy(),
        }
        self._last_obs = self._obs()
        return self._last_obs, float(reward), terminated, truncated, info
