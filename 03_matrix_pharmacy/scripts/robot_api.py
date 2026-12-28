# -*- coding: utf-8 -*-
"""统一机器人接口（RobotAPI）与仿真适配器（SimAdapter）。

建图/定位/探索核心只依赖 RobotAPI，不直接依赖 MotrixSim 或真机 SDK：
- 仿真侧：SimAdapter 包装 PharmacyRobotSim；
- 真机侧：后续实现 RealAdapter（包装 Galbot SDK），接口保持一致。

坐标与单位约定：
- 位姿 pose = (x, y, yaw)：地图/世界坐标系，x 向前、y 向左、z 向上，单位 m / rad。
- get_cloud() 返回 (N, 3) 点云，机器人本体系：x 向前、y 向左（相对底盘原点），
  z 为离地高度（米）。
- 速度 twist = (vx, vy, wz)：本体系 m/s, m/s, rad/s。
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np

from robot_env import PharmacyRobotSim

DT = 0.04        # 一个控制周期 = 20 个物理步长（步长 0.002 s）
SUBSTEPS = 20
PHYSICS_DT = 0.002


class RobotAPI(ABC):
    """算法层依赖的最小机器人接口。"""

    # ---------------- 传感器 ----------------
    @abstractmethod
    def get_cloud(self) -> np.ndarray:
        """返回 (N, 3) 点云，本体系 x 前 y 左，z 为离地高度。"""

    @abstractmethod
    def get_ultrasonic(self) -> np.ndarray:
        """返回 (8,) 超声波距离（米），按超声阵列顺序。"""

    @abstractmethod
    def get_imu(self) -> dict:
        """返回 {'accel': (3,), 'gyro': (3,), 'vel': (3,)}。"""

    @abstractmethod
    def get_odom_twist(self) -> np.ndarray:
        """返回 (3,) 本体系里程计速度 (vx, vy, wz)，含真实传感器噪声/漂移。"""

    def get_pose_hint(self):
        """外部定位源（如真机官方定位服务）给出的绝对位姿 (x, y, yaw)；没有返回 None。"""
        return None

    def truth_pose(self):
        """仿真真值位姿，仅用于评估；真机返回 None。"""
        return None

    # ---------------- 控制 ----------------
    @abstractmethod
    def set_twist(self, vx: float, vy: float, wz: float) -> None:
        """下发本体系速度指令。"""

    @abstractmethod
    def stop(self) -> None:
        """停止底盘。"""

    @abstractmethod
    def step(self, n: int = SUBSTEPS) -> None:
        """推进仿真 n 个物理步长；真机侧可 sleep 对应时间。"""

    @property
    @abstractmethod
    def time(self) -> float:
        """当前仿真/任务时间（秒）。"""


class SimAdapter(RobotAPI):
    """把 PharmacyRobotSim 适配成 RobotAPI。

    点云由仿真真值位姿转到本体系（等价于真实传感器只输出自身坐标系下的测量），
    但位姿估计不使用真值：算法层只拿到含噪里程计、点云和超声波，自行做扫描匹配。
    """

    def __init__(self, sim: PharmacyRobotSim | None = None, odom_noise: float = 0.015,
                 odom_scale_err: float = 0.02, odom_bias: float = 0.01, seed: int = 0):
        self.sim = sim or PharmacyRobotSim()
        self.rng = np.random.default_rng(seed)
        self.odom_noise = float(odom_noise)
        self.odom_scale_err = float(odom_scale_err)
        self.odom_bias = float(odom_bias)
        self._time = 0.0
        self._scale = np.array([1.0 + self.odom_scale_err, 1.0 + self.odom_scale_err,
                                1.0 + self.odom_scale_err], dtype=float)
        self._bias = self.rng.uniform(-self.odom_bias, self.odom_bias, size=3)

    # ---------------- 传感器 ----------------
    def get_cloud(self) -> np.ndarray:
        raw = self.sim.lidar_raw()
        pts = raw[..., 1:4]
        valid = raw[..., 0] > 0
        world = pts[valid]
        if world.size == 0:
            return np.zeros((0, 3), dtype=float)
        tx, ty, yaw = self.sim.base_xy_yaw()
        c, s = math.cos(yaw), math.sin(yaw)
        dx = world[:, 0] - tx
        dy = world[:, 1] - ty
        body = np.empty_like(world)
        body[:, 0] = c * dx + s * dy
        body[:, 1] = -s * dx + c * dy
        body[:, 2] = world[:, 2]
        return body

    def get_ultrasonic(self) -> np.ndarray:
        return self.sim.ultrasonic_array(3.0)

    def get_imu(self) -> dict:
        return self.sim.imu()

    def get_odom_twist(self) -> np.ndarray:
        """模拟轮式里程计：真值速度加尺度误差、常值偏置和白噪声。"""
        w = self.sim.base_twist_body().copy()
        w = w * self._scale + self._bias + self.rng.normal(0.0, self.odom_noise, size=3)
        return w

    def truth_pose(self):
        return self.sim.base_xy_yaw()

    def reset_pose(self, x: float, y: float, yaw: float, settle_steps: int = 60):
        self.sim.reset_pose(float(x), float(y), float(yaw), settle_steps=settle_steps)
        self._time = 0.0

    # ---------------- 控制 ----------------
    def set_twist(self, vx: float, vy: float, wz: float) -> None:
        self.sim.set_base_twist(float(vx), float(vy), float(wz))

    def stop(self) -> None:
        self.sim.stop_base()

    def step(self, n: int = SUBSTEPS) -> None:
        n = int(n)
        self.sim.step(n)
        self._time += n * PHYSICS_DT

    @property
    def time(self) -> float:
        return self._time
