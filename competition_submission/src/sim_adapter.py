# -*- coding: utf-8 -*-
"""MotrixSim 适配层接口（比赛资产发布前模板）。

设计原则
--------
- 本文件只定义本队代码与仿真器之间的接口，不猜测 MotrixSim 0.10.0 的 API。
- 2027-01-01 官方资产与公开基础场景发布后，只在本文件的
  ``MotrixSimAdapter`` 中填入真实调用；上层运控/模型代码不直接依赖仿真器细节。
- 允许读取药盒位姿；禁止修改药盒位姿、吸附、焊接或以任何方式瞬移物体。
  因此接口只提供只读位姿查询，不提供物体位姿写入方法。

2027-01-01 拿到资产后必须逐项核对（核对完把结论写进 README）：
1. MotrixSim 0.10.0 的 Python 包名、导入方式与版本查询方式；
2. 加载 ``scene_mjcf/scene.xml`` 的函数签名，以及机器人 description 的引用方式；
3. 场景中 4 个药盒、4 个收纳格、备货区的 body/geom/site 命名；
4. 读取药盒与收纳格位姿的函数签名、坐标系、单位与四元数顺序；
5. 机器人关节/末端执行器/夹爪的命令接口、动作维度、限幅与控制频率；
6. 仿真步进函数签名、单步 dt、仿真时间读取方式（每项限时 180 秒仿真时间）；
7. 接触力/夹爪状态读取方式（预测式力控安全层需要）；
8. 随机种子、场景重置、隐藏场景切换方式；
9. 无头运行与日志/录像开关；Ubuntu 24.04 + Python 3.12.3 下的依赖。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence


@dataclass(frozen=True)
class Pose:
    """只读位姿。position 单位米；quaternion 顺序以官方资产核对结果为准。"""

    position: Sequence[float]
    quaternion: Sequence[float]


@dataclass(frozen=True)
class SceneSnapshot:
    """某一仿真时刻的只读场景快照。"""

    sim_time_s: float
    box_poses: Mapping[str, Pose]
    slot_poses: Mapping[str, Pose]
    robot_state: Mapping[str, Any]


class SimAdapter(ABC):
    """上层策略唯一允许依赖的仿真接口。"""

    @abstractmethod
    def load_scene(self, scene_xml: Path, robot_model: str) -> None:
        """加载场景。robot_model 取 'g1' 或 'gr3'，与提交 ZIP 命名一致。"""

    @abstractmethod
    def snapshot(self) -> SceneSnapshot:
        """读取当前仿真时间、药盒/收纳格位姿与机器人状态（只读）。"""

    @abstractmethod
    def apply_command(self, command: Mapping[str, Any]) -> None:
        """下发一帧机器人命令。

        TODO(2027-01-01): 按官方资产核对命令字段（关节位置/速度、末端增量、
        夹爪开合等）、维度、单位与限幅后，在此做统一校验与裁剪。
        """

    @abstractmethod
    def step(self) -> None:
        """推进一个控制步。单步 dt 以官方资产核对结果为准。"""

    @abstractmethod
    def stop(self) -> None:
        """安全停机：停止下发新命令并释放仿真资源。可重复调用。"""


class MotrixSimAdapter(SimAdapter):
    """MotrixSim 0.10.0 的真实适配实现（资产发布后填写）。

    TODO(2027-01-01): 下载官方资产与公开基础场景后，按本文件头部的核对清单
    逐项确认函数签名，再实现下列方法。核对完成前故意抛错，避免用猜测的
    API 跑出看似成功、实则口径错误的结果。
    """

    _TODO = (
        "MotrixSim 0.10.0 适配层尚未实现：请在 2027-01-01 官方资产发布后，"
        "按 src/sim_adapter.py 头部核对清单确认 API 签名并完成实现。"
    )

    def load_scene(self, scene_xml: Path, robot_model: str) -> None:
        raise NotImplementedError(self._TODO)

    def snapshot(self) -> SceneSnapshot:
        raise NotImplementedError(self._TODO)

    def apply_command(self, command: Mapping[str, Any]) -> None:
        raise NotImplementedError(self._TODO)

    def step(self) -> None:
        raise NotImplementedError(self._TODO)

    def stop(self) -> None:
        # 安全停机在任何阶段都必须可调用且不抛错。
        return None


def _has_real_file(directory: Path) -> bool:
    """True if directory holds a non-empty file that is not a placeholder
    (.gitkeep / README.md). v9: an empty weights dir with only .gitkeep
    used to pass layout validation (fake completeness)."""
    if not directory.is_dir():
        return False
    for f in directory.rglob("*"):
        if f.is_file() and f.name not in (".gitkeep", "README.md") \
                and f.stat().st_size > 0:
            return True
    return False


def validate_submission_layout(root: Path) -> Dict[str, bool]:
    """检查提交目录结构是否齐全（不导入仿真器，可在任意环境运行）。

    v9: existence is not enough -- scene.xml must be non-empty, weights
    must contain a real non-empty file, and a robot description directory
    (official name confirmed 2027-01-01) must contain real files."""
    scene = root / "scene_mjcf" / "scene.xml"
    robot_dirs = ("galbot_one_golf_description", "gr3_description",
                  "robot_description")
    checks = {
        "run_control.py": (root / "run_control.py").is_file(),
        "run_model.py": (root / "run_model.py").is_file(),
        "scene_mjcf/scene.xml": scene.is_file() and scene.stat().st_size > 0,
        "src/": (root / "src").is_dir(),
        "model/MODEL.md": (root / "model" / "MODEL.md").is_file(),
        "model/weights/ (real file)": _has_real_file(root / "model" / "weights"),
        "model/train/": (root / "model" / "train").is_dir(),
        "model/records/": (root / "model" / "records").is_dir(),
        "robot_description/ (real files)": any(
            _has_real_file(root / d) for d in robot_dirs),
        "README.md": (root / "README.md").is_file(),
        "requirements.txt": (root / "requirements.txt").is_file(),
    }
    return checks
