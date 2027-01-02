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
9. 无头运行与日志/录像开关；Ubuntu 24.04 + Python 3.12.3 下的依赖；
10. 药品身份来源（scene_name/manifest/position/ocr，见 identity_inputs）；
11. 官方是否检查药盒朝向及判定口径（orient 权重可选，缺失降级不报错）。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Pose:
    """只读位姿。position 单位米；quaternion 顺序以官方资产核对结果为准。"""

    position: Sequence[float]
    quaternion: Sequence[float]


@dataclass(frozen=True)
class PoseFeatures:
    """orient 判定用的姿态特征（与开发侧选择器 state 口径对齐）。

    up_z: 药盒上方向与世界 +Z 的点积（正放≈1）；cos_front/sin_front:
    药盒正面朝向的余弦/正弦分量；psi: 由 sin/cos 还原的偏航角（弧度，
    可为 None 表示只有 cos 的旧口径）。由四元数换算时依赖官方四元数
    顺序与药盒局部轴定义，资产核对前不猜测，见 pose_features()。"""

    up_z: float
    cos_front: float
    sin_front: Optional[float] = None
    psi: Optional[float] = None


@dataclass(frozen=True)
class SceneEntities:
    """场景实体命名清单（资产核对后填入，顺序即比赛收纳格顺序）。

    box_names/slot_names 为场景 body 名（原样保留，不凭中文名猜测）；
    slot_drugs 与 slot_names 等长、逐位对应收纳格指定药品（中文名，
    与 task_common.MEDICINE_BOXES 同口径）；staging_name 为备货区
    body/site 名（无则 None）。"""

    box_names: Tuple[str, ...] = ()
    slot_names: Tuple[str, ...] = ()
    slot_drugs: Tuple[str, ...] = ()
    staging_name: Optional[str] = None


@dataclass(frozen=True)
class RobotSpec:
    """机器人命令接口规格（资产核对后填入，未核对字段保持空/None）。

    command_fields 为 apply_command 接受的字段名元组；action_dim 为
    模型动作维度（与权重 act_dim 核对）；control_hz 为控制频率；
    joint_limits/gripper_range 为限幅（字段名 -> (下限, 上限)）。
    机器人型号 G1/GR-3 参数不得硬编码互套，以实际 description 为准。"""

    robot_model: str = ""
    command_fields: Tuple[str, ...] = ()
    action_dim: Optional[int] = None
    control_hz: Optional[float] = None
    joint_limits: Mapping[str, Tuple[float, float]] = field(
        default_factory=dict)
    gripper_range: Optional[Tuple[float, float]] = None


@dataclass(frozen=True)
class IdentityInputs:
    """药品身份判定输入（喂 src/identity.py，来源资产核对后确认）。

    source ∈ identity.SOURCES（position/manifest/scene_name/ocr）；
    identity_map 为 manifest 映射（对象名或药品名 -> 格号/格名）；
    ocr_labels 为 {对象名: OCR 文本}（OCR 引擎由调用方注入，本包
    不内置 OCR 依赖）。默认 position = 当前按位置分配行为。"""

    source: str = "position"
    identity_map: Mapping[str, Any] = field(default_factory=dict)
    ocr_labels: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SceneSnapshot:
    """某一仿真时刻的只读场景快照。

    pose_features 与 box_poses 同键（orient 判定用，适配层填入；
    未填时上层按正放处理并记录降级）；identity_inputs 为本场景的
    身份判定输入（隐藏场景切换时随场景更新）。"""

    sim_time_s: float
    box_poses: Mapping[str, Pose]
    slot_poses: Mapping[str, Pose]
    robot_state: Mapping[str, Any]
    pose_features: Mapping[str, PoseFeatures] = field(default_factory=dict)
    identity_inputs: IdentityInputs = field(default_factory=IdentityInputs)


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

    # -- v38 适配接口骨架（scene/robot/identity/orient）----------------
    # 以下为非抽象方法：资产核对前调用即明确抛错，不猜测 MotrixSim API；
    # MotrixSimAdapter 核对后逐项覆写，上层只依赖此处签名。

    def scene_entities(self) -> SceneEntities:
        """返回场景实体命名清单（药盒/收纳格/备货区 body 名与格-药对应）。

        TODO(资产核对): 从 scene.xml 解析或按官方命名填入；slot_drugs
        顺序与比赛收纳格 1-4 一致（退热贴/999感冒灵/感冒灵颗粒/创可贴，
        以官方资产为准复核）。"""
        raise NotImplementedError(
            "scene_entities 未实现：资产核对后按 scene.xml 实际命名填入。")

    def robot_spec(self) -> RobotSpec:
        """返回机器人命令接口规格（字段/维度/频率/限幅）。

        TODO(资产核对): 按所选机器人（G1 或 GR-3）description 与官方
        命令接口填入；两种机器人参数不互套。"""
        raise NotImplementedError(
            "robot_spec 未实现：资产核对后按官方命令接口填入。")

    def identity_inputs(self) -> IdentityInputs:
        """返回本场景药品身份判定输入（喂 src/identity.py）。

        TODO(资产核对): 确认身份来源——scene.xml body 命名含药品信息
        则 scene_name；官方 manifest 给映射则 manifest；两者皆无且
        备货顺序固定才可用 position；仅视觉可辨则 ocr（引擎另行注入）。
        非 position 来源解析失败必须报错，禁止静默回退位置分配。"""
        raise NotImplementedError(
            "identity_inputs 未实现：资产核对后确认身份来源再填入。")

    def pose_features(self, pose: Pose) -> PoseFeatures:
        """由药盒位姿换算 orient 判定特征（up_z/cos_front/sin_front/psi）。

        TODO(资产核对): 确认四元数顺序（wxyz/xyzw）与药盒局部上/前
        轴定义后再实现换算；口径与开发侧选择器 state 一致。"""
        raise NotImplementedError(
            "pose_features 未实现：确认四元数顺序与局部轴定义后再实现。")

    def contact_state(self) -> Mapping[str, Any]:
        """读取接触力/夹爪状态（力控安全层用，只读）。

        TODO(资产核对): 确认接触力读取方式、单位与峰值口径
        （成功判定力口径阈值 18 N 不在此改动）。"""
        raise NotImplementedError(
            "contact_state 未实现：资产核对后按官方接触力接口填入。")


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
        "src/identity.py": (root / "src" / "identity.py").is_file(),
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
