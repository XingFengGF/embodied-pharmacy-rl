# -*- coding: utf-8 -*-
"""基础运控策略（40 分线）：专家状态机 + 读取药盒位姿。

策略形态（资产发布后按真实场景填充）：
- 依次处理 4 盒药（退热贴 / 999感冒灵 / 感冒灵颗粒 / 创可贴），
  每盒对应 1 个指定收纳格，10 分/盒，3 个隐藏场景取平均；
- 每盒走 select -> pregrasp -> descend -> close（力控闭合）-> lift ->
  carry -> lower -> release 状态机，复用仓库专家状态机与 v4 预测式
  力控安全层的设计；
- 允许读取药盒位姿做抓取规划；禁止修改位姿/吸附/焊接；
- 失败恢复：抓空/滑脱/掉落回 select 重试并计数，超时前优先保已完成盒数；
- 药品身份经 src/identity.py 分配（position/manifest/scene_name/ocr），
  来源资产核对后确认，非 position 解析失败报错、不静默回退。

Hybrid 对齐（v38）：本文件定义专家相位与残差模型参与点
（RESIDUAL_NODES / RESIDUAL_HOLD_PHASES，与开发侧 hybrid_residual.py
同口径），供 model_policy 的残差策略挂接。运控线（40 分）默认不挂
残差（residual_hook=None，纯专家）；模型线（60 分）走 Hybrid 时由
model_policy 注入同一套参与点。参与点语义：残差是专家伺服目标的
有界偏移（非逐步速度），hold 相位保持上一节点偏移不撤销，其余
相位偏移归零且不做反向 unwind 动作。

TODO(2027-01-01): 拿到公开基础场景后核对并填入：
1. 药盒与收纳格的实际 body 命名及对应关系（sim_adapter.scene_entities）；
2. 备货区/收纳格坐标系、抓取高度与接近方向；
3. 机器人（G1 或 GR-3）末端/夹爪命令字段与限幅（sim_adapter.robot_spec）；
4. 接触力读取方式与力控阈值（按药盒尺寸缩放）；
5. 180 秒内 4 盒的时间预算分配与单盒重试上限；
6. snapshot -> identity 对象/格位列表的映射（resolve_identity 已备纯逻辑）。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from . import identity as _identity
from .sim_adapter import IdentityInputs, SceneSnapshot
from .task_common import MEDICINE_BOXES

# 专家状态机相位（与开发侧 clutter_expert 相位名对齐，资产核对后复核）。
EXPERT_PHASES = (
    "select", "pregrasp", "descend", "close", "lift", "air",
    "reorient", "carry", "lower", "release", "retreat", "hold", "done",
)

# Hybrid 残差参与点：专家相位 -> 残差通道（有界目标偏移）。
# 与开发侧 hybrid_residual.py 决策节点一致：
#   pregrasp/descend 抓取偏移 (dx, dy 米; dyaw 弧度)
#   lift/air         抬升高度增量 (dz 米)
#   carry/lower      放置修正 (place_dxy 米，单通道对角偏移，已接线
#                    但 v38 默认关闭，见 DEFAULT_ACTIVE_NODES)
RESIDUAL_NODES: Dict[str, Tuple[str, ...]] = {
    "pregrasp": ("dx", "dy", "dyaw"),
    "descend": ("dx", "dy", "dyaw"),
    "lift": ("dz",),
    "air": ("dz",),
    "carry": ("place_dxy",),
    "lower": ("place_dxy",),
}

# v38 默认启用节点（与开发侧 DEFAULT_ACTIVE_NODES 一致）：只开
# grasp/lift，平移 cap 一律 <=2cm；place 节点已接线但默认关闭
# （place_dxy 恒 0），开启须显式传 active_nodes 并重跑消融。
DEFAULT_ACTIVE_NODES: Tuple[str, ...] = ("grasp", "lift")
# 相位 -> 节点名（hold 相位归属上一节点）
NODE_OF_PHASE: Dict[str, str] = {
    "pregrasp": "grasp", "descend": "grasp", "close": "grasp",
    "lift": "lift", "air": "lift", "reorient": "lift",
    "carry": "place", "lower": "place", "release": "place",
}

# Hold 相位：不产生新决策，保持上一节点已施加偏移（否则专家未偏移
# 伺服目标会在闭合/释放瞬间把末端拖回，抵消模型决策）。
RESIDUAL_HOLD_PHASES: Dict[str, Tuple[str, ...]] = {
    "close": ("dx", "dy", "dyaw"),
    "reorient": ("dz",),
    "release": ("place_dxy",),
}

# 残差通道物理上限（与开发侧 hybrid_residual RESIDUAL_LIMITS 同口径；
# 上限永不突破，实际可达偏移受伺服增益限制，见 MODEL.md）。
RESIDUAL_LIMITS: Dict[str, float] = {
    "dx": 0.02, "dy": 0.02, "dyaw": 0.15, "dz": 0.02, "place_dxy": 0.02,
}

# 残差钩子签名：(phase, snapshot) -> {通道: 偏移}；返回空/None = 无偏移。
ResidualHook = Callable[[str, SceneSnapshot], Optional[Mapping[str, float]]]


def clip_residual(phase: str,
                  residual: Optional[Mapping[str, float]]
                  ) -> Dict[str, float]:
    """按参与点与上限裁剪残差：非节点相位一律归零，未知通道丢弃。"""
    channels = RESIDUAL_NODES.get(phase, ())
    out: Dict[str, float] = {}
    for ch in channels:
        value = float((residual or {}).get(ch, 0.0))
        limit = RESIDUAL_LIMITS[ch]
        out[ch] = max(-limit, min(limit, value))
    return out


class ControlPolicy:
    """专家状态机运控。资产核对完成前 act() 明确抛错，不假装可运行。

    residual_hook 默认 None（运控线纯专家）；Hybrid 模型线注入后，
    act() 在专家命令上叠加 clip_residual 裁剪过的目标偏移——命令
    字段映射依赖 sim_adapter.robot_spec 核对结果，核对前注入钩子
    且产生非零残差时明确抛错，不猜测命令格式。"""

    def __init__(self, root: Path, logger: logging.Logger,
                 residual_hook: Optional[ResidualHook] = None,
                 identity_inputs: Optional[IdentityInputs] = None):
        self.root = root
        self.logger = logger
        self.boxes = list(MEDICINE_BOXES)
        self.phase = "select"
        self.attempts = 0
        self.residual_hook = residual_hook
        self.identity_inputs = identity_inputs or IdentityInputs()
        self.logger.info("运控策略初始化：目标药盒 %s 身份来源 %s 残差 %s",
                         self.boxes, self.identity_inputs.source,
                         "on" if residual_hook else "off")

    @staticmethod
    def participation_points() -> Dict[str, Tuple[str, ...]]:
        """Hybrid 残差参与点清单（供 MODEL.md 声明与消融核对）。"""
        return dict(RESIDUAL_NODES)

    def resolve_identity(self, objects: Sequence[Mapping[str, Any]],
                         pads_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
                         bin_center_x: float,
                         all_pads: Optional[Sequence[Mapping[str, Any]]] = None
                         ) -> Dict[str, Any]:
        """药品身份 -> 收纳格分配（纯逻辑，委托 src/identity.py）。

        objects/pads 结构见 identity.assign_slots；snapshot 到该结构
        的映射在资产核对后补（body 名/格-药对应来自 scene_entities）。
        非 position 来源解析失败抛 ValueError，不静默回退位置分配。"""
        inputs = self.identity_inputs
        return _identity.assign_slots(
            list(objects),
            {arm: list(pads) for arm, pads in pads_by_arm.items()},
            bin_center_x, source=inputs.source,
            identity_map=dict(inputs.identity_map),
            ocr_labels=dict(inputs.ocr_labels),
            all_pads=list(all_pads) if all_pads else None)

    def _expert_command(self, snapshot: SceneSnapshot
                        ) -> Optional[Mapping[str, Any]]:
        raise NotImplementedError(
            "运控状态机尚未接入比赛场景：请在 2027-01-01 资产发布后，"
            "按 src/control_policy.py 头部 TODO 核对场景命名与命令接口并实现。"
        )

    def apply_residual(self, command: Optional[Mapping[str, Any]],
                       phase: str, snapshot: SceneSnapshot
                       ) -> Optional[Mapping[str, Any]]:
        """在专家命令上叠加残差目标偏移（Hybrid 参与点）。

        无钩子/任务结束/残差全零时原样返回专家命令（消融关模型 =
        纯专家逐位一致）；非零残差的命令字段映射待 robot_spec 核对。"""
        if command is None or self.residual_hook is None:
            return command
        residual = clip_residual(phase, self.residual_hook(phase, snapshot))
        if not any(residual.values()):
            return command
        raise NotImplementedError(
            "残差偏移 %s 的命令字段映射尚未实现：资产核对后按 "
            "sim_adapter.robot_spec 的命令字段把目标偏移换算为命令增量"
            "（偏移/伺服步长，范数封顶，见开发侧 hybrid_residual.py）。"
            % residual)

    def act(self, snapshot: SceneSnapshot) -> Optional[Mapping[str, Any]]:
        command = self._expert_command(snapshot)
        return self.apply_residual(command, self.phase, snapshot)
