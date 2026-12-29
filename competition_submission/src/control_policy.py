# -*- coding: utf-8 -*-
"""基础运控策略（40 分线）：专家状态机 + 读取药盒位姿。

策略形态（资产发布后按真实场景填充）：
- 依次处理 4 盒药（退热贴 / 999感冒灵 / 感冒灵颗粒 / 创可贴），
  每盒对应 1 个指定收纳格，10 分/盒，3 个隐藏场景取平均；
- 每盒走 select -> pregrasp -> descend -> close（力控闭合）-> lift ->
  carry -> lower -> release 状态机，复用仓库专家状态机与 v4 预测式
  力控安全层的设计；
- 允许读取药盒位姿做抓取规划；禁止修改位姿/吸附/焊接；
- 失败恢复：抓空/滑脱/掉落回 select 重试并计数，超时前优先保已完成盒数。

TODO(2027-01-01): 拿到公开基础场景后核对并填入：
1. 药盒与收纳格的实际 body 命名及对应关系；
2. 备货区/收纳格坐标系、抓取高度与接近方向；
3. 机器人（G1 或 GR-3）末端/夹爪命令字段与限幅；
4. 接触力读取方式与力控阈值（按药盒尺寸缩放）；
5. 180 秒内 4 盒的时间预算分配与单盒重试上限。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, Optional

from .sim_adapter import SceneSnapshot
from .task_common import MEDICINE_BOXES


class ControlPolicy:
    """专家状态机运控。资产核对完成前 act() 明确抛错，不假装可运行。"""

    def __init__(self, root: Path, logger: logging.Logger):
        self.root = root
        self.logger = logger
        self.boxes = list(MEDICINE_BOXES)
        self.phase = "select"
        self.attempts = 0
        self.logger.info("运控策略初始化：目标药盒 %s", self.boxes)

    def act(self, snapshot: SceneSnapshot) -> Optional[Mapping[str, Any]]:
        raise NotImplementedError(
            "运控状态机尚未接入比赛场景：请在 2027-01-01 资产发布后，"
            "按 src/control_policy.py 头部 TODO 核对场景命名与命令接口并实现。"
        )
