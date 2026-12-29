# -*- coding: utf-8 -*-
"""模型策略（60 分线）：训练模型必须参与抓取/转运/放置的决策或控制。

合规要点（比赛口径）：
- 模型仅做识别/定位、其余全由规则脚本完成 => 模型项 0 分；
- 因此本策略要求模型输出直接进入控制回路：至少参与抓取目标/顺序决策，
  并参与抓取、转运、放置某一阶段的动作生成或残差修正；
- 权重缺失或加载失败时直接报错停机，禁止静默回退到纯专家脚本冒充模型成绩；
- 训练代码、权重、训练记录随包提交（model/train、model/weights、
  model/records），模型参与方式写在 model/MODEL.md。

迁移思路（现有 dagger5 路线）：
- 以专家状态机在比赛场景采集演示，BC 热启 + DAgger 纠正，PPO 只做
  带 KL 锚的保守微调；选模优先 lift/place 而非 grasp；
- 观测以药盒/收纳格位姿与机器人本体状态为主（允许读位姿），
  动作与运控共用同一命令接口，外层保留预测式力控安全层；
- 3 个隐藏场景取平均、每项 180 秒：训练时对药盒初始位姿做随机化，
  并把单盒完成时间纳入选模指标。

TODO(2027-01-01): 资产发布后核对观测字段、动作字段、权重文件格式与
推理依赖（评测环境 Ubuntu 24.04 / Python 3.12.3 / NumPy 2.5.1，
不要引入评测环境没有的推理框架，除非随包提供且 requirements 写明）。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, Optional

from .sim_adapter import SceneSnapshot


class ModelPolicy:
    """BC/DAgger 策略推理封装。权重就位前 act() 明确抛错。"""

    def __init__(self, root: Path, logger: logging.Logger):
        self.root = root
        self.logger = logger
        self.weights_dir = root / "model" / "weights"
        weights = sorted(
            p for p in self.weights_dir.glob("*") if p.is_file() and p.name != ".gitkeep"
        ) if self.weights_dir.is_dir() else []
        if not weights:
            raise FileNotFoundError(
                "model/weights/ 下没有模型权重：模型项要求提交权重且模型参与控制，"
                "禁止无权重运行或回退纯脚本。"
            )
        self.weights = weights
        self.logger.info("模型权重: %s", [p.name for p in weights])
        # TODO(2027-01-01): 在此加载权重并做一次前向自检，
        # 确认观测/动作维度与比赛场景接口一致。

    def act(self, snapshot: SceneSnapshot) -> Optional[Mapping[str, Any]]:
        raise NotImplementedError(
            "模型推理尚未接入比赛场景：请在 2027-01-01 资产发布后核对"
            "观测/动作接口，完成权重加载与前向推理实现。"
        )
