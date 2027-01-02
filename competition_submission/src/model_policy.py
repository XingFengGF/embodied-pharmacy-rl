# -*- coding: utf-8 -*-
"""模型策略（60 分线）：与开发侧共用同一技能选择器（v10）。

v7-v9 提交包里是选择器的另一份手写实现：没有放置重试、没有步数
预算、力尖峰中止逻辑与开发侧不一致，开发侧 eval_chained 过了不代表
提交包行为一样。v10 起 src/skill_selector.py + src/skill_cfg.py 是
开发侧 03_matrix_pharmacy/scripts/ 同名文件的 vendored 副本（文件头
标注，合并树自检断言正文逐字节一致），本文件只做三件事：

- 权重加载：model/weights/ckpt_skill_<线>_best.npz 优先（与开发侧
  load_skill_agents prefer_best 同口径），缺 _best 回退
  ckpt_skill_<线>.npz；必需线（grasp/lift_carry/place）缺失直接
  报错，禁止静默回退纯脚本；orient 为可选线（v38：官方朝向口径
  未确认、专家 orient 已延期），缺失只降级不硬报错——异常姿态盒
  由选择器走 grasp/专家兜底路径，降级状态记日志并在 act 返回中
  声明（degraded 字段），MODEL.md 须同步声明。
  格式与 train_skills.py 的 PPOAgent checkpoint 一致，纯 NumPy 前向。
- 适配：NumpySkillPolicy.act(obs, deterministic, rng) 满足选择器
  agent 契约；snapshot.robot_state['obs'/'state'] 喂选择器，返回
  {'action': 14 维, 'skill', 'event'}。
- 预算：total_step_budget = 50 Hz x 180 s = 9000（skill_cfg
  CHAINED_STEP_BUDGET），与开发侧串联评估同口径；放置重试、掉落
  重决策、力口径只记不中止、时间特征技能相对化，全部由共用
  选择器实现，不在本文件另写一份。

专家兜底不在提交包内（无专家实现）：重试耗尽中止该盒，MODEL.md
须声明。Hybrid 路线（v38 拍板修正版）：专家流程 + 残差模型，
参与点与 control_policy.RESIDUAL_NODES 对齐（pregrasp/descend
抓取偏移、lift/air 抬升增量、carry/lower 放置修正，hold 相位
保持偏移）；本文件提供 HybridResidualPolicy 骨架（残差权重可选
加载、enabled=False 消融归零）与 ModelPolicy 的 expert_action
注入点（选择器专家兜底/残差参与），专家实现接入后在此接线，
不另写一份选择器。技能串联与 Hybrid 二选一以 MODEL.md 声明为准。
输入契约缺字段抛 RuntimeError 写明缺什么（2027-01-01 适配点：
sim_adapter.snapshot() 填 obs/state，apply_command() 映射命令）。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np

from .control_policy import (DEFAULT_ACTIVE_NODES, NODE_OF_PHASE,
                             RESIDUAL_LIMITS, RESIDUAL_NODES,
                             clip_residual)
from .sim_adapter import SceneSnapshot
from .skill_cfg import CHAINED_STEP_BUDGET
from .skill_selector import SkillSelector

SKILL_NAMES = ("grasp", "orient", "lift_carry", "place")
# orient 可选（v38）：缺失降级不硬报错，异常姿态走 grasp/专家兜底。
REQUIRED_SKILLS = ("grasp", "lift_carry", "place")
OPTIONAL_SKILLS = ("orient",)
# Hybrid 残差通道顺序（与开发侧 hybrid_residual RESIDUAL_NAMES 对齐）。
RESIDUAL_CHANNELS = ("dx", "dy", "dyaw", "dz", "place_dxy")


class NumpySkillPolicy:
    """PPOAgent checkpoint 的 actor 前向（tanh MLP + 观测归一化）。

    act 签名与开发侧 agent 契约一致：act(obs, deterministic, rng)
    -> (action, None, None)，供共用 SkillSelector 直接驱动。"""

    def __init__(self, path: Path):
        z = np.load(str(path))
        layers = []
        i = 0
        while f"a_W{i}" in z.files:
            layers.append((np.asarray(z[f"a_W{i}"], dtype=float),
                           np.asarray(z[f"a_b{i}"], dtype=float)))
            i += 1
        if not layers:
            raise ValueError(
                f"{path.name} 不是技能 checkpoint：缺少 a_W0/a_b0 等 actor "
                "权重键（期望 train_skills.py 写出的 ckpt_skill_*.npz 格式）")
        self.layers = layers
        self.obs_dim = int(layers[0][0].shape[0])
        self.act_dim = int(layers[-1][0].shape[1])
        self.obs_mean = (np.asarray(z["obs_mean"], dtype=float)
                         if "obs_mean" in z.files else None)
        self.obs_std = (np.asarray(z["obs_std"], dtype=float)
                        if "obs_std" in z.files else None)

    def act(self, obs, deterministic=True, rng=None):
        a = np.asarray(obs, dtype=float).reshape(-1)
        if a.shape[0] != self.obs_dim:
            raise ValueError(
                f"观测维度 {a.shape[0]} 与权重期望 {self.obs_dim} 不一致："
                "2027-01-01 在 sim_adapter.snapshot() 核对 obs 字段构成，"
                "或确认放入的是当前场景训练的权重")
        if self.obs_mean is not None and self.obs_std is not None:
            a = (a - self.obs_mean) / self.obs_std
        for j, (w, b) in enumerate(self.layers):
            a = a @ w + b
            if j < len(self.layers) - 1:
                a = np.tanh(a)
        return np.clip(a, -1.0, 1.0), None, None


def _weight_path(weights_dir: Path, name: str) -> Path:
    """_best 优先（开发侧 prefer_best 同口径），缺失回退普通 ckpt。"""
    best = weights_dir / f"ckpt_skill_{name}_best.npz"
    return best if best.is_file() else weights_dir / f"ckpt_skill_{name}.npz"


class HybridResidualPolicy:
    """Hybrid 残差模型骨架：专家流程 + 有界残差参与（v38）。

    参与点与 control_policy.RESIDUAL_NODES 对齐，通道上限
    RESIDUAL_LIMITS；残差是专家伺服目标偏移（非逐步速度），hold
    相位保持、其余相位归零的施加逻辑在专家实现接入时按开发侧
    hybrid_residual.py 落地，本骨架只负责权重与决策输出：

    - 权重 model/weights/ckpt_residual_best.npz 优先、缺 _best 回退
      ckpt_residual.npz（NumpySkillPolicy 同格式，act_dim 须为 5）；
      权重缺失不报错但 available=False 且 residual() 恒零——此时
      不得宣称模型参与，MODEL.md 须声明（与 orient 降级同理）；
    - enabled=False 为消融开关：输出恒零，专家动作逐位不变；
      参与证明 = 开/关模型在扰动/隐藏场景的成功率差；
    - active_nodes 默认 ("grasp", "lift")：place 节点已接线但
      v38 默认关闭，carry/lower/release 相位残差恒零；
    - residual(phase, obs) 只返回该相位参与通道的裁剪后偏移。
    """

    def __init__(self, root: Path, logger: logging.Logger,
                 enabled: bool = True,
                 active_nodes=DEFAULT_ACTIVE_NODES):
        self.logger = logger
        self.enabled = bool(enabled)
        self.active_nodes = tuple(active_nodes)
        weights_dir = root / "model" / "weights"
        best = weights_dir / "ckpt_residual_best.npz"
        path = best if best.is_file() else weights_dir / "ckpt_residual.npz"
        self.policy: Optional[NumpySkillPolicy] = None
        self.weight_file: Optional[str] = None
        if path.is_file():
            policy = NumpySkillPolicy(path)
            if policy.act_dim != len(RESIDUAL_CHANNELS):
                raise ValueError(
                    f"残差权重 {path.name} act_dim={policy.act_dim}，期望 "
                    f"{len(RESIDUAL_CHANNELS)}（dx/dy/dyaw/dz/place_dxy）")
            self.policy = policy
            self.weight_file = path.name
            self.logger.info("残差权重就位: %s obs_dim=%d enabled=%s",
                             path.name, policy.obs_dim, self.enabled)
        else:
            self.logger.warning(
                "model/weights/ 无残差权重（ckpt_residual[_best].npz）："
                "Hybrid 残差降级为零偏移，不得宣称模型参与，"
                "MODEL.md 须声明。")

    @property
    def available(self) -> bool:
        return self.policy is not None

    @staticmethod
    def participation_points() -> Dict[str, Any]:
        """残差参与点清单（供 MODEL.md 声明与消融核对）。"""
        return dict(RESIDUAL_NODES)

    def residual(self, phase: str, obs) -> Dict[str, float]:
        """该专家相位的残差偏移 {通道: 值}，已按上限裁剪。

        非参与相位/禁用/无权重时返回该相位通道的零偏移（非参与
        相位为空 dict），与 control_policy.clip_residual 同口径。"""
        if not self.enabled or self.policy is None \
                or phase not in RESIDUAL_NODES \
                or NODE_OF_PHASE.get(phase) not in self.active_nodes:
            return clip_residual(phase, None)
        action, _, _ = self.policy.act(obs)
        raw = {ch: float(action[i]) * RESIDUAL_LIMITS[ch]
               for i, ch in enumerate(RESIDUAL_CHANNELS)}
        return clip_residual(phase, raw)


class ModelPolicy:
    """共用 SkillSelector 串联技能权重；必需线缺失报错，不回退脚本。

    orient 权重可选：缺失降级（degraded 含 'orient'），异常姿态盒
    由选择器走 grasp/专家兜底。expert_action 为 Hybrid 注入点：
    专家实现接入后传入（选择器兜底/残差参与），默认 None 与既有
    行为一致。"""

    def __init__(self, root: Path, logger: logging.Logger,
                 n_boxes: int = 4, expert_action=None):
        self.root = root
        self.logger = logger
        self.expert_action = expert_action
        self.weights_dir = root / "model" / "weights"
        self.policies: Dict[str, NumpySkillPolicy] = {}
        self.weight_files: Dict[str, str] = {}
        self.degraded = []
        missing = []
        for name in SKILL_NAMES:
            path = _weight_path(self.weights_dir, name)
            if not path.is_file():
                if name in OPTIONAL_SKILLS:
                    # v38: orient 可选，缺失降级不硬报错。选择器在
                    # agents 无 orient 时异常姿态走 grasp/专家兜底。
                    self.degraded.append(name)
                    self.logger.warning(
                        "可选技能权重缺失，降级运行: %s（异常姿态盒走 "
                        "grasp/专家兜底；MODEL.md 须声明 orient 未启用）",
                        path.name)
                else:
                    missing.append(path.name)
            else:
                self.policies[name] = NumpySkillPolicy(path)
                self.weight_files[name] = path.name
        if missing:
            raise FileNotFoundError(
                "model/weights/ 缺少必需技能权重 %s：模型项要求必需技能线"
                "（grasp/lift_carry/place）权重齐全且模型参与控制，禁止"
                "无权重运行或回退纯脚本。权重由 train_skills.py 产出"
                "（ckpt_skill_<name>_best.npz 优先）。" % missing)
        dims = {(p.obs_dim, p.act_dim) for p in self.policies.values()}
        if len(dims) != 1:
            raise ValueError(f"技能权重维度不一致: {sorted(dims)}")
        self.obs_dim, self.act_dim = next(iter(dims))
        self.logger.info("技能权重就位: %s obs_dim=%d act_dim=%d 降级: %s",
                         self.weight_files, self.obs_dim, self.act_dim,
                         self.degraded or "无")
        self.n_boxes = int(n_boxes)
        self.reset()

    @property
    def orient_available(self) -> bool:
        return "orient" in self.policies

    def reset(self) -> None:
        self.selector = SkillSelector(
            self.policies, expert_action=self.expert_action,
            n_boxes=self.n_boxes,
            total_step_budget=CHAINED_STEP_BUDGET, confirm_steps=2,  # v35: was 5
            max_retries_per_box=2, place_retries=1,
            min_steps_per_box=max(1, CHAINED_STEP_BUDGET
                                  // max(1, self.n_boxes) // 2))

    # 与旧实现/自检兼容的只读视图（真值在共用选择器里）
    @property
    def box(self):
        return self.selector.box

    @property
    def skill(self):
        return self.selector.skill

    @property
    def boxes_done(self):
        return self.selector.boxes_done

    @property
    def boxes_aborted(self):
        return self.selector.boxes_aborted

    @property
    def events(self):
        return self.selector.events

    def act(self, snapshot: SceneSnapshot) -> Optional[Mapping[str, Any]]:
        robot_state = snapshot.robot_state or {}
        if "obs" not in robot_state or "state" not in robot_state:
            raise RuntimeError(
                "snapshot.robot_state 缺少 'obs'/'state'：2027-01-01 适配点"
                "——在 sim_adapter.snapshot() 中按比赛场景填入技能观测向量"
                "与选择器状态 dict（cur_*/carry_ready/psi/placed_count/"
                "active_count），字段口径见开发侧 SkillEnv._state。")
        if self.selector.done:
            return None  # 任务结束（task_common 据此停机）
        action, info = self.selector.step(robot_state["obs"],
                                          robot_state["state"])
        if info.get("event"):
            self.logger.info("selector box=%d skill=%s event=%s",
                             info["box"], info["skill"], info["event"])
        return {"action": [float(x) for x in action],
                "skill": info["skill"], "event": info["event"],
                "degraded": list(self.degraded)}
