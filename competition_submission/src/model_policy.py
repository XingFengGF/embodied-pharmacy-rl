# -*- coding: utf-8 -*-
"""模型策略（60 分线）：技能选择器 + NumPy 技能权重推理（v7 最小接线）。

v6 的 act() 是裸 NotImplementedError：权重放进 model/weights/ 也跑不起来。
v7 给出可运行的最小实现，与开发侧 scripts/skill_selector.py 同口径：

- 权重：model/weights/ckpt_skill_<grasp|orient|lift_carry|place>.npz，
  格式与 train_skills.py 写出的 PPOAgent checkpoint 一致（actor 权重
  a_W*/a_b* + obs_mean/obs_std），纯 NumPy 前向（tanh MLP），无新依赖；
  缺任何一条线直接报错列出缺失文件，禁止静默回退纯专家冒充模型成绩。
- 选择器：按目标盒姿态 decide grasp/orient -> lift_carry -> place，
  切换用与 skill_cfg.skill_success 相同的判据 + 连续确认窗；掉落回
  decide 重读姿态；单技能超时重试，重试耗尽中止该盒（专家兜底不在
  提交包内实现：提交包没有专家，兜底策略 2027-01-01 按规则确认后
  再决定，并在 MODEL.md 声明）；当前盒力 > min(18 N, cur_f_crush)
  立即中止该盒（历史峰值不连坐后续盒；整局力口径由评估侧记）。
- 输入契约：snapshot.robot_state 须含
    'obs'   技能策略观测向量（维度须与权重一致，不一致明确报错）
    'state' 选择器状态 dict（与 SkillEnv._state 同口径）：cur_grasped/
            cur_lifted/cur_dropped/cur_force/cur_peak_force/cur_f_crush/
            carry_ready（或 carry_dist_xy+carry_clearance_m）/held/
            up_z/cos_front/sin_front/psi/placed_count/active_count；
            累计 grasped/lifted/placed/dropped/peak_force 仅作 legacy
            回退，绝不作当前盒判据
  缺字段时抛 RuntimeError 写明缺什么——这是 2027-01-01 适配点：
  sim_adapter.snapshot() 须按比赛场景把观测与状态填进 robot_state，
  apply_command() 须把返回的 {'action': [14 维], 'skill', 'event'}
  映射到比赛命令字段。在此之前 act() 不假装能跑，但报错可定位。
- 混合方案（hybrid residual）是 2027-01-08 未过线时的切换路线，
  骨架在开发侧 scripts/hybrid_residual.py；若切换，本文件替换为
  专家流程 + 残差模型，MODEL.md 同步改参与方式与消融结果。
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np

from .sim_adapter import SceneSnapshot

SKILL_NAMES = ("grasp", "orient", "lift_carry", "place")
FORCE_LIMIT_N = 18.0
# 与开发侧 skill_cfg.SKILLS[...]['max_steps'] / skill_selector 阈值一致；
# 2027-01-01 核对控制频率后按 180 秒预算复核，改动须两边同步。
# v7 时域（b）：grasp 680 / lift_carry 580，与开发侧 SKILLS 同步
SKILL_MAX_STEPS = {"grasp": 680, "orient": 450, "lift_carry": 580, "place": 300}
# 异常判定与专家候选窗一致（a）：up_z>=0.80 且 psi in [-55,32]deg 可抓
ABNORMAL_UP_Z = 0.80
PSI_MIN_RAD = -0.9599  # -55 deg
PSI_MAX_RAD = 0.5585   # +32 deg
GRIP_DIMS = (6, 13)
CONFIRM_STEPS = 5
MAX_RETRIES_PER_BOX = 2


class NumpySkillPolicy:
    """PPOAgent checkpoint 的 actor 前向（tanh MLP + 观测归一化）。"""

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

    def act(self, obs) -> np.ndarray:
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
        return np.clip(a, -1.0, 1.0)


def _skill_done(skill: str, state: Mapping[str, Any],
                placed_baseline: Optional[int] = None) -> bool:
    """与开发侧叠加判据一致（力守卫单独处理）：当前盒增量（a，cur_* /
    placed_count 基线优先于累计标志）+ carry 分布到达（b，lift_carry
    不认 lifted-only）。"""
    held = bool(state.get("held"))
    if skill == "grasp":
        grasped = (bool(state["cur_grasped"]) if "cur_grasped" in state
                   else bool(state.get("grasped")))
        return grasped and held
    if skill == "orient":
        return (held and float(state.get("up_z", 0.0)) > 0.97
                and float(state.get("cos_front", 0.0)) > 0.94)
    if skill == "lift_carry":
        dropped = (bool(state["cur_dropped"]) if "cur_dropped" in state
                   else bool(state.get("dropped")))
        if not held or dropped:
            return False
        if "carry_ready" in state:
            return bool(state["carry_ready"])
        d, c = state.get("carry_dist_xy"), state.get("carry_clearance_m")
        return bool(d is not None and c is not None
                    and float(d) <= 0.05 and 0.035 <= float(c) <= 0.13)
    if skill == "place":
        if placed_baseline is not None and state.get("placed_count") is not None:
            return int(state["placed_count"]) > int(placed_baseline)
        return bool(state.get("placed"))
    raise ValueError(f"unknown skill {skill!r}")


class ModelPolicy:
    """技能选择器串联四条技能权重；权重/观测缺失明确报错，不回退脚本。"""

    def __init__(self, root: Path, logger: logging.Logger,
                 n_boxes: int = 4):
        self.root = root
        self.logger = logger
        self.weights_dir = root / "model" / "weights"
        self.policies: Dict[str, NumpySkillPolicy] = {}
        missing = []
        for name in SKILL_NAMES:
            path = self.weights_dir / f"ckpt_skill_{name}.npz"
            if not path.is_file():
                missing.append(path.name)
            else:
                self.policies[name] = NumpySkillPolicy(path)
        if missing:
            raise FileNotFoundError(
                "model/weights/ 缺少技能权重 %s：模型项要求四条技能线权重"
                "齐全且模型参与控制，禁止无权重运行或回退纯脚本。"
                "权重由 train_skills.py 产出（ckpt_skill_<name>.npz）。"
                % missing)
        dims = {(p.obs_dim, p.act_dim) for p in self.policies.values()}
        if len(dims) != 1:
            raise ValueError(f"四条技能权重维度不一致: {sorted(dims)}")
        self.obs_dim, self.act_dim = next(iter(dims))
        self.logger.info("技能权重就位: %s obs_dim=%d act_dim=%d",
                         sorted(self.policies), self.obs_dim, self.act_dim)
        self.n_boxes = int(n_boxes)
        self.reset()

    def reset(self) -> None:
        self.box = 0
        self.skill: Optional[str] = None
        self.skill_steps = 0
        self.confirm = 0
        self.retries = 0
        self.boxes_done = 0
        self.boxes_aborted = 0
        self.events = []
        self._placed_baseline: Optional[int] = None
        self._peak_baseline = 0.0
        self._seen_peak = 0.0
        self._last_action = [0.0] * 14

    # ------------------------------------------------------------ internals
    def _log(self, event: str, detail: str = "") -> None:
        self.events.append((self.box, event, detail))
        self.logger.info("selector box=%d %s %s", self.box, event, detail)

    def _enter(self, skill: str, why: str) -> None:
        self.skill = skill
        self.skill_steps = 0
        self.confirm = 0
        self._log("enter", f"{skill} ({why})")

    def _decide(self, state: Mapping[str, Any]) -> None:
        up_z = float(state.get("up_z", 1.0))
        psi = state.get("psi")
        if psi is None and state.get("sin_front") is not None:
            psi = math.atan2(float(state["sin_front"]),
                             float(state.get("cos_front", 1.0)))
        if psi is None:  # legacy cos-only：符号盲保守界 |psi|<=32deg
            psi = math.acos(max(-1.0, min(1.0,
                                          float(state.get("cos_front", 1.0)))))
        if up_z < ABNORMAL_UP_Z or not (PSI_MIN_RAD <= float(psi) <= PSI_MAX_RAD):
            self._enter("orient",
                        f"abnormal up_z={up_z:.2f} psi={math.degrees(float(psi)):.0f}deg")
        else:
            self._enter("grasp", "normal pose")

    def _seam_action(self):
        # 接缝步保持夹爪指令（a）：零动作=夹爪半开，会松掉已抓盒
        action = [0.0] * len(self._last_action)
        for d in GRIP_DIMS:
            if d < len(action):
                action[d] = self._last_action[d]
        return action

    def _next_box(self, how: str) -> None:
        if how == "placed":
            self.boxes_done += 1
        else:
            self.boxes_aborted += 1
        self._log("box_done", how)
        self.box += 1
        self.skill = None
        self.retries = 0
        self._placed_baseline = None
        self._peak_baseline = self._seen_peak

    def _fail_attempt(self, why: str) -> None:
        self.retries += 1
        self._log("fail", f"{self.skill}: {why} (retry {self.retries})")
        if self.retries <= MAX_RETRIES_PER_BOX:
            self.skill = None  # 回 decide 重读姿态
        else:
            self._next_box("aborted")

    # ------------------------------------------------------------------ act
    def act(self, snapshot: SceneSnapshot) -> Optional[Mapping[str, Any]]:
        robot_state = snapshot.robot_state or {}
        if "obs" not in robot_state or "state" not in robot_state:
            raise RuntimeError(
                "snapshot.robot_state 缺少 'obs'/'state'：2027-01-01 适配点"
                "——在 sim_adapter.snapshot() 中按比赛场景填入技能观测向量"
                "与选择器状态 dict（grasped/held/lifted/placed/dropped/"
                "cur_*/carry_ready/psi/placed_count/active_count），"
                "字段口径见 src/model_policy.py 头部。")
        obs = robot_state["obs"]
        state = robot_state["state"]
        if self.box >= self.n_boxes:
            return None  # 任务结束（task_common 据此停机）
        if self._placed_baseline is None and state.get("placed_count") is not None:
            self._placed_baseline = int(state["placed_count"])
        self._seen_peak = max(self._seen_peak,
                              float(state.get("peak_force", 0.0) or 0.0))
        limit = min(FORCE_LIMIT_N,
                    float(state.get("cur_f_crush",
                                    state.get("f_crush", float("inf")))))
        if state.get("cur_force") is not None:
            force, crush = float(state["cur_force"]), float(state["cur_force"]) > limit
        else:  # legacy：仅新峰值越线才中止，历史峰值不连坐
            force = float(state.get("peak_force", 0.0) or 0.0)
            crush = force > limit and force > self._peak_baseline
        if crush:
            self._log("crush_abort", "force=%.1fN limit=%.1fN" % (force, limit))
            self._next_box("aborted")
            return {"action": self._seam_action(), "skill": None,
                    "event": "crush_abort"}
        if self.skill is None:
            self._decide(state)
        dropped = (bool(state["cur_dropped"]) if "cur_dropped" in state
                   else bool(state.get("dropped")))
        if (self.skill in ("lift_carry", "place") and dropped
                and not state.get("held") and not state.get("cur_on_pad")):
            self._fail_attempt("dropped")
            return {"action": self._seam_action(), "skill": self.skill,
                    "event": "dropped"}
        if _skill_done(self.skill, state, self._placed_baseline):
            self.confirm += 1
            if self.confirm >= CONFIRM_STEPS:
                nxt = {"grasp": "lift_carry", "orient": "lift_carry",
                       "lift_carry": "place", "place": None}[self.skill]
                done_skill = self.skill
                self._log("success", done_skill)
                if nxt is None:
                    self._next_box("placed")
                else:
                    self._enter(nxt, "prev success")
                return {"action": self._seam_action(), "skill": self.skill,
                        "event": f"skill_success:{done_skill}"}
        else:
            self.confirm = 0
        if self.skill_steps >= SKILL_MAX_STEPS[self.skill]:
            self._fail_attempt("skill timeout")
            return {"action": self._seam_action(), "skill": self.skill,
                    "event": "skill_timeout"}
        self.skill_steps += 1
        action = self.policies[self.skill].act(obs)
        self._last_action = [float(x) for x in action]
        return {"action": list(self._last_action), "skill": self.skill,
                "event": None}
