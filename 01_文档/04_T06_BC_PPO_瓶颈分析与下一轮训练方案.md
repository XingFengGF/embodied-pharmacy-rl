# T-06：BC/PPO 闭环失败瓶颈定位与下一轮训练方案

> 日期：2026-12-28
> 会话：WorkBuddy@XFGF-DESKTOP（T-06 认领者）
> 输入：`01_文档/03_评估报告_T-02_run23_heldout_100.md`、`logs/clutter_rl_run19|run22|run23/{config.json,metrics.csv}`、`03_matrix_pharmacy/scripts/{clutter_env.py,train_clutter_rl.py,ppo_numpy.py,eval_clutter_policy.py,eval_clutter.py}`
> 约束：本机 DESKTOP-FBEGD4N 按项目约定**不跑仿真/GPU 训练与评估**；本文为基于代码与既有日志的静态分析，所有仿真消融与训练由 Hub 主机 LAPTOP-SCFAECIK（Trae-Lenovo）执行。

---

## 1. 结论摘要

run23 的 0/100 成功不是"感知不准"或"抓不准"，而是**策略塌缩到近常量动作、全程没有任何抓取尝试**。三条根因按影响排序：

1. **奖励势函数在远离目标时完全平坦 + 平铺惩罚过重 → "不动"成为严格局部最优**。`_phi_obj` 的接近项 `phi1` 距离尺度只有 0.25 m，超过即归零；接触项 `phi2` 要 `d_app < 0.07 m` 或已夹持才有梯度；其余阶段全部依赖 `held/lifted`。从初始状态到靠近物体前，`K_PHI=20` 的塑形梯度恒为 0，而每步固定扣 `R_TIME=0.03`、`R_NO_GRASP=0.05`、移动扣 `R_PATH=0.6/m`、接触扣 `R_OVER_FORCE=0.2/步`。不动 240 步成本约 −15，与 run22/run23 实测 return −15 ~ −26 完全吻合。
2. **BC 闭环分布偏移从未被 DAgger 修复，且选模规则把策略锁死在开环 BC 解上**。run19 的 BC 专家数据 7/16 成功（grasp/lift/orient 均为 1.0），但 `eval_bc` 闭环 0/2、φ 0.048、0 抓取；DAgger 用 clean BC 数据集上的 actor MSE 做验证选模，并用 `mse_new <= mse_best*1.15` 回退 BC 权重，等价于禁止策略为了闭环纠偏而偏离开环专家拟合。
3. **run22→run23 走的是从零起步的纯 RL 路线，没有 BC/KL 锚定**。run22 `pure_rl: true` 且 `resume: ""`，在 c0/max_steps=240 上 20 次更新全 0 抓取、return −15 ~ −23；run23 仅 resume run22 继续 5 次更新，塌缩延续。`ppo_numpy.py` 的 log_std 是全局共享且无参考策略 KL 约束，`ent_coef=0.003` 偏低，actor 输出层 `out_gain=0.01` 初始近零，使"常量动作"成为极易到达的吸引子。

此外有一个**必须消除的评估混淆因素**：run23 权重训练于 2026-12-26（T-05 合入前的 actor obs 语义），而 T-02 评估运行于 2026-12-28 的 live 代码（T-05 已切断 actor obs 的 GT 依赖）。维度仍是 `OBS_DIM=100`，但语义已变；后续结论必须用当前 live 代码重训后重新验证。不过 run22 训练期就已出现 0 抓取与 −20 return，说明观测错配不是塌缩主因。

---

## 2. 证据链

| 来源 | 配置 / 阶段 | 成功率 | φ | return | grasp / lift / orient | 说明 |
|---|---|---|---|---|---|---|
| run19 `bc` | 16 demos, c2, 600 步 | 7/16 = 0.438 | 1.603 | +219.89 | 1.0 / 1.0 / 1.0 | 专家示范本身可用，动作标注没问题 |
| run19 `dagger 1` | 6 局 | 0/6 | 0.784 | −9.28 | 0.833 / 0.333 / 0.167 | 闭环开始掉，抓到但抬/定向失败 |
| run19 `eval_bc` | DAgger 后闭环 2 局 | 0/2 | 0.048 | −99.57 | 0 / 0 / 0 | **BC→闭环崩溃点** |
| run19 `ppo 1..6` | 6 局/更新 | 0 | 0.099–0.35 | −57.7 ~ −101.75 | grasp 0–0.5, lift 0 | PPO 未恢复闭环 |
| run22 `ppo 1..20` | `pure_rl`, c0, 240 步 | 0 | 0.029–0.069 | −15.55 ~ −22.65 | 0 / 0 / 0 | **纯 RL 从零即塌缩** |
| run23 `ppo 1..5` | resume run22, c0, 240 步 | 0 | 0.022–0.054 | −15.48 ~ −26.46 | 0 / 0 / 0 | 塌缩延续 |
| T-02 held-out | run23 latest, perc on/off 各 100 局 | 0/100（CI 上界 3.7%） | 0.0013 / 0.0019 | −74.86 / −74.57 | 0 / 0 / 0 / 0 | 全部 `timeout_no_grasp`，最大指力 0 N |

补充量化：
- 动作平滑度 `||a_t − a_{t−1}||₂` 均值 0.0019（on）/ 0.0004（off），14 维动作逐帧几乎不变；感知 on/off 的成功、φ、轨迹长度（平均 994 步 = 加权步数上限）完全一致 → 策略已不消费观测。
- perception on 感知步延迟 308.1 ms、非感知步 27.2 ms、控制步均值 62.3 ms；off 全步 21.6 ms。感知延迟在 50 Hz 控制下超实时，但**不是本轮 0 成功的主因**（off 同样 0 成功）。

---

## 3. 根因深挖

### 3.1 势函数 `phi1` 的梯度死区（最关键的可修项）

`clutter_env.py:854-891`：

```
phi1 = 0.15 * clip(1 - d_app / 0.25, 0, 1)
phi2 = 0.15 * (1 if grasped else clip(fmin / 6.0, 0, 1))   # fmin 仅在 d_app < 0.07 或 held 时非零
phi3 = 0.20 * lift_prog      # 需 held
phi4..phi6                   # 需 lifted
```

因此只要 TCP 距抓取点 `d_app > 0.25 m`，`phi=0` 且所有分量对动作无梯度。双臂从初始位到箱内抓取点通常远大于 0.25 m，这意味着**整个接近阶段没有任何正向塑形**，只有负惩罚。`M_GRASP=5 / M_LIFT=5 / M_ORIENT=10 / M_PLACE=120` 虽高，但需先穿过无梯度荒原才可能拿到，对局部策略搜索不可达。

### 3.2 "不动"的成本核算

`clutter_env.py:62-75`：`R_TIME=0.03`、`R_NO_GRASP=0.05`（宽限 `GRASP_GRACE_STEPS=150` 步）、`R_PATH=0.6/m`、`R_OVER_FORCE=0.2/步`、`R_LOOKAWAY=0.03/步`、`R_SMOOTH=0.002`。

c0 上限 240 步时，完全不动的累计惩罚 ≈ `240×0.03 + (240−150)×0.05 = 7.2 + 4.5 = −11.7`（若腕部俯仰抬头再扣至多 `240×0.03 = −7.2`，合计约 −19）。这与 run22/run23 的 `-15 ~ -26` 高度一致。相反，伸臂靠近 0.5 m 立刻付 `0.3` 的路径成本，且穿出 0.25 m 之前拿不到任何 φ 收益；一旦误触还可能吃 `0.2/步` 的过力惩罚。**不动是期望回报严格更优的局部最优**。

### 3.3 BC 与 DAgger 的选模悖论

`train_clutter_rl.py:1048-1085`：DAgger 采集 `policy_prob=0.4, noise=0.03` 的闭环轨迹后与 BC 数据拼接，`fit_policy(..., val_obs=obs_bc, val_act=act_bc)` 以**干净专家开环数据集的 MSE** 选最佳 actor，随后又用 `mse_new <= mse_best * 1.15` 决定是否保留新权重，否则回退 BC 权重。

DAgger 的本质是让策略从"自己闭环会访问到的偏移状态"学会纠偏；用开环专家分布的 MSE 做验收会把纠偏行为判为"偏离专家"并回滚。结果 run19 `eval_bc` 直接 0/2、φ 0.048，PPO 从该权重出发也未能恢复。

### 3.4 PPO 实现的稳定化缺口

`ppo_numpy.py`：
- `log_std` 为 state-independent 全局向量，仅受 `ent_coef=0.003` 与 clip/KL 早停（`epoch_kl > 0.04`）约束，没有对 BC 参考策略的 KL 锚；
- actor 输出层 `out_gain=0.01`，初始均值近零，配合"不动最省"的奖励，常量动作是近起点吸引子；
- `gamma=0.997, lam=0.95`，在 240 步 episode 上 GAE 方差高，且每更新仅 6 局，advantage 归一化后噪声被放大；
- `critc_obs` 有 34 维 GT extras（非对称 actor-critic 设计允许），但 critic 的 privileged 信息不能替代 actor 的探索信号。

---

## 4. 下一轮训练方案（按执行顺序）

### 阶段 0：诊断消融（先量化上限，别急着训）

由 Trae-Lenovo 在 Hub 主机用**同一 100 局 held-out 口径**（`eval_clutter_policy.py --episodes 100 --seed-base 950000 --max-steps 400,1000,1600 --workers 4`）依次评：

1. `eval_clutter.py --policy expert`（专家脚本闭环成功率上限；若专家闭环也低，问题不止学习算法，需回查感知/控制链路）；
2. `logs/clutter_rl_run19/ckpt_bc.npz`（独立评 BC 权重，不被 DAgger 污染）；
3. `logs/clutter_rl_run22/ckpt_ppo_latest.npz` 与 `run23/ckpt_ppo_latest.npz`。

同时记录 actor 输出均值范数、log_std、动作方差与 φ 曲线，并对比 `bc_data.npz` 与闭环 eval 的 actor obs 均值/方差与感知通道非零率，量化分布偏移。

### 阶段 1：奖励重塑（最高优先级，先修再训）

在 `clutter_env.py` 中保持 `OBS_DIM` / `CRITIC_OBS_DIM` 不变，仅调整奖励参数与接近势：

| 项 | 现值 | 建议 | 理由 |
|---|---|---|---|
| `phi1` 距离尺度 | 0.25 m | 0.60 m（或覆盖整个 bin 半径） | 消除远距离 φ 梯度死区 |
| `phi2` 接触门限 `d_app` | 0.07 m | 0.12 m | 让接近末段提前获得接触引导 |
| `R_PATH` | 0.6 /m | 0.08 /m（或仅在 `held` 时计） | 不再惩罚探索性伸臂 |
| `R_NO_GRASP` | 0.05 /步 | 0.20 /步 | 让"不动"比尝试抓取更亏 |
| `GRASP_GRACE_STEPS` | 150（3 s） | 60（1.2 s） | c0 仅 240 步，150 步宽限过长 |
| `R_TIME` | 0.03 /步 | 0.01 /步 | 降低时间成本占比 |
| `R_OVER_FORCE` | 0.2 /步（超即扣） | `0.2 × clip((fmax−f_safe)/f_safe, 0, 1)` | 按超出比例惩罚，避免轻微触碰即重罚 |

调整后核算：不动 240 步 ≈ `240×0.01 + 180×0.20 = −38.4`；伸臂 0.5 m 仅 `0.04` 的路径成本且立即获得 `K_PHI×Δphi1 ≈ 20×(0.15×0.5/0.6) ≈ +2.5` 的塑形，探索收益转正。

### 阶段 2：BC + 闭环 DAgger 修复

1. `fit_policy` 的 DAgger 环节改为**按闭环评估成功率/return 选模**，去掉以 `obs_bc/act_bc` 开环 MSE 为验证集的硬约束与 `1.15×` 回退规则；每轮 DAgger 后跑 3–6 局闭环 eval 决定是否采纳。
2. 混合数据中为专家纠偏片段加权、剔除无进展的失败垫步；采集覆盖 c0/c1/c2（`--curriculum` 轮训），`bc_min_success` 只保留成功或达到 grasp 里程碑的示范。
3. 增加 actor obs 的 running mean/std 归一化（统计量在 BC 后冻结；critic_obs 前 `OBS_DIM` 维同步变换），缓解开环专家与闭环观测的尺度差，不改观测维度与 checkpoint 形状。

### 阶段 3：PPO 稳定化与课程

1. **从 BC 权重热启**（`--resume <new_run>/ckpt_bc.npz`），不再 resume 已塌缩的 run22/run23；禁止 `pure_rl` 从零在长 horizon 上硬训。
2. `ent_coef` 0.003 → 0.01；`log_std` 下限钳制 ≥ −0.7（σ ≥ 0.50）；加入对 BC 参考策略的 KL 早停阈值 0.02–0.04。
3. 训练与评估口径统一：先在 `--curriculum 0 --max-steps 400` 上收敛（与评估 c0 一致），再逐步引入 c1/c2；`episodes_per_update` 6 → 12，`eval_every` 5 → 2，按闭环 eval 成功率保存 `ckpt_ppo_best.npz`。
4. 使用当前 live 代码（含 T-05 新 sensor-only actor obs）重训，避免旧 checkpoint 的观测语义错配。

### 阶段 4：验收口径（与 T-02 直接可比）

新权重一律用 `eval_clutter_policy.py --episodes 100 --seed-base 950000 --max-steps 400,1000,1600 --workers 4` 评估 perception on/off 两组，对照 T-02 报告：

- c0 成功率显著高于 0%（Wilson 95% CI 下界 > 3.7%），目标 ≥ 30%；
- `grasp_rate ≥ 50%`，φ 均值 > 0.3，`timeout_no_grasp` 不再占 100%；
- 动作平滑度均值 > 0.02（证明不再塌缩为常量动作）、最大指力 > 0（出现真实接触）；
- 感知 on 相对 off 在成功率或 φ 上有可测量增益，证明 actor 重新消费感知输入。

---

## 5. 分工与复现

- **本机（DESKTOP-FBEGD4N）**：只做静态代码/日志分析、文档与方案，不跑仿真/GPU 训练与评估。
- **Hub 主机（Trae-Lenovo，LAPTOP-SCFAECIK）**：执行阶段 0–4 的仿真消融、奖励改动后的重训与 100 局 held-out 评估，回传 `eval_summary.json` 与训练 `metrics.csv`；改动前建议新开 run 目录，不覆盖 run19/run22/run23 日志。

参考命令（在 motrixsim venv、本地 SSD 副本执行，非网盘 SMB 路径）：

```powershell
& '<SIM_PY>' scripts/eval_clutter_policy.py `
  --ckpt logs/clutter_rl_run19/ckpt_bc.npz --episodes 100 --workers 4 `
  --out-dir logs/evals/diag_run19_bc --label run19_bc
```
