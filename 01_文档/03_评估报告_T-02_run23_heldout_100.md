# T-02 评估报告：run23 PPO 策略 100 局 held-out 基线（perception on/off）

> 日期：2026-12-28
> 负责人：Trae-Lenovo（Hub 主机 LAPTOP-SCFAECIK）
> 任务：T-02 独立评估脚本（100 局固定 held-out，覆盖 curriculum 0/1/2、perception on/off）
> 脚本：`03_matrix_pharmacy/scripts/eval_clutter_policy.py`（新增，不改训练逻辑）

---

## 1. 方法

- **被测权重**：`logs/clutter_rl_run23/ckpt_ppo_latest.npz`（纯 PPO，hidden=128，sha256 `ca624b68d9c1…fd2471`，839,988 B）。
- **策略模式**：确定性（`agent.act(..., deterministic=True)`，取动作均值）。
- **held-out 种子**（与训练种子不重叠）：
  `seed = seed_base + curriculum * 1000 + i`，`seed_base = 950000`；c0: 950000–950033（34 局），c1: 951000–951032（33 局），c2: 952000–952032（33 局），共 **100 局**。
- **步数上限**：c0 = 400、c1 = 1000、c2 = 1600（50 Hz 控制，对应 8 s / 20 s / 32 s 仿真时间）。
- **感知设置**：两组各 100 局：
  - `perception on`：`use_perception=True`，`perception_every=8`，YOLO 走 GPU worker（torchscript `models/yolo/med4_det.torchscript`）；
  - `perception off`：`use_perception=False`（actor 感知输入全零，纯本体感觉 + 上一动作）。
- **并行**：4 个 headless ClutterEnv worker（每个 ~0.9 GB 显存 / ~1.7 GB 内存）；串行启动避免场景加载冲突。
- **指标**：成功率 + Wilson 95% CI；`steps` / 仿真时间 / 墙钟时间；抓取/抬起/定向/放置里程碑与放置个数；失败分类；力（finger force max / mean / 超安全力比例）；动作平滑度 `||a_t − a_{t−1}||₂`（mean/p95/max）；控制步延迟与"感知步 vs 非感知步"延迟。

### 复现命令（motrixsim venv，本地 SSD 副本）

```powershell
# perception on（约 26.5 分钟，4 workers）
& 'D:\matrix sim\motrixsim\.venv\Scripts\python.exe' scripts/eval_clutter_policy.py `
  --ckpt logs/clutter_rl_run23/ckpt_ppo_latest.npz --episodes 100 --workers 4 `
  --out-dir logs/evals/eval_run23_latest_perc --label run23_ppo_latest

# perception off（约 9.5 分钟）
& 'D:\matrix sim\motrixsim\.venv\Scripts\python.exe' scripts/eval_clutter_policy.py `
  --ckpt logs/clutter_rl_run23/ckpt_ppo_latest.npz --episodes 100 --workers 4 --no-perception `
  --out-dir logs/evals/eval_run23_latest_noperc --label run23_ppo_latest_noperc

# 快速冒烟（1 局 40 步）
... --curricula 0 --episodes-per-curriculum 1 --max-steps 40 --workers 1
```

---

## 2. 结果

### 2.1 总体（各 100 局）

| 设置 | 成功 | 成功率 (95% CI) | 平均步数 | 平均仿真时间 | 平均墙钟/局 | 平均 return | 平均 φ | 抓取/抬起/定向/放置率 | 掉落/扰动率 | 最大力均值 | 动作平滑度均值 | 控制步延迟均值 | 感知步延迟 | 非感知步延迟 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| perception on | 0/100 | 0.0% [0.0%, 3.7%] | 994.0 | 19.88 s | 62.29 s | −74.86 | 0.0013 | 0/0/0/0 % | 0/0 % | 0.0 N | 0.0019 | 62.3 ms | 308.1 ms | 27.2 ms |
| perception off | 0/100 | 0.0% [0.0%, 3.7%] | 994.0 | 19.88 s | 21.89 s | −74.57 | 0.0019 | 0/0/0/0 % | 0/0 % | 0.0 N | 0.0004 | 21.6 ms | — | 21.6 ms |

### 2.2 按 curriculum（perception on）

| 组 | n | 成功 | 95% CI | 平均步数 | 平均 wall/局 | 平均 return | 平均 φ | 动作平滑度均值 (p95) | 控制步延迟均值 (p95) | 感知步延迟 | 失败分类 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c0 | 34 | 0 | [0.0%, 10.2%] | 400 | 25.93 s | −26.48 | 0.0039 | 0.0029 (0.0206) | 62.9 ms (328.6 ms) | 324.5 ms | `timeout_no_grasp` ×34 |
| c1 | 33 | 0 | [0.0%, 10.4%] | 1000 | 62.59 s | −75.62 | 0.0000 | 0.0016 (0.0090) | 62.2 ms (311.2 ms) | 304.4 ms | `timeout_no_grasp` ×33 |
| c2 | 33 | 0 | [0.0%, 10.4%] | 1600 | 99.46 s | −123.96 | 0.0000 | 0.0012 (0.0034) | 61.9 ms (303.0 ms) | 295.0 ms | `timeout_no_grasp` ×33 |

### 2.3 按 curriculum（perception off）

| 组 | n | 成功 | 95% CI | 平均 φ | 动作平滑度均值 | 控制步延迟均值 (p95) | 失败分类 |
|---|---|---|---|---|---|---|---|
| c0 | 34 | 0 | [0.0%, 10.2%] | 0.0057 | 0.0002 | 20.9 ms (25.9 ms) | `timeout_no_grasp` ×34 |
| c1 | 33 | 0 | [0.0%, 10.4%] | 0.0000 | 0.0004 | 22.0 ms (27.4 ms) | `timeout_no_grasp` ×33 |
| c2 | 33 | 0 | [0.0%, 10.4%] | 0.0000 | 0.0006 | 22.1 ms (26.9 ms) | `timeout_no_grasp` ×33 |

### 2.4 产物（网盘，git 忽略）

- `03_matrix_pharmacy/logs/evals/eval_run23_latest_perc/`：`eval_episodes.csv`（100 行逐局）、`eval_summary.csv`、`eval_summary.json`
- `03_matrix_pharmacy/logs/evals/eval_run23_latest_noperc/`：同上（perception off）
- 本地原始输出：`E:\具身智能项目、\matrix_pharmacy\logs\evals\...`（同内容）

---

## 3. 关键发现

1. **0/100 成功（95% CI 上界 3.7%）**：两组完全一致，失败全部为 `timeout_no_grasp`（全程未发生任何抓取）；φ（接近/抬起进展）均值 0.001–0.004，几乎为 0，说明策略连"靠近物体"都没学出来。
2. **策略输出接近常量动作**：动作平滑度 `||a_t − a_{t−1}||₂` 均值仅 0.0019（on）/ 0.0004（off）；每步 14 维动作几乎不变 → 策略塌缩到一个固定输出，不是"感知错误导致的抓不准"。
3. **感知开/关无差异**：两种设置下成功、φ、轨迹长度完全相同（平均 994 步，等于加权上限），说明当前策略对感知输入完全不敏感（或塌缩后不再依赖观测）。
4. **力与安全**：全程最大指力 0 N，无掉落/扰动/压碎，说明策略没有接触物体——失败是"完全不动/不动到物体"，不是碰撞或力控问题。
5. **延迟基线**（可作为后续对照）：perception on 时非感知步 ~27 ms、感知步 ~308 ms（约 1/8 的步触发感知）；perception off 全步 ~22 ms。感知步是主要延迟来源，但当前 50 Hz 控制下（平均 62 ms/步）单步慢于实时 20 ms，如要真机/更高频需注意。
6. **与训练日志一致**：run23 的 metrics.csv 训练中 success=0、grasp=0，本次独立 held-out 评估确认这不是训练种子过拟合/评估种子问题，而是策略本身塌缩（与 Sprint0 审计判断一致）。

## 4. 对 T-06 的输入与建议

- 下一步应评估 **BC 权重（run19 `ckpt_bc.npz`）与专家脚本**在同一 100 局 held-out 集上的表现，确认"BC 闭环 0 成功"是同一类塌缩还是执行期偏移；本脚本已支持任意 `PPOAgent.save()` 的 `.npz`（自动推断 hidden）。
- 针对 run23 的塌缩，优先排查：PPO 训练是否在 BC 初始化后迅速把动作均值拉向常数（KL/ratio 裁剪、log_std 变化、奖励尺度/负惩罚过大导致"不动最省"）；建议 T-06 用本评估脚本做消融对照（BC vs BC+DAgger vs PPO），并检查 PPO 的 action 均值/log_std 轨迹与 BC 初始化权重差异。
- 评估口径统一：后续新权重都用 `--episodes 100 --seed-base 950000 --max-steps 400,1000,1600`，直接对比本报告数字。

## 5. 局限

- 本次只评了 run23 latest 一个权重；未评 best/run19 BC/专家脚本（T-06 可补）。
- c0/c1/c2 步数上限为本脚本设定的评估上限（400/1000/1600），与训练 run23 的单值 max_steps 不同；若策略能完成但需更多步，会被记成 timeout——当前策略 0 抓取，该上限不影响结论。
- 感知 on/off 只在 `perception_every=8` 与 GPU YOLO 下评估。
