# 92 grasp 开训本地回传结果（v31，2027-01-01）

接 89 号末尾 + 94 号第 2/3 步。用户指示"你先训 grasp"：按 94 号
第 2 步开训 grasp（`--expert-gate 0.85` 人工降门），随后执行第 3
步三技能串联评估 smoke。运行副本 `E:\具身智能项目、\matrix_pharmacy`，
开发 sim venv（Python 3.13 / MotrixSim 1.0.0），跑前已清 EPR_*。

## 实际命令

```
python scripts/train_skills.py --skills grasp --workers 11 --rounds 4 --episodes-per-round 48 --eval-episodes 20 --seed 0 --expert-gate 0.85 --out-dir logs/skills/run_v31_grasp_20270101
```

- 运行时长：约 9 分 55 秒（metrics time_s 合计 595.0 s + BC/eval 开销）
- worker：11；无中途重启；exit code 0；round 0 gate_pass=1
- selection 块 950000，决策块 970000 未触碰

## 逐 round 指标（metrics.csv，v31 新口径）

| round | policy_prob | collect placed | collect force | eval placed | eval force | crush | eval peakF mean | eval peakF p95 | collect peakF mean | collect peakF p95 | demo kept (ep/steps) | demo filtered | force filtered | transition_frac | time_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 0.9792 | 0.9792 | 0.1500 | 0.0000 | 0.100 | 1556.62 | 10231.12 | 5.49 | 9.43 | 47 / 7867 | 1 | 0 | 0.288 | 95.5 |
| 1 | 0.4 | 0.5208 | 0.0208 | 0.3000 | 0.1000 | 0.200 | 202.55 | 330.79 | 160.96 | 966.88 | 1 / 367 | 47 | 24 | 0.112 | 146.2 |
| 2 | 0.6 | 0.3333 | 0.0833 | **0.7000** | **0.6000** | 0.050 | 77.10 | 446.24 | 38.78 | 88.64 | 4 / 1355 | 44 | 12 | 0.162 | 147.6 |
| 3 | 0.8 | 0.1875 | 0.1042 | 0.5500 | 0.3500 | 0.150 | 199.88 | 643.17 | 141.79 | 137.40 | 5 / 1379 | 43 | 4 | 0.183 | 165.7 |

最佳 ckpt：**round 2**（force 0.60 / placed 0.70 / crush 0.05）。

training_record.md 实测列（已回填）：
- 演示条数：57 kept / 192 usable（过滤 135，其中 placed 但 >18N 40）
- 演示步数 / 过渡段占比：10968 步 / 0.186
- BC epochs / DAgger 轮次：80 / 4 轮
- placed 成功率（best round 2，selection 950000）：0.7000
- 力口径成功率：0.6000
- crush 率 / 峰值力 p95：0.0500 / 446.24 N（force 口径，pre-roll p95 0.00 N 单列）

## 产物清单（out-dir 原路径 + 已同步网盘）

out-dir：`E:\具身智能项目、\matrix_pharmacy\logs\skills\run_v31_grasp_20270101\`
同步落点：`N:\具身智能项目\03_matrix_pharmacy\logs\skills\run_v31_grasp_20270101\`

| 文件 | 大小（字节） |
|---|---|
| config.json | 985 |
| metrics.csv | 1122 |
| training_record.md | 912 |
| ckpt_skill_grasp.npz | 2210548（最终 round 3） |
| ckpt_skill_grasp_best.npz | 2210548（最佳 round 2） |

## 训练结论（供上游）

- grasp 策略训练效果差：best round 2 eval placed 0.70 / force 0.60
  （目标 0.95）；DAgger 后 collect force 从 0.979 掉到 0.02-0.10，
  演示保留数从 47 局骤降到 1-5 局/轮（policy 收集的局大多失败，
  BC 数据迅速枯竭）；eval peakF 口径下出现 1556.62/10231.12 N 的
  极端值（round 0），round 2/3 也有 77-200 N mean、446-643 N p95，
  远高于专家 9.83 N p95。疑似策略动作在接触阶段输出大幅值导致
  大力（crush 0.05-0.15），或 eval peak 统计仍混入非目标接触。
- 与专家 current 100 的 0.95/0.96 差距巨大：专家演示充足但
  BC/DAgger 未学到稳定抓取，需上游判断是超参/数据问题（如
  演示 57 局偏少、BC epochs 80、DAgger 比例 0.4/0.6/0.8 过高）
  还是动作/观测接口问题。

## 第 3 步 串联评估 smoke

- 命令：`python scripts/eval_chained.py --mode selector --ckpt-dir logs/skills/ckpt_merged_v31 --curriculum 1 --episodes 20 --seed-base 950000 --allow-selection-seeds --max-steps 9000 --out-dir logs/skills/chained_v31_smoke`
- ckpt_merged_v31：`ckpt_skill_lift_carry_best.npz`（run_v30_lift_place_20270101）、
  `ckpt_skill_place_best.npz`（同上）、`ckpt_skill_grasp_best.npz`
  （run_v31_grasp_20270101，round 2）。
- **首次运行报错（上游 bug，已最小修复）**：
  `ppo_numpy.py` 的 `PPOActorCritic.act` 在调用方不传 `critic_obs`
  时把 actor obs（254 维）直接喂给 critic（`critic_obs_dim=288`），
  `_norm_critic` 广播报错 `shapes (1,254) (288,)`。eval_chained →
  skill_selector.py:532 的 `agent.act(obs, deterministic=True, rng=...)`
  不传 critic_obs（评估只需要动作）。修复：`ppo_numpy.py` `act`
  增加 `has_critic = (co.shape[1] == self.critic_obs_dim)`，不匹配
  时 value 返回 0.0（训练路径 train_skills 传 critic_obs，行为不变；
  成功判定/专家行为零改动）。运行副本与 GitHub 快照已打补丁。
- 修复后 smoke 运行中（顺序 20 局，约 3 分钟/局）：已完成前 3 局——
  ep1 seed 950000 placed 1/4、placed_ok 0、force_ok 0、model_only 0、
  peakF 263.1 N、fallbacks 2、fail=force_over_18、steps 8999；
  ep2 seed 950001 placed 0/4、fail=incomplete、fallbacks 1；
  ep3 seed 950002 placed 0/4、fail=incomplete、fallbacks 1。
  完整结果待跑完后补入本文并同步 `chained_v31_smoke` 产物。
