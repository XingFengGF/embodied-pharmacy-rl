# 91 lift_carry/place 开训本地回传结果（v30，2027-01-01）

接 89 号。全流程裁决 lift_carry/place 已放行，按 89 号命令在
运行副本 `E:\具身智能项目、\matrix_pharmacy` 下开训（不等 88 号
grasp 判定；grasp 判定见 90 号：第 1 步 timeout 3/20 未过，未开训）。
技能级只有 BC/DAgger，没有 PPO。

## 实际命令与环境

```
# 先清 EPR_*（已执行，清后为空）
Get-ChildItem Env:EPR_* | ForEach-Object { Remove-Item "Env:$($_.Name)" }
python scripts/train_skills.py --skills lift_carry,place --workers 11 --rounds 4 --episodes-per-round 48 --eval-episodes 20 --seed 0 --out-dir logs/skills/run_v30_lift_place_20270101
```

- 解释器：开发 sim venv `D:\matrix sim\motrixsim\.venv\Scripts\python.exe`（Python 3.13 / MotrixSim 1.0.0）
- 运行时长：约 17 分 11 秒（13:08:43 → 13:25:54；metrics 各轮 time_s 合计 912 s）
- worker 数：11（allocation：lift_carry 6 / place 5）
- 中途重启：无；worker 无死亡；exit code 0
- 配置：`eval_seed_base=950000`（selection 块）、决策块 970000 未触碰；
  `expert_gate=0.90` 未改；`no_force_shield=false`、`no_hard_clamp=false`；
  `bc_epochs=80`、`hidden=256`、`perception=false`；round 0 gate_pass=1。

## 每技能逐 round 指标（metrics.csv）

### lift_carry（max_steps 580，target 0.95）

| round | policy_prob | collect placed | collect force | eval placed | eval force | crush | eval peakF mean | eval peakF p95 | preroll_fail | placed_count_mean | time_s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 0.9348 | 0.9130 | 0.2105 | 0.2105 | 0.000 | 146.97 | 644.24 | 0.042 | 1.042 | 233.5 |
| 1 | 0.4 | 0.5870 | 0.5435 | 0.8000 | 0.8000 | 0.000 | 160.17 | 1143.15 | 0.042 | 1.042 | 207.1 |
| 2 | 0.6 | 0.5778 | 0.5778 | **1.0000** | **1.0000** | 0.000 | 13.28 | 14.56 | 0.062 | 1.083 | 232.3 |
| 3 | 0.8 | 0.5000 | 0.4783 | 0.7500 | 0.7000 | 0.000 | 17.04 | 28.30 | 0.042 | 1.000 | 239.3 |

最佳：**round 2**（eval placed 1.000 / force 1.000，crush 0，peak p95 14.56 N）。

### place（max_steps 300，target 0.95）

| round | policy_prob | collect placed | collect force | eval placed | eval force | crush | eval peakF mean | eval peakF p95 | preroll_fail | placed_count_mean | time_s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 1.0000 | 1.0000 | 0.8421 | 0.6842 | 0.100 | 21.29 | 43.80 | 0.062 | 2.062 | 233.5 |
| 1 | 0.4 | 0.9500 | 0.7500 | 0.9500 | 0.7500 | 0.050 | 21.41 | 50.50 | 0.167 | 1.896 | 207.1 |
| 2 | 0.6 | 0.7391 | 0.6522 | 0.8333 | 0.7778 | 0.150 | 24.75 | 99.54 | 0.042 | 1.750 | 232.3 |
| 3 | 0.8 | 0.6957 | 0.5000 | **1.0000** | **0.8947** | 0.000 | 59.04 | 130.11 | 0.042 | 1.729 | 239.3 |

最佳：**round 3**（eval placed 1.000 / force 0.8947，crush 0，peak p95 130.11 N）。

说明：`演示过滤后条数（peak≤18N）` 在当前 train_skills 日志与
metrics.csv 中未输出（无该字段/打印），本次无法回传该项；
如需可让上游在 train_skills 补打印后重跑或从统计中导出。
collect_success 双口径（placed/force）见上表 collect placed/force 列。

## 产物文件清单（out-dir 原路径 + 已同步网盘）

out-dir：`E:\具身智能项目、\matrix_pharmacy\logs\skills\run_v30_lift_place_20270101\`
同步落点：`N:\具身智能项目\03_matrix_pharmacy\logs\skills\run_v30_lift_place_20270101\`

| 文件 | 大小（字节） | 说明 |
|---|---|---|
| config.json | 1412 | 实际参数、allocation、seed 块、skill specs |
| metrics.csv | 1292 | 8 行（2 技能 × 4 round）逐 round 指标 |
| training_record.md | 1381 | 模板（实测列 TODO，未自动填） |
| ckpt_skill_lift_carry.npz | 2210548 | 最终 ckpt（round 3） |
| ckpt_skill_lift_carry_best.npz | 2210548 | 最佳 ckpt（round 2，force 1.000） |
| ckpt_skill_place.npz | 2210548 | 最终 ckpt（round 3） |
| ckpt_skill_place_best.npz | 2210548 | 最佳 ckpt（round 3，force 0.8947） |

另：训练 stdout 日志 `logs/skills/run_v30_lift_place_20270101.log`
一并同步。

## 供上游参考的异常

- lift_carry round 0/1 collect peakF mean 147.0/160.2 N、p95
  644.2/1143.2 N（round 1 eval p95 1143.2 N），而 crush 率
  为 0、placed 0.93/0.59；round 2 起回落到 mean 13-17 N、
  p95 14.6-28.3 N。疑似 collect 阶段存在离群大力（未触发
  crush 判据）或统计被个别局拉高，建议上游核对 lift_carry
  collect 力尖峰（grasp 侧 18N 口径是逐局 peak，lift_carry
  eval 的 peakF 统计口径是否同口径需确认）。
- place round 3 最佳 ckpt 的 eval peak p95 130.11 N（mean
  59.04），force 0.8947 距 target 0.95 尚差 1 局；后续若
  需开训 grasp 或继续迭代可参考。
- training_record.md 为模板，实测列 TODO，未自动填写；本回传
  以 metrics.csv 为准。

## grasp（88 号判定）

90 号：v30 第 1 步默认 extended 20 局 placed/force 0.85/0.85、
尖峰 0，但 timeout 3/20 未满足 ≤2/20 → 未放行，未执行 89 号
grasp 训练命令（`run_v30_grasp_20270101` 未创建）。
