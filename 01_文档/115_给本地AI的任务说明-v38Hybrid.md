# 115 给本地 AI 的任务说明 v38 Hybrid（2027-01-02）

背景与定版见 114 号。本轮目标：训出 grasp/lift 残差权重，
跑完 A–F 消融判定（+ G/H/R 额外归因组），给出 1/8 路线
锁定判定所需的全部读数。顺序不可跳：清开关 → 自检 →
训练 → selection 冒烟 → 冻结 → judgment 100 配对 → 分档
判定。所有命令在 `03_matrix_pharmacy/` 下、sim venv python。

消融定义（与 `hybrid_residual.ABLATION_MODES` 一致）：
判定组 A 纯专家（残差禁用，逐 bit 专家动作）/ B 训练残差
全开（grasp+lift，place 默认关）/ C 零残差（接线活着、
输出强制为零）/ D 未训练残差（同架构同 seed 随机初始化）/
E 固定残差（恒定半上限偏移）/ F 状态打乱残差（训练权重 +
固定特征置换）；额外归因组 G grasp-only / H lift-only /
R 随机残差（同界同速率），只报读数、不参与锁定判定。

**接口契约**：`scripts/train_hybrid_residual.py` 与
`scripts/eval_hybrid.py` 为 v38 入口，参数以本号为准且已与
实际 `--help` 对齐。若 `--help` 与本号不一致，停下把
`--help` 输出回传，不要自行改参数凑跑、不要改代码。

## 第 0 步 清 EPR_* 残留（必做）

```powershell
Get-ChildItem Env:EPR_* | ForEach-Object { Remove-Item "Env:$($_.Name)" }
Get-ChildItem Env:EPR_*   # 应无输出
git rev-parse --short HEAD   # 记录 commit，回传时报
```

之后只在指定步骤手设开关，跑完一组清一组。本轮所有命令
都不需要手设 EPR_*；各 summary 的 `epr_env` 应为空对象，
对不上停下重跑该组。

## 第 1 步 自检

```powershell
python scripts/test_v38.py
python scripts/test_hybrid_residual.py
python scripts/test_v37.py
python scripts/eval_hybrid.py --self-test
```

全过才继续（项数以实际输出为准，回传时报）。重点确认
test_v38 覆盖：2cm cap（lift_dz 已收紧）、place 残差默认
恒 0、hybrid 步为 expert-lead（专家动力学）、force guard
残差清零衰减、A 组逐 bit 等于纯专家、extended 开关
（current 放置与改前逐位一致）、orient 降级、identity 入包。
任一失败停下回传，不要改代码凑过。

## 第 2 步 训练残差权重

```powershell
python scripts/train_hybrid_residual.py --collect-episodes 60 --epochs 200 --seed 10000 --distribution mixed --curriculum 1 --max-steps 9000 --out-dir logs/hybrid/residual_v38
```

- 收集/训练种子 <100000（本命令 10000 段），**禁止**用
  950000/970000 块任何种子收集或选型。
- `--distribution mixed` 逐种子交替 extended/current
  （extended 起，占比 ≥50%）；弱点种子逐臂候选重跑与基线
  同种子同分布配对。注意收集量：每个弱点种子最多
  1 + 2×(12 候选 + 6 refine) ≈ 37 局重跑，60 种子是
  按此乘数定的量，不要自行加大 `--collect-episodes` 硬凑。
- 产物：`logs/hybrid/residual_v38/residual.npz`（权重）、
  `train_report.json`、`collect_summary.json`、`dataset.npz`。
- 回传训练 summary：收集种子数、extended 种子数、弱点
  种子数、有效标签数（samples / nonzero_labels）、专家
  力口径失败种子数、最终 train/val loss、权重文件路径与
  大小、`epr_env`。专家收集力口径成功率异常低（<50%）
  停下回传，不要加大 episodes 硬凑。

## 第 3 步 selection 冒烟（A–F + G/H/R 额外组，各 20 局，950000 块）

```powershell
python scripts/eval_hybrid.py --modes ABCDEFGHR --weights logs/hybrid/residual_v38/residual.npz --curriculum 1 --distribution current --episodes 20 --seed-base 950000 --allow-selection-seeds --max-steps 9000 --out-dir logs/hybrid/sel_v38_current
python scripts/eval_hybrid.py --modes ABCDEFGHR --weights logs/hybrid/residual_v38/residual.npz --curriculum 1 --distribution extended --episodes 20 --seed-base 950000 --allow-selection-seeds --max-steps 9000 --out-dir logs/hybrid/sel_v38_extended
```

一次调用内九组同种子集配对（950000–950019）；summary 落
各 out-dir 的 `ablation_summary.json`。selection 是冒烟/
归因，不是判定：脚本打印的 checks 只作参考，冻结门槛看
下面三条（读 verdict.stats）。任何一局 sim_unstable/崩溃：
记录 seed 与组别，继续其余组，不改代码。

**进入 judgment 的门槛（selection 读数）**，三条全满足才冻结：

1. B 组 extended 力口径 ≥ A 组（残差在专家弱点集不帮倒忙）；
2. B 组 current 力口径 ≥ A 组 −10pp（20 局即不低于 A−2 局；
   judgment 收紧到 −5pp）；
3. B 组任一分布 peak max < 500N（无灾难尖峰）。

不满足：**不要碰 970000**，停下回传 selection 全部读数议
归因（标签/特征/权限，看 G/H 哪侧有效、R 是否 ≈ B），
改完仍用 selection 块重冒烟。

## 第 4 步 冻结 + judgment 100 配对（970000 块，只跑一轮）

冻结清单（跑前逐项确认并回传）：权重文件、commit、
全部 EPR_* 为空、max_steps=9000、curriculum=1。
冻结后到 judgment 跑完，禁止改权重/阈值/开关/代码。

```powershell
python scripts/eval_hybrid.py --modes ABCDEF --weights logs/hybrid/residual_v38/residual.npz --curriculum 1 --distribution current --episodes 100 --seed-base 970000 --max-steps 9000 --out-dir logs/hybrid/jud_v38_current
python scripts/eval_hybrid.py --modes ABCDEF --weights logs/hybrid/residual_v38/residual.npz --curriculum 1 --distribution extended --episodes 100 --seed-base 970000 --max-steps 9000 --out-dir logs/hybrid/jud_v38_extended
```

六组同种子集配对（970000–970099），两分布各一轮。
judgment 结果出来后若再改任何东西，本轮判定作废，重判
用 970100 段并在回传中声明作废原因——不许在同一判定段
上调参重跑。G/H/R 不进 judgment（归因读数已在 selection）。

## 判定分档（1/8 锁定用）

主指标 force_success（4 盒全 placed 且峰值力 ≤18N），
B 组 judgment 读数，两分布分别判：

- **A 档（锁定 Hybrid）**：B 力口径 ≥50%（两分布均然），
  且参与证明成立（B 严格优于 max(C, D, E, F)，两分布
  均然），且 extended B>A、current B≥A−5pp（100 局即
  B 不低于 A−5 局）。脚本每分布打印 `JUDGMENT: PASS/FAIL`
  即此三条的编码。→ 1/8 锁定路线，残差权重进提交包，
  余下时间做资产适配与提交包打包。
- **B 档（有条件锁定）**：B 力口径 ≥50% 但参与增益不成立
  （extended B≤A，或 B 不优于 C/D/E/F 之一）。→ 模型参与
  证据不足，不许直接锁定；回传议：缩权限（只留 G/H 中
  有效的一侧）、补标签重训（selection 重冒烟 + 新 judgment
  段），或降级为纯专家保底并如实声明。
- **C 档（不锁定）**：B 力口径 <50%（任一分布），或 B 组
  出现 >500N 灾难尖峰，或 current B<A−5pp。→ Hybrid 修正版
  不成立，停下回传完整 summary 议保底方案，不要自行
  改 cap/阈值试错。

附带读数（每组每分布都要，均在 `ablation_summary.json`
的 verdict.stats / by_mode）：placed 率、placed boxes
均值与分布、peak mean/p95/max、>18N 局数、>500N 局数、
残差饱和占比（residual_saturation_frac_mean）、
guard_triggers_total 均值、相位超时 log 计数均值、
步数均值/最大值、paired B vs A win/loss/tie、`epr_env`。

红线：judgment 段不调参；训练不用判定种子；不改默认
开关试错；只发截图不算完成。

## 回传落点

`01_文档/116_v38Hybrid本地回传结果.md`，含：

- commit、自检四项结果（项数/全过与否）；
- 训练 summary（收集/extended/弱点/标签/loss/权重路径）；
- selection A–F + G/H/R × 两分布：力口径/placed/peak
  p95+max，及三条冻结门槛逐条结论；
- judgment A–F × 两分布：同上 + 附带读数全项 +
  每分布 JUDGMENT PASS/FAIL；
- A/B/C 档判定与依据，各 summary 的 `epr_env`（应全为空）；
- 崩溃/sim_unstable 的 seed 与组别；
- 若判定作废重判：作废原因与新种子段声明。
