# 95 给本地 AI 的任务说明 grasp 开训（2027-01-01）

决策（治宇 2027-01-01）：先开训 grasp，extended 修复
并行。依据：current 100 局 force 0.950 / placed 0.960，
已达无条件放行线（≥0.90）；extended 0.740、退化 21pp
超 15pp 红线、timeout 11/50，修复走 97/98 号，不再
阻塞训练。94 号回传落点原定 95 号，顺延为 96 号，
本文为 grasp 开训说明。

所有命令在 `03_matrix_pharmacy/` 下、sim venv python。
若已按 94 号第 2 步开训，不要重复启动、不要换 out-dir，
在回传里写明实际命令即可；未开训按本文跑。

## 第 0 步 清 EPR_* 残留（必做）

```powershell
Get-ChildItem Env:EPR_* | ForEach-Object { Remove-Item "Env:$($_.Name)" }
Get-ChildItem Env:EPR_*   # 应无输出
```

（bash: `unset $(compgen -e EPR_)`。）之后不手设任何
EPR_*，默认配置即全开。

## 第 1 步 grasp 开训

显式 `--skills grasp`、独立新 out-dir（不复用
lift/place 目录，权重/指标会串）：

```powershell
python scripts/train_skills.py --skills grasp --workers 11 --rounds 4 --episodes-per-round 48 --eval-episodes 20 --seed 0 --expert-gate 0.85 --out-dir logs/skills/run_v32_grasp_20270101
```

- `--expert-gate 0.85` 是人工判定后的降门（current
  0.950 实际已过 0.90 无条件线；代码未编码带条件
  放行）。不要改默认、不要用 `--no-expert-gate`。
  round 0 若被 gate 拦下，停下回传 collect_success。
- `--eval-seed-base` 不改：默认 selection 块 950000；
  决策块 970000（2027-01-08）保持未触碰。
- 演示只采 current tier（已知，93 号记录在案）；
  extended 泛化靠串联评估暴露，不在本步改 tier。
- worker 死亡/长时间无输出：停下回传最后日志，
  不要无限等（主进程无 resume）。
- 技能级只有 BC/DAgger，没有 PPO，不要汇报成三者接通。

## 第 2 步 串联评估 smoke（grasp ckpt 出来后）

三技能 best ckpt 合并同一目录（lift/place 来自
run_v30_lift_place_20270101，grasp 来自第 1 步 out-dir；
若 grasp 实际 out-dir 不同，替换路径并在回传注明），
selection 种子，决策块 970000 不碰：

```powershell
mkdir logs/skills/ckpt_merged_v32
Copy-Item logs/skills/run_v30_lift_place_20270101/ckpt_skill_lift_carry_best.npz,logs/skills/run_v30_lift_place_20270101/ckpt_skill_place_best.npz,logs/skills/run_v32_grasp_20270101/ckpt_skill_grasp_best.npz logs/skills/ckpt_merged_v32/
python scripts/eval_chained.py --mode selector --ckpt-dir logs/skills/ckpt_merged_v32 --curriculum 1 --episodes 20 --seed-base 950000 --allow-selection-seeds --max-steps 9000 --out-dir logs/skills/chained_v32_smoke
```

smoke 结果不作 2027-01-08 决策依据，只验证管线接通。

## 回传清单（落点 96 号）

结果写 `01_文档/96_grasp开训与串联smoke本地回传结果.md`，
原始产物留原路径一起同步上游，只发截图不算完成：

- grasp 逐 round：collect placed/force 双口径、
  demo_kept/filtered/force_filtered 条数、eval
  placed/force、crush 率、collect/eval peak p95
  （v31 新口径）、training_record.md 实测列。
- ckpt 清单：`ckpt_skill_grasp_best.npz` 与最终 ckpt
  文件名（权重本体同步网盘）、实际命令、运行时长、
  worker 数、是否中途重启、gate round 0 结果。
- 串联 smoke：placed/force 双口径、model_only 口径、
  boxes 完成分布、步数分布、fallback 触发次数、
  ckpt_files 实际加载清单。
- current/extended 复测数字若已跑（94 号第 1 步）
  一并写入，不要另开编号。
