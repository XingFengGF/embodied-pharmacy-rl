# 89 给本地 AI 的任务说明 开训 lift_carry/place（2027-01-01）

全流程验证裁决：lift_carry/place 已放行，现在开训，
不等 88 号 grasp 判定。grasp 等 88 号放行判定通过后
按本文末尾命令单独开。orient 已降级（方案 2），不训。
技能级只有 BC/DAgger，没有 PPO，不要汇报成三者接通。

所有命令在 `03_matrix_pharmacy/` 下、用 sim venv python
执行。

## 第 0 步 清 EPR_* 残留（必做）

历轮消融可能在 shell 里残留 EPR_* 环境变量，会静默
污染训练且不记录。开训前在当前 shell 清掉：

```powershell
Get-ChildItem Env:EPR_* | ForEach-Object { Remove-Item "Env:$($_.Name)" }
Get-ChildItem Env:EPR_*   # 应无输出
```

（bash: `unset $(compgen -e EPR_)`，再 `env | grep EPR_`
应无输出。）之后不要手设任何 EPR_*，默认配置即 v30
全开。

## 第 1 步 lift_carry/place 开训

显式 `--skills`（不要用默认，默认含 grasp 会被
expert gate 拦下或混训）、新 out-dir（不要复用旧
run 目录，权重/指标会串）：

```powershell
python scripts/train_skills.py --skills lift_carry,place --workers 11 --rounds 4 --episodes-per-round 48 --eval-episodes 20 --seed 0 --out-dir logs/skills/run_v30_lift_place_20270101
```

- `--eval-seed-base` 不要改：默认 selection 块 950000；
  决策块 970000（2027-01-08）必须保持未触碰。
- `--expert-gate` 不要改：默认 0.90，lift_carry/place
  门槛已过；round 0 若被 gate 拦下，停下回传
  collect_success，不要用 `--no-expert-gate` 绕过。
- worker 进程死亡/长时间无输出：停下回传最后日志，
  不要无限等（主进程无 resume）。

## 回传清单

结果写 `01_文档/91_lift_place开训本地回传结果.md`，
原始产物留 out-dir 原路径，一起同步回上游：

- out-dir 下 `config.json`、`metrics.csv`、
  `training_record.md`、每技能 `ckpt_skill_<name>_best.npz`
  与最终 ckpt 的文件名清单（权重本体同步网盘）。
- 每技能逐 round：collect_success（placed/force 双口径）、
  演示过滤后条数（peak≤18N）、eval placed/force 成功率、
  crush 率、peak p95。
- 实际命令、运行时长、worker 数、是否中途重启。
- 只发截图不算回传完成。

## grasp（88 号放行后才跑）

88 号判定带条件/无条件放行后，单独一条线、单独
out-dir，`--expert-gate 0.85` 是人工判定后的降门
（代码未编码带条件放行，不要改默认 0.90、不要用
`--no-expert-gate`）：

```powershell
python scripts/train_skills.py --skills grasp --workers 11 --rounds 4 --episodes-per-round 48 --eval-episodes 20 --seed 0 --expert-gate 0.85 --out-dir logs/skills/run_v30_grasp_20270101
```

回传同上，落点 `01_文档/92_grasp开训本地回传结果.md`。
88 号未放行则本节不执行。
