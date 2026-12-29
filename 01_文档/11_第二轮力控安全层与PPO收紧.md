# 11 第二轮：力控安全层 + PPO 收紧（基于 T-22 结果）

> 基线：`d680e51`，run_20261228_144044。T-22 结论：抓取已起来（held-out 76%），
> 卡在 crush 35%（峰值力均值 276 N，专家约 11 N）、抓到抬不起 39%；
> PPO 33/60 次回滚、`kl_ref` 漂到 1.41，best 由 3 局小样本选出。

## 改了什么

1. **力控安全层**（`anti_collapse_cfg.force_shield_action` + `clutter_env` 执行前拦截，默认开）：
   - 指力 > 1.2×`F_safe`：夹爪禁止继续闭合（命令封顶在当前闭合量附近），位置增量减半；
   - 指力 > 0.8×`F_crush`：夹爪每步微开 0.05，该臂位置/旋转增量冻结；
   - 专家峰值力约 11 N，正常不触发；`info` 新增 `shield_level/shield_triggers/shield_crush_triggers` 计数；
   - 训练与评估均可用 `--no-force-shield` 关闭做消融，**报告时必须注明带/不带安全层**。
2. **超力惩罚改对数尺度**：`0.2·log1p((f−F_safe)/F_safe)`，封顶 1.0/步。
   20 N 罚 0.139/步，276 N 罚 0.664/步（旧版两者都罚 0.2，学不到区别）。
3. **PPO 收紧**：`lr` 1.5e-4 → 4e-5，`kl_ref` β 0.1 → 0.5。
4. **20 局固定种子选模**：PPO eval 默认每 5 次更新跑 20 局，种子固定 70000+（与 DAgger 选模同口径），
   不再用 3 局选 best。

自检：`python 03_matrix_pharmacy\scripts\test_anti_collapse.py` 应输出
`ALL ANTI-COLLAPSE CHECKS PASSED (47 checks)`。

## 运行顺序（先便宜后贵）

### 第 0 步：不重训，先验证安全层（约 1 小时内）

用现有权重各跑 held-out 100 局（感知开，c0，400 步），安全层开/关对照：

- `ckpt_dagger_5.npz`（DAgger 最佳，之前没跑过 held-out）
- `ckpt_ppo_best.npz`
- 专家策略（确认安全层不伤专家，应仍接近 100/100）

看 crush 率、峰值力、抬起率是否如预期变化。这一步决定下一轮从哪个权重起步。

### 第 1 步：从最佳权重 resume 只跑 PPO（省 BC/DAgger 的约 2.5 小时）

```powershell
& '<SIM_PY>' 03_matrix_pharmacy\scripts\train_clutter_rl.py `
  --resume <最佳权重路径> --updates 60 --workers 5
```

默认即新参数（lr 4e-5、β 0.5、20 局固定种子 eval、安全层开）。

### 第 2 步（可选）：全量重训

若第 0/1 步显示安全层下 DAgger 数据分布明显不同，再跑默认全量训练
（BC 100 + DAgger 8×12 + PPO 60，约 5 小时量级，eval 变 20 局会再增加一些）。

## 回传清单

1. 第 0 步三组对照的 `eval.csv` + `eval_summary.json`（注明安全层开/关、权重名）；
2. 训练目录 `config.json`、`metrics.csv`、完整日志；
3. PPO 的 rollback 次数、`kl_ref` 起止值、eval 抓取/抬起/放置曲线；
4. held-out 100 局逐局结果（感知开；感知关可选）与失败分类；
5. 安全层触发统计（日志/info 里的 shield_triggers，如有汇总）；
6. 报错时完整 traceback + 前 50 行日志 + 完整命令。

## 附：综合包（第三轮，一次尽量解决多个问题）

在上面第二轮基础上，默认参数再叠加（目标是直接训出可用模型，减少来回轮次）：

- **动作限速**：夹爪命令每步最多变化 0.1（命令分数），位置增量动作每步最多变化 0.6，
  防止夹爪一帧砸闭；与安全层同属控制器层，`--no-force-shield` 一并关闭。
- **奖励**：抬升里程碑 5→8；全部放置成功额外 +20。
- **BC**：权重改位置 3 / 旋转 1 / 夹爪 2（夹爪权重 4 鼓励饱和闭爪）；训练时加
  σ=0.02 的归一化观测噪声，抗感知抖动；BC 150 局、120 epochs。
- **DAgger**：10 轮×16 局，噪声 0.02；PPO 门槛改看最佳抓取率（旧版看最后一轮，会误杀）。
- **容量与规模**：hidden 128→256（新 checkpoint 评估需 `--hidden 256`，旧权重用 128）；
  max_steps 400→600（专家约 201 步，策略之前在 400 步超时）；PPO 80 次更新×16 局，
  gamma 0.995。
- **全程最佳权重**：新增 `ckpt_best_overall.npz`，在 BC/DAgger 与 PPO 之间按同一组
  固定种子取最好者交付，不再出现 PPO best 比 DAgger best 差还被选中的情况；
  PPO 连续 3 次 eval 无改善则早停并恢复全程最佳。

代价：默认全量训练预计约 7–9 小时（T-22 是 5.2 小时）。赶时间可先跑第 0 步对照，
再 `--resume` 只跑 PPO；但 hidden 改 256 后旧权重不能 resume 进新网络，
resume 需加 `--hidden 128`。

验收口径（c0，held-out 100 局，感知开，带安全层）：成功率 ≥30%、crush ≤5%、
峰值力均值 ≤30 N。达不到时看失败分类决定下一轮，不再盲目加训练量。
