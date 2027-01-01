# 41 v15 第 2 步 grasp 门槛 B 本地回传结果（2026-12-31）

`diagnose_skills.py --gate b --skills grasp --episodes 100 --workers 11 --out logs/skills/diagnose_v15_grasp_b100.json`

## 结果

| 指标 | 值 |
|---|---|
| placed 口径 | 0.820 |
| force 口径 | 0.640 |
| force_over_limit_rate | 0.36 |
| placed_but_force_fail | 18 |
| crush_rate | 0.00 |
| peakF_p95 | 64.24 N |
| peak_fmin/fmax 中位 | 2.81 / 4.67 N |
| fail_classes | force_over_18 18, timeout 18, None 64 |
| peak_step_hist | 11-50: 21, >50: 79 |
| peak_expert_phase_hist | close 63, descend 37 |
| crush_phase_hist | descend 36 |
| fail_expert_phase_hist | select 45, close 19, pregrasp 5, done 2, descend 1 |
| preroll_fail_rate | 0.0 |

## 判定

按 33 号放行规则：force 口径 0.64 < 0.85 → **停下修尖峰，不进第 3 步训练**。

- 相比 v10 的 0.96/0.77（100 局），placed 降到 0.82、force 降到 0.64，力超限率 36%；crush 仍为 0。
- 力尖峰主要发生在 close 63 / descend 37；失败相位以 select 45 为主（重复重试后超时 18 局），close 19。
- 与 v15 门槛 A（20/20，p95 6.52 N）反差大，问题只在随机化位置/姿态下出现：分指力定向偏移与 close 首触暂停在随机场景下没有收敛（36% 局峰值 >18N，18 局超时）。
- 回传文件：`logs/skills/diagnose_v15_grasp_b100.{json,log}`（已复制到网盘，logs 被 gitignore 未入库）。
