# 45 v16 第 2 步 grasp 门槛 B 本地回传结果（2026-12-31）

`diagnose_skills.py --gate b --skills grasp --episodes 100 --workers 11 --out logs/skills/diagnose_v16_grasp_b100.json`（默认组：directed_offset=true, first_contact_pause=false）

## 结果

| 指标 | v16 | v15（41 号） | v10（参考） |
|---|---|---|---|
| placed 口径 | 0.960 | 0.820 | 0.96 |
| force 口径 | 0.760 | 0.640 | 0.77 |
| force_over_limit_rate | 0.24 | 0.36 | — |
| placed_but_force_fail | 20 | 18 | — |
| crush_rate | 0.00 | 0.00 | 0 |
| peakF_p95 | 59.06 N | 64.24 N | — |
| peak_fmin/fmax 中位 | 3.02 / 4.78 N | 2.81 / 4.67 N | — |
| fail_classes | force_over_18 20, timeout 4, None 76 | force_over_18 18, timeout 18 | — |
| peak_step_hist | 11-50: 25, >50: 75 | 11-50: 21, >50: 79 | — |
| peak_expert_phase_hist | close 76, descend 24 | close 63, descend 37 | — |
| crush_phase_hist | descend 23, close 1 | descend 36 | — |
| fail_expert_phase_hist | select 25, close 20, pregrasp 3 | select 45, close 19, pregrasp 5 | — |
| preroll_fail_rate | 0.0 | 0.0 | — |

## 判定

按 33 号放行规则：force 0.76 < 0.85 → **停下回传，不进第 3 步训练**。

- v16 相比 v15 明显修复（placed 0.82→0.96、force 0.64→0.76、timeout 18→4、select churn 45→25），基本回到 v10 的 0.96/0.77 水平；crush 仍为 0。
- 剩余瓶颈仍是 24 局峰值 >18 N（其中 20 局 4/4 放置成功但力口径失败），峰值相位 close 76 / descend 24；crush_phase 集中在 descend 23；失败相位 select 25 / close 20。
- 缺口：43 号要求回传“护栏触发次数与 directed_off 幅值分布（验 8mm 限幅是否常态打满）”，`diagnose_skills.py` 的 JSON 汇总没有该字段（护栏日志只在 worker 内部 expert.log，不汇总），本次无法直接给出；如需可另做探针采集。
- 回传文件：`logs/skills/diagnose_v16_grasp_b100.{json,log}`（已复制到网盘，logs 被 gitignore 未入库）。
