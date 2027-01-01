# 52 v18 第 2 步 grasp 门槛 B（current 100 局）与 extended 50 局本地回传结果（2026-12-31）

## 1. current 档 100 局（`logs/skills/diagnose_v18_grasp_b100.json`）

| 指标 | v18 current | v16（45 号） |
|---|---|---|
| placed 口径 | 0.960 | 0.960 |
| force 口径 | 0.760 | 0.760 |
| force_over_limit_rate | 0.24 | 0.24 |
| placed_but_force_fail | 20 | 20 |
| crush_rate | 0.00 | 0.00 |
| peakF_p95 | 59.06 N | 59.06 N |
| peak_fmin/fmax 中位 | 2.87 / 4.53 N | 3.02 / 4.78 N |
| fail_classes | force_over_18 20, timeout 4, None 76 | force_over_18 20, timeout 4, None 76 |
| peak_expert_phase_hist | close 76, descend 24 | close 76, descend 24 |
| crush_phase_hist | descend 23, close 1 | descend 23, close 1 |
| fail_expert_phase_hist | select 25, close 20, pregrasp 3 | select 25, close 20, pregrasp 3 |
| guard_trigger_count | mean 0.26 / max 2 / total 26 | — |
| directed_off_mm | count 26 / mean 7.13 / max 8.0 / full_8mm_frac 0.154 | — |
| close_reason_hist | free 2377, contact 1037, corner 49, over_safe 0, df_freeze 6 | — |
| close_intervention_steps | mean 10.92 / max 284 / total 1092 | — |
| close_steps | mean 34.69 / max 365 / total 3469 | — |
| close_corner_freezes_mean | 0.48 | — |
| close_df_freezes_mean | 0.06 | — |

判定：按 33/47 号规则 force 0.76 < 0.85 → **停下回传，不进训练**。

要点：
- v18 的 close 曲线在跑（介入均值 10.92 步、corner 49 步、df_freeze 6 步、cmd_hash 逐局已验证），但 100 局汇总与 v16 完全一致（0.96/0.76、p95 59.06、失败分布相同），close 尖峰（峰值相位 close 76）没有被消除；`directed_off` 8mm 打满比例仅 0.154，说明 v16 的 8mm 限幅已不是常态饱和。
- `over_safe` 计数仍为 0（v18 已统计但本批未命中）。

## 2. extended 档 50 局（`logs/skills/diagnose_v18_grasp_ext50.json`，泛化探针）

| 指标 | extended | current（100 局） | 差值 |
|---|---|---|---|
| placed 口径 | 0.880 | 0.960 | −0.08 |
| force 口径 | 0.640 | 0.760 | −0.12 |
| peakF_p95 | 65.29 N | 59.06 N | +6.23 N |
| fail_classes | force_over_18 12, timeout 6, None 32 | force_over_18 20, timeout 4 | — |
| 峰值相位 | close 32, descend 18 | close 76, descend 24 | — |
| guard_trigger_count | mean 0.48 / max 2 / total 24 | mean 0.26 | — |
| directed_off_mm | count 22 / mean 7.26 / max 8.0 / full_8mm_frac 0.273 | 0.154 | — |
| close_reason_hist | free 1780, contact 1266, corner 165, over_safe 0, df_freeze 4 | — | — |
| close_intervention_steps | mean 28.7 / max 254 / total 1435 | 10.92 | — |
| close_corner_freezes_mean | 3.30 | 0.48 | — |

- extended 退化：placed −8 pp、force −12 pp（未超过 47 号“force 跌 >15 个百分点”的大幅退化线），peakF_p95 +6.2 N；crush 仍 0；corner 介入明显增多（165 步 / mean 3.3），但力口径仍降到 0.64。
- 回传文件：`logs/skills/diagnose_v18_grasp_{b100,ext50}.{json,log}`（已复制到网盘，logs 被 gitignore 未入库）。
