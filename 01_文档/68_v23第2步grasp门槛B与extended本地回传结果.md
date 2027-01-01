# 68 v23 第 2 步 grasp 门槛 B（current 100 局）与 extended 50 局本地回传结果（2026-12-31）

## 1. current 档 100 局（`logs/skills/diagnose_v23_grasp_b100.json`）

| 指标 | v23 | v22（64 号，20 局） | v16（45 号） |
|---|---|---|---|
| placed 口径 | **0.840** | 0.800 | 0.960 |
| force 口径 | **0.840** | 0.750 | 0.760 |
| force_over_limit_rate | **0.04** | 0.25 | 0.24 |
| placed_but_force_fail | 0 | 1 | 20 |
| crush_rate | 0.00 | 0.00 | 0.00 |
| peakF_p95 | **9.91 N** | 24.70 N | 59.06 N |
| peak_fmin/fmax 中位 | 2.91 / 4.66 N | 3.08 / 4.88 N | 2.87 / 4.53 N |
| fail_classes | **timeout 16**, None 84 | force_over 1, timeout 4 | force_over 20, timeout 4 |
| peak_expert_phase_hist | close 74, descend 13, select 13 | close 15, descend 5 | close 76, descend 24 |
| crush_phase_hist | close 2, descend 2 | descend 5 | descend 23, close 1 |
| fail_expert_phase_hist | **descend 12, pregrasp 10, select 7, close 3** | done 4, pregrasp 3, descend 2, close 1 | select 25, close 20, pregrasp 3 |
| guard_trigger_count | mean 0.61 / max 8 / total 61 | 1.65 / 12 / 33 | 0.26 / 2 / 26 |
| directed_off_mm | count 33 / mean 4.44 / max 5.69 / full8 0 | mean 5.0 / max 5.4 | mean 7.13 / full8 0.154 |
| close_reason_hist | free 2495, contact 4442, corner 76, df_freeze 109, predict 859 | — | — |
| close_intervention_steps | mean 54.86 / max 296 / total 5486 | 55.4 | 10.92 |
| close_steps | mean 79.81 / max 322 | 76.15 | 34.69 |
| adm_events | mean 2.03 / max 45 / total 203 | 3.25 / 24 / 65 | — |
| spike_event_count | **4** | 13 | — |

判定：按 33 号规则 force 0.84 < 0.85 → **停下回传，不进训练**（差 1 局）。

要点：
- v23 把力尖峰基本解决：force_over 率 24%→4%，p95 59.1→9.9 N，placed_but_force_fail 0，crush 0，尖峰事件 13→4。
- 现在瓶颈变成 **timeout 16/100**（v16 仅 4/100）：force 口径与 placed 口径都是 0.84（失败全是 timeout，没有 force 失败），失败相位 descend 12 / pregrasp 10 / select 7 / close 3。疑似 v20–v23 叠加的降速/分段/软化/走廊抬升让单次 descend 步数明显变长，680 步 grasp 时域内重试轮次不够 → 超时。
- 其余指标正常：guard 0.61、directed_off 均值 4.44 mm（限幅内）、close 曲线介入 54.86 步/局。

## 2. extended 档 50 局（`logs/skills/diagnose_v23_grasp_ext50.json`）

| 指标 | extended | current | 差值 |
|---|---|---|---|
| placed 口径 | 0.660 | 0.840 | **−0.18** |
| force 口径 | 0.640 | 0.840 | **−0.20** |
| force_over_limit_rate | 0.02 | 0.04 | — |
| crush_rate | 0.00 | 0.00 | — |
| peakF_p95 | 10.34 N | 9.91 N | +0.43 N |
| fail_classes | timeout 17, force_over_18 1, None 32 | timeout 16 | — |
| peak_expert_phase_hist | close 28, descend 11, select 11 | — | — |
| fail_expert_phase_hist | **pregrasp 14, descend 11, close 6, select 5** | — | — |
| guard_trigger_count | mean 1.12 / max 8 / total 56 | 0.61 | — |
| directed_off_mm | count 24 / mean 4.4 / max 5.42 / full8 0 | 4.44 | — |
| close_reason_hist | free 920, contact 1682, corner 21, df_freeze 33, predict 1552 | — | — |
| adm_events | mean 2.7 / max 21 / total 135 | 2.03 | — |
| spike_event_count | 1 | 4 | — |

- extended 退化：placed −18 pp、force −20 pp，**超过 47/63 号“force 跌 >15 个百分点”红线**，按规则回传不进训练；失败同样几乎全是 timeout（17/50 = 34%，失败相位 pregrasp 14 / descend 11），力尖峰不是主因（force_over 1/50、p95 10.3 N）。

## 结论与建议

- 力控目标基本达成（current force_over 4%、p95 9.9 N、crush 0、尖峰 4）；但 force/placed 被 timeout 拖到 0.84，卡在 0.85 线下 1 局；extended 因 timeout 34% 退化 20 pp 超红线。
- 下一步杠杆应是 **grasp 时域/重试预算与接近耗时**：例如放宽 grasp 时域（680 步）或减少 descend 分段/软化带来的步数膨胀、重试周期预算，而不是继续调力控阈值；extended 的 pregrasp 失败（14/50）也提示对齐容差/感知抖动在更大 yaw/tilt/位置扰动下导致 stage1 久等。

回传文件：`logs/skills/diagnose_v23_grasp_{b100,ext50}.{json,log}`（已复制到网盘，logs 被 gitignore 未入库）。
