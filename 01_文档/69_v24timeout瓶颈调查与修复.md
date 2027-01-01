# 69 v24 timeout 瓶颈调查 + 修复（2027-01-01）

## 68 号回传判读

力尖峰基本解决：force_over 24%→4%、p95 59→9.9N、
placed_but_force_fail 0、crush 0、尖峰事件 13→4。瓶颈
变成 timeout：current 16/100（v16 只有 4/100），extended
17/50（34%），退化 20 个百分点超 15pp 红线；extended
失败相位 pregrasp 14 / descend 11 / close 6 / select 5；
失败全部是 timeout，没有一局力失败，force 与 placed
同为 0.84。下一步不调力控阈值，调时间预算。

## 调查（时间预算，先调查后实施）

servo 步长 = min(err×ACT_POS/pos_step, ACT_POS, cap)，
ACT_POS=15mm。逐段解析估算（纯函数
`stage1_steps_estimate` 可复算）：

| 段 | 距离 | v23 参数 | 步数 | 备注 |
|---|---|---|---|---|
| pregrasp | 观察位→pregrasp | 增益 1、15mm/步 | ~20-40 | peer 同行等待另计，无上限 |
| stage0 升 z | 13mm | cap 1.5、ps 0.040 | ~9 | 簇 A 区，保持慢 |
| stage1 平移 | 90mm | cap 1.5、ps 0.040 | **~58** | v22 cap 3 时 ~29 |
| stage2 下降 | 68mm | 分段 cap + 软增益 | ~48 | 末 10mm 增益受限，危险区保持 |
| close | — | predict 限速 | 均值 ~76 | 力安全相关，不动 |

1. **stage1 是最大浪费**。1.5mm/step cap 是簇 A 保险，
   针对 stage0 升 z 时指底 top+18mm 名义净空被倾斜/下沉
   吃掉的刮擦；stage1 在 hover top+60mm 平移，指底约
   top+55mm，离倾斜抬边邻盒（约 +5mm）40mm 以上，
   慢 cap 不买任何安全，每次尝试白吃约 39 步，重试
   轮次直接少一轮。
2. **时域镜像漂移（硬伤）**。descend 超时 v20 起是 240
   （`descend_ctrl.descend_timeout`），但 skill_cfg
   `EXPERT_PHASE_TIMEOUTS['descend']` 一直是 140——合成
   镜像检查解析 `t_phase > N` 字面量，descend 的界是
   函数调用，漂移不可见。grasp 时域 680 < 干净路径
   超时和 140+240+380=760，慢但有效的尝试加一轮重试
   按构造装不下。这正是 v7 立的规矩（时域短于超时和
   = 门槛量的是时域不是能力）被自己违反。
3. **对齐容差 3mm 尾巴**。stage1 末段增益衰减 +
   感知刷新（每 8 步 grasp_pos 跳变）下 xy_err 在
   3mm 附近久等；指垫对 25mm 盒的跨骑余量 >30mm，
   定向偏移本身就把捏取线移 up to 8mm，5mm 指令
   偏移仍在跨骑内。
4. **pregrasp 失败 14/50** 主要是时域在 pregrasp 相位
   耗尽：peer 同行锁等待（另一臂 extended 更慢）+
   重试轮次把时域吃到 pregrasp 就没了。行锁本身是
   碰撞安全，不放宽；靠时域修正 + stage1 提速把
   预算还回来。
5. close 失败 6 是时域在 close 中途耗尽（重试后），
   不是 close 本身失败；close 限速与力安全绑定，不动。

## 修复组合（独立消融，默认全开）

| 件 | 开关 | 内容 |
|---|---|---|
| stage1 快速平移 | `EPR_DESCEND_V24_STAGE1` | stage1 cap 1.5→4.5mm/步、pos_step 0.040→0.020；仅 v23 走廊抬升开时生效（hover top+60 才有净空），stage0 保持慢 |
| 对齐容差 | `EPR_DESCEND_V24_ALIGN` | xy 对齐容差 3→5mm |
| 时域镜像修正 | `EPR_HORIZON_V23=1` 回退 | descend 镜像 140→240；grasp 时域 680→780，orient 1880→2080，串联单盒最坏 1660、4 盒 6640 < 9000 比赛预算 |

stage1 解析步数 58→19，每次尝试省约 39 步；时域 +100。
两者叠加约多一轮重试预算。selector fallback 与提交包
vendored 副本（skill_cfg/skill_selector）已同步。

## 门槛 A 不回归论证

stage1 提速只在 hover 高度、指底净空 40mm+ 时发生，
不接触任何物体；对齐 5mm 在指垫跨骑余量内；时域变长
只让慢局有机会完成，不改变干净路径动作。风险：stage1
快速平移的实际 TCP 滞后/摆动（PD 跟踪）若远超指令
步长估算，可能在 hover 高度摆动刮擦——净空 40mm 是
缓冲，70 号小样本看尖峰事件是否回升；对齐 5mm +
rel_yaw 角部接触叠加看 force 是否回落。

## 风险（待 70 号验证）

- 全部合成自检 + 解析估算，未跑仿真；timeout 16→?
  不保证过 0.85 放行线（需 timeout 至少降 1-2 局且
  force 不回落；extended 退化需回到 15pp 内）。
- 时域 780 让演示更长，BC 训练时域/时间特征分布随之
  变（time_feature 分母），训练侧无代码改动但旧权重
  时间特征口径变化——当前无可用 grasp 权重，无实际
  影响，记录在案。
