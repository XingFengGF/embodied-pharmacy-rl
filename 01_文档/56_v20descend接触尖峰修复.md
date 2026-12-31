# 56 v20 descend 接触尖峰修复（2026-12-31）

## 归因修正（55 号回传）

11 个尖峰事件**全部在 descend 相位，无一在 close**：单步
0→57.45N、cmd=0（夹爪未闭合）、rel_yaw 仅 −2.3°。超限尖峰
来自机械臂下压时手指压在盒顶/刚体接触上的一步跳变；
peak_phase_hist 里 close 76 的"峰值"只是正常捏取 ~4-6N。
v17-v19 close 侧改动（predict/contact/corner/df/thresh）对这些
尖峰结构上无效，保留不回退（不伤正常捏取），但不是解。
v19 descend 末段限速（增益 0.22、~3.3mm/步）仍一步跳 50N+。

## 修复组合（三件独立消融，默认全开）

| 件 | 开关 | 内容 |
|---|---|---|
| 接近速度降量级 | `EPR_DESCEND_V20_SPEED` | `_servo` 新增 `pos_cap` 硬限 TCP 步长：stage0 transit 3mm/步；stage2 分段 >40mm 7.5、25-40mm 3、10-25mm 1、最后 10mm **0.4mm/步**（比 v19 低一个量级，一步穿透深度与力跳变近似成比例缩小）。descend 超时 140→240 步 |
| 接触即停 | `EPR_DESCEND_V20_CONTACT` | descend 中 fmax>1.5N 立即停/退回 select 重试，不等 v13 护栏 3 步持续 >6/12N；复用既有定向偏移重试（接触侧分指力判定）联动。防同局重复尖峰（55 号同局 4 事件） |
| 抓取高度下限 | `EPR_DESCEND_V20_HEIGHT` | grasp z 不低于 top 派生捏取高 −3mm（top_z−half_h+z_off−0.003），抬升上限 +8mm 保捏取在侧面；仅 up_z≥0.30 的 box，侧放沿用 +6mm 规则。中心估计偏低时不再把手指多压进盒顶 |

纯函数在新 `descend_ctrl.py`。统计新增
`desc_contact_stop_count`（train 基线差分 → diagnose 分布）。

## 步数预算

stage2 从 hover ~70mm：分段 cap 估算 ~37 步（cap 受限近似，
不含增益衰减），stage0 transit 3mm/步约 +10-20 步；descend
超时 240 覆盖。整任务 9000 步预算下每盒多 ~30 步可忽略；
grasp 技能时域 680 步内重试次数可能少一轮，看 timeout 局。

## 门槛 A 不回归论证

直立盒指垫跨骑、descend 无指垫载荷 → 接触即停不触发；
高度下限只抬偏低的 z（正常 z 已在 floor 上则不变）；速度
cap 只拉长接近步数。test_v20 断言覆盖纯函数与接线。

## 风险（待 57 号验证）

- 接触即停 1.5N 可能把擦碰邻盒/箱壁的无害接触也变重试，
  attempts 耗尽或 timeout 上升则看 desc_contact_stop_count
  与 fail 相位分布，必要时阈值升到 2N 或只对单指触发。
- 末段 0.4mm/步若仍一步跳 >18N，说明穿透力与步长非线性
  （PD 刚度主导），下一步是降 servo 刚度/力限位而非再降速；
  尖峰窗口（峰值前样本力）可判读。
- 高度抬升 +8mm 上限可能使捏取偏高滑脱，看 grasp placed。

## 自检

test_v20 新增 25 项；全套见回传。全部合成自检，尖峰是否真降
待 57 号消融+门槛验证，不保证过 0.85。
