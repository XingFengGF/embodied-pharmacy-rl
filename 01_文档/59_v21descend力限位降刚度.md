# 59 v21 descend 力限位 / 降刚度（2026-12-31）

## 58 号回传判读

降速把 p95 89.9→41.5N、placed 0.75→0.85，但 force 口径
0.70 未提高；接触即停不减少尖峰事件（26 vs 26）、反增 30 次
接触停止重试，关 contact 组 force 0.75 反而略好。尖峰仍是
descend 下压单步 0→30-49N，0.4mm/步仍一步 >18N，PD 刚度
主导。结论：杠杆在下压阶段力限位/降刚度/更软接近，不再
降速、不再 close 曲线。

## 几何核查（任务 4）

- 仿真 PD 刚度在场景 MJCF actuator（arm kp 5000/3400/1400），
  专家/提交侧改不了（官方资产同理）；"降刚度"只能做专家侧
  增益与目标整形。
- 开爪指垫内侧 ±68.5mm，盒长 100mm；横向余量约 9mm（v16
  实测）。手指压盒顶不是几何必然：xy 对齐时指垫跨骑盒侧，
  descend 无载荷（门槛 A 20/20、p95 6.17N、contact_stop 0）。
  压盒顶发生在 xy 未对齐就下降、或低高度横向扫过盒顶/角部
  时——v20 stage0 有 t>80 超时旁路，xy 误差 >8mm 也进下降；
  stage0 斜线 transit 也在盒顶高度横扫。
- 抓取高度：grasp z = 中心/top 派生捏取高 + z_off 5mm，
  v20 高度下限保留。指宽已全开（cmd=0），无再预开空间。

## 修复组合（独立消融，默认全开）

| 件 | 开关 | 内容 |
|---|---|---|
| 分段接近 | `EPR_DESCEND_V21_SEGMENT` | stage0 只升 z 到 hover（xy 保持）→ stage1 在 hover 高度平移 xy（对齐容差 3mm）→ stage2 纯垂直下降 xy 冻结。取消超时旁路，手指不在盒顶高度横扫 |
| 导纳力限位 | `EPR_DESCEND_V21_ADMIT` | descend 指垫载荷 >0.8N 时 z 目标抬升（力比例、上限 6mm），PD 目标退到接触面上方而非继续下压；载荷 <0.3N 几何衰减回抓取高。不走 select 重试，无 churn。统计 `adm_events` |
| 软增益 | `EPR_DESCEND_V21_SOFT` | 专家侧降刚度：距抓取高 >30mm 原增益、15-30mm pos_step×1.5、<15mm ×2.5（上限 0.40） |
| 接触即停默认关 | `EPR_DESCEND_V20_CONTACT` | 58 号证明有害，默认关；diagnose `--descend-v20-contact` 可开回消融 |

纯函数在 `descend_ctrl.py`（admittance_lift / soft_pos_step /
descend_segment）。

## 门槛 A 不回归论证

直立盒 descend 无指垫载荷 → 导纳不触发（lift 恒 0）；软增益
只拉长末段步数（descend 超时 240 覆盖，58 号变慢未超时）；
分段接近 hover 高度与 v20 相同，只是路径拆成升-移-降，
对齐容差 3mm 比 v20 的 8mm 更严。test_v21 断言覆盖。

## 风险（待 60 号验证）

- 分段接近步数增加，grasp 时域 680 内重试可能少一轮，
  看 timeout 局与 descend 步数。
- 导纳抬升 6mm 上限若接触面估计偏差大，仍可能压住；
  adm_events 多但尖峰不降说明抬升不够/太晚，下一步是
  接触前高度区间目标 z 硬下限（不低于 top_z+余量再降）。
- xy 对齐 3mm 若感知抖动导致 stage1 久等，descend 超时
  240 兜底进 close 的路径已不存在（分段无旁路）——看
  fail 相位是否新增 descend timeout；必要时容差放宽 5mm。

## 自检

test_v21 新增 27 项；24 组可跑全过（5 组需 motrixsim 跳过）。
全部合成自检，尖峰是否真降待 60 号验证，不保证过 0.85。
