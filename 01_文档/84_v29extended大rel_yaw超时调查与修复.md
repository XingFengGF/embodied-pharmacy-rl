# 84 v29 extended 大 rel_yaw descend/pregrasp timeout 调查 + 修复（2027-01-01）

## 83 号回传判读

extended 消融 20 局：默认 timeout 3/20 与关 predict 组相同，
未进第 2 步。predict 两段只省 close_steps 总量 14 步
（2128→2114），corner/missed 两件样本内未触发。3 个真
timeout 全在大 rel_yaw 区（14.1°/16.6°/14.4°）：700000
right descend/left pregrasp，700013 right pregrasp/left
descend，700011 right close（close_steps 306）/left
pregrasp。尖峰仍 0。v28 三件治的是 close 单相位耗时，
不是这 3 局的病灶。

## 调查

1. **pregrasp 臂是行锁受害者**：grasp 门槛单任务 + v27
   skip 守卫，peer 在 pregrasp 等行锁，根源臂在
   descend/close 重试循环。失败相位报 descend/pregrasp
   不等于卡在对齐容差。
2. **重试周期成本吃光时域**：一次失败尝试 =
   select（回观察位）+ pregrasp 转运 + descend（≤240）
   + close（≤240/380），约 200-300 步；780 时域只装
   ~3 次尝试，attempts 预算 6 次根本用不完，失败只能
   读 timeout。大 rel_yaw 让每相位都慢（stage2 软增益、
   descend guard 接触、close creep 按 rel_yaw 缩放），
   extended 烧的是周期成本，不是 v28 调的单相位上限。
   close_steps 306 是跨尝试累计，同理。
3. **手 yaw 钳对称、墙距不对称**：`_refresh_grasp`
   reach_left = 88.7−33·sin(th) mm，reach_right =
   88.7+33·sin(th) mm。向远离本侧墙方向 yaw（left
   th>0 / right th<0）reach 反而缩小，±8° 钳在该侧
   纯浪费对齐。向墙侧 reach 增长；列距墙 88mm
   （extended 位置扰动 ±15mm），现有设计已容忍
   grasp_pos 墙钳 ~7mm pinch 平移（8° reach 95.3mm
   vs 名义净空 88mm）。盒投影宽 rel14°=48mm、
   17°=53mm，角部先接触是几何必然，rel 本身不降，
   descend/close 每相位都付大 rel 税。
4. 对齐容差（5mm）/行锁本身无证据是病灶：stage1
   在 hover 高度、行锁是碰撞安全，均不动。时域不抬
   （同 81 号理由）。

## 修复（两件，默认全开，独立消融）

1. **条件手 yaw 钳** `EPR_V29_HAND_YAW`：有利侧
   （knuckle 远离本侧墙）手 yaw 放宽到 16°，rel
   14-17° 降到 ~0-9°，退出 predict/corner/creep 区；
   不利侧按 reach ≤ 墙净空+7mm 平移容忍限幅，
   下限钳回 v28 的 8°（不利侧不比 v28 收紧）。
   注意：有利侧放宽对 current 同样生效——current
   yaw ±0.30rad≈17°，有利侧 theta>8° 的局手 yaw
   会超过 v28 的 8°，current 行为确实改变（不是
   只 extended 变），是否回归由 85 号 current 100
   复测判定，不能预设不回归。
   setup 与 pregrasp 精修两处同钳。瓶子保持 ±8°。
2. **原地快速重试** `EPR_V29_FAST_RETRY`：
   descend_contact / close-missed / close 失败重试
   不再回 select+观察位，同任务同目标 re-setup 后
   直进 descend stage0（分段抬升/平移/垂直安全路径，
   行锁不放）；close 来源先原地开爪再抬升防拖盒。
   连续上限 2 次，之后回 select 重扫（盒可能已移位）。
   over-force / moved-abort 保持 select 路径。
3. diagnose 新增 --no-v29-hand-yaw/--no-v29-fast-retry
   + ablation 字段 + hand_yaw_max_deg/fast_retry_total
   分布（验证钳是否真放宽、快速重试是否真触发；
   fast_retry_cnt 是连续计数、select/lift 时清零，
   局末值会漏计触发次数，触发量看累计
   fast_retry_total）。

成功判定零改动。全部合成自检（test_v29 新增 30 项），
未跑仿真。

## 预期与风险

- 目标：extended 退化回 15pp 内（force ≥0.74 对
  current 0.89），current force ≥0.85。有利侧放宽
  对 current 同样生效、行为改变，current 是否
  回归未知，85 号 current 100 复测判定。
  有利侧约半数大 rel 局 rel 直接降到个位数；
  不利侧靠快速重试把周期成本砍掉 select/pregrasp
  段，780 内可多装 1-2 次尝试。
- 风险：手 yaw 16° 时中心侧 knuckle 伸向邻列
  （列距 148mm，envelope ~89mm + 盒半投影 ~26mm，
  解析有余量，未实测）；快速重试目标估计陈旧
  （descend 内 _refresh_target 更新，连续 2 次上限
  兜底）；开爪等待占步数抵消部分收益。
  85 号判定：尖峰回升或 current 回落停下。
