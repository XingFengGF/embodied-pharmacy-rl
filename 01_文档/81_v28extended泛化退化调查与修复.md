# 81 v28 extended 泛化退化调查 + 修复（2027-01-01）

## 80 号回传判读

current 100：placed 0.900 / force 0.890，首次过 0.85 线，
尖峰 4 局。extended 50：placed/force 0.700/0.700，退化
19-20pp 超 15pp 红线，timeout 12/50，expert_failed 3，
close_steps mean 105.1（current 75.7），尖峰 0、p95 9.77N。
用户决策：先修 extended 再开训。

## 调查

1. **rel_yaw 分布跳变**：extended yaw ±0.45rad（25.8°），
   手 yaw 钳 ±8°，rel_yaw 最高 17.8°，P(rel≥8°)=38%；
   current yaw ±0.30rad 时该比例只有 7%。extended 不是
   current 的小扰动，是三分之一以上局进入大 rel_yaw 区。
2. **predict cap 覆盖整个自由闭合段**：rel≥8° 时 v19
   predict cap 0.003 从 cmd=0 起生效，cmd 到接触点
   （投影宽度 25cos+100sin mm，rel15° 约 50mm）约 0.29，
   自由段约 97 步，还没接触就吃掉时域八分之一；rate
   cap 0.0035 同样全程绑定。close_steps +29 与此吻合。
3. **corner backoff 振荡**：大 rel_yaw 下角部先接触是
   正常几何，corner 干预（fmax>3.5N 且 fmin<0.35fmax）
   反复触发，每次 backoff 0.02 把盒 pivot 进度清零，
   creep ramp floor 0.0006 补不回来，close 在
   ramp/backoff 间振荡。
4. **close-missed 160 中止**：大 rel_yaw 合法 close
   creep 超 160 步被中止，换一轮完整重试周期
   （select+pregrasp+descend+close 约 300 步），780
   时域装不下 → timeout 12/50。
5. **尖峰 0 是过慢证据**：extended p95 9.77N、尖峰
   0/50，力裕量没用上，时间先耗尽。descend 不是主因
   （expert_failed 仅 3/50）。时域不抬：780 是串联
   预算（4 盒最坏 6640<9000）的一部分，抬时域掩盖
   问题且挤压串联重试空间。

## 修复（三件，默认全开，独立消融）

1. **predict 两段** `EPR_V28_PREDICT`：cmd<0.12 保持
   base ramp；cmd≥0.12 cap 0.003→0.0045。注意
   `PREDICT_CMD_FAST_END=0.12` 是**解析假设、非几何
   事实**：由投影宽度估算推出 cmd<0.12 时接触不
   可能，未在仿真中实测接触 cmd 分布；若 82 号
   消融见远段尖峰，即假设错误，应下调该界。rate
   cap 仅在 pre-contact/predict 段同步 0.0035→0.005
   （否则覆盖新 predict cap），contact 段保持
   0.0035 不变。解析估算自由段省 25+ 步。
2. **corner 预算** `EPR_V28_CORNER`：仅 |rel_yaw|≥8°
   时生效——每 close 前 6 次 corner 全 backoff，
   之后 backoff 降到 0.005 creep（fmax>f_hi/f_safe
   档不变，f_abort 不变）。小 rel_yaw corner 路径
   与 v19 完全一致（test_v28 已覆盖）。
3. **close-missed 放宽** `EPR_V28_MISSED`：|rel_yaw|≥8°
   且已见 corner 时中止界 160→240，让 creep 完成
   而不是买 300 步重试周期。
4. diagnose 新增 --no-v28-predict/--no-v28-corner/
   --no-v28-missed + ablation 字段 + rel_yaw_max_deg
   分布（验证 timeout 局是否集中大 rel_yaw）。

成功判定零改动。全部合成自检（test_v28 新增 22 项，
全套 test_v* 通过），未跑仿真。

## 预期与风险

- 目标：extended 退化回 15pp 内（force ≥0.74 对
  current 0.89）。current 防回归只能说 rel<8° 路径
  不变、current 约 7% 局进入改动区——**不能保证
  current 不回归**，须靠 82 号 current 100 复测
  实测判定（force 回落即停下）。
- 风险：predict 提速后 close 尖峰回升（current 尖峰
  2 局在 close corner，rel 7.4° 本就不在 predict
  区）；corner creep 后 fmax 冲 f_abort 变重试。
  82 号判定：尖峰率上升或 current force 回落停下。
