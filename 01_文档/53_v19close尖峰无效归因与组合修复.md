# 53 v19 close 尖峰无效归因与组合修复（2026-12-31）

## 数据（52 号回传，grasp 门槛 B）

current 100 局 placed 0.96 / force 0.76，与 v16 逐项一致
（p95 59.06N、峰值相位 close 76/descend 24）；曲线介入均值
10.92 步/局（free 2377、contact 1037、corner 49、df_freeze 6、
**over_safe 0**）；extended 50 局 force 0.64，退化 12pp 未超
15pp 红线。结论：曲线在跑但对尖峰零效果。

## 归因：尖峰发生在一个采样周期内，反应式介入结构上太晚

1. **力采样滞后一整步**：控制 50Hz、每步 5 个物理子步，
   `env.forces` 在子步跑完后采样一次，专家决策用的是上一步
   样本。角部接触的力跳变（接触→压溃）在一个 20ms 采样间隔
   内完成：决策样本看到的还是跳变前的值，峰值先被记录，
   corner/df/over_safe 判定在下一拍才评估到——介入步数不少，
   但全部发生在峰值之后，只影响重试不影响峰值分类。
2. **over_safe=0 是签名证据**：100 局 24 局超 18N，却没有任何
   一步在决策样本上出现"均衡力落在 (10,18] 带"。均衡捏取力
   上升是渐进的、必然穿过该带；零命中说明尖峰全是角部型
   一步跳变（fmin≈0、fmax 从 <5N 直冲 18N+），且 corner
   分支（fmin<0.35fmax）优先于 over_safe——跳变样本即使被
   看到也记 corner/abort，不记 over_safe。
3. **contact 缩放幅度不足且下限反抬**：contact 1037 步是介入
   主体，但单指受载时 scale≈0.075、ramp 计算值低于 creep
   下限 0.0012/步，下限把 ramp 抬回——接触段实际速度被下限
   钉死，缩放再强也不降速。且接触判定本身要等 fmax>2N
   （yaw 大时 1N）的样本出现，跳变局可能从 free 直接跳到
   峰值，contact 段根本没机会运行。
4. **corner 5N 阈值太晚**：跳变前样本 fmax 常 <5N，5N 介入
   点在跳变轨迹上不存在；49 步 corner 全是峰值后/重试中的
   二次接触。
5. **descend 24 局同理**：护栏需 3 步持续触发，末段
   ≤7.5mm/step 下压时 3 个样本足够穿过 18N，护栏触发时
   峰值已记录。

推论：任何"看到力再反应"的阈值下调都只能提高跳变前样本恰好
落在介入带的概率，不能保证。唯一在跳变之前起作用的杠杆是
**接触前速度**——由 rel_yaw 预测角部接触、提前把 cmd 速度
压下来，使一步跳变的幅度本身变小。

## 修复组合（四件独立消融，默认全开）

| 件 | 开关 | 内容 |
|---|---|---|
| 阈值下调 | `EPR_CLOSE_V19_THRESH` | corner 5→3.5N、contact 2→1.2N（yaw 大 1→0.6N）、df 3→1.5N/步、creep 下限 0.0012→0.0006、corner 回退 0.01→0.02 |
| 接触前预测减速 | `EPR_CLOSE_V19_PREDICT` | free 段 \|rel_yaw\|≥8° 时 ramp 上限 0.003/步（reason=predict 计数）；门槛 A yaw≈0 不触发 |
| cmd 变化率硬限幅 | `EPR_CLOSE_V19_RATE` | \|rel_yaw\|≥8° 时 ramp 硬上限 0.0035/步（含 contact 段） |
| descend 末段限速 | `EPR_DESCEND_V19_SLOW` | 距抓取点 <25mm 增益 ACT_POS/0.22；\|rel_yaw\|≥8° 接近段 /0.16 |

close_ramp 默认参数保持 v17 行为（旧自检不变），专家默认传
四开关为开。门槛 A 论证：yaw≈0 时 predict/rate 不触发，
均衡捏取 ramp 仍 0.015（test_v19 断言）；descend 末段限速
只拉长最后 25mm 的步数（t_phase>140 兜底不变），正常盒
指垫不接触、护栏不触发。风险：close 变慢可能吃 160 步
close-missed 窗口（看 fail 相位 close 与 predict 步数）；
descend 变慢吃 140 步超时（看 descend 步数/超时局）。

## 尖峰帧记录

专家 descend/close 每步记环形轨迹（phase/t/f0/f1/cmd/reason/
rel_yaw，cmd 为决策前值）；fmax>18N 时冻结前后各 5 步窗口
进 `spike_events`（每臂每局上限 8），经 train_skills 基线
差分进 stat，diagnose 汇总 `spike_event_count` + `spike_events`
逐事件窗口。回传后可直接读跳变：峰值前一样本 fmax 是多少、
cmd 速度多少、reason 是什么——验证/证伪上面的归因。

## 自检

test_v19 新增 30 项；21 组可跑全过（约 681 项），5 组需
motrixsim 跳过。全部合成自检，尖峰是否真降待 54 号验证。
