# 49 v18 close 介入统计盲区修复

## 背景（48 号回传）
v17 消融 20 局：门槛 B 默认组与关曲线组汇总一致（placed 0.90 / force 0.85，p95 57.96N），freeze 均值 0.0，但 peak_fmin/fmax 中位有差异（2.83/4.46 vs 3.04/4.69）。按 47 号停在第 1 步。本地指出统计盲区：`close_corner_freezes/close_df_freezes` 只在 reason=corner/df_freeze 时计数，优先于 df_freeze 的 over_safe（fmax>10N 冻结+回退 0.04）与接触段 contact 缩放不计数，freeze=0 不能区分"曲线没跑"与"曲线经未计数分支介入"。

## 判定：曲线在跑（现有证据）
接线核对（48 号）代码路径在；中位力差异说明 cmd 轨迹已不同——若曲线未跑，同种子两组逐局完全一致，中位力不可能不同。汇总率一致是 20 局小样本下介入未改变成功/力口径分类，不是未运行。v18 把这个判定变成逐局可核字段，不再靠中位力推断。

## 修复
1. 专家全计数：每 close 步按 reason（free/contact/corner/over_safe/df_freeze）计数，`close_steps` 总步数；介入步数 = 非 free 步数（contact 缩放 ramp 已不同于 v16，计介入）。
2. 逐局 cmd 轨迹哈希 `close_cmd_hash`（close 阶段 cmd 量化滚动哈希）：同种子消融开/关对比，哈希不同 = 曲线跑了（即使汇总率一致）；哈希+reason 全同 = 曲线真惰性。
3. diagnose 输出：`close_reason_hist`（分支总步数）、`close_intervention_steps/close_steps` 分布、`close_episodes` 逐局行（seed/reasons/介入步数/cmd_hash/peak_force）。
4. train_skills 基线差分同步（预滚交接不污染）。

## 阈值评估（先不改，给数据依据）
若重跑后介入步数仍低，候选下调：CORNER_F 5→4N、CONTACT_F 2→1.5N、DF_FREEZE_N 3→2N。依据看 reason 直方图：corner+over_safe 占比低而 peak 仍高 = 尖峰在阈值下发生，下调有据；contact 占比高但 force 口径不变 = creep 幅度不足，应加强缩放而非下调阈值。本版不改阈值，避免与统计修复混杂归因。

## 自检
test_v18 16 项；全套见回传。未验证：介入分布实测，待本地重跑第 1 步。
