# 30 v12 orient 修复 + grasp 力尖峰（朝向要求成立前提）

日期：2026-12-30。基线 `6cf584f`。用户决定：先按朝向要求成立推进
（本地判据 up_z>0.97、cos_front>0.94 保留），不等 1 月 1 日官方确认。
依据 29 号诊断。分两组提交、分开评估。

## 组 (i) orient 低成本修复 + 相位日志

1. **orient 时域 450 → 1880**（skill_cfg.skill_horizon）：
   干净路径超时和 1040（pregrasp140+descend140+close380+lift80+air140
   +reorient160）+ 一轮完整 close 重试 820（select160+pregrasp140
   +descend140+close380）+ margin 20。旧 450 连干净路径超时和都装不下，
   侧放 timeout 97% 是时域构造结果。
   与串联 9000 预算关系：异常盒串行最坏 1880+580+300=2760，
   四盒全异常 11040 > 9000，选择器全局预算+每盒预留会截断后盒重试；
   干净 orient 一遍约 200–400 步，1880 是门槛测能力用的超时和上限。
2. **gate 相位日志**：train_skills stat 新增 peak_expert_phase /
   peak_fmin / peak_fmax / crush_step / crush_phase，diagnose 汇总
   peak/crush/fail 相位直方图。倒置 crush 86% 到底在 close 还是
   reorient，复跑小样本即可定论，不再靠推测。
3. **倒置 reorient crush 缓解**（clutter_expert）：
   - 大角度（>60°）分段旋转：先转到中点航点（90°）再到终点；
     近 180° 时旋转轴由 Re+I 恢复（rot_err 除 sin(angle) 在 180°
     数值失效）。
   - 大角度 rot_scale 0.55→0.35，超时 160+extra（按角度核算，上限+220），
     旋转中心抬高 5cm。
   - 指力 >0.70*F_crush 时暂停旋转（rot_scale=0），等盒子重新落座，
     不硬推过 crush。
   - 持握力伺服下限：cmd 不低于抓取达成值 cmd_grasp，除非指力
     >0.85*F_crush。旧逻辑 f_max>8N 就 0.03/步松夹，180° 转动中
     载荷转移触发松夹→盒移位→再夹尖峰。
   - stuck 判定 25→40 步且暂停期间不计 stuck。
4. **侧放低位 pinch jam 缓解**：up_z<0.30 时抓取点抬高 6mm
   （仍在 25mm 侧面上，顶边在中心+12.5mm）、close ramp 0.015→0.008、
   descend 增益降为 ACT_POS/0.16。

## 组 (ii) grasp 力尖峰 + place 预滚（单独评估）

1. **grasp yaw 尖峰**：手 yaw 钳 ±8° 不放宽（指节扫壁有实测依据，
   见 _setup_grasp 注释）。改 close 侧：
   - 记录 rel_yaw（盒 yaw − 手 yaw，门槛 B 最大 14°）；
   - close ramp 按 |rel_yaw| 缩放：14° 时 0.015→约 0.0066/步，
     给角部接触留出盒子旋转/滑入对齐的时间；
   - 角部接触提前制动：fmax>目标窗上限（8N）且 fmin<0.35*fmax
     （单指加载）时 cmd −0.03 回退，早于 f_safe/f_abort 介入。
2. **place 预滚失败 3%**：静态定位为预算截断嫌疑——预滚预算 1200
   只含干净路径，一次 close 重试（820）装不下，恢复中的专家被截断；
   且失败无原因记录。修复：PREROLL_MAX_STEPS 1200→2020（+一轮重试），
   preroll_fail_reason 全路径记录（env_*/expert_*/empty_handed_at_*/
   budget_exhausted_at_*/jitter_drop），diagnose 汇总分布。
   注：test_v7 预滚预算断言同步更新为新口径。

## 自检

新增 test_v12_i（19 项）、test_v12_ii（12 项）；既有 13 组全过
（合计见 31 号清单）。全部合成自检，无仿真闭环。

## 未验证项

- 分段 reorient 是否真降倒置 crush（待相位日志复跑确认 crush 相位，
  若 crush 实际在 close，本组 reorient 改动不对症，需按日志再修）。
- 侧放抬高抓取点是否仍捏得住（25mm 面上偏高 6mm 的滑落风险）。
- grasp ramp 缩放是否拖慢正常抓取/降低 grasp 成功率（分开评估正是为此）。
- place 预滚 3% 是否真是预算截断（待 preroll_fail_reasons 分布）。
