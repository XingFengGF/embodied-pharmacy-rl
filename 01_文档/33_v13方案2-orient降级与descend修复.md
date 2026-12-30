# 33 v13 方案 2：orient 降级 + descend 单指压盒修复（2026-12-30）

用户拍板方案 2：orient 降级等 2027-01-01 确认官方朝向判定，修 descend
单指压盒，精力转 grasp/lift/place 训练 + 混合方案。基线 `b67a545`。

## 1. descend 单指压盒：根因与修复

**根因（代码实证）**：专家 `descend` 阶段**完全没有力监控**。夹爪张开
下降时任何指垫力都是碰撞，但 servo 只看位置误差（<5mm 或 140 步超时）。
侧放盒 footprint 宽 50mm（直立 25mm）、倾斜盒一侧边缘抬高，横向偏差
（感知噪声/靠墙钳位偏移/yaw）使一根手指落在盒顶上，servo 继续下压——
v12 小样本 side/tilted fmin 中位 0、fmax 中位 27–33N、
crush_phase=descend 15/20 与此完全吻合。压完才进 close/重试循环吃光时域。

**修复**（`clutter_expert.py` descend 入口）：力护栏——
`fmax>6N 且 fmin<0.35·fmax`（单指）或 `fmax>12N`（任何硬接触）持续
3 步 → 中止下降、退回 select 重试，重试横向搜索偏移
（`_refresh_grasp` 既有 off 表 ±8/±16mm）随之生效。尝试耗尽才判
`descend_contact` 失败。

**正常姿态不回归论证**：直立盒宽 25mm，张开指垫间距留 >30mm 横向余量，
descend 全程指垫不接触盒体，护栏不触发；邻盒误触时中止重试也优于硬压。
门槛 A grasp 100% 的路径不经过护栏触发条件。仍需本地小样本实证（34 号）。

## 2. orient 降级

- `skill_cfg.SKILLS['orient']['deferred']=True`，新增
  `DEFERRED_SKILLS` / `ACTIVE_SKILL_ORDER`。
- `train_skills` / `diagnose_skills` 默认技能集排除 orient（显式
  `--skills ...,orient` 仍可跑，不删代码）。
- 选择器：orient agent 改为可选；异常姿态且无 orient 权重 → 直接走
  专家兜底（adopt 接管保留），无专家时退 grasp 尝试，不崩溃。
  `load_skill_agents` 缺 orient 权重不再报错，其余缺失仍大声报错。
- 提交包 vendored `skill_cfg.py`/`skill_selector.py` 已同步。

**2027-01-01 确认清单**（资产/赛规发布当天逐项确认，写入回传）：
1. 官方收纳判定是否查朝向（up_z/cos_front）与中心高；
2. 隐藏场景备货区姿态分布（是否出现倒置/侧放/大倾斜）；
3. 药品身份来源（scene.xml 命名/manifest/外观，identity.py 三分支）；
4. 评测机联网与 requirements 离线安装条件。

**确认后两分支**：
- 要求朝向且异常姿态出现 → orient 复活，先试中间姿态重抓
  （29 号 P2-1），双臂交接后置；`deferred` 标记摘除即可恢复训练线。
- 不要求朝向或异常姿态不出现 → orient 永久绕过，异常盒专家兜底/
  直接抓放，训练资源全投 grasp/lift/place + 混合。

## 3. grasp/lift/place 训练放行规则（明确口径）

现状：lift_carry 门槛 A/B 均 100% 过；place 可用局 100%（预滚预算已修）；
grasp 门槛 B placed 96%、力口径 77%（v10 100 局），v12 小样本
placed 90%/力 85%（20 局，不下结论）。v12 close 制动 + v13 descend
护栏均未在 100 局门槛验证。

放行规则（按序执行，不含糊）：
1. **lift_carry、place 立即放行训练**，不等 grasp。
2. grasp 先按 34 号重跑门槛 B 100 局（v12+v13 修复后）：
   - 力口径 ≥90% → 无条件放行；
   - 力口径 85–90% 且 placed ≥90% → **带条件放行**：BC/DAgger 演示
     只用力口径合格局（peak≤18N 过滤），训练照常，串联评估单独报
     grasp 力口径；理由：演示过滤后数据力分布干净，剩余尖峰是专家
     闭合控制问题，不污染策略，1 月 8 日判定前再修专家或靠力护栏；
   - 力口径 <85% 或 placed <90% → 不放行，先修力尖峰（close 相位
     日志定位）再重跑门槛。演示过滤救不了这个量级的数据污染。
3. orient 不阻塞以上任何一条。

## 4. 混合方案现状与 1 月 8 日前清单

现状核查：`hybrid_residual.py` 已实现有界目标偏移 servo（累计 ≤2cm）、
决策节点残差、`enabled=False` 消融开关、`ablation_report()` 对比表，
52 项合成自检过；**无仿真闭环、无训练好的残差权重、无消融实测数据**。

1 月 8 日决策门槛前最小版本清单：
- [ ] 残差策略训练入口（专家轨迹 + 扰动场景，BC 残差或小规模 RL）；
- [ ] 混合串联评估脚本（专家+残差整任务，判定种子块 970000，
      ≥100 局，双口径 + model_only 口径）；
- [ ] 消融证明：同种子集 enabled vs disabled 对照，成功率差 +
      置信区间；扰动场景（位姿噪声/yaw 增大）下差值应为正——
      这是模型参与审查的核心证据，关模型成功率不降 = 模型没参与；
- [ ] MODEL.md 声明兜底/残差分工与消融结果。
顺序：grasp/lift/place 训练与串联评估先行（技能线数据同时喂残差训练），
混合清单在 1 月 8 日判定前一周内补齐；判定不过线即切混合时不再现写。

## 5. 自检

新增 `test_v13.py` 15 项；16 组共 523 项全过（508+15）。
全部合成自检，无仿真闭环：descend 护栏是否真降 side/tilted 压盒、
是否误触发正常抓取，待本地小样本（34 号第 1 步）。
