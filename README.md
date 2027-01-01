# Embodied Pharmacy — 双臂药房药品取放与收纳（项目原样公开版）

> 本仓库是项目的**原样公开版**：代码、文档、配置、协作脚本与数据采集脚本均按项目现状直接发布，未对路径、内网地址、机器名或机器用户名做逐字替换。
> 仅剔除了含真实访问令牌的本地凭据文件，详见文末说明。
> 模型权重、采集数据集与 3D 模型资产未包含在仓库中（体积原因）；防塌缩改造的完整文本运行产物（`config.json` / `metrics.csv` / `console.log` / held-out 逐局 `eval.csv` 与汇总）已随仓库公开。

---

## 1. 背景

这是一个面向**药店货架场景**的具身智能操作项目，目标是用双臂机器人在杂乱的药品容器中完成识别、抓取、姿态调整与归位收纳。

- **仿真平台**：MotrixSim 1.0.0（物理步长 `dt = 0.004 s`，5 substeps / 控制步 → 50 Hz 控制）
- **机器人**：Galbot G1（双臂 + 固定轮式底盘，27 个 actuator，仅仿真）
- **场景**：根据真实药店布局构建的 MJCF 场景（4 个交互货架 × 3 层 = 12 个目标 slot，60 个可交互药品 body：40 药盒 + 20 药瓶，正面朝 −Y，Z 轴向上，单位米；药盒/药瓶包装为程序化生成的虚构中文标签，不含真实品牌）
- **视觉链路**：双腕 RGB 640×480 + raycast 深度 64×48（4 通道 `[z, X, Y, Z]` 世界命中点）→ YOLO 检测（GPU worker）→ bbox 内点云反投影 → 已知形状拟合（中心 / up / front）→ 双相机融合物体地图 → 显式基座系三维坐标 + 6×8 深度栅格 + 关节/夹爪状态 + 上步动作 → **254 维 actor 观测**
- **动作空间**：14 维（双臂末端增量 + 夹爪控制）；非对称 actor-critic，**critic 额外消费 34 维 GT 状态**（训练期可用，actor 严格不可见）
- **训练流水线**：专家脚本 → BC 热启 → DAgger → PPO（也做过纯 RL 从零起步的对照 run22/run23）
- **算力约束**：单卡 RTX 5060 8 GB / 16 GB RAM；5 个仿真 worker + YOLO GPU worker 约占用 6.5 GB 显存。MotrixSim 1.0.0 的 GPU 物理后端在该卡（sm_120 / Windows）会因 Warp AOT preload 触发 access violation，因此**物理仿真固定 CPU，GPU 仅用于渲染与 YOLO 推理**。

项目最初的实施规范假设「YOLO 只输出 2D 框送入 PPO、PPO 直接与仿真交互」，后续审计（见 `01_文档/SPRINT0_AUDIT_20261227.md`）证实真实链路已经是 RGB-D 三维目标定位 + 专家/BC/DAgger/PPO 混合流水线，因此本仓库以**代码现状**为准，并保留审计与方案演进记录。

---

## 2. 最终实现目标

1. **闭环任务目标**：在 12 个 slot / 60 件药品的杂乱药箱中，双臂自主完成 **抓取 → 调正姿态 → 放置到各自目标垫**，全部 6 件目标都放对才算一次成功；在 `c0 / c1 / c2` 三个课程难度以及不同随机种子上稳定泛化。
2. **感知目标**：仅依赖腕部 RGB-D + YOLO 的三维定位与形状估计即可完成任务，不依赖 actor 侧的 GT 物体身份/位置（critic 的 GT 仅用于训练期价值估计）；感知开/关对照应体现出感知对成功率的真实贡献。
3. **评估目标**：建立统一 held-out 协议（`seed_base = 950000`，c0 34 局 / c1 33 局 / c2 33 局 = 100 局，步长上限 400/1000/1600），输出成功率与 Wilson 95% CI、抓取/抬起/定向/放置分项、逐回合失败分类、力与动作平滑度指标，作为所有策略改动的唯一裁判。
4. **长期路线**：在拿到非零闭环基线后，按阶段引入交互轨迹记录（Phase B）、小型 action-conditioned latent dynamics / JEPA MVP（Phase C），并根据实测收益决定是否接入 actor 表征或 latent MPC（Phase D）；不预设直接用大模型替换现有策略。

---

## 3. 当前遇到的问题（公开申明）

### 3.1 核心阻塞：策略塌缩，held-out 100 局 0 成功

T-02 独立评估（run23 PPO checkpoint，报告见 `01_文档/03_评估报告_T-02_run23_heldout_100.md`）：

| 指标 | perception on | perception off |
|---|---|---|
| 成功率 | **0/100**（Wilson 95% CI [0.0%, 3.7%]） | **0/100**（[0.0%, 3.7%]） |
| 失败分类 | 100 局全为 `timeout_no_grasp` | 同左 |
| 平均 return / φ | −74.86 / 0.0013 | −74.57 / 0.0019 |
| 平均步数 | 994.0（等于上限加权值） | 994.0（完全一致） |
| 最大指力均值 | **0.0 N** | **0.0 N** |
| 动作平滑度均值 | 0.0019 | 0.0004 |

策略收敛到**近乎常量的微小动作**，既不靠近物体也不张合夹爪；感知开/关产生完全相同的轨迹，说明策略已不依赖观测。训练日志（run22/run23）同样显示 success=0、grasp=0、return ≈ −15 ~ −26、φ ≈ 0.04 ~ 0.06。

### 3.2 已定位的根因

1. **奖励死区 + 不动成为局部最优**（`01_文档/04_T06_BC_PPO_瓶颈分析与下一轮训练方案.md`）
   - 旧 `_phi_obj` 接近项 `phi1` 距离尺度仅 **0.25 m**，起点距目标 0.3–0.6 m 时 φ 梯度恒为 0；
   - `R_PATH = 0.6/m`、`R_NO_GRASP = 0.05`、`GRASP_GRACE_STEPS = 150`、`R_TIME = 0.03` 与二值过力惩罚叠加，使「原地不动 240 步 ≈ −15」严格优于「探索靠近」，与 run22/23 实测吻合。
2. **DAgger 选模锁死**：run19 的 BC 在专家数据上开环拟合良好（train MSE 0.077 / val MSE 0.0056），但闭环 0/6；DAgger 用「对 clean BC 数据的 MSE ≤ 1.15× 才保留」的判据选快照，把本应加入的纠正行为又回滚掉了。
3. **PPO 熵塌缩且无锚定**：`ent_coef = 0.003` 过小、`log_std` 无下界（可降到 σ≈0.05）、纯 RL 从零训练无 BC 参考策略，best ckpt 按 `(sr, rm)` 选择容易停在 0 分平台。
4. **actor 观测 GT 泄漏（已修）**：`_update_held_est` 曾用 GT `held_by` 门控，`_build_obs` 直接用 `slot_of.get(focus)` 查目标槽、暴露 focus lifted 标志，工作空间盒与 YOLO venv 路径也写死。现已改为纯本体感知 + 感知 track 判定，`_build_obs` 全段无 GT 引用，GT 仅保留在 critic_obs。
5. **感知与 YOLO 泛化尚未验证**
   - ft5/ft6 使用同一份 `yolo_clutter_all2.yaml`，验证集只有 `yolo_clutter_obs/val` 80 张（val mAP50 = 0.994），**不能代表泛化**；已准备 160 张完全隔离测试集与 A/B 脚本（`04_medicine_yolo/scripts/eval_clutter_ab.py`）待实跑。
   - raycast 深度→3D 定位误差、形状拟合角误差、双腕相机一致性缺少独立实测报告；评估脚本与模板已就绪（`03_matrix_pharmacy/scripts/eval_perception_accuracy.py`）。
6. **评估口径 bug（已修）**：`eval_clutter.py` 默认 `--seed-base` 原为 90000，与训练内 eval 种子重叠，已改为 950000 与 `eval_clutter_policy.py` 统一。
7. **数据/算力与工程约束**：GPU 物理后端不可用、8 GB 显存限制大模型；同一时刻只能一台机器占用 GPU 训练；训练与评估必须在 SSD 本地 clone 上运行，避免在网络共享盘上做大量小文件读写。

### 3.3 防塌缩改造与最新结果（T-22，run_20261228_144044）

完整说明见 `01_文档/09_防塌缩改造与回传清单.md` 与 `01_文档/10_防塌缩改造回传结果.md`；核心代码为 `03_matrix_pharmacy/scripts/anti_collapse_cfg.py`、`test_anti_collapse.py` 及改造后的 `clutter_env.py` / `ppo_numpy.py` / `train_clutter_rl.py`。

**改造内容**：探索噪声 `std` 从 ≥0.50 降到 0.04–0.20（约 0.10，夹爪更低）；BC 数据拟合 mean/std 后冻结存入 checkpoint、训练/worker/评估共用；BC 损失改加权 Huber（位置 2 / 旋转 1 / 夹爪 4）；DAgger 默认 8 轮×12 局、policy 比例 0.2→0.8、选模改固定种子 20 局按 placed/success/grasp 排序；奖励尺度 place 120→10、`K_PHI` 20→5、`R_NO_GRASP` 0.20→0.03；PPO KL>0.02 提前停、>0.08 整次回滚；BC/DAgger 闭环抓取率 <20% 自动跳过 PPO；`metrics.csv` 新增 placed/std/KL/rollback。合成自检 `test_anti_collapse.py` 35 项全过。

**训练与 held-out 实测（c0 / 400 步 / 60 次 PPO 更新 / 5.19 h）**：

| 阶段 / 评估 | 成功 | 抓取 | 抬起 | 定向 | 放置 | φ | return |
|---|---|---|---|---|---|---|---|
| BC 闭环（20 局） | 0 | 0.60 | 0.00 | 0.00 | 0.00 | 0.368 | −28.0 |
| DAgger 5（最终 best，20 局） | 0 | 0.65 | 0.30–0.35 | 0.30–0.35 | 0.10 | 0.45 | −20.1 |
| PPO 60 次更新 rollout | 0 | 0.31（0.00–0.58，后期 0.00–0.08） | 0.01 | — | 0.004 | 0.37→0.13 | −36.2 |
| **held-out 100 局 · 感知开** | **0/100** [0, 3.7%] | **76%** | 6% | 5% | 1% | — | — |
| **held-out 100 局 · 感知关** | **0/100** [0, 3.7%] | 0% | 0% | 0% | 0% | — | — |
| 专家上限 · 感知开 | **100/100** [96.3, 100%] | 100% | 100% | 100% | 100% | — | — |

- 失败分类（感知开）：`timeout_no_grasp` 20、`timeout_grasp_no_lift` 39、`timeout_no_place` 3、`timeout_partial_place` 1、`crush` 35、`fell` 2、`drop` 4、`disturb` 0；感知关 100/100 为 `timeout_no_grasp`。
- **当前瓶颈**：防塌缩改造把抓取率从 0 提到 76%，但 PPO 阶段 60 次更新中 **33 次 rollback**，`kl_ref` 从 0.02 单调涨到 **1.41**（β=0.1 锚点太弱），策略持续漂离 BC/DAgger；同时策略学会闭爪却没学会力控（峰值力均值 276 N / 最大 4207 N，专家仅 10.9 N，导致 35% `crush`）与抬升（39% `timeout_grasp_no_lift`）。
- **下一轮只调一组变量**：先把 KL 锚 β 从 0.1 提到 0.5–1.0，其次把 lr 从 1.5e-4 降到 3e-5~5e-5 并统一 rollback 判定与日志 KL 口径；目标是在 c0 先拿到非零成功率，再进入 JEPA/MPC 阶段。

### 3.4 第二轮力控安全层 + 第三轮综合补丁 v3（run_20261229_012602）

完整说明见 `01_文档/11_第二轮力控安全层与PPO收紧.md` 与 `01_文档/12_第三轮综合补丁v3回传结果.md`；自检 `test_anti_collapse.py` 已扩到 55 项全过。

**新增内容**：执行前力控安全层（指力 >1.2×`F_safe` 禁止继续闭爪、>0.8×`F_crush` 微开 0.05 并冻结臂增量，可用 `--no-force-shield` 消融）、超力惩罚改对数尺度、动作限速、PPO `lr` 1.5e-4→4e-5 与 KL 锚 β 0.1→0.5、20 局固定种子选模、`hidden` 128→256、`max_steps` 400→600、全程最佳 `ckpt_best_overall.npz` 与连续 3 次 eval 无改善早停。

**旧权重安全层开/关对照（c0 held-out 100 局，感知开，600 步）**：`dagger_5` crush 39%→24%、峰值力均值 182.4→88.3 N；`ppo_best` crush 34%→20%、峰值力均值 1081.8→112.2 N（最大 84233→1371 N），但抬起 10%→6%、`timeout_grasp_no_lift` 46→52；专家开关安全层均 100/100、峰值力 10.9 N。说明安全层能减轻但不能消除 crush（20–24%），且存在「安全 vs 抓稳」权衡。

**默认全量训练（在 PPO 17/80 次更新时按用户要求手动提前停止）**：BC 150/150 演示成功；DAgger 10 轮仅第 6 轮被接受（抓取 0.60、放置均值 0.10、φ 0.36、return −76.0）；PPO 17 次更新仅 1 次 rollback（上轮 33/60），`kl_ref` 0.028→0.086（上轮漂到 1.41），β=0.5 有效抑制漂移，但 eval 抓取 0.15–0.40、抬起 ≤0.10、放置 ≤0.05、success 恒 0；最终 `ckpt_best_overall.npz` 与 `ckpt_dagger_6.npz` MD5 一致。第 5 步 held-out 100 局因提前停止未执行，验收口径（success ≥30%、crush ≤5%、峰值力均值 ≤30 N）仍未达标。核心瓶颈仍是 **lift → orient → place**，且 KL 锚把策略锁在了只会「抓」的弱参考附近。

### 3.5 第四轮 v4：混合架构、泛化改造与 4 盒 Pose-oracle 修复

完整说明见 `01_文档/13_第四轮v4混合架构与泛化改造.md` 与 `01_文档/14_给本地AI的任务说明-v4.md`，提交骨架见 `competition_submission/`。按比赛初赛口径修订：MotrixSim **0.10.0**，从备货区抓取 4 盒药（退热贴 / 999感冒灵颗粒 / 感冒灵颗粒 / 创可贴）放入 4 个指定收纳格，每场景限时 180 s 仿真时间、3 个隐藏场景平均，模型必须参与抓取/转运/放置决策或控制（仅识别定位的模型项计 0 分）；允许读取药盒位姿，禁止修改位姿/吸附/焊接。

**v4 路线**：专家状态机做主干 + 预测式力控安全层（用力的变化率向前投影 3 步提前限闭合，非对称夹爪限速）+ 几何感知通用化（按实测三轴尺寸分类、YOLO 无检出时纯几何聚类降级、无绿色标记时几何推断 front、力限按尺寸缩放）+ 专家加固（滑脱/掉落回 select 重抓、无目标重扫）+ 训练降本（默认关 GUI、max_steps 600→400、DAgger 10×16→6×12、PPO 80→60、DAgger 数据质量门控）。学习策略继续迭代但不再是唯一交付物。

**最新 4-box / Pose-oracle 更新（`9559224`）**：`03_matrix_pharmacy/assets/visual/textures/` 下换成 4 类药盒贴图（保留 `_orig_medbox/` 原图），`pharmacy_clutter.json` 与 1–4 号收纳槽映射同步（c0 用 class0+2）；`clutter_env.py` / `clutter_expert.py` / `train_clutter_rl.py` 修复：锁定轮式底座、放慢 reorient、BC 只用成功演示、仿真失败保护，并新增 `--init-from` 课程热启动。

**Pose-oracle 文本结果**：`03_matrix_pharmacy/logs/clutter_rl/run_pose_oracle_{c0_v1,c1,c1_v2,c1_v3}/` 与 6 组 `diag_expert_*` / `v4_pose_oracle_*` 评估；例如 `v4_pose_oracle_c0_heldout20`（20 局、c0_noperc）抓取 0.95、抬起 0.20、定向 0.20、放置 0、success 0，crush 10/20、p95 峰值力 1688 N——抓取已稳定，抬升与放置仍是主要瓶颈。

### 3.6 第五轮 v5：多线技能训练、惩罚重做与力控硬限幅（本地回传）

完整说明见 `01_文档/15_v5多线技能训练与惩罚重做.md`、`01_文档/16_给本地AI的任务说明-v5.md` 与 `01_文档/17_v5多线技能训练本地回传结果.md`。v5 把整任务拆成 `grasp / orient / lift_carry / place / full` 五条技能线（`skill_cfg.py` / `skill_env.py` / `train_skills.py`），重做 crush/过力/抬升/抓后未抬惩罚，并新增夹爪硬限幅（实测力 ≥ `F_safe` 冻结闭合、≥0.75×`F_crush` 接触急停）；合成自检扩到 **96 项全过**。

**本地执行（11 worker，pose-oracle，force_shield + hard_clamp 默认 ON，主训练 35.8 分钟，无 OOM）**：

| 技能（round 3，最终） | eval 成功率 | 目标 | crush | 峰值力 p95 (N) | 目标 |
|---|---|---|---|---|---|
| grasp | 0.15 | ≥0.95 | 0.20 | 438.49 | ≤30 N |
| orient | 0.00 | ≥0.90 | 0.00 | 162.71 | ≤30 N |
| lift_carry | 0.05 | ≥0.95 | 0.00 | 993.74 | ≤30 N |
| place | 0.95 | ≥0.95 | 0.05 | 148.28 | ≤30 N |

- 仅 `place` 达成功率目标（95%），crush 与峰值力全线未达标；round 0 纯专家 collect 成功率异常偏低（grasp 0.312 / orient 0.000 / lift_carry 0.292 / place 0.938），与整任务专家 100% 反差明显。
- 硬限幅消融（grasp，`--no-hard-clamp`，24 局）：eval peakF mean/p95 = 79.97/179.20 N、crush 0.10，反而低于主训练 round 0 的 3251.52/3335.40 N、crush 0.15（两轮 BC 数据量 48 vs 24 不同，非严格同策略对照，未能验证硬限幅抑制力尖峰）。
- 整任务专家对照（c1，20 局，`v5_expert_c1_20`）：**20/20 = 100%**、crush 0、峰值力均值 17.67 N（≤20 N）、平均 408.8 步——专家线未退化。
- full 串联线：`run_full_20261229_224335` 的 `metrics.csv` 为空——`train_skills.py` 把 `full` 排除在 dispatch 之外且没有独立评估分支（bug，已回传未自行修改）。
- **并行修复重跑（`run_20261229_225117`，15.5 分钟，对比串行 35.8 分钟）**：`train_skills.py` 新增 `dispatch_many()`，同一轮同时向四条线的 worker 池派发并回收（评估阶段也并发），实测 9 个 worker 同时满负荷（grasp 3 + orient 2 + lift_carry 2 + place 2）。最终轮：grasp eval 0.35 / crush 0.25 / p95 100.3 N；orient 0 / 0.10 / 311.9 N；lift_carry 0.10 / 0.00 / 100.2 N；**place 1.00 / 0.00 / 8.55 N（全部达标）**。自检仍 96 项全过。
- 环境备注：参赛环境 `E:\envs\motrixsim-0.10.0-py312` 缺少 Pillow，`import perception_yolo` 即失败，本次训练使用开发 venv（Python 3.13 / MotrixSim 1.0.0）完成。

### 3.7 第六至十轮 v6–v10：选择器串联、18N 力判据与专家门槛 A/B

完整说明见 `01_文档/18_v6技能环境修复与诊断.md` 至 `01_文档/28_v10第0-2步本地回传结果.md`。v6–v10 依次完成技能环境修复与诊断、选择器串联、奖励对齐 18N 力判据、独立决策种子与 PPO 门控、串联 9000 步预算 / 18N 记录制 / 专家接管 adopt / 最佳 checkpoint / 时间特征对齐 / 提交选择器一致性 / 身份抽象；13 组自检共 **477 项全过**。

**第 0–2 步本地回传（`28_v10第0-2步本地回传结果.md`）**：
- 参赛环境补装 `mujoco 4.2.0`、`pillow 13.0.0`；`competition_submission` dry-run 退出码 2（符合预期，仅缺官方资产 `scene_mjcf/scene.xml`、`robot_description/`）。
- 专家 c1 100 局双口径（判定块种子 970000）：开发 venv placed **100/100**、力口径 **99/100**、平均峰值力 10.9 N / p95 11.88 N；参赛 MotrixSim 0.10.0 placed **99/100**、力口径 **98/100**、p95 11.83 N。两组 `crush` 均为 0，专家主干未退化。
- 门槛 A/B 诊断中发现并修复两处接线 bug：`train_skills.py` 的 `use_policy` 被 `deterministic=True` 覆盖导致跑成随机初始化 PPO，`skill_env.py` 的 `placed_success` 只置局部 `done` 未写回 `self.env.done` 导致 worker 继续跑到整任务超时。修复后最终 `diagnose_v10_gate.json`（2619.8 s）：快照恢复 `lift_carry` / `place` 均 20/20 PASS；门槛 A `grasp` 1.000、`lift_carry` 1.000、`place` 1.000（预滚失败 3% > 2% 未过）；门槛 B `lift_carry` / `place` 1.000 PASS，`grasp` 力口径 0.770 FAIL；**`orient` 三场景专家自身大面积失败**（倒置 crush 86%/40%、侧放几乎全 timeout、倾斜 fell/crush 多），是当前最大短板。门槛未全过，按文档停在第 2 步，未启动第 3 步训练。

### 3.8 第十二轮 v12：orient 相位诊断、分段 reorient 与力尖峰制动

完整说明见 `01_文档/29_orient诊断与修改方案.md` 至 `01_文档/32_v12小样本相位复跑本地回传结果.md`。v12 放宽 orient 时域（1880 步）、增加相位直方图日志与分段 reorient、grasp 力尖峰制动及 preroll 预算；15 组自检共 **508 项全过**。

**第 0–1 步小样本相位复跑（各 20 局/格，11 worker，`diagnose_v12_orient20` / `diagnose_v12_grasp20`）**：
- 门槛 A `orient` 仍为 inverted 0.000 / side 0.000 / tilted 0.050，crush 0.15 / 0.05 / 0.00，>18N 率 50% / 80% / 60%。相位直方图定位到两类不同失效：倒置的 crush 并不集中在 close（仅 1 局），而分散在 select/done/carry/reorient，主因是 reorient/carry 掉盒（fell 9/20）与超时（8/20）；侧放/倾斜的峰值集中在 descend（fmin 中位 0、fmax 中位 27–33 N，单指压盒），失败相位集中在 done/select（专家提前判失败）。各场景 `preroll_fail_rate=0`。
- 门槛 B `grasp` normal 小样本 placed 0.900 / force 0.850（v10 的 100 局为 0.96 / 0.77，小样本仅作定位）；力尖峰 16/20 在 close，fmax 中位 4.69 N，少数局尖峰拉高 p95。
- v12 修复未对症 orient 主因，按 31 号文档停在第 1 步回传，未跑 100 局门槛、未进第 3 步训练。当前核心瓶颈仍是 **orient 专家策略本身**。

### 3.9 第十三至十四轮 v13–v14：descend 护栏、定向偏移探针与初赛/决赛分层

完整说明见 `01_文档/33_v13方案2-orient降级与descend修复.md` 至 `01_文档/37_v14第0-1步小样本本地回传结果.md`（含 `35_v14初赛决赛分层整合.md`）。v13 新增 descend 力护栏与 orient 降级不阻塞；v14 增加相对表面 descend 诊断、转移保持与初赛/决赛分层。自检 v13 16 组 **523 项**、v14 17 组 **550 项**全过。

**v13 第 0–1 步小样本（`diagnose_v13_orient20` / `diagnose_v13_grasp20`）**：
- orient 三场景仍全 0%（inverted / side / tilted），>18N 率 50% / 80% / 60%；descend 护栏对 side/tilted 的 descend 压盒有部分缓解（descend crush 15→6、8→6，fmax 中位 32.84→26.33 N、26.76→20.96 N），但单指压盒未消失、峰值/失败大量转到 done/select，inverted 与 v12 完全一致。
- grasp 门槛 A normal：placed 1.000 / force 1.000 PASS，crush 0，>18N 率 0，peakF_p95 5.74 N，峰值相位 close 20/20，护栏未误触发正常抓取。

**v14 第 0–1 步小样本（`diagnose_v14_orient20` / `diagnose_v14_grasp20` / `probe_v14_surface.log`）**：
- orient 三场景仍 0 / 0 / 0，>18N 率 40% / 70% / 65%，descend crush 与 v13 持平（side 6 / tilted 8）；grasp 门槛 A normal placed 1.000 / force 1.000 PASS、peakF_p95 5.71 N，护栏无回归。
- 逐局 surface coords 探针显示定向偏移方向**不稳定**：side `lat` 正 13 / 负 7、tilted 正 15 / 负 7，幅值聚在 ±15–16 mm（tilted 另有 ±30 mm），符号两侧都有，说明捏取点估计能反映「偏了约半指宽」但不能稳定判断哪只指垫接触。按 36 号文档停在第 1 步回传，未硬跑第 2 步 100 局门槛；后续需改为基于分指力（fmin/fmax）判定接触侧。

### 3.10 第十五至三十五轮 v15–v35：力控/时域打磨、技能重训与串联力尖峰

主体代码见 `7538d5b`（v15）至 `94da110`（v35），本地回传见 `01_文档/40` 至 `01_文档/107`。

- **v15–v29（力控与时域逐轮消融）**：v15 改为分指力接触侧判定（几何符号源 100%、偏移方向与受力指 100% 一致、正常抓取 20/20 且 p95 6.52 N），orient 降级不阻塞；此后依次做 close 力曲线、预测减速、接触停/高度下限、分段 descend、导纳限力、z floor、hover 走廊、skip churn guard、阶段超时退出、yaw 限幅等消融。grasp 门槛 B 与 extended 一度达到 `force_over` 4% / p95 9.9 N / crush 0，但 timeout 与 extended 退化（>20 pp）反复卡住 0.85 门槛与 15 pp 红线，按分步口径多次停在 step1/step2 未重训。
- **v30–v33（技能重训）**：`lift_carry` / `place` 各 4 轮 × 48 局（11 worker，17.1 min），最佳 `lift_carry` eval 1.000 / 1.000 crush 0，最佳 `place` placed 1.000 / force 0.8947 crush 0；`grasp` 按人工降门 0.85 开训（v31），6 轮复训最佳 round5 eval placed 0.60 / force 0.55 / crush 0 / p95 96.3 N（力 < 0.60 未放行）；v33 串联 smoke 20 局 `boxes_by_model` 0、peakF p95 10144.78 N。
- **v34–v35（串联断点与力尖峰）**：grasp obs mask、expert fallback 出口与 cap、anti-windup、rot cap、shield 脱困、grasp reset seam、expert finish-all；同 ckpt（`ckpt_merged_v33`）串联四组各 20 局，自检 `test_v35` 71 / `test_v34` 56 全过。主组 `boxes_by_model_total` 0/80、`force_success_rate` 0.000、`unresolved_boxes` 28、`peak_force_p95` **6633.46 N（>500 N）**；3c 关 anti-windup 组 p95 10323.51 N、>500 N 局 9 个（主组 3 个），anti-windup 有改善但未消除离群尖峰（离群局跨组互换，需上游定位 rot cap / seam / IK q 限幅方向）。按 106 号口径停在回传、不重训。
- **当前核心阻塞**：串联下 grasp 策略的力尖峰与 `boxes_by_model=0`（模型未产出药盒、全靠专家救援），以及 orient 专家自身 0% 成功。

---

## 4. 仓库内容（原样目录结构）

```
README.md                              本文件（背景 / 目标 / 问题 / 说明）
00_README_迁移说明.md                   迁移与目录说明
AGENTS.md, CLAUDE.md                    协作 agent 说明
01_文档/                                设计、Sprint 0 审计、环境配置、接入指南、
                                        03/04/06/07/08/09/10/11/12/13/14/15–107 各阶段评估与回传报告
competition_submission/                 比赛提交骨架（run_control / run_model、src 适配层与文档）
03_matrix_pharmacy/
  README.md, CREDITS.md                 场景说明与素材来源
  assets/visual/textures/               4 类药盒贴图（含 _orig_medbox/ 原图）
  mjcf/                                 MJCF/XML 场景定义（含 pharmacy_clutter、G1 场景）
  scripts/                              核心实现：
    clutter_env.py                      50 Hz 双臂杂乱抓取环境、观测/奖励/事件
    clutter_expert.py                   专家状态机（重抓、重扫与 v4 加固）
    perception_yolo.py                  双腕 RGB-D + YOLO + 深度反投影 + 形状拟合 + 融合
    ppo_numpy.py                        NumPy PPO（含 KL 锚与 rollback 保护）
    anti_collapse_cfg.py, test_anti_collapse.py
                                        防塌缩/预测式力控参数集中配置与合成自检
    train_clutter_rl.py                 BC / DAgger / PPO 主训练流水线
    rl_workers.py, yolo_gpu_worker.py   并行 worker 与 GPU 推理 worker
    eval_clutter.py, eval_clutter_policy.py, eval_perception_accuracy.py, eval_metrics.py
                                        100 局 held-out、策略评估、感知精度评估与统一口径统计
    diag_policy_rollout.py, traj_recorder.py, jepa_latent_mvp.py
                                        轨迹诊断、Phase B/C 轨迹记录与 latent dynamics MVP
  logs/                                 防塌缩 run_20261228_144044_anti_collapse、
    v3 run_20261229_012602_v3_stopped_at_ppo17 与 4 个
    run_pose_oracle_* 文本产物（config.json / metrics.csv / console.log），以及
    anti_collapse / v3_ctrl_* / diag_expert_* / v4_pose_oracle_* 对照评估的
    eval.csv / eval_summary.json / .log；v5 技能线 logs/skills/run_20261229_220435、
    ablation_no_hard_clamp、run_full_20261229_224335 与 v5_expert_c1_20 专家对照；
    v9 专家 c1 100 局双口径 v9_expert_c1_100_{dev,comp}、v10 门槛 A/B 诊断
    diagnose_v10_gate*.{json,log} 及 v12–v35 小样本相位、descend 与消融诊断
    diagnose_v1{2,3,4}_*、diag_v3*、chained_v33/v34/v35_* 与训练 run_v3*
    的 json / log / csv 文本指标（不含 .npz 权重）
04_medicine_yolo/
  README.md, requirements.txt           视觉模块说明与依赖
  configs/                              数据与训练配置（含 160 张隔离集 data_clutter_holdout.yaml）
  scripts/                              train / evaluate / eval_clutter_ab / 数据准备脚本
  inference/, pipeline/, docs/          推理、数据处理与视觉文档
.switchboard/, .claude/, .codex/, .cursor/, .gemini/, .opencode/, .mcp.json, opencode.json
                                        多机协作 hook / MCP 与 IDE 配置（不含真实访问令牌）
```

代码与文档中的盘符路径、内网 IP、机器名与用户名均按项目原始状态保留，未做替换。使用时请按 `01_文档/00_环境配置说明.md` 与 `01_文档/02_其他电脑接入指南.md` 替换为你自己的环境，并重新执行 `switchboard join` 生成本机凭据。

---

## 5. 依赖与运行提示

- 仿真环境：Python + `numpy / scipy / mujoco / motrixsim 1.0.0 / onnxruntime (CPU) / PIL / matplotlib`
- YOLO 环境：Python + `torch (CUDA) / ultralytics / onnxruntime-gpu`（见 `04_medicine_yolo/requirements.txt`）
- 物理后端固定 CPU；GPU 只承担 YOLO 推理与渲染。为避免显存争抢，YOLO GPU worker 通常与训练进程分离启动（见 `train_clutter_rl.py` 的 `--yolo-py` / `YOLO_PY` / `YOLO_VENV` 配置）。
- 本仓库**不含**预训练权重、采集数据集与 3D 模型资产，无法直接开箱训练；可按场景/配置说明自行准备数据与资产，或直接阅读代码、运行文本日志与评估报告了解实现和问题定位。

---

## 6. 剔除内容说明

为保证协作凭据不泄露，仅剔除了含真实令牌的本地凭据文件：

- `.switchboard/local.json`（含 `cloneToken` / `machineToken`）
- `.claude/settings.local.json`（含 `SWITCHBOARD_CLONE_TOKEN`）
- `07_switchboard/HUB_INFO.md`（含 Hub 加入密钥）

其余所有文件（含 `.switchboard/config.json`、`hook.mjs`、IDE 与 MCP 配置、环境配置与接入指南、协作说明）均按原样保留；这些配置中的鉴权字段均使用环境变量占位符，不含真实密钥。模型权重（`.npz` / `.pt` / `.torchscript` / `.onnx`）、采集数据集与其余历史训练日志因体积原因未上传；`03_matrix_pharmacy/logs/` 下仅公开了防塌缩、v3、v4 pose-oracle、v5 技能线与 v9/v10/v12–v35 专家门槛诊断、技能重训及串联评估的文本指标与逐局评估结果。

> 本仓库用于技术交流与问题讨论，未附加开源许可证；未经作者许可请勿商用或再分发。若你希望复现实验或讨论上述瓶颈，欢迎通过 GitHub Issue 交流。
