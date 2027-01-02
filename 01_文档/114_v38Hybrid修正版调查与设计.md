# 114 v38 Hybrid 修正版调查与设计（2027-01-02）

基线 7443149（v37）。本地任务说明见 115 号，回传落 116 号。
本号是**路线转向的设计定版**：放弃 model_only（纯技能选择器串联），
模型项改走 Hybrid = 专家状态机全流程 + 学习残差只在 grasp/lift
两个节点做有界修正。1 月 8 日锁定路线，1 月 18 日提交 ZIP；
官方资产未发，提交包按接口契约解耦推进，不等资产。

## 1. 为什么转向（证据，不再重议）

| 事实 | 数值 | 含义 |
|---|---|---|
| 专家 current / extended | 0.95 / 0.74（力口径） | 专家流程本身能打，弱点集中在 grasp 大 yaw 与 descend 段 |
| 技能串联 boxes_by_model | 0/80（至 v35/v36） | 单技能权重接不起来，seam/入口分布问题在剩余时间内不可控 |
| policy 峰值力 p95 | 18028 N | policy 步动力学放开后力不可控，18N 口径下纯 policy 无安全案例 |
| 单技能 grasp（v33 动力学） | placed 0.60 | 模型有局部能力，但不足以独立承担全流程 |

结论：模型参与的最小诚实形态是**有界残差修正专家**，不是替代
专家。专家保流程与 18N 力口径，残差只在专家最弱的两个节点
（grasp 大 yaw/descend、lift 起升）提供学习修正；参与证明靠
消融（第 5 节），不是靠声明。

## 2. 现有代码状态核查（只读核查，2027-01-02）

- `03_matrix_pharmacy/scripts/hybrid_residual.py`：已存在但**隔离
  未接线**。已有 `ResidualPolicy`（小 MLP，tanh 有界输出）、
  `OffsetServo`（applied offset 积分 + 速率限幅 + 节点切换重置）、
  `HybridExpert` 包装器（不改 `clutter_expert`，捕获专家步前
  phase/state）、`ablation_report()`。`enabled=False` 时逐 bit
  返回纯专家动作——消融 A 的地基已在。
  - 残差通道 5 个：grasp_dx/dy（±2cm）、grasp_dyaw
    （±0.15rad）、lift_dz（±2cm，v38 已由 3cm 收紧）、
    place_dxy（±2cm，已接线但 v38 默认关闭，见第 3 节）。
  - v38 接线已完成：`train_hybrid_residual.py`（弱点挖掘 +
    候选 offset 搜索标签）、`eval_hybrid.py`（A–F 配对判定 +
    G/H/R 额外归因组）、`clutter_env` distribution 开关
    （current 默认零变化 / extended 对齐
    `skill_cfg.SCENE_TIERS['extended']`：yaw ±0.45、tilt ±0.15、
    xy 额外 ±0.015 并按旋转半长 clip 入 bin）、
    `test_v38.py` 合成自检（2cm cap/place 默认关/expert-lead
    步/消融语义/extended 开关/orient 降级/identity 入包）。
  - 已知诚实上限：deadbeat 相位（servo_step=ACT_POS）可达
    offset 饱和在 ~1.5cm / dyaw ~0.06rad，低于 cap；descend
    stage2（pos_step=0.10）可达满 2cm。cap 是上界、永不超。
  - 已知接线 caveat：专家相位转移判据看未平移目标，大 offset
    会延迟转移至相位超时（慢、非死锁）。遥测须记相位超时计数，
    区分"残差帮倒忙"与"转移判据迟钝"。
- `clutter_env.py` 安全层：force shield + hard clamp（v5 起）、
  v37 policy/expert 动力学拆分（`skill_cfg.v37_dynamics`）、
  expert 极端层（步前 `fmax>=2*F_crush` 或单步 `df>=25N` 锁存
  escape 后撤）、policy 极端锁存（`fmax>=10*F_crush`，只防
  fell 级尖峰）。安全层 import 失败显式报错、不静默关闭。
- 提交包：已按第 6 节契约解耦——`identity.py` 入包（与开发侧
  正文一致）、orient 权重可选降级、place 节点默认关闭
  （`DEFAULT_ACTIVE_NODES=('grasp','lift')`）、残差 cap 与开发侧
  同口径；专家状态机本体与 `sim_adapter.py` 场景映射仍等官方
  资产填入，不猜 API。

## 3. v38 架构（定版）

```
感知/位姿 ──> ClutterExpert 状态机（全流程，expert-lead 步）
                  │ 专家动作 a_expert (14维)
                  ▼
            HybridExpert 包装器
              ├─ grasp 节点 (pregrasp/descend, close 保持):
              │    残差 dx,dy ∈ ±2cm, dyaw ∈ ±0.15rad
              ├─ lift 节点 (lift/air, reorient 保持):
              │    残差 dz ∈ ±2cm（由 3cm 收紧）
              └─ place 节点: v38 关闭（place_dxy 恒 0）
                  │ a = clip(a_expert + offset_add)
                  ▼
            ClutterEnv.step（专家动力学 + 分层安全，见第 4 节）
```

定版决策及理由：

1. **残差只开 grasp/lift，平移 cap 一律 ≤2cm。** place 段专家
   本来强、且 place_dxy 是对角单通道（表达不了单轴修正），
   开它只增加归因噪声。lift_dz 由 3cm 收紧到 2cm，与"残差
   ≤2cm"口径统一，消融时不留例外通道。
2. **每一步都是 expert-lead 步。** 残差在 `env.step` 之前折入
   专家动作，`ClutterExpert.act(advance=True)` 的 expert-lead
   标记照常置位，env 对整步施加专家动力学（v35 windup、IK
   gate、q_step、shield/clamp、expert 极端层）。**禁止**把
   hybrid 步标成 policy 步——那会把 v33 policy 动力学（无
   anti-windup/escape、峰值力 p95 18028N 的来源）带回来。
   这是本设计最重要的一条接线约束，自检必须覆盖。
3. **残差语义是目标 offset、不是每步速度。** 沿用现有
   OffsetServo：applied offset 以 `MAX_OFFSET_STEP`
   （平移 3mm/步、dyaw 0.01rad/步）向模型期望 offset 积分，
   action add-on = applied/servo_step 且范数 cap 1.0，永不
   outvote 饱和的专家 servo。节点外 offset 记账清零、无 unwind
   动作（专家下一 servo 目标吸收物理位置）。
4. **模型输入只用传感器侧特征**（现有 `featurize`：
   rel_pos、up/front cos、双指力、grip_frac、phase one-hot），
   不读仿真真值；`expert_arm_state` 已按此实现。决赛真机
   （G1 或 GR-3，未定）上同一特征契约，参数不硬编码机型。
5. **训练数据**（已实现，`train_hybrid_residual.py`）：弱点
   挖掘 + 候选搜索标签——纯专家跑每个训练种子，弱点种子
   （力口径失败 / 峰值力 >12N / grasp 入口 |yaw|>0.20）逐臂
   在同种子同分布下重跑固定候选 offset，按 placed 优先、
   力次之评分，最优候选（须胜零候选 margin）作该臂节点入口
   特征的 BC 标签；非弱点种子给低权重零标签防漂移。模仿专家
   本身只会学到零残差，标签必须来自结果对照。分布
   `--distribution mixed` 逐种子交替 extended/current
   （extended 起、占比 ≥50%）；候选重跑与基线同分布配对。
   训练/收集种子 <100000，selection 950000 块只做选型，
   judgment 970000 块只做判定（第 5 节纪律）。

## 4. 分层安全（定版）

| 层 | 机制 | 保什么 | 现状 |
|---|---|---|---|
| L0 残差界 | 平移 ≤2cm、dyaw ≤0.15rad，tanh 硬界 + OffsetServo clamp | 模型最大作恶半径 | 已有，lift_dz 已收紧 2cm、place 默认关 |
| L1 offset 速率 | MAX_OFFSET_STEP 积分限幅、add-on 范数 ≤1.0 | 目标不跳变、不 outvote 专家 | 已有 |
| L2 专家动力学 | v35 windup、IK gate、q_step、shield/clamp | 18N 力口径的主力 | 已有（v37 拆分后专家步默认） |
| L3 expert 极端层 | `fmax>=2*F_crush` 或 `df>=25N` 锁存 escape 后撤，迟滞解除 | 尖峰在口径失败前截断 | 已有（v37） |
| L4 policy 极端层 | 残差侧极端防 fell：`fmax>=10*F_crush` 时残差清零并锁存 escape | fell/灾难尖峰兜底，不承担 18N 口径 | env 侧已有 policy 极端锁存；hybrid 步为 expert-lead，包装器侧 force guard（指力 ≥12N 期望残差清零、applied 衰减回专家目标）已实现并入 test_v38 自检 |

口径分工说清：**18N 由专家层（L2/L3）保，L4 只防 fell 级
灾难**。任何"残差开着峰值力系统性高于纯专家"的读数都是
设计失败信号，不许用 L4 阈值下调去掩盖（那是把专家层的活
推给兜底层）。

## 5. 消融 A–F 与判定（定版）

同一批种子配对跑，唯一变量是残差来源。判定组 A–F：

| 组 | 配置 | 回答什么 |
|---|---|---|
| A | 纯专家（residual disabled，逐 bit 专家动作） | 基线 |
| B | 训练残差全开（grasp+lift 节点，place 默认关） | 主方案 |
| C | 零残差（接线活着、输出强制为零） | 接线本身是否改变行为 |
| D | 未训练残差（同架构同 seed 随机初始化） | 增益来自训练还是架构/初始化运气 |
| E | 固定残差（恒定有界偏移，默认半上限正偏移） | 恒定偏置对照 |
| F | 状态打乱残差（训练权重 + 固定特征置换） | 学到的状态映射对照 |

额外归因组（只报读数、不参与锁定判定，也不许替代缺失的
A–F 组）：G grasp-only（训练权重只开 grasp 节点）、
H lift-only（只开 lift 节点）、R 随机残差（同界、同速率、
固定随机种子流）。

- **主指标**：force_success 率（4 盒全 placed 且峰值力 ≤18N），
  placed 率、boxes 分布、peak mean/p95/max、>18N 局数、
  >500N 局数、残差饱和占比、guard 触发计数、相位超时
  log 计数、步数均值/最大值，一并报（`eval_hybrid.py`
  summary 的 verdict.stats / by_mode 均已输出，含 epr_env）。
- **场景两套**（`--distribution`，clutter_env 开关）：
  current 分布测不劣化（curriculum 1：yaw ±0.20、tilt ±0.03、
  槽位 xy ±0.003，默认行为与 v37 前逐位一致），extended
  分布测参与增益（yaw ±0.45、tilt ±0.15、xy 额外 ±0.015
  clip 入 bin，对齐 `skill_cfg.SCENE_TIERS['extended']` 与
  skill_env extended 档；专家弱点集）。只在 current 上
  B≥50% 没有证明力——专家本身 0.95。
- **种子纪律**：selection 块 950000 只用于选型/冒烟（A–F +
  G/H/R 额外组，每组 20 局、两分布）；judgment 块 970000
  用于 1/8 锁定判定，A–F 各 100 局配对（同种子集、预注册、
  跑前冻结权重与开关，一次 `--modes ABCDEF` 调用内配对）。
  judgment 跑完后**任何**改权重/改阈值/改开关都使该判定
  作废，重判须用新种子段（970100 起）并在回传中声明。
- **锁定线（1/8）**，两分布分别判、三条缺一不算锁定：
  1. B 力口径 ≥50%（两分布均然）；
  2. 参与证明：B 严格优于 max(C, D, E, F)（同种子配对）；
  3. B 对 A：extended B>A（严格），current B≥A−5pp
     （100 局即 B 不低于 A−5 局）。
  `eval_hybrid.py` 的 judge() 已按此编码（extended
  max_regress_vs_a=-1、current =5 局）；G/H/R 读数只用于
  归因（哪侧节点有效），不进锁定线。按 115 号分档处置，
  不许事后改线。

## 6. 提交包解耦（不等资产）

资产未发不阻塞以下工作，全部按接口契约先行：

1. `model_policy.py` Hybrid 残差骨架：残差权重 npz 可选加载、
   enabled=False 消融归零、active_nodes 默认 grasp/lift
   （place 默认关）；必需技能权重缺失明确报错，禁止静默
   回退纯脚本（沿用现有纪律）；残差权重缺失时恒零且不得
   宣称模型参与。专家本体 vendored 待资产/判定后接入。
2. `control_policy.py` 接同一专家状态机（40 分线与 60 分线
   共用专家、60 分线多残差层，差异可审计）。
3. `sim_adapter.py` 只留契约面：snapshot 填传感器侧特征
   （rel_pos/forces/grip/phase/位姿估计），apply_command
   映射 14 维动作；用 mock adapter 做离线自检，资产到后
   只填映射、不改策略。
4. MODEL.md 声明：模型参与节点（grasp/lift 残差，place
   默认关）、消融证据（A–F 判定表 + G/H/R 额外归因）、
   orient 降级、药品身份来源、AI 工具使用声明。权重与
   训练记录进 `model/weights/`、`model/records/`。
   `src/identity.py` 已入包（position/manifest/scene_name/ocr，
   非 position 解析失败报错、不静默回退）。

## 7. 风险清单

| 风险 | 触发信号 | 处置 |
|---|---|---|
| 残差与专家相位转移判据打架（offset 延迟转移至超时） | 相位超时计数 B 组显著高于 A 组 | 先看遥测归因；必要时转移判据改看平移后目标，属专家改动、须单独消融 |
| deadbeat 相位 offset 饱和 ~1.5cm，grasp 修正量不足 | 残差饱和占比高且 G 组无增益 | 接受上限或只在 descend stage2 放大；不许突破 2cm cap |
| 残差学成"恒定偏置"（无状态依赖） | F 组 ≈ B 组 | 参与证明失败，查标签/特征，不许靠声明过关 |
| 专家弱点集（大 yaw）残差也救不回 | extended B≤A | 1/8 按 B/C 档处置：缩残差权限（看 G/H 哪侧有效）或纯专家保底 + 残差只作 lift |
| 药品身份未解（哪盒是哪药） | 资产发布后 inspect 才能定 | identity.py 已支持 position/manifest/scene_name/ocr，资产到先跑 inspect 再定 |
| orient 要求未明（官方是否查朝向） | 资产/答疑确认 | 维持降级：异常姿态走专家 fallback，残差不承担 orient |
| 决赛机型 G1 vs GR-3 未定 | 官方确认 | 特征/动作契约机型无关，禁止硬编码 G1 参数 |
| 180s 预算被残差重试吃掉 | B 组步数分布右尾 >9000 | 残差不新增重试逻辑；步数超预算按失败计，不改口径 |

## 8. 外部确认问题清单（向官方/资产发布方确认）

1. 药品身份来源：scene.xml body 命名 / manifest / 位置约定，
   哪一种是权威？备货盒与收纳格对应关系如何给出？
2. 放置是否检查朝向（up/front 容差多少）？异常初始姿态
   （倒置/侧放/倾斜）是否出现在隐藏场景？
3. 隐藏场景的位姿随机范围（yaw/位置/倾斜）与公开场景差多少？
4. 决赛真机机型（Galbot G1 或 Fourier GR-3）何时定？末端/
   夹爪命令字段与限幅、接触力读取方式？
5. 力口径定义：峰值力按单帧 max、哪几个 body 的接触力、
   18N 是否为硬失败线？
6. 模型项参与定义：专家流程 + 学习残差（grasp/lift 节点）
   是否满足"模型参与抓取/搬运/放置决策或控制"？消融证据
   以何种形式提交？
7. 模型项是否允许读取药盒位姿（与运控项同权）？感知输入
   限制（RGB-D/YOLO 是否可用）？
8. 评测机环境：MotrixSim 版本、能否 pip install 声明依赖
   （mujoco/pillow 已 pin）、有无网络？
9. 提交格式：ZIP 结构、入口文件命名、权重文件大小上限、
   AI 工具使用声明的格式要求？
10. 单局时长上限（是否 180s/4 盒）与超时计分方式？

以上问题不阻塞 v38 开发；资产/答疑一到，按序核对并回填
本号与提交包 TODO。
