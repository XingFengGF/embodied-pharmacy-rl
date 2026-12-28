# Embodied Pharmacy — 双臂药房药品取放与收纳（项目原样公开版）

> 本仓库是项目的**原样公开版**：代码、文档、配置、协作脚本与数据采集脚本均按项目现状直接发布，未对路径、内网地址、机器名或机器用户名做逐字替换。
> 仅剔除了两个含真实访问令牌的本地凭据文件（`.switchboard/local.json`、`.claude/settings.local.json`），详见文末说明。
> 模型权重、采集数据集、3D 资产与训练日志未包含在仓库中（体积原因），但相关脚本与配置全量保留。

---

## 1. 背景

这是一个面向**药店货架场景**的具身智能操作项目，目标是用双臂机器人在杂乱的药品容器中完成识别、抓取、姿态调整与归位收纳。

- **仿真平台**：MotrixSim 1.0.0（物理步长 `dt = 0.004 s`，5 substeps / 控制步 → 50 Hz 控制）
- **机器人**：Galbot G1（双臂 + 固定轮式底盘，27 个 actuator，仅仿真）
- **场景**：根据真实药店布局构建的 MJCF 场景（4 个交互货架 × 3 层 = 12 个目标 slot，60 个可交互药品 body：40 药盒 + 20 药瓶，正面朝 −Y，Z 轴向上，单位米；药盒/药瓶包装为程序化生成的虚构中文标签，不含真实品牌）
- **视觉链路**：双腕 RGB 640×480 + raycast 深度 64×48（4 通道 `[z, X, Y, Z]` 世界命中点）→ YOLO 检测（GPU worker）→ bbox 内点云反投影 → 已知形状拟合（中心 / up / front）→ 双相机融合物体地图 → 显式基座系三维坐标 + 6×8 深度栅格 + 关节/夹爪状态 + 上步动作 → **254 维 actor 观测**
- **动作空间**：14 维（双臂末端增量 + 夹爪控制）；非对称 actor-critic，**critic 额外消费 34 维 GT 状态**（训练期可用，actor 严格不可见）
- **训练流水线**：专家脚本 → BC 热启 → DAgger → PPO（也做过纯 RL 从零起步的对照 run22/run23）
- **算力约束**：单卡 RTX 5060 8 GB / 16 GB RAM；5 个仿真 worker + YOLO GPU worker 约占用 6.3 GB 显存。MotrixSim 1.0.0 的 GPU 物理后端在该卡（sm_120 / Windows）会因 Warp AOT preload 触发 access violation，因此**物理仿真固定 CPU，GPU 仅用于渲染与 YOLO 推理**。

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

### 3.3 已实施的修复与待验证结论

`01_文档/07_JEPA与MPC引入评估_T06后续.md` 与 `01_文档/08_T12_修复后闭环验收与对照口径.md` 记录了最新状态：

- **奖励重塑**：`phi1` 0.25→0.60 m、`phi2` 接触门限 0.07→0.12 m；`R_PATH` 0.6→0.08/m、`R_NO_GRASP` 0.05→0.20、`GRASP_GRACE_STEPS` 150→60、`R_TIME` 0.03→0.01；过力惩罚改为连续比例。
- **DAgger 闭环选模**：每轮后在闭环确定性评估上按 `(success_rate, return)` 决定接受/回滚，不再用开环 MSE 选快照。
- **PPO 稳定化**：`ent_coef` → 0.01、`log_std` 下界 clamp 到 −0.7（σ ≥ 0.50）、BC/DAgger 后启用 `β·KL(π‖π_ref)` 锚定（默认 β=0.5），日志新增 `kl_ref`。
- **当前待办**：新训练 `run_20261228_111307`（c0 / 400 步）及同口径 100 局 held-out 评估尚待在具备仿真/GPU 的主机上完成。**Phase A 门槛**：c0 成功率 ≥ 30%，或至少抓取/抬起率显著非零且 φ 明显上升；否则继续调奖励与探索，暂不进入 JEPA 阶段。

---

## 4. 仓库内容（原样目录结构）

```
README.md                              本文件（背景 / 目标 / 问题 / 说明）
00_README_迁移说明.md                   迁移与目录说明
AGENTS.md, CLAUDE.md                    协作 agent 说明
01_文档/                                设计、Sprint 0 审计、环境配置、接入指南、T-02/T-03/T-04/T-06/T-12 报告与方案
03_matrix_pharmacy/
  README.md, CREDITS.md                 场景说明与素材来源
  mjcf/                                 MJCF/XML 场景定义（含 pharmacy_clutter、G1 场景）
  scripts/                              核心实现：
    clutter_env.py                      50 Hz 双臂杂乱抓取环境、观测/奖励/事件
    clutter_expert.py                   专家策略
    perception_yolo.py                  双腕 RGB-D + YOLO + 深度反投影 + 形状拟合 + 融合
    ppo_numpy.py                        NumPy PPO（含 log_std 下界与 KL 锚）
    train_clutter_rl.py                 BC / DAgger / PPO 主训练流水线
    rl_workers.py, yolo_gpu_worker.py   并行 worker 与 GPU 推理 worker
    eval_clutter.py, eval_clutter_policy.py, eval_perception_accuracy.py
                                        100 局 held-out 评估、策略评估、感知精度评估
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
- 本仓库**不含**预训练权重、采集数据集与 3D 模型资产，无法直接开箱训练；可按场景/配置说明自行准备数据与资产，或直接阅读代码与评估报告了解实现与问题定位。

---

## 6. 剔除内容说明

为保证协作凭据不泄露，仅剔除了两个含真实令牌的本地凭据文件：

- `.switchboard/local.json`（含 `cloneToken` / `machineToken`）
- `.claude/settings.local.json`（含 `SWITCHBOARD_CLONE_TOKEN`）

其余所有文件（含 `.switchboard/config.json`、`hook.mjs`、IDE 与 MCP 配置、环境配置与接入指南、协作说明）均按原样保留；这些配置中的鉴权字段均使用环境变量占位符，不含真实密钥。

> 本仓库用于技术交流与问题讨论，未附加开源许可证；未经作者许可请勿商用或再分发。若你希望复现实验或讨论上述瓶颈，欢迎通过 GitHub Issue 交流。
