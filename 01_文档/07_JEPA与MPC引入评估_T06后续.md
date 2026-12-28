# JEPA / 世界模型 / MPC 引入评估（T-06 坍缩修复之后）

> 日期：2026-12-28
> 背景：T-02 基线（run23）0/100 成功、动作近乎常量；新跑 run_20261228_110016 显示 BC 开环拟合好（train mse 0.077 / val 0.0056）但闭环 0/6，DAgger 0/6，PPO 继续坍缩。用户要求：先解决策略坍缩，并评估是否该引入 JEPA 等来改进。
> 相关：`01_文档/embodied_robotics_yolo_ppo_rgbd_jepa_mpc_execution_plan.md` §7–§9、`01_文档/04_T06_BC_PPO_瓶颈分析与下一轮训练方案.md`

---

## 1. 结论（TL;DR）

1. **策略坍缩不是表征问题，现阶段不应把 JEPA / 大世界模型作为主线替换。** 直接原因已定位为三处可修复的训练问题（奖励死区与路径惩罚过重、DAgger 用开环 MSE 选模导致拒绝纠正行为、PPO 熵系数过小且 log_std 无下界导致塌缩到近常量动作），本轮已按 T-06 方案改掉并重跑（见 §3）。
2. **JEPA / latent world model 值得做，但应放在"坍缩修复并拿到非零基线之后"作为并行的 Phase C 小实验**，先做最小 action-conditioned latent dynamics MVP（按执行计划 §8），用验收指标决定是否接入 actor 或 MPC，而不是一次性引入 V-JEPA 2 这类大模型。
3. 如果目标是"低维观测下的控制改进/样本效率"，**TD-MPC2 风格的 latent MPC / 世界模型 RL 比 JEPA 更贴近当前问题**；JEPA 的价值主要在**高维视觉表征与动作条件预测**（wrist RGB-D、遮挡、接触动态），等基线证明视觉/预测是瓶颈时再上。

---

## 2. 为什么现在不先引入 JEPA

| 证据 | 说明 |
|---|---|
| 观测已是 254 维紧凑向量 | 含双腕 3D 目标坐标、6×8 深度栅格、关节/夹爪状态、上步动作；不是原始像素。BC 在专家数据上 train mse 0.077 / val 0.0056，说明网络容量与表征足以拟合专家动作 |
| 闭环 0/6 vs 开环 mse 0.0056 | 典型 compounding error + 选模错误：DAgger 用"对 clean BC 数据的 MSE"选快照并回滚，把 DAgger 想加入的纠正行为又删掉了 |
| 奖励死区 | 旧 phi1 尺度 0.25 m（起点距物体 0.3–0.6 m 时 φ≡0）、R_PATH=0.6/m 压过接近奖励（向目标移 1 cm 得 +0.15、路径罚 −0.006/步 × 多步）、R_NO_GRASP 宽限 150 步、过力惩罚二值阶跃 → "不动"比"探索"更优 |
| PPO 塌缩机制 | ent_coef 0.003 过小、log_std 无下界（可降到 exp(−3)=0.05）、纯 RL 无 BC 锚点 → 策略快速收敛到常量动作，且评估选 best 只看 (sr, rm) 容易停在 0 分平台 |
| 算力约束 | RTX 5060 8 GB / 16 GB RAM；V-JEPA 2（1B+ 参数）无法在此微调；当前训练 5 env + YOLO GPU worker 已占 ~6.3 GB 显存 |

结论：JEPA 解决的是"高维视觉表征/动力学预测"问题，而当前失败发生在"奖励设计 + 模仿学习选模 + PPO 稳定化"，换表征不会自动修复这些。

---

## 3. 本轮已实施的坍缩修复（T-06 方案落地）

改动文件：`03_matrix_pharmacy/scripts/clutter_env.py`、`train_clutter_rl.py`、`ppo_numpy.py`（已通过 `compileall` 门禁，冒烟测试通过）。

1. **奖励重塑**（`clutter_env.py`）
   - `phi1` 接近尺度 0.25 → 0.60 m；`phi2` 接触门限 0.07 → 0.12 m（起点就有 φ 梯度）
   - `R_PATH` 0.6 → 0.08 /m；`R_NO_GRASP` 0.05 → 0.20；`GRASP_GRACE_STEPS` 150 → 60；`R_TIME` 0.03 → 0.01
   - 过力惩罚改为按相对超力比例 `R_OVER_FORCE * clip((fmax − f_safe)/f_safe, 0, 1)`，不再是二值阶跃
2. **DAgger 闭环选模**（`train_clutter_rl.py`）
   - 去掉"对 clean BC 数据的 MSE ≤ 1.15× 才保留"的回滚；改为每个 DAgger 轮次后在闭环评估（`--dagger-eval-episodes`，默认 3 局确定性）上比较 `(success_rate, return)`，变好才接受，否则回滚到最佳策略；DAgger 的 `fit_policy` 不再用 clean demos 的 MSE 选快照
3. **PPO 稳定化**（`ppo_numpy.py` / `train_clutter_rl.py`）
   - `ent_coef` 0.003 → 0.01；`log_std` 下界 clamp 到 −0.7（std ≥ 0.50）
   - 新增 **KL 锚定**：BC/DAgger 结束后 `agent.set_reference()` 快照参考策略，update 中对 actor 均值加 `β·KL(π‖π_ref)` 惩罚（`--kl-ref`，默认 0.5；纯 RL 从零开始时不启用），日志新增 `kl_ref`
   - `eval_every` 4 → 2、`episodes_per_update` 8 → 12、`dagger_iters` 1 → 2；best ckpt 仍按闭环 `(sr, rm)` 保存
4. **新训练**：`run_20261228_111307`（curriculum 0，max_steps 400，workers 5，GUI + 监控窗口），用于先验证 c0 能否学出非零抓取/放置。

**验收门槛（Phase A）**：c0 held-out 100 局成功率从 0% 提升到 ≥30%，或至少 grasp/lift 率显著非零且 φ 明显上升；否则回到奖励/探索继续调，不进入 JEPA 阶段。

---

## 4. JEPA / 世界模型路线（建议分阶段，对齐执行计划 §7–§9）

### Phase B：数据记录（1–2 天，可与 Phase A 并行）
按执行计划 §8.1 记录交互轨迹（成功 + 失败）：wrist RGB-D（建议 128×96 或 160×120）、proprio、上一动作、动作、奖励、事件（grasp/lift/place/drop/disturb/crush/over-force）、GT 只放评估侧。落盘为 `npz` 分片 + 索引 `jsonl`，总量控制在几十 GB 内。

### Phase C：最小 latent dynamics MVP（先不上大模型）
- 输入：双腕 RGB-D（小分辨率）+ proprio + action（14 维）；输出：下一时刻 latent 增量 + 关键状态（TCP、夹爪、物体 3D/姿态）+ 事件 logits。
- 编码器：小型 CNN（<1M 参数）或冻结的轻量视觉骨干（如 DINOv2-S / 自训小 ViT），latent 维度 64–128；预测器 2–3 层 MLP/GRU。
- 训练：多步 rollout 预测损失（latent + 事件 + 状态），数据增强（亮度/遮挡/噪声），按时间切分 train/val。
- 验收（对应计划 §8.3）：
  1. 动作敏感性：固定状态换不同动作，预测 latent/状态应显著变化（不是忽略动作的恒等映射）；
  2. 多步滚动误差（1/4/8 步）明显优于"复制上一帧"基线；
  3. 事件预测 F1（grasp/drop/crush）达到可用水平；
  4. 若用于候选动作排序（CEM/MPC），在仿真中比随机/BC 基线有提升。

### Phase D：接入方式选择（按收益决定，不预设）
- **A. 辅助表征**：把 latent 作为 actor 额外输入或辅助预测损失，先小规模消融（不改 checkpoint 兼容性）。
- **B. Latent MPC**：在 latent 空间用 CEM 规划短视野动作序列（配合现有低维动作接口），与 BC/PPO 策略做残差/候选评分。
- **C. 动作块/扩散策略**：若问题是高频抖动与长视野信用分配，ACT / Diffusion Policy 往往比 JEPA 更直接。
- 只有当"视觉泛化/接触预测"被证明是主要瓶颈时，才考虑更大的视频预训练模型（V-JEPA 2 等）；在 8 GB 显存上建议冻结特征或蒸馏小模型。

### 参考开源与取舍
- **LeJEPA**（2025，理论化 JEPA 训练，适合小数据/小模型）— 可借鉴损失设计，不直接上大规模。
- **DINO-WM**（在 DINOv2 patch 特征上做世界模型）— 与 Phase C 最接近，可参考其 latent 预测与规划接口。
- **V-JEPA 2**（Meta，1B+）— 表征强但显存/数据要求高，8 GB 卡不适合微调，可离线提特征或蒸馏。
- **TD-MPC2 / PLDM** — 低维观测下的 latent 世界模型 + MPC/扩散规划，若目标是控制性能提升，优先评估 TD-MPC2 风格（比 JEPA 更直接对接 PPO/MPC）。
- **ACT / Diffusion Policy** — 模仿学习侧的强基线，适合作为 BC 失败后的对照。

---

## 5. 触发"正式引入 JEPA"的判断条件

满足任一条再投入 Phase C 之后的资源：
1. Phase A 修复后 c0 达标，但 c1/c2 或换位/遮挡场景失败，且失败分析指向**视觉表征或接触动态预测**而非策略/奖励；
2. 需要**短视野预测**来避免掉落/压碎/超力（事件预测 F1 是明确瓶颈）；
3. 计划中的 MPC 阶段需要可微/可查询的动力学模型。

在此之前，优先级是：修复后的基线训练与评估（T-06/本轮修复）→ 数据记录（Phase B）→ MVP 小模型（Phase C）。

---

## 6. 变更与运行记录

- 代码改动（待合入 `switchboard/live`）：`clutter_env.py`（奖励重塑）、`train_clutter_rl.py`（DAgger 闭环选模 + PPO 默认参数 + KL 锚 + 日志）、`ppo_numpy.py`（ent_coef=0.01、log_std 下界、KL 参考策略）。
- 新训练：`E:\具身智能项目、\matrix_pharmacy\logs\clutter_rl\run_20261228_111307`（c0 / max_steps 400 / GUI 监控），日志 `console.log`、`metrics.csv`。
- 冒烟测试：`logs/clutter_rl/_smoke_fix`（无 GUI，1 update）验证 DAgger 回滚、KL 锚、best ckpt 保存均正常。
- Phase B/C 实现（`traj_recorder.py` 轨迹记录 + `jepa_latent_mvp.py` 最小 MVP）与 LAPTOP 运行命令见 `01_文档/08_JEPA_PhaseBC_轨迹记录与MVP实现.md`。
