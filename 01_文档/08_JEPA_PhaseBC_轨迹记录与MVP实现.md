# JEPA Phase B/C 实现说明：交互轨迹记录 + 最小 latent dynamics MVP

> 日期：2026-12-28
> 对应需求：`01_文档/07_JEPA与MPC引入评估_T06后续.md` §4 Phase B / Phase C（§5 触发条件、§4 Phase D 接入判定）
> 新增脚本：`03_matrix_pharmacy/scripts/traj_recorder.py`（Phase B）、`03_matrix_pharmacy/scripts/jepa_latent_mvp.py`（Phase C）
> 未修改 `clutter_env.py`：记录器只读取 ClutterEnv 现有属性（`last_rgb_by_side` / `last_depth_by_side` / `tcp` / `Rtcp` / `grip_q` / `forces` / `tcp_vel` / `held_est` / `gt` / `active` / `held` / `placed` / `milestones` / `focus` / `F_safe` / `kind` 等），env 的 API 与默认行为保持原样。

---

## 1. 文件与职责

| 文件 | 角色 | 依赖 |
|---|---|---|
| `scripts/traj_recorder.py` | 采集成功+失败轨迹 → `npz` 分片 + `index.jsonl`；提供 `load_index / iter_shards / iter_episodes` 只依赖 numpy 的读取 API；`--self-test` 合成数据闭环 | 采集需要 motrixsim 环境（sim venv）；读取/自测只需 numpy |
| `scripts/jepa_latent_mvp.py` | Phase C 最小 action-conditioned latent dynamics MVP：训练、评估、JSON 报告、`--self-test` | 训练/评估需要 torch（CPU 可跑）；`--self-test` 在无 torch 时只跑 numpy 管线检查，有 torch 时额外跑一遍极小 CPU 训练+评估 |
| `01_文档/08_JEPA_PhaseBC_轨迹记录与MVP实现.md` | 本文档（schema / 格式 / 模型 / 指标 / 命令 / 验收） | — |

---

## 2. Phase B：数据 schema

### 2.1 记录约定（时间索引）

每一步 `t` 在 `env.step(a_t)` **之前**记录状态 `s_t`，随后执行 `a_t` 并记录该动作产生的 `reward_t / done_t / events_t`。
因此一条长度为 `T` 的轨迹表示转移 `t = 0..T-2`：`(s_t, a_t) → (s_{t+1}, r_t, event_t)`；最后一步 `T-1` 的动作只记录标签，下一状态不落盘（`done` 为 env 终止标记）。
腕部 RGB-D 使用 env 上一次感知刷新时的帧（`env.last_rgb_by_side/depth_by_side`，每 `--perception-every` 步刷新一次，`frame_step` 记录实际采集步号）。

### 2.2 每步数组字段表（npz 内按时间轴拼接）

| 键 | 形状 / dtype | 含义 | 是否模型输入 |
|---|---|---|---|
| `rgb_right` / `rgb_left` | `(T, H, W, 3)` uint8 | 右/左腕 RGB 降采样帧（默认 160×120） | 是 |
| `depth_right` / `depth_left` | `(T, H, W)` float16 | 右/左腕深度（米），有效 `0<d<=1.5`，`1.5` 表示无效（与 env obs 饱和值一致） | 是 |
| `proprio` | `(T, 34)` float32 | actor 可得本体/接触状态，布局见 §2.3 | 是 |
| `obs` | `(T, 254)` float32 | env 原始 actor 观测（`env.obs`，纯传感器信息，含 prev_action / 时间 / 深度栅格等） | 是（可选） |
| `prev_action` | `(T, 14)` float32 | 上一步实际执行动作 | 是（可选） |
| `action` | `(T, 14)` float32 | 本步实际执行动作（执行前加噪并 clip 到 [-1,1]） | 是（条件输入） |
| `reward` | `(T,)` float32 | env 奖励 | 否（可选辅助目标，MVP 未用） |
| `done` | `(T,)` uint8 | env 终止标记 | 否 |
| `events` | `(T, K)` uint8 | 事件标签（K=10，见 §2.4），由动作 `a_t` 触发 | 否（预测目标标签） |
| `frame_step` | `(T,)` int32 | 腕部帧最近一次被 env 渲染采集的 step 下标 | 否 |
| `gt_pos` | `(T, N_obj, 3)` float32 | **评估侧 GT**：物体世界坐标 | **禁止** |
| `gt_rot` | `(T, N_obj, 3, 3)` float32 | **评估侧 GT**：物体世界旋转 | **禁止** |
| `gt_active` | `(T, N_obj)` uint8 | **评估侧 GT**：物体是否在本局 bin 中激活 | **禁止** |
| `gt_held` | `(T, N_obj)` uint8 | **评估侧 GT**：物体是否正被夹持 | **禁止** |
| `gt_placed` | `(T, N_obj)` uint8 | **评估侧 GT**：物体是否已放置成功 | **禁止** |

> GT 字段只放评估侧，Phase C 绝不会把 `gt_*` 作为模型输入；`--state-gt-objects` 仅供把物体 3D 位置加入**预测目标**（默认关闭）。

### 2.3 `proprio` 34 维布局（index header 的 `proprio_layout` 同步保存）

| 名称 | 下标 | 维度 | 来源（actor 可得） |
|---|---|---|---|
| `right.tcp_base` | 0–3 | 3 | TCP 在基座系坐标（与 env obs 相同） |
| `right.approach_axis` | 3–6 | 3 | 右臂接近轴世界向量 `a_w` |
| `right.closing_axis` | 6–9 | 3 | 右臂闭合轴世界向量 `c_w` |
| `right.grip_q` | 9–10 | 1 | 夹爪关节开度 / 1.703（GRIPPER_CMD_MAX） |
| `right.forces` | 10–12 | 2 | 两指接触力 / 15，clip 到 [0,1.5] |
| `left.tcp_base` | 12–15 | 3 | 同右臂 |
| `left.approach_axis` | 15–18 | 3 | |
| `left.closing_axis` | 18–21 | 3 | |
| `left.grip_q` | 21–22 | 1 | |
| `left.forces` | 22–24 | 2 | |
| `right.tcp_vel` / `left.tcp_vel` | 24–30 | 3+3 | TCP 速度 / 0.5，clip 到 [-2,2] |
| `right.contact` / `left.contact` | 30–32 | 1+1 | 指力最大值 > 0.5 N |
| `right.lift_flag` / `left.lift_flag` | 32–34 | 1+1 | `held_est` active 且 lifted（传感器抬升记忆） |

### 2.4 事件词汇（`event_names`，10 类）

| 事件 | 推导来源（env 现有字段） |
|---|---|
| `grasp` / `lift` / `orient` / `place` / `drop` / `disturb` | `info['milestones']` 相对上一步**新增**的 milestone（每个 milestone 只触发一次） |
| `crush` / `fell` | `info['fail'] == 'crush' / 'fell'`（终止步） |
| `overforce` | 任一臂指力最大值 > 该臂 focus 物体种类的 `F_safe` |
| `contact` | 任一臂指力最大值 > 0.5 N |

> 事件只做标签（预测目标）；env 内部部分 milestone 由 GT 逻辑判定，但标签不进入模型输入。

### 2.5 分片与索引约定

输出目录结构（`--out`）：

```
<out_dir>/
  index.jsonl
  shard_0000.npz
  shard_0001.npz
  ...
```

- **分片**：每 `--shard-episodes`（默认 5）条 episode 或缓冲步数达到 `--shard-steps`（默认 3000）时写一个 `shard_XXXX.npz`（`np.savez`；`--compress` 改用 `savez_compressed`）。
- **npz 内容**：§2.2 的所有时间拼接数组 + `ep_lens` int32 `(n_ep,)`（每局步数）+ `ep_meta` unicode `(n_ep,)`（每局 JSON 元数据）+ `obj_names` unicode `(N_obj,)`（`gt_*` 第二维物体名顺序）。
- **`index.jsonl`**（逐行 JSON，UTF-8）：
  - `{"kind":"header", ...}`：`schema="traj_recorder/v1"`, `version`, `created`, `img_h/img_w`, `act_dim`, `obs_dim`, `proprio_dim`, `proprio_layout`, `event_names`, `obj_names`, `depth_max`, `depth_invalid`, `frame_note`, `gt_note`；
  - `{"kind":"shard", "file", "shard_index", "episodes", "steps", "bytes"}`：每个分片一条；
  - `{"kind":"episode", "shard", "ep_in_shard", "global_ep", "seed", "curriculum", "policy", "noise", "success", "fail", "steps", "return", "phi", "milestones", "placed", "truncated", "events_present", "n_objects"}`：每局一条；
  - `{"kind":"footer", "shards", "episodes", "steps", "bytes"}`：收尾统计。
- **容量上限**：`--max-gb`（默认 20 GiB，`0`=不限）；每局开始前检查"已落盘字节 + 缓冲估算字节"，到量即停。估算：160×120 约 **193 KB/步**（RGB 115 KB + 深度 77 KB + 其余约 1.4 KB），1000 步/局 ≈ 193 MB，20 GiB ≈ 100 局 ≈ 10 万步；128×96 约 123 KB/步。
- **读取 API（只依赖 numpy）**：
  - `load_index(out_dir)` → `{header, episodes, shards, footer, dir}`；
  - `iter_shards(out_dir, only_files=None)` → 逐分片 `(shard_info, data)`，`data` 含拼接数组、`ep_lens`、`ep_meta`（已解析 dict 列表）、`obj_names`；
  - `iter_episodes(out_dir, only_success=None, max_episodes=0)` → 逐局 `{meta, obj_names, <字段数组>}`。

### 2.6 采集行为与参数

- `--policy expert`：脚本专家 `ClutterExpert`；`--policy bc --ckpt <PPOAgent npz>`：加载 `ppo_numpy.PPOAgent`（`--deterministic` 可选确定性动作）。
- `--noise`（默认 0.05）：执行动作前加高斯噪声（`clip` 到 [-1,1]），使 drop / disturb / overforce / crush 等事件出现；`--noise 0` 即纯净专家。
- `--episodes N`：目标局数；`--min-success S` + `--max-episodes M`：成功数不足时继续采到 `M` 上限；`--stop-on-fail`：首局失败即停（配合 `--noise 0` 可只采成功轨迹）。
- `--curriculum`：单值或逗号列表（如 `0,1,2`，按局循环）；`--seed`：第 `i` 局 seed = `seed + i`。
- 失败/截断：env 终止（`fail`=crush/fell/timeout）即停；expert 状态机 `done` 且失败或已过 hold 窗口时提前结束（与 `clutter_expert.py` 一致），此时 `meta.truncated=true`。
- GPU YOLO：默认尝试调用 `train_clutter_rl.start_yolo_gpu` 启动 CUDA worker（`--yolo-py` 指定 YOLO venv python）；`--no-gpu-yolo` 关闭（回退 CPU onnxruntime）。
- `--img-size WxH`（默认 `160x120`）；`--self-test` 不依赖 motrixsim/torch，用合成数据验证落盘 → 索引 → 读取闭环。

---

## 3. Phase C：最小 latent dynamics MVP

### 3.1 输入 / 模型结构（<1M 参数）

- **输入**：双腕 RGB-D（RGB/255 到 [0,1]，深度 0–1.5 m，无效=1.5）+ `proprio`（34 维，按训练集 mean/std 归一化）+ `action`（14 维，原值 [-1,1]）。
- **编码器 `Encoder`**：
  - 共享小 CNN `WristEncoder`（两腕共享权重）：输入 4 通道（3 RGB + 1 depth）→ Conv5×5/16 → GN/ReLU → Conv3×3/32 → GN/ReLU → Conv3×3/48 → GN/ReLU → AdaptiveAvgPool(3×4)（FLOPs/特征数与输入分辨率解耦）→ Linear(576→`feat_dim`，默认 64)；
  - proprio：MLP `proprio_dim→prop_hidden(64)→32`；
  - 融合：`Linear(2*feat_dim+32 → latent_dim)`，`latent_dim` 默认 96（建议 64–128），无归一化层（配合下列方差正则防坍缩）；
  - **EMA 目标编码器** `target_encoder`（online 编码器深拷贝、`requires_grad=False`，每步 `θ_t ← ema·θ_t + (1-ema)·θ_o`，默认 ema=0.99）；默认参数量级：约 5 万（`feat_dim=64, latent_dim=96, hidden=192` 时 encoder≈4.7 万、predictor≈6 万，远小于 1M；脚本会打印并警告 ≥1M）。
- **预测器 `Predictor`**：输入 `[z_t, a_t]` → `predictor_layers`（2 或 3）层 MLP（宽度 `hidden` 默认 192，ReLU）→ 三个头：
  - `delta_head`：latent 增量 `Δz`，rollout 用 `z_{k} = z_{k-1} + Δz`；
  - `state_head`：下一时刻关键状态（归一化空间）。关键状态默认取 actor 可得 proprio 字段：`right.tcp_base(3)+left.tcp_base(3)+right.grip_q(1)+left.grip_q(1)+right.forces(2)+left.forces(2)+right.tcp_vel(3)+left.tcp_vel(3)` = 18 维；若 header 缺少某字段则跳过并在报告 `state_spec.skipped` 列出；`--state-gt-objects` 可把前 `--gt-object-count`（默认 2）个物体 GT 位置（6 维）**仅追加到预测目标**（绝不作输入）；
  - `event_head`：事件 logits（类别 = 数据集 header `event_names` 中实际存在的 10 类，按数据集自动确定）。

### 3.2 训练

- **损失**（总损失 = `latent_weight·L_latent + state_weight·L_state + event_weight·L_event + var_coef·L_var`，默认均 1.0 / 1.0 / 1.0 / 0.1）：
  - `L_latent`：多步 rollout（默认 `--rollout-steps 4`）每步 `MSE(z_k, z*_t+k)`，`z*` 为 EMA 目标编码器输出（no_grad）；
  - `L_state`：每步 `MSE(state_pred_k, state*_t+k)`（归一化关键状态）；
  - `L_event`：每步 `BCEWithLogits(event_logits_k, events_{t+k})`，`pos_weight = clip(训练集负样本数/正样本数, 1, 100)`（类别不平衡权重，正样本为 0 的类权重置 1）；
  - `L_var`：在线编码器 latent 的 VICReg 式方差 hinge `mean(relu(1 − std_batch(z_t)))`，防表征坍缩。
- **数据增强**（纯 torch tensor 操作，`--no-aug` 关闭）：亮度缩放/平移（`--aug-bright 0.15`）、高斯噪声（RGB `aug_noise`、深度 0.2×、proprio 0.5×）、随机遮挡矩形（`--aug-occ-prob 0.3`，边长比例 `--aug-occ-size 0.25`，RGB 置 0、深度置 1.5）。
- **切分**：按采集时间顺序（episode 顺序 = shard/局顺序）切分，后 `--val-frac`（默认 0.2，至少 1 局）为 val，其余 train。
- **优化**：Adam（`--lr` 默认 1e-3）、梯度裁剪 5.0；每 epoch 打印 train/val 分项损失；按固定 val 窗口总损失保留最佳 epoch 权重；`--epochs/--batch-size/--rollout-steps/--windows-per-epoch/--val-batches` 可调；`--device auto|cpu|cuda`。
- **产物**：ckpt（默认 `<out>/ckpt_jepa_mvp.pt`，含 encoder/predictor state_dict、config、state_spec、归一化统计、event_names、pos_weight、训练信息；torch.save，加载时 `torch.load(..., weights_only=False)`）、报告 `<out>/report.json`。

### 3.3 指标定义（对齐 07 文档 §4 Phase C）

| 指标 | 口径 |
|---|---|
| **a. 动作敏感性** | 固定 `--sens-samples` 个 val 状态 `z_t`，每状态采样 `--sens-actions` 个随机动作 `U(-1,1)^14`，预测一步 `z_{t+1}=z_t+Δz` 与下一状态。报告：`latent_pairwise_dist_mean`（不同动作预测 latent 两两 L2 距离均值）、`latent_dev_from_mean`、`latent_delta_norm_mean`、`state_std_norm_mean`（不同动作预测归一化状态的标准差均值）、`state_dev_raw_mean`。阈值：`--sens-latent-min 1e-3` 且 `--sens-state-min 1e-4`。 |
| **b. 多步滚动误差 vs 复制上一帧基线** | 在 val 上对每个 horizon `h∈--eval-horizons`（默认 1,2,4,8）采样 `--eval-samples` 个起点，用真实动作序列 rollout `h` 步（teacher-forced actions），比较：① **latent 空间**：模型 `z_hat_k` 与 online 编码器真值 `z_{t+k}` 的 MSE，基线为复制 `z_t`；② **状态空间**：归一化关键状态 MSE（模型/复制），并报告还原物理单位后的整体 raw RMSE。`beats_baseline = (latent_mse_model < latent_mse_copy) 且 (state_mse_norm_model < state_mse_norm_copy)`；同时给出 `*_improvement = copy/model`。无该 horizon 的可用数据时记为 `skipped`。（MVP 无像素 decoder，不做像素 MSE，口径以 latent + state 为准；见 §3.3 备注。） |
| **c. 事件预测 F1** | 1 步预测 sigmoid 概率，逐类计算 support / precision / recall / F1@阈值 0.5（`--f1-threshold`），另给 best-threshold F1 作为参考上界；`grasp/drop/crush` 为目标类，逐类输出状态：`evaluated` / `insufficient_val_support`（val 支持数 < `--f1-min-support`，默认 5）/ `no_val_support`。不平衡处理：loss 用 pos_weight；宏/微 F1 只在 val support>0 的类上汇总（零支持类不参与聚合、单独列出）。 |
| **d. 候选动作排序（MPC 离线代理）** | 每个 val 起点构造 `--n-candidates`（默认 8）个候选：第 0 个为真实动作，其余一半 `U(-1,1)^14`、一半真实动作 + `0.35·N(0,1)` 扰动（clip）。模型对每个候选预测一步 latent/状态/事件：① **状态一致性**：按"预测下一 (latent, 归一化状态) 与真实下一 (latent, 状态) 的负平方距离"打分，统计真实动作的 Top-1 / MRR / 平均排名，和随机候选基线（Top-1=1/M、MRR=mean(1/k)、平均排名=(M+1)/2）比较；另给 latent-only / state-only 分项；② **事件一致性**：在真实发生某事件的 step 上，按预测事件概率排序，统计真实动作排名（逐类 + 汇总）。阈值：`--rank-min-anchors`（默认 8），Top-1 与 MRR 均高于随机基线才判过。 |

> 备注：b 的"复制上一帧"基线在 latent 空间即 `z_t` 重复，在状态空间即 `state_t` 重复；两个空间都要求优于基线（`pass_definition` 写入报告）。若后续发现 latent 目标噪声大导致 latent copy 过强，可在 Phase D 前调整编码器/目标（如 L2 normalize、InfoNCE 辅助）后再评，不应放宽口径。

### 3.4 验收门槛（默认值，均可在 CLI 覆盖）

- **a**：`latent_pairwise_dist_mean ≥ 1e-3` 且 `state_std_norm_mean ≥ 1e-4`。
- **b**：每个有数据的 horizon 上，latent MSE 与归一化状态 MSE 均严格小于复制基线。
- **c**：`grasp/drop/crush` 中 schema 存在的每一类，val support ≥ 5 且 F1@0.5 ≥ 0.5；任一目标类无 val 支持或支持不足则 `c=false`（说明需要更多轨迹）。
- **d**：状态一致性 Top-1 > 1/M 且 MRR > 随机基线，锚点数 ≥ 8；事件排序一致性作为参考项输出（不强制进 overall）。
- **overall_pass** = a ∧ b ∧ c ∧ d（详见报告 `acceptance.pass_definition`）。报告 JSON 同时保留全部原始数值，便于人工复核。

---

## 4. LAPTOP 完整运行命令（采集 → 训练 → 评估 → 报告）

> 约定（见 `01_文档/00_环境配置说明.md` / `02_其他电脑接入指南.md`）：仓库 clone 到本地 SSD，如 `D:\work\pharmacy`；`<SIM_PY>` = sim venv（Python 3.13 + motrixsim 1.0.0，无 torch）；`<TORCH_PY>` = yolo venv（Python 3.12 + torch CUDA，如 `torch 2.7.1+cu128`）。不要把 `.venv`、日志、数据集提交到 git（`logs/` 已忽略）。

```powershell
cd D:\work\pharmacy\03_matrix_pharmacy

# 0) 快速自检（任意环境即可；有 torch 时 Phase C 自检会多跑一遍极小 CPU 训练+评估）
& '<SIM_PY>'   scripts\traj_recorder.py  --self-test
& '<TORCH_PY>' scripts\jepa_latent_mvp.py --self-test

# 1) 采集 expert 成功+失败轨迹（sim venv；默认 160x120，20 GiB 上限；--noise 0.05 产生扰动/失败事件）
& '<SIM_PY>' scripts\traj_recorder.py --policy expert --episodes 40 --min-success 20 --max-episodes 80 `
    --curriculum 2 --noise 0.05 --img-size 160x120 --max-gb 20 `
    --out logs\jepa\traj_expert_160x120 --yolo-py '<YOLO_PY>'

# 1b) 可选：纯净成功轨迹（无噪声，失败即停；用于对比/更多成功样本）
& '<SIM_PY>' scripts\traj_recorder.py --policy expert --episodes 30 --noise 0.0 --stop-on-fail `
    --curriculum 0,1,2 --img-size 160x120 --out logs\jepa\traj_expert_clean --yolo-py '<YOLO_PY>'

# 1c) 可选：BC 策略轨迹（用于覆盖 BC 闭环访问分布）
& '<SIM_PY>' scripts\traj_recorder.py --policy bc --ckpt logs\clutter_rl\<run>\ckpt_bc.npz `
    --episodes 20 --noise 0.05 --deterministic --curriculum 2 --img-size 160x120 `
    --out logs\jepa\traj_bc --yolo-py '<YOLO_PY>'

# 2) 训练 + 评估 + 写报告（torch 环境；默认按采集时间顺序最后 20% 作 val）
& '<TORCH_PY>' scripts\jepa_latent_mvp.py `
    --data logs\jepa\traj_expert_160x120 `
    --out logs\jepa\run_mvp_20261229 `
    --device cuda --epochs 30 --batch-size 16 --lr 1e-3 `
    --latent-dim 96 --rollout-steps 4 --val-frac 0.2
# 报告/ckpt 默认: logs\jepa\run_mvp_20261229\report.json / ckpt_jepa_mvp.pt（可用 --report / --ckpt-out 覆盖）

# 3) 查看验收结果与关键指标
$r = Get-Content logs\jepa\run_mvp_20261229\report.json -Raw | ConvertFrom-Json
$r.acceptance | ConvertTo-Json -Depth 6
$r.metrics.action_sensitivity | ConvertTo-Json -Depth 4
$r.metrics.rollout | ConvertTo-Json -Depth 4
$r.metrics.events_f1.per_class | ConvertTo-Json -Depth 4
$r.metrics.candidate_ranking.state_consistency | ConvertTo-Json -Depth 4
```

**可选参数提示**
- 显存/内存有限（16 GB RAM）：数据加载会把选中分片读入内存（160×120 约 193 MB/1000 步·局）。用 `--img-size 128x96` 采集可降到约 123 MB/局·千步；训练时可用 `--max-shards N` / `--max-episodes N` 限制加载量；CPU 冒烟用 `--device cpu --epochs 2 --windows-per-epoch 64 --batch-size 8`。
- 只评估部分类别/事件：事件类别由数据 header `event_names` 自动确定；目标类固定 `grasp/drop/crush`，若某类在 val 无支持，报告会标 `insufficient_val_support`/`no_val_support`，应增加采集局数。
- 跑完把 `logs\jepa\` 下的数据/ckpt/报告按协作文档拷到网盘 `N:\具身智能项目\03_matrix_pharmacy\logs\...` 共享，不要 `git add`。

---

## 5. 验证状态（待 LAPTOP 实跑填写）

**本机已执行（2026-12-28，Windows / Python 3.10.11 / torch 2.14.0+cu126 可用，无 motrixsim）**
- `python -m py_compile scripts\traj_recorder.py scripts\jepa_latent_mvp.py`：通过。
- `python scripts\traj_recorder.py --self-test`：通过（合成 5 局 / 3 分片 / 60 步落盘→索引→读取闭环；structured 合成数据含 grasp 事件）。
- `python scripts\jepa_latent_mvp.py --self-test`：通过（numpy 指标函数 + 合成 8 局数据管线 + torch CPU 2 epoch 极小训练/评估/报告往返，指标均有限；rollout 4 个 horizon 均可评估）。
- 合成数据上的小规模试跑（非真实数据、不构成验收结论）：训练能收敛、状态 MSE 优于复制基线、候选排序优于随机基线；latent MSE 在玩具数据上未优于复制基线。**真实 motrixsim 采集、真实轨迹指标、GPU 训练、Phase B/C 正式验收数字全部待 LAPTOP 实跑填写。**

| 待填项 | LAPTOP 实跑值 |
|---|---|
| 采集命令行 / 局数 / 成功-失败数 / 总步数 / 磁盘大小 | 待 LAPTOP 实跑填写 |
| 事件支持数（grasp/drop/crush/…） | 待 LAPTOP 实跑填写 |
| a 动作敏感性（latent_pairwise_dist_mean / state_std_norm_mean） | 待 LAPTOP 实跑填写 |
| b rollout MSE（模型 vs 复制基线，1/2/4/8 步） | 待 LAPTOP 实跑填写 |
| c 事件 F1（grasp/drop/crush，F1@0.5 / best / support） | 待 LAPTOP 实跑填写 |
| d 候选排序（Top-1 / MRR / 平均排名 vs 随机基线） | 待 LAPTOP 实跑填写 |
| `acceptance.overall_pass` 与未通过项原因 | 待 LAPTOP 实跑填写 |

**本机未实测路径**（仅静态检查/代码完整）：真实 `ClutterEnv` 采集（`record_real`，依赖 motrixsim + 感知/YOLO 链路）、BC ckpt 加载采集、`--device cuda` 训练路径、真实数据上的 checkpoint 加载。

---

## 6. 已知限制

1. **RNN/GRU 未实现**：预测器为 2–3 层 MLP（按 MVP 最小实现，07 文档允许 MLP 或 GRU）；多步 rollout 仅靠 latent 递推，不显式建模历史。
2. **像素空间指标缺失**：MVP 无 decoder，b 的口径为 latent + 关键状态；图像空间仅通过编码器输入间接评估。
3. **腕部帧刷新率**：记录的是 env 最近一次感知刷新帧（每 `perception_every` 步一次），相邻若干步的 RGB-D 会重复；`frame_step` 标注真实采集步号。
4. **数据加载内存**：Phase C 把选中分片读入 RAM（npz 不支持 memmap），大数据集需 `--max-shards/--max-episodes` 或较小 `--img-size`。
5. **事件标签来源**：部分 milestone（drop/disturb/place 等）由 env 内部 GT 逻辑判定（作为标签可用，但训练输入严格只用 actor 观测 + 动作）；`gt_*` 数组与模型输入隔离。
6. **候选排序为离线代理**：d 是离线一致性指标，不等价于仿真闭环 CEM/MPC 收益；真正的规划收益需 Phase D 在仿真中评估。

---

## 7. Phase D 接入判定条件摘要（来自 07 文档 §4–§5）

满足以下条件再投入 Phase D（并在接入前用上面报告做决策依据；**先看 Phase A 修复后基线是否达标**）：
1. **触发条件**（07 §5 满足任一条）：Phase A 修复后 c0 达标但 c1/c2 或换位/遮挡失败，失败分析指向视觉表征/接触动态预测；或短视野预测（避免掉落/压碎/超力）是明确瓶颈（事件 F1 低）；或 MPC 阶段需要可查询的动力学模型。
2. **本 MVP 验收参考**：先要求 a（动作敏感）、b（多步优于复制基线）、c（grasp/drop/crush F1 达门槛）通过；d 的候选排序优于随机基线作为接入 MPC 的参考信号。
3. **接入方式按收益决定，不预设**：A 辅助表征（latent 作为 actor 额外输入/辅助损失，小规模消融且不改 ckpt 兼容）；B latent MPC（latent 空间 CEM 短视野规划 + 现有 14 维动作接口，与 BC/PPO 做残差/候选评分）；C 动作块/扩散策略（若瓶颈是高频抖动与长视野信用分配）。只有视觉泛化/接触预测被证明是主要瓶颈时，才考虑更大视频预训练模型（8 GB 显存下冻结特征或蒸馏小模型）。
