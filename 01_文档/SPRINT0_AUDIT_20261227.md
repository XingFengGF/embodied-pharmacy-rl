# Sprint 0 现状审计报告（对应《药品取放与收纳：现有方案优化及 JEPA–MPC 新支线实施规范》）

> 日期：2026-12-27
> 审计方式：只读静态审计 + 资产/日志核对；**未修改任何代码、权重、配置或数据，未启动训练**。
> 标注约定：**[证实]** = 代码/文件/日志直接可证；**[推测]** = 基于代码结构或日志推断；**[未知]** = 仓库内无证据。

---

## 1. 工程定位与运行环境

| 项 | 现状 | 证据 |
|---|---|---|
| 主工程 | `E:\具身智能项目、\matrix_pharmacy` | 目录结构 |
| 仿真环境 Python | `D:\matrix sim\motrixsim\.venv\Scripts\python.exe`（numpy / mujoco / motrixsim 1.0.0 / onnxruntime CPU / scipy / PIL / matplotlib） | README §7、脚本注释 [证实] |
| YOLO 环境 Python | `D:\具身智能项目、\medicine_yolo\.venv\Scripts\python.exe`（torch 2.7.1+cu128、ultralytics 8.3.253、onnxruntime-gpu） | `scripts/train_clutter_rl.py:369` [证实] |
| 机器人 | 仅 **Galbot G1**（双臂 + 固定轮式底盘）；仓库中未发现 Fourier GR-3 相关内容 | 全脚本 grep 无匹配 [证实] |
| 版本控制 | 工程目录 **无 `.git`**，且本机 `git` 命令不可用；版本基线靠独立目录 + `models_yolo_motrix_datasets_20261226.zip`（1.58 GB）快照 | [证实] |
| 当前是否有训练在跑 | 无（`Get-Process python` 为空；run23 控制台以窗口关闭结束） | [证实] |

---

## 2. 与计划文档前提的关键差异（先看这一节）

计划文档 §0.1 的部分前提已经过时，若按文档字面执行会做重复工作：

1. **"YOLO 输出二维检测框进入 PPO" → 已不是现状。**
   当前 actor 观测已经是 **双腕 RGB-D + YOLO 三维定位**：深度反投影 → bbox 内点云 → 已知形状拟合 → 物体中心/up/front → 双相机融合物体地图 → 显式基座系三维坐标 + 6×8 深度栅格 + 抓取点相对坐标进入 254 维观测。**[证实]**
   → 计划 Sprint 1/2 的"RGB-D 三维目标定位"主链路已实现，**缺的是独立精度评估报告与实机可替代性验证**，不是重新实现。
2. **"PPO 直接与仿真环境交互训练" → 只有 run20–23 是纯 PPO。**
   主流水线为 专家脚本 → BC → DAgger → PPO（非对称 actor-critic，critic 额外吃 34 维 GT）。纯 PPO 从零训练（run22/23）到目前仍是 0 成功、0 抓取。**[证实]**
3. **"任务：药品取放与收纳" → 当前 clutter 任务是"双臂从乱堆容器中抓取→调正→放到各自目标垫，6 件全放完才成功"。**
   药品摆放方式实际为 **2 列 × 3 行规则排布 + 小抖动**，不是设计文档里的随机堆叠；无质量/摩擦逐回合随机化（质量烘焙在 XML 中）。**[证实，见 §4.3]**
4. **奖励/成功阈值以代码为准，与 `docs/CLUTTER_RL_TECHNICAL_DESIGN.md` v1（12-25）已有大量出入**（动作 10→14 维、夹力阈值、阶段势函数、里程碑奖励等）。设计文档已落后于代码。**[证实]**

---

## 3. 当前真实数据流（阶段 A1）

```
MotrixSim (dt=0.004s, 5 substeps/控制步 → 50Hz 控制)
 ├─ right_wrist_camera (RGB 640×480) ─┐
 ├─ left_wrist_camera  (RGB 640×480) ─┤→ letterbox 640×640, /255, CHW
 ├─ right/left_wrist_camera_depth     │        │
 │    (raycast 64×48, 4通道[z,X,Y,Z]世界命中点)  ▼
 ├─ joint pos / gripper joint pos     │   YOLO med4_det (GPU worker, 批推理)
 ├─ 指节接触力 (link net contact forces) │        │ 4类: bottle/box/cabinet/gripper
 └─ 相机位姿 model.get_camera_poses()  │        ▼
                                       └→ WristPerception.estimate():
                                          点云(世界系) + bbox 过滤 + 实例聚类 +
                                          已知形状拟合(PCA/圆柱/长方体) +
                                          绿色正面标记 → front + 时序跟踪
                                                │
                                                ▼
                                       双腕融合物体地图 obj_map
                                       (0.05m 匹配 / 5帧中值 / 同侧优先 / 去重)
                                                │
                                                ▼
                                  _build_obs() → actor obs 254 维
                                  (+34 维 GT → critic obs 288 维)
                                                │
                                                ▼
                               PPOAgent (NumPy MLP 254→128→128→14, tanh)
                                                │
                                                ▼
                                  action 14 维 [-1,1]
                                                │
                                                ▼
                            双 7-DOF IK (mujoco 运动学, 每臂独立)
                            solve_R(iters=6, lam=0.05) → 7 关节位置指令
                            + 夹爪指令 0..1 → 执行器 0..1.703
                                                │
                                                ▼
                             model.step × 5 → 更新 proprio / 接触力 / 感知 / 奖励
```

### 3.1 观测 schema（actor `OBS_DIM = 254`，`clutter_env.py:84, 1030-1210`）[证实]

| 分组 | 维度 | 内容 / 归一化 |
|---|---|---|
| 每臂本体（×2） | 24 | TCP 基座系位置/0.60?（代码未除，直接 `_base_frame(tcp)`）；approach 轴 3、closing 轴 3；夹爪开度/1.703；两指接触力/15（clip 1.5） |
| 每臂主目标（×2） | 30 | valid、kind(盒=1)、目标相对 TCP 在 approach/closing/normal 三轴分量、up 3、front 3、front_conf、conf、点数≥4 标志、staleness（15 维/臂） |
| 每臂腕部视图摘要（×2） | 4 | 视野内活跃检测数/4、最近目标沿光轴距离 |
| 静态地图（×2 + 1） | 13 | 目标垫相对 TCP 基座系 3、容器中心相对 TCP 3；容器宽/0.34 |
| 上一步动作 | 14 | prev_action |
| 时间 | 1 | steps/max_steps |
| TCP 速度（×2） | 6 | tcp_vel/0.5 clip ±2 |
| 接触标志（×2） | 2 | 力 > 0.5 N |
| 焦点已抬起标志（×2） | 2 | **来自 GT `ever_lifted`** |
| 焦点 up_z / cos_front（×2） | 4 | 来自感知主目标 |
| 到各自目标垫 xy 距离（×2） | 2 | /0.3，缺省 1.0 |
| 每臂腕部深度栅格（×2） | 96 | 6×8 格，格内有效深度中值/0.6，无效=1.5 |
| 每臂显式基座系坐标（×2） | 56 | 抓取目标绝对坐标+相对 TCP、当前分配垫、3 个垫、2 个候选物体(相对 TCP + kind + front_conf) |

Critic 额外 34 维（每臂 17）：GT 相对位置/up/front/up_z/cos_front/抬升量/到垫距离/kind/左右手持标志/phi。

### 3.2 动作 schema（`ACT_DIM = 14`，`clutter_env.py:4-12, 839-875`）[证实]

| 维度 | 含义 | 步长 | 限制 |
|---|---|---|---|
| dx,dy,dz | TCP 目标世界系增量 | `ACT_POS=0.015 m` | 工作空间盒（硬编码：右 `[1.04,2.16,0.745]~[1.66,2.82,1.16]`，左 `[0.84,2.16,0.745]~[1.38,2.82,1.16]`） |
| droll,dpitch,dyaw | 绕 approach 轴 / closing 轴 / 世界 Z 增量 | `ACT_ROT=0.06 rad` | IK 失败（pe>0.05 或 ae>0.30）则保持上一目标 |
| gripper | `[-1,1] → [0,1] → ×1.703` 绝对闭合指令 | 绝对量 | 执行器 forcerange ±0.7 N·m |

控制频率 50 Hz；夹爪关节阻尼 0.4、摩擦 0.02。底盘固定：每个 reset 重置基座位姿，每步 wheel ctrl=0。

### 3.3 奖励与终止（`clutter_env.py:62-78, 781-1021`）[证实]

- 势函数塑形：`K_PHI=20 × ΔΦ`，`Φ` 6 段各 0.15/0.15/0.20/0.20/0.15/0.15（接近、夹力、抬升、调向、搬运、放置）。
- 里程碑：+5 抓取、+5 抬升、+10 调向（连续 5 步 up_z>0.97 且 cos_front>0.94）、+120 放置。
- 惩罚：时间 −0.03/步；路径 −0.6/m；动作平滑 −0.002·mean(Δa²)；空手且腕相机光轴朝上（z>0.10）−0.03/臂/步；超 F_safe −0.2/臂/步；150 步无持续夹持后 −0.05/步；抬起后非目标垫掉落 −5；碰倒已放好药品 −5；夹坏 −20 并终止；掉落边界 −20 并终止。
- 力阈值（manifest）：盒 F_safe=10 N / F_crush=18 N；瓶 F_safe=15 N / F_crush=30 N；F_target=[5,8] N；实测夹持力盒≈10.4 N、瓶≈8.2 N；夹合到位步数盒≈83、瓶≈193（50Hz）。
- 成功：全部 active 物体各自满足 `dxy≤r+0.02 (r=0.045)`、`|z-(pad_z+h/2)|≤0.02`、`up_z>0.97`、`cos_front>0.94`、未夹持且双手退开（距 TCP>0.085 或夹爪开度<0.05），连续保持 `HOLD_NEED=8` 步。
- 失败：`crush`（夹持力>F_crush）、`fell`（z<0.55 或出界 x∉(0.70,1.75) / y∉(2.25,3.05)）、`timeout`（steps≥max_steps）。

### 3.4 传感器接口现状

- 场景中已配（README §8.1）：25 路 jointvel、IMU（accel/gyro/velocimeter）、Mid-360 激光雷达、3 路 raycast 深度（头/左腕/右腕 64×48, fx=fy=50, cx=32, cy=24, near 0.05, far 6）、3 路 RGB（640×480）、4 路触觉、8 路超声波。
- clutter_env **实际使用**：左右腕 RGB + 左右腕 raycast 深度、关节位置（`get_dof_pos`）、夹爪关节位置、指节接触力（`get_link_net_contact_forces`）、相机位姿（`get_camera_poses`）。**未使用**：头部相机、雷达、IMU、超声波、触觉传感器、关节速度。**[证实]**
- 深度单位：米；4 通道输出 `[depth, X, Y, Z]` 为世界系命中点；无效像素 depth≤0.02（或 min_depth=0.03）被剔除。RGB 与深度分辨率不同，通过世界点投影到 RGB 像素做对齐（`_cloud`），不是直接像素索引。**[证实]**
- 相机位姿：`model.get_camera_poses(data)[cam_idx]` 返回引擎相机位姿（xyzw），仿真中等同真值；代码未从编码器 FK 计算腕相机外参 → **实机迁移时这一项必须替换**。**[证实]**

---

## 4. 感知链路（YOLO + RGB-D）审计

### 4.1 YOLO 推理

| 项 | 值 | 证据 |
|---|---|---|
| 运行时权重 | `models/yolo/med4_det.torchscript`（训练时 GPU worker 加载）；`med4_det.onnx` 为 CPU 回退 | `train_clutter_rl.py:937`、`perception_yolo.py:53` |
| 模型版本 | 与 `clutter_ft5` 导出一致（哈希/输出比对：torchscript vs ft5 onnx maxdiff 0.0006）；**更新的 `clutter_ft6`（val mAP50 0.994）已训练但未部署** | 本审计实测比对 [证实] |
| 架构/输入 | YOLO11s，输入 640×640 letterbox（灰 114 填充），RGB/255，CHW | `_letterbox` |
| 置信度/NMS | env 传 `det_conf=0.15`；NMS IoU=0.45（自实现）；`merge=False` | `clutter_env.py:128`、`perception_yolo.py:84,267` |
| 类别映射 | 0=medicine_bottle, 1=medicine_box, 2=medicine_cabinet, 3=robot_gripper；actor 只用 0/1 作为物体，3 用于排除夹爪区域 | `DET_NAMES`、`estimate` |
| GPU worker | `yolo_gpu_worker.py`，本地 TCP 127.0.0.1:47811，torch.jit CUDA；跨环境微批 max 12 张 / 3 ms；失败自动回退 CPU onnxruntime | `yolo_gpu_worker.py` |
| 姿态模型 | `gripper_pose.onnx` 存在但 clutter_env 不加载（`use_pose=False`，用编码器 FK 算 TCP） | `clutter_env.py:567` |

### 4.2 YOLO 训练与数据（clutter 模型）

- 训练工程：`D:\具身智能项目、\medicine_yolo`（`scripts/train.py`、`configs/`）；clutter 微调链 `clutter_ft → ft2 → … → ft6`，日志在 `matrix_pharmacy/intermediate/_yolo_ft*_log.txt` 与 `D:\...\medicine_yolo\results\logs\clutter_ft*`。**[证实]**
- `clutter_ft6` 配置（日志 args）：YOLO11s，`model=checkpoints_clutter_ft2/best.pt`，`data=yolo_clutter_all2.yaml`，epochs=10，batch=8，imgsz=640，lr0=0.001，cos_lr，close_mosaic=5，seed=42，augment 默认（fliplr=0.5, mosaic=1.0 等）。**[证实]**
- 数据：`datasets/yolo_clutter` 700 train / 120 val；`yolo_clutter_obs` 477/80；`yolo_clutter_sparse` 236/40；`yolo_clutter_all2.yaml` 合并 train=1413 张，**val 仅用 `yolo_clutter_obs/val` 80 张（491 实例）**。**[证实]**
- 指标（`clutter_ft6` val）：all P=0.991 R=0.981 mAP50=0.994 mAP50-95=0.954；bottle 0.995/0.949；box 0.992/0.922；gripper 0.995/0.990。`clutter_ft5`：P=0.995 R=0.977 mAP50=0.993 mAP50-95=0.948。**[证实]**
- 风险：val 来自同一仿真采集批次，**未见按场景/轨迹隔离的独立测试集指标**；真实相机域（此前记忆中的域差距问题）对 clutter 模型**无评估记录**。**[未知/缺口]**
- 其他数据集：`yolo_4class_batch_2000_v2`（1398/404/195）、`seg_4class_v3b`（2501/463/218）、`pose_gripper_v3`（1731 张）；真实数据 `medicine_merged_v2` 在 `D:\...\medicine_yolo`。**[证实]**

### 4.3 三维定位与场景

- 物体：`clutter_box_01..06`（0.10×0.025×0.05 m，质量 0.0575–0.1985 kg 烘焙）、`clutter_bottle_01..02`（r=0.02, h=0.10，质量 0.18/0.32 kg）。**[证实]**
- 容器：中心 (1.25, 2.60)，内区 x∈[1.088,1.412]、y∈[2.508,2.692]，底面 z=0.754；基座 (1.21, 1.78, π/2)。**[证实]**
- 目标垫：左 x=0.95、右 x=1.54，y=2.61/2.56/2.51，半径 0.045，表面 z=0.75；共 6 个，左右各 3。**[证实]**
- 课程（`_place_objects`）：c0 = 2 盒（每臂 1，前排，yaw±0.08、tilt±0.03 rad）；c1 = 4 盒（前+中排，yaw±0.20）；c2 = 4 盒+2 瓶（后排，yaw±0.30）。位置固定 2 列×3 行 ±3 mm 抖动。**未做逐回合质量/摩擦/尺寸随机化，未做容器/目标垫位置扰动（C3 换场景未实现）**。**[证实]**
- 感知精度：`intermediate/_probe_eval.py` 存在（对 GT 统计 xy/z/top/front 误差），但**没有保存下来的结果日志**；`_probe_map2.py/png` 有融合地图可视化。**[未知：当前精度数字需重跑]**
- 设计/代码中的真值依赖：奖励、里程碑、终止用 GT（合理，仅训练）；critic 额外 34 维 GT（非对称 AC 设计）。但 actor obs 里 **"focus 已抬起"标志与 `held_est` 激活条件依赖 GT `held_by`/`ever_lifted`**，与 `clutter_env.py` 顶部"actor 纯传感器、无 GT"的注释不完全一致，属于需要记录的**部分特权信息泄漏**。**[证实]**

---

## 5. 训练与评估流程

### 5.1 流水线（`scripts/train_clutter_rl.py`）

1. BC：专家采集（`collect_demos`，仅成功回合给 return-to-go，失败为 NaN）→ `fit_policy`（Adam，actor MSE + critic 回归，默认 80 epochs、batch 128、lr 1.5e-3）。
2. DAgger（默认 1 轮、6 局、policy_prob 0.4、噪声 0.03、lr 4e-4；BC 演示 MSE 劣化 >15% 回滚）。
3. PPO（`ppo_numpy.py`）：actor MLP [254,128,128,14] tanh，out_gain 0.01；critic [288,128,128,1]；log_std 初值 −0.9；lr 1.5e-4（critic ×4）；γ=0.997、λ=0.95、clip=0.2、epochs=2、minibatch=128、ent_coef=0.003、vf_coef=0.5、max_grad_norm=0.5；critic 先做 4 epoch 预热；KL>0.04/0.05 早停；动作 clip 后重算 logp；timeout 用 critic bootstrap。
4. 并行：`workers` 个子进程（run23 用 6 = 主进程 1 + 5 worker），主进程带 GUI/监控窗口；每 worker 独立 MotrixSim + RenderApp + GPU YOLO 客户端。

### 5.2 评估现状（对照计划 A2 的缺口）

- 评估内嵌训练：`eval_every=5`，`eval_episodes=2`（run23），deterministic，种子 `90000+seed*10`，场景分布与训练相同（同 curriculum）。**[证实]**
- **没有**独立 50–100 回合评估脚本/固定 held-out 测试集；**没有** success 置信区间、pick/place 分项、完成时间、碰撞率、掉落率、恢复率、动作平滑度、感知/控制延迟统计；失败原因只在控制台打印，未按回合落盘。**[证实，缺口]**
- 评估种子固定为 90000/90001 两局，不同 run 间不可比也不充分。**[证实]**

### 5.3 当前基线成绩（从日志核对）

| 对象 | 结果 | 证据 |
|---|---|---|
| 专家脚本（带感知、无 actor GT） | c0 3/3、c1 6/6、c2 8/8 全 6 件放置成功；最终复检 c2 2/2 | `intermediate/_dual_out_fix_cur0/1/2.txt`、`_dual_out_final_cur2.txt` [证实] |
| BC 暖启动（演示采集阶段） | 成功率 25%–60%（run9 60% @10 局；run13 25% @24 局；run17/19 43.8% @16 局，curriculum 2、max_steps=600） | `logs/clutter_rl_run*/metrics.csv` [证实] |
| BC 策略闭环评估 | 全部 0/2（eval_bc） | 同上 [证实] |
| PPO（BC/DAgger 后） | run9/11/13/17/19 均 0 成功，偶有 grasp | 同上 [证实] |
| 纯 PPO（run21） | 63 轮、每轮 12 局，0 成功、偶有 grasp（≤0.083） | `logs/clutter_rl_run21/metrics.csv` [证实] |
| 纯 PPO（run22→run23） | run22 20 轮 0 成功；run23 续训 5 轮（cur=0, 2 物体, max_steps=240, pure_rl, workers=6, perception_every=8），0 成功、0 grasp、phi 0.02–0.10、return −15~−26 | `logs/clutter_rl_run22/23` [证实] |

**结论：目前唯一稳定完成任务的是专家脚本；学习型策略（BC/DAgger/PPO）闭环成功率仍为 0。** 计划文档所说"偶尔能完成抓取和放置"更接近 BC 演示/早期实验现象，最新 run22/23 没有体现。

---

## 6. 基线资产盘点（A2 要求）

| 资产 | 位置 | 状态 |
|---|---|---|
| YOLO 运行时权重 | `models/yolo/med4_det.torchscript`（=ft5）、`med4_det.onnx`（=ft5）、`gripper_pose.onnx`（未用） | 可追溯；ft6 未部署 |
| YOLO 训练权重 | `D:\具身智能项目、\medicine_yolo\models\checkpoints_clutter_ft{1..6}\best.pt` | 存在 |
| PPO checkpoint | `logs/clutter_rl_run23/ckpt_ppo_latest.npz`（840 KB，含 actor/critic/log_std，无 Adam 状态）；run23 无 best | 存在；run22 有 best |
| 训练配置 | 各 run 目录 `config.json` | 完整 |
| 场景/manifest | `mjcf/pharmacy_clutter.xml`、`pharmacy_clutter.json`（含 `_pre_*`、`_bak` 旧版） | 完整 |
| 数据集 | `datasets/yolo_clutter*`、`yolo_4class_batch_2000_v2`、`seg_4class_v3b`、`pose_gripper_v3` | 存在；无版本/划分说明文档 |
| 代码版本 | 无 git；快照 `models_yolo_motrix_datasets_20261226.zip` | 缺口 |
| 日志 | `logs/clutter_rl_run*/`（console txt + metrics.csv） | 存在；缺逐回合明细/失败轨迹 |

---

## 7. 与计划文档的逐项映射（Sprint 0–2）

| 计划条目 | 现状 | 结论 |
|---|---|---|
| A1 数据流/schema | 本报告 §3 已补齐 | 完成（本报告） |
| A2 基线固化/50–100 局评估 | 无固定评估脚本/测试集；eval 仅 2 局 | **主要缺口** |
| B1 YOLO 独立测试集 | 仅有同批 val 80 张；无隔离测试集、无真实图评估 | **缺口** |
| B2 推理链路核对 | 预处理/阈值/类别映射已核对；无调试视频导出 | 部分完成 |
| C1 深度接口 | 已确认（64×48、米、4 通道世界点、由世界点投影对齐 RGB） | 完成 |
| C2 bbox+深度 | 已实现（bbox 内点云 + 聚类 + 形状拟合 + 有效点数/置信度） | 已实现，缺精度报告 |
| C3 反投影/外参 | 引擎给世界命中点 + 相机位姿；腕相机外参随臂实时变化 | 已实现（仿真）；实机需换 FK |
| C4 与 GT 误差统计 | 有探针脚本，无留存结果 | **缺口（可快速补）** |
| C5 空间观测 | 已远超最小要求（254 维含 3D 坐标/深度栅格） | 完成 |
| D1–D2 PPO 状态升级 | 已是 RGB-D 3D 观测；A/B/C 对照实验未做 | **缺口：对照实验** |
| D3 奖励审计 | 奖励项完整可解释；存在势函数+里程碑+硬约束 | 已有，需失败归因验证 |
| D4 稳定性诊断 | 仅 metrics.csv 聚合；无 entropy/clipfrac 落盘、无逐回合失败分类 | **缺口** |
| E GT 上限诊断 | critic 用 GT，但未做 actor 观测 A/B/C 对照 | **缺口** |
| 新支线 JEPA+MPC | 仓库内无任何轨迹数据集/世界模型/MPC 代码 | 未开始 |

---

## 8. 已证实 / 推测 / 未知清单

**已证实**
- 环境、观测/动作维度、控制频率、奖励/终止、课程、感知链路、PPO 超参、资产位置均如 §3–§6。
- 运行时 YOLO = clutter_ft5；ft6 未部署。
- 专家 c0/c1/c2 全成功；所有学习策略闭环成功率为 0。
- 无 git、无独立测试集、无 50+ 局评估、无逐回合失败日志。
- actor obs 中存在少量 GT 派生量（focus lifted、held_est 门控）。
- 工作空间盒、停放位姿等为环境内硬编码，未从 manifest 读取。

**推测**
- BC 闭环 0% 的主因是复合误差 + 观测中感知噪声/时序错位（与设计文档风险一致），但尚无逐阶段失败分布数据证实。
- 纯 PPO 0% 与奖励塑形尺度、探索噪声、240 步截断有关（run23 max_steps=240 对 2 物体可能偏紧）。

**未知（需要用户提供或后续实测）**
- 真实相机下 clutter 模型检测效果（无评估记录）。
- 感知三维定位当前实际误差（需重跑 `_probe_eval.py`）。
- 多台电脑的分工与硬件配置（计划 §12 提到 3–4 台，仓库内无记录）。
- 是否有 MATLAB/MATRiX 或 Fourier GR-3 相关资产不在本工程内。

---

## 9. 建议的下一步（最小改动，先补证据再改模型）

1. **补基线评估工具（不改训练逻辑）**：新增独立评估脚本，固定 100 局 held-out 种子（按 curriculum 分组），输出成功率/置信区间、抓取/放置分项、完成时间、碰撞/掉落/失败原因分类、动作平滑度、感知与控制延迟，写 `eval.csv`。
2. **补感知精度报告**：重跑 `_probe_eval.py`（curriculum 1/2、多 seed）落盘统计；核对 ft5 vs ft6 是否切换（切换需独立评估，避免只换权重不验证）。
3. **补 YOLO 独立测试集评估**：从 `yolo_clutter*` 中按采集批次/场景隔离 val，再评估 precision/recall/mAP 与混淆矩阵；真实图单独统计。
4. **清理真值泄漏与硬编码**：把 focus lifted / held_est 门控改为纯接触力+编码器判定；工作空间盒/停放位姿移入 manifest。
5. **再做 PPO 诊断**：在固定评估下记录 entropy/clipfrac/梯度范数/逐阶段失败分布，先定位 BC/PPO 0% 的瓶颈（感知 vs 控制 vs 奖励 vs 截断），再决定是否加 JEPA/MPC。

> 复现命令（现有基线，勿覆盖旧目录）：
> ```powershell
> # 专家/环境冒烟（motrixsim venv）
> & 'D:\matrix sim\motrixsim\.venv\Scripts\python.exe' 'E:\具身智能项目、\matrix_pharmacy\scripts\clutter_env.py' --episodes 2 --curriculum 2
> # 训练入口（示例，输出目录必须新建）
> & 'D:\matrix sim\motrixsim\.venv\Scripts\python.exe' 'E:\具身智能项目、\matrix_pharmacy\scripts\train_clutter_rl.py' --out-dir 'E:\具身智能项目、\matrix_pharmacy\logs\clutter_rl_run24' --curriculum 0 --pure-rl --updates 400 --episodes-per-update 6 --max-steps 240 --perception-every 8 --workers 6
> ```
