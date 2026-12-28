# Vision Dataset Factory — 分阶段实施计划（VISION_DATASET_FACTORY_IMPLEMENTATION_PLAN）

- 对应方案书：`Vision_Dataset_Factory_数据采集平台方案 (1).md`
- 对应审计：`docs/COLLECTOR_TECHNICAL_AUDIT.md`（证据：`logs/phase0_audit.json`、`logs/phase0_seg_id_check.json`、`logs/phase0_minimal_verify.json`、`datasets/phase0_smoke/`）
- 本文件只规划“机器人自动数据采集与自动标注平台”，不包含 YOLO 训练、RL、抓取决策、OCR/条码识别、复杂 Agent。

---

## 0. 阶段 0 完成情况（已通过，允许进入阶段 1）

| 交付物 | 状态 |
|---|---|
| `docs/COLLECTOR_TECHNICAL_AUDIT.md` | 已完成 |
| `docs/VISION_DATASET_FACTORY_IMPLEMENTATION_PLAN.md`（本文件） | 已完成 |
| 能力审计脚本 `scripts/phase0_audit_probe.py` → `logs/phase0_audit.json` | 已完成并运行通过 |
| 8-bit 分割 ID 验证 `scripts/phase0_seg_id_check.py` → `logs/phase0_seg_id_check.json` | 已完成并运行通过 |
| 最小可运行链路 `scripts/verify_phase0_minimal_capture.py` → `datasets/phase0_smoke/`、`logs/phase0_minimal_verify.json` | 已完成，`ok=true` |

阶段 0 的关键技术结论（后续设计必须遵守）：

1. MotrixSim 1.0.0 CPU 物理可用；`RenderApp(headless=True)` 可以离屏渲染机器人自身 `<camera>`（需 ≥2 次 `sync` 预热，首帧为暗帧）。
2. 相机世界位姿来自 `model.get_camera_poses(data)`，四元数顺序是 **xyzw**（MJCF XML 内是 wxyz）；返回的是 MuJoCo 相机系（`+X 右 +Y 上 -Z 前`），光学系需乘 `diag(1,-1,-1)`。
3. 3 路 `raycastcamera` 深度可用且与 RGB 对齐；当前 64×48，与 640×480 RGB 分辨率不一致。
4. `msd.Segmentation.Id` 的 `render_id = geom_id + 1`；**R8 输出，id≥255 钳制为 255**。本场景药品/环境 geom id 安全，机器人高索引 geom（含夹爪）不安全。
5. 相机需在 `world.build()` 前配置；机器人相机通过 `body.find_camera(name)` 访问（`world.hierarchy.cameras` 对机器人内嵌相机为空）。
6. 底盘：差速前进/后退、同向原地旋转实测可行；平移组合未验证可用，暂不启用；轮式速度执行器 + 闭环位姿控制。
7. 夹爪 1-DOF 位置执行器存在，但 ctrl-开合方向非线性且未标定。
8. 旧 `collect_sim_dataset.py` / `sim_dataset/` 使用固定场景相机且类别 ID 与新规范相反，**不接入本平台**。

---

## 1. 平台目标架构与落地位置

在现有项目下新增平台目录（与 `mjcf/`、`assets/` 等并列）：

```text
<PROJECT_ROOT>/03_matrix_pharmacy\
├─ mjcf/                                 # 现有场景（只通过生成脚本/临时 XML 修改，不手改原文件）
├─ vision_dataset_factory/               # 新平台（阶段 1 开始实现）
│  ├─ configs/
│  │  ├─ cameras.yaml                    # 各机器人相机：启用、分辨率、fovy、深度配置
│  │  ├─ classes.yaml                    # 固定类别 ID、环境类别开关
│  │  ├─ scenes.yaml                     # 场景 XML、初始状态、slot/药品来源
│  │  ├─ randomization.yaml              # 随机化范围与种子策略
│  │  └─ capture_actions.yaml            # 动作库参数、限位、超时、稳定阈值
│  ├─ simulation/
│  │  ├─ adapter.py                      # MotrixSim 启动/加载/步进/build 前配置/关停
│  │  ├─ gt_cameras.py                   # 临时 XML 克隆 *_gt_seg 相机（标注辅助）
│  │  └─ scene_builder.py                # 备选：运行时生成/修改场景 XML（如深度分辨率）
│  ├─ robot_control/
│  │  ├─ robot_adapter.py                # 状态读取 + 执行器控制 + 复位
│  │  ├─ kinematics.py                   # 坐标变换 / 相机位姿换算 / 四元数工具
│  │  └─ actions.py                      # 动作库 + 完成判定 + 超时 + 稳定判定
│  ├─ sensors/
│  │  ├─ manager.py                      # 采集事件：RGB/Depth/状态/IMU/Lidar/Touch
│  │  ├─ camera.py                       # 渲染相机预热、抓图、Id 图校验
│  │  └─ raycast.py                      # raycastcamera 读取、reshape、时间戳/缓存记录
│  ├─ capture/
│  │  ├─ controller.py                   # 采集任务编排（复位→稳定→动作→稳定→抓取→落盘）
│  │  └─ writer.py                       # 样本目录 + metadata + robot_state + calibration
│  ├─ annotation/
│  │  ├─ seg_parser.py                   # render_id↔geom↔body 映射、8-bit 安全检查
│  │  ├─ bboxes.py                       # 可见像素 bbox；可见度/截断比例
│  │  └─ gripper.py                      # 夹爪 Mask/Keypoints/3D（阶段 3 专项）
│  ├─ quality/
│  │  ├─ image_checks.py                 # 亮度/对比度/模糊/重复/异常渲染
│  │  ├─ label_checks.py                 # 类别、越界、mask 尺寸、数值合法性
│  │  ├─ consistency.py                  # 时间戳/标定/多模态一致性
│  │  └─ report.py                       # 机器可读 + 批次报告
│  ├─ export/
│  │  ├─ yolo_detection.py               # 固定两类；可选环境类别
│  │  ├─ yolo_segmentation.py
│  │  └─ raw_export.py                   # 原始数据按筛选条件打包/复制
│  └─ cli.py                             # 命令行入口（采集/检查/导出/预览）
├─ datasets/                             # 数据集输出（phase0_smoke 已存在）
├─ logs/
└─ docs/
```

原则：
- 先完成 Python 核心链路（阶段 1–5），阶段 6 Web 界面为可选项。
- 所有新增脚本/模块可复跑；不改写 `pharmacy_with_g1.xml` 原件，GT 相机与配置变体一律通过临时 XML 副本生成并清理。
- 仿真进程与外部工具/Python 环境隔离：平台入口使用 MotrixSim venv（`<MOTRIXSIM_ROOT>\.venv\Scripts\python.exe`）；不安装 Torch。

---

## 2. 统一数据契约（阶段 2 起执行）

### 2.1 坐标与姿态

| 项 | 约定 |
|---|---|
| 世界系（原生） | 右手系，Z 向上，单位米；店面系：+X 沿货架排、+Y 指向后墙货架、+Z 向上 |
| 机器人基体系 | `base_link` 局部：+X 前、+Y 左、+Z 上；静止初态 `world_from_base = Rz(+90°)` |
| 相机 API 返回 | `get_camera_poses` → `[pos(3), quat_xyzw(4)]`（世界系，MuJoCo 相机系 x 右 y 上 -z 前） |
| 光学系 | +X 右、+Y 下、+Z 前；由 `R_optical = R_cam · diag(1,-1,-1)` 得到 |
| 四元数存储 | 平台统一 `xyzw`，metadata 写 `"quaternion_order": "xyzw (MotrixSim API); MJCF XML wxyz"` |
| bbox | 原始像素 `xyxy = [x_min, y_min, x_max, y_max]`，半开区间 `[x_min,x_max) × [y_min,y_max)`；像素 `(u,v)` 覆盖 `[u,u+1)×[v,v+1)` |
| 深度 | 统一存米 `depth_unit="m"`、`depth_scale=1.0`；raycast 深度已是米；深度与 RGB 分开记录各自长宽/内参 |
| 相机内参 | 每相机单独记录 `fx, fy, cx, cy, fovy_deg, width, height`；腕部外参每帧由 `get_camera_poses` 更新 |

### 2.2 类别配置（`configs/classes.yaml` 草案）

```yaml
# 固定 ID，不得因排序或新增类别改变（2026-12-24 需求确认：4 类多目标检测）
0: medicine_bottle     # 药瓶（每个瓶独立 bbox，同类多实例）
1: medicine_box        # 药盒（每个盒独立 bbox，同类多实例）
2: medicine_cabinet    # 药柜 = cabinet_vis + shelf_group_01..04_vis
3: robot_gripper       # 机械手 = 左右夹爪本体(base+指节/指) 合并一类；原始标注保留 left/right instance_id
export_scope: yolo_detection_4class  # 只导出这 4 类；不导出药架编号/柜台/货架层等环境细节
notes:
  - visible_only_per_frame：每帧只标当前相机实际可见的对象，同类可出现多个框
  - gripper_bbox_source: 3d_mesh_vertex_projection_clipped（8-bit Id 图钳制导致夹爪不能直接按 Id 查表）
```

### 2.3 样本目录与 metadata

沿用方案书 §9.1/§9.2，并按审计补充：

```text
datasets/batch_0001/sample_000001/
├─ rgb/head.png / left_wrist.png / right_wrist.png        # 仅保存实际启用的机器人相机
├─ depth/head.npy（float32 米）等
├─ segmentation/<camera>_gt_seg_ids.png                   # GT 标注辅助，不是机器人传感器
├─ annotations/instances.json
├─ robot_state/robot_state.json
├─ calibration/camera_calibration.json
├─ preview/head_overlay.jpg / head_side_by_side.jpg
└─ metadata.json
```

`metadata.json` 必须包含：`sample_id, batch_id, timestamp(=step_count*dt), step_count, timestep, scene_id, robot_id, robot_pose, joint_states, capture_action, randomization_seed, randomization_config, annotation_source, simulation_version, coordinate_convention{native_world_frame, robot_base_frame, camera_optical_frame, quaternion_order, bbox_format}, sensors[], target_instance_ids, target_classes, ground_truth{...}`。

- `sensors[]` **只能**列实际机器人传感器（`head_rgb`、`head_depth`、`left_wrist_rgb`、……）；GT 分割相机放 `ground_truth` 字段，禁止冒充传感器。
- 每个传感器记录 `timestamp`（同一采集 step 的仿真时间）、`step_index`、`update_period_s`（若有缓存）、`frame_cache_note`。
- 无数据的传感器不得生成文件或条目。

---

## 3. 阶段 1：机器人运动控制 MVP

### 3.1 RobotAdapter 接口（基于已验证 API）

| 方法 | 实现（已验证） |
|---|---|
| `get_base_pose()` | `model.get_body("base_link").floatingbase.get_translation/get_rotation` → pos + quat xyzw |
| `get_base_velocity()` | `floatingbase.get_global_linear_velocity/get_global_angular_velocity`（API 存在，阶段 1 再实跑验证读数） |
| `get_joint_state(names)` | `model.get_joint(n).get_dof_pos(data)` / `get_dof_vel(data)` |
| `set_joint_target(name, q)` | `model.get_actuator(name).set_ctrl(data, q)`（position 执行器） |
| `set_wheel_speed(v1..v4)` | `model.get_actuator("wheelN_joint").set_ctrl`；范围 ±42.935 rad/s |
| `get_tcp_pose(side)` | `model.get_link("..._gripper_tcp_link").get_pose(data)` |
| `get_camera_pose(name)` | `model.get_camera_poses(data)[index]` |
| `reset_scene()` | `data.reset(model)`（已验证恢复 base、关节、ctrl）或新建 `SceneData` |
| `set_base_pose(pos, quat)` | 仅用于“复位/随机化初始条件”：`floatingbase.set_translation/set_rotation` + 若干 step 稳定；**不得在正式采集中用来代替运动** |

### 3.2 动作库（`configs/capture_actions.yaml`）

首版启用（全部需闭环、限位、超时、失败处理、完成判定）：

| 动作 | 实现路径 | 完成判定 |
|---|---|---|
| `observe_rest` | 无动作，等待稳定 | 速度阈值保持 N 步 |
| `move_to_position(base_xy, yaw)` | 差速轮速内环：根据 base 位姿误差生成左/右轮速（前进/后退 + 旋转），小幅多次闭环 | 位置误差 < 阈值 && yaw 误差 < 阈值 && 速度近似 0，或超时失败 |
| `rotate_base(delta_yaw)` | 4 轮同向速度（±v），方向与幅值经标定；闭环读取 yaw 误差 | yaw 误差 < 阈值（如 1°）或超时 |
| `move_forward(dist)` / `move_backward(dist)` | 差速轮速（左 −v 右 +v / 反向），速度标定后闭环位移 | 位移误差 < 阈值或超时 |
| `arm_extend` / `arm_retract` | 双臂位置执行器插值轨迹（关节空间），每步限速 | 到达目标关节角 ± 容差、速度≈0 |
| `arm_adjust_height` | 调整肩/肘组合目标位或 `leg_joint`（首版用臂关节，慎用 leg） | 同上 |
| `wrist_rotate` | 前臂/腕部关节轨迹 | 同上 |
| `look_at_target(target_xyz)` | 头部两关节控制（必要时臂调整），用相机位姿做几何瞄准 | 目标点投影接近画面中心/满足朝向误差 |
| `return_home` | 关节目标回 0 + 底盘回初始位姿（经闭环移动，而非瞬移） | 全部到位 |

明确不启用：
- 左右平移：待用 4 轮速度—底盘速度实验标定混控矩阵后再启用（当前仅有 45° 轮布局的结构分析，尚无可靠标定）。
- 夹爪开合作为必需动作：先标定 ctrl↔开口方向/宽度关系（审计 §3.3 已证明当前非线性）。`set_gripper` 可先作为实验接口，不放进首个采集流程。

### 3.3 安全与完成判定（源自方案书 §5.4）

- 关节限位检查：使用 `model.joint_limits` 或 `joint.range` 对目标与轨迹裁剪。
- 碰撞/安全约束：首版采用场景几何安全包络（如 base 与货架最小距离、臂末端工作箱）+ 仿真器接触力/触觉异常检测；不做复杂规划。
- 动作超时：按最大速度 + 裕量计算；每步检查，超时记录失败并进入复位。
- 稳定判定：**不得只用 sleep**。检查 base 线/角速度、关键关节速度、药品速度（或场景最大 dof_vel）连续 K 步低于阈值；渲染相机还需做图像稳定性检查（见 §4.1）。
- 异常停止/机器人复位：动作抛错 → 记录日志与状态快照 → 调用 `reset_home` 或丢弃当前样本并新建 `SceneData`。

### 3.4 阶段 1 验收

- 机器人通过自身执行器完成一组预设观察动作（至少：`rotate_base`、`move_forward/backward`、`arm_extend/retract`、`arm_adjust_height`、`look_at_target`、`return_home`），过程中录到头部与腕部相机视角发生对应变化（用相机位姿变化量 + 图像差作为证据）。
- 动作失败率、超时可观测；`reset_home` 能把机器人恢复到初始状态。
- 交付：`scripts/run_phase1_actions_demo.py`（或平台 CLI 子命令）+ 日志/证据 + 更新本计划阶段状态。

---

## 4. 阶段 2：多传感器采集

### 4.1 采集时序（每次采集事务）

```text
复位/随机化初始条件（设置种子）
  → 物理 settle（速度阈值判定，非固定 sleep）
  → 执行捕获动作（可多个子动作）
  → 动作完成判定 + 稳定判定（base/关节/画面）
  → 渲染预热（>=2 次 sync，检测 RGB std/亮度稳定）
  → 固定 step_index 调用 capture：各启用相机 RGB、GT seg；读深度/IMU/关节/状态
  → 写样本目录 + metadata + 校验完整性
```

### 4.2 传感器清单与开关（按审计事实）

| 逻辑 sensor_id | 来源（已验证） | 默认启用 | 备注 |
|---|---|---|---|
| `head_rgb` | `<camera name=head_camera>`，640×480 | 是 | 需 build 前配置 `render_target=Image/resolution` |
| `left_wrist_rgb`、`right_wrist_rgb` | 腕部 `<camera>` | 是（动作后视角有效才保存；视野内无目标也可保存，由 QA 判断） | 静止看自身夹爪；需配合 arm 动作 |
| `head_depth` | `raycastcamera` `head_camera_depth` | 是 | 64×48 米制；记录单独内参 |
| `left/right_wrist_depth` | 腕部 raycastcamera | 是 | 64×48 |
| `imu_accel/gyro/velocimeter` | `<sensor>` | 是 | 3 项数值存入 robot_state |
| `joint_states` | `get_joint`（25 个主动关节 pos/vel + 关节速度传感器） | 是 | 不是伪造传感器，注明来源于 API |
| `mid360_lidar` | `<lidar name=mid360_lidar>` | 可选（默认关） | 体积大 360×32×4；需要时记录 |
| `finger_touch` | 4 路 `<touch>` | 可选（默认关） | 静止为 0；接触时记录 |

- 头部深度与 RGB 分辨率不一致：首版按各自内参分别记录；阶段 2 后半段可在临时 XML 中生成 640×480 的 raycast depth 变体（`fx=fy=579.41,cx=320,cy=240`），验证性能与对齐后作为 `camera_profiles` 配置项；需测试帧率后再决定默认值。
- GT 分割相机：按需在临时 XML 中克隆 `*_gt_seg`（同 link/pose），与 RGB 相机 **同一 step** 抓取；解析时必须检查 Id 图：出现 255 像素则记录警告并在标注中跳过/隔离，不能错误映射为 geom 254。
- 渲染预热：launch 后至少 2–3 次 `sync`；采集前可比较相邻两帧均值/直方图差异判断是否稳定（阈值在阶段 2 实测后固化）。

### 4.3 时间关联

- 平台维护 `step_index`；`timestamp = step_index * timestep`；每步末尾采集状态。
- 对带 `update_period` 的传感器（depth 30 Hz、lidar 10 Hz），记录 `sensor_update_period_s` 和 `observed_cache_age_steps`（平台按上次采样步号估计）；元数据明确 `"sync_policy": "step_locked_soft_sync"`，不声称硬件同步。
- 已知限制：raycast 文档说明 step 内采样使用积分前位姿；采集应尽量在稳定状态下进行（速度近似 0），使帧间位姿差异可忽略，并在 QA 中检查相机位姿变化是否低于阈值。

### 4.4 阶段 2 验收

- 同一采集事件成功保存：头部 RGB、头部深度、左右腕 RGB/深度（启用时）、机器人状态、25 路关节状态、IMU、标定文件、metadata；文件存在且可解析；`sensors[]` 与实际文件一一对应（不伪造）。
- 至少一组动作后采集：腕部相机因机械臂运动出现货架药品，且其 `camera_pose` 随关节状态变化。
- 时间步索引、时间戳关联字段完整。

---

## 5. 阶段 3：自动标注

### 5.1 已可交付部分（基于阶段 0 验证）

- **Instance Segmentation GT**：平移用 GT 相机 Id 图；`render_id=geom_id+1`；映射链 `geom_id → geom_name → body_name(instance_id) → class_id`。
  - 药品规则：`^(medicine_(box|bottle))_(\d+)_vis$`；class_id 固定 `0=medicine_bottle, 1=medicine_box`。
  - 环境对象：按 `configs/classes.yaml` 的 geom 名映射；同一对象多 geom（如装饰货架）合并到同一实例。
- **Bounding Box**：由可见像素外接矩形生成半开区间 `xyxy`；导出 YOLO Detection 时才转归一化 `cx,cy,w,h`。
- **3D Ground Truth**：`body.get_position/get_rotation` 提供世界坐标位置 + 四元数（xyzw）；可直接存。
- **Instance Mask**：Id 图可见像素置 1 得到实例二值 Mask（药品/环境安全；机器人高索引 geom 受限）。
- **预览叠加图**：RGB + bbox + 类名/class_id/instance_id；可选 Mask 半透明叠加；低可见度标记；原图不改。

### 5.2 需要本阶段实现与验证

1. **可见度与截断比例**（方案书 §7.2.1）：
   - `visible_ratio = 可见像素数 / 无遮挡完整投影到图像范围内的像素数`
   - `truncation_ratio = 投影到图像边界外的像素数 / 完整投影像素数`
   - 实现建议（需验证精度）：用场景 3D 几何（药品盒/瓶近似几何或真实网格）+ 相机内外参解析投影生成“完整投影 Mask”，按图像边界裁剪得分母；与 Id 图可见像素相交得 `visible_ratio`；全投影与边界裁剪之差得 `truncation_ratio`。需要用合成场景（已知遮挡/截断）逐例核对，特别是被层板挡住但不贴边的 `medicine_bottle_013` 类反例。
   - 阶段 0 已确认：仅凭“bbox 是否贴图像边”无法判断完整可见；不得直接当作 `visible_ratio`。
2. **多 geom 合并**：药品已确认 1 个 `_vis` + 1 个 `_col`；环境 `shelf_group_XX_vis` 等单个 geom；若后续引入多视觉 geom 对象，按 body/配置显式合并，禁止按类别把不同实例合并。
3. **夹爪标注专项**（先验证再声称）：
   - 3D 中心/姿态/开口宽度：来自 link 位姿/关节状态/正向运动学；左右指由 link 名固定区分（`left_gripper_r/l_finger_link`、`touch_site`）。
   - 关键点：`*_gripper_r/l_touch_site` 或定义的指尖点，经相机投影到 2D。
   - Mask：当前受 8-bit id 钳制影响。先做实验选型：
     - 方案 A：调整合并后 XML 的 geom 顺序或精简非必要机器人碰撞 geom，使所有需要 Mask 的视觉 geom 索引 ≤253（同时检查不改变物理行为与药品/环境索引）；
     - 方案 B：GT 渲染专用模型变体（只保留需要 Mask 的几何，索引少，物理仍用原模型；需保证每帧位姿同步）；
     - 方案 C：不依赖 Id 图，用 3D 几何 + 深度缓冲做可见性投影。
     通过可行性实验后才能写入“已支持”。
4. **类别配置与导出开关**：药柜/药架/工作台保留在原始标注，YOLO 默认只导出两类药品。

### 5.3 阶段 3 验收

- 对选定样本自动生成药品/环境 bbox、3D 位置姿态、可见 Mask；叠加预览图正确；投影一致性测试通过（阶段 0 已建立起点：中心误差 <5 px、IoU≥0.6）。
- 遮挡、出画面、不可见、多 geom、跨相机同实例 ID 稳定均有测试样例与结果记录。
- 夹爪部分：只有在所选 Mask 方案经实际运行验证后才标记完成；否则如实记录限制。

---

## 6. 阶段 4：场景随机化与批量采集

### 6.1 随机化（全部记录 seed 与配置）

- 药品位置/偏航/翻倒/间距/组合/数量：首版沿用已验证的 `floatingbase.set_translation/set_rotation` 重置到 slot 可用区域 + 物理落地稳定；细化范围需保证不穿模/不悬空/不越层。
- 遮挡程度：通过摆放间距/前后位置调控；记录每实例可见度（来自阶段 3）。
- 机器人观察姿态：初始 base 位姿/朝向、头部/臂初始姿态、目标观察距离与角度；由动作库执行真实运动到观察位。
- 环境随机化（光照强度/方向、材质、背景、货架布局）：**先审计 MotrixSim 运行时/构建期接口**（MJCF `<light>`、材质、`msd` 可视化设置），只实现已验证部分；未支持项在配置里显式标注不支持，不伪造。
- 相机随机化（曝光、噪声、模糊）：仅当仿真器支持真实配置时启用；MotrixSim 不支持 MJCF `noise`/`cutoff` 等传感器属性，可在后处理层做明确标注的图像退化（但这属于数据增强/输出处理，需在元数据记录“post_process”，不得当作传感器原始输出）。

### 6.2 复位与采集前稳定

- 每轮：新建 `SceneData` 或 `data.reset(model)` → 放药/设机器人初态 → 运行物理 settle → 依速度阈值判定稳定（记录耗时/剩余速度）。
- 复位只设置初始条件；正式采集观察视角仍必须由动作库真实运动产生。

### 6.3 批量执行

- 任务配置：batch_id、samples、seed、动作配方、启用相机、输出路径、失败重试策略。
- 日志/失败恢复/续跑：每样本原子落盘（先写临时目录再重命名），失败样本写错误摘要与状态快照，不影响后续任务。
- 阶段 4 验收：同一种子重复运行场景配置一致（记录并比对）；连续批量采集稳定运行并统计失败样本。

---

## 7. 阶段 5：质量检查与数据导出

### 7.1 质量检查（`quality/`）

- 图像：解码失败、全黑/近空白、过曝/欠曝、明显模糊（拉普拉斯方差）、重复/近重复帧（哈希/像素差）、小目标比例、异常渲染（大面积单一色/NaN）。
- 标签：文件存在、class_id 合法、bbox 越界/零宽高、mask 尺寸与 RGB 一致、mask 空/实例 id 错、关键点有效、3D 数值有限、多 geom 合并正确、ignore/截断处理正确。
- 多模态：RGB/Depth/状态时间戳与 step 关联、内外参缺失、腕部外参随关节变化、深度与图像尺寸/内参记录、坐标约定字段齐全。
- 分布统计：各类别实例数、各相机数量、距离/角度/高度分布、遮挡分布、光照/随机化配置分布、空标签/失败比例。
- 输出：机器可读 JSON + 批次 Markdown 报告 + 人工抽样预览（复用预览图）。

### 7.2 数据导出（`export/`）

- YOLO Detection：默认只导 `0=medicine_bottle, 1=medicine_box`；环境类别由导出配置开关控制；标签写 `class cx cy w h`（归一化）；支持按批次/相机/类别/标注类型/场景/随机化筛选。
- YOLO Segmentation：由实例 Mask 生成多边形/掩码；Mask 尺寸与图像一致；导出前校验。
- YOLO Pose：仅当关键点语义与目标格式（如 Ultralytics）验证通过后启用，默认关。
- 原始多模态导出：按筛选复制原始目录结构；**导出不得覆盖/删除原始数据**。
- 低可见度规则：`visible_ratio < 0.2` 标记 `ignore`，默认丢弃整帧或启用“忽略区域灰块化”导出副本（灰块只写导出副本，原始 RGB 不改；导出清单记录策略）。
- 如后续做 train/val/test 拆分：按场景/轨迹/物体摆放组合分组，避免近重复泄漏。
- 验收：导出的 YOLO 数据可被独立解析工具读取；质量检查能定位异常；原始数据完整保留。

---

## 8. 阶段 6：可选 Web 界面（非第一版必需）

只有在阶段 0–5 核心链路稳定后再评估。可选模块：机器人与传感器监控、采集参数配置、进度/异常展示、样本与标注浏览、批次筛选与导出。技术栈才引入 FastAPI + React/TS，数据源为本地文件系统 + SQLite/JSON；不提前启动。

---

## 9. 风险与决策顺序（延续方案书 §17 并加入本次审计发现）

| 风险/限制 | 影响 | 决策/行动 | 阶段 |
|---|---|---|---|
| Id 图 8-bit 钳制（id≥255→255） | 夹爪 Mask 不可直接用；错误映射可能污染标签 | 平台强制检查 255 像素；药品/环境安全；夹爪 Mask 方案 A/B/C 专项验证；未通过前明确标注不支持 | 3 |
| 首帧渲染为暗帧 | 图像/标签无效 | 采集前 ≥2–3 次 sync + 画面稳定性阈值；QA 拦截暗帧 | 1/2 |
| 腕部相机静止看自身/外侧 | 腕部数据无目标 | 观察动作必须配合臂/腕姿态；QA 检查腕部有效目标比例 | 1/2 |
| 深度 64×48 与 RGB 640×480 不一致 | RGB-D 对齐困难 | 分别记录内参；验证 640×480 raycast 变体（改 XML）后再启用对齐深度 | 2 |
| `raycastcamera` 缓存帧/无全局 sim time | 时间关联与位姿错配 | 步级锁存 + step_index 记录；稳定态采集；QA 检查相机位姿变化 | 2/5 |
| 夹爪 ctrl 开合方向未标定/非线性 | 动作语义错误（旧 grasp 测试假设可疑） | 阶段 1 先标定 ctrl↔指尖几何间距；不把夹爪动作作为首版必需 | 1 |
| 底盘前进/后退速度不对称、平移未标定 | 开环动作不可靠；伪造能力风险 | 全部闭环控制；平移禁用直到标定出混控矩阵并测试通过 | 1 |
| 可见度/截断计算未实现 | 遮挡/截断样本统计与 ignore 规则无法落地 | 阶段 3 用投影 Mask 方案实现并对照反例验证 | 3 |
| 环境随机化 API 未审计 | 方案可能无法实现 | 阶段 4 开始前先做小规模 API 探测（光照/材质）；不支持项在配置中显式声明 | 4 |
| 旧 `sim_dataset`/旧脚本类别映射相反 | 保护标签混淆 | 新平台固定新 ID；旧数据隔离/必须重映射 | 1 |
| 条码非合法码制/分辨率不足 | 后续条码模块无可用素材 | 本阶段不做；若未来需要，先改贴图为合法码制并验证距离/分辨率 | 不在本阶段 |

---

## 10. 结构化的下一步工作清单（按执行顺序）

1. **阶段 1 前置（小任务）**
   - 标定夹爪 ctrl↔开口宽度/方向（输出标定表与结论）。
   - 标定轮速→底盘速度映射：至少验证前进/后退/旋转在不同速度和方向下的响应（含闭环测试）；如要做平移，先设计 4 轮混控并验证。
   - 建立 `vision_dataset_factory/` 骨架、configs、`simulation/adapter.py`、`robot_control/robot_adapter.py`。
2. **阶段 1 实现与验收**：动作库闭环 + 超时/限位/稳定判定/复位；运行演示脚本并保存证据。
3. **阶段 2 实现与验收**：采集 controller、传感器封装、样本 writer、metadata 规范化；验证头部+腕部采集与时间关联；测试 640×480 深度变体是否可行。
4. **阶段 3 实现与验收**：GT 相机注入、Id 解析与 8-bit 安全检查、bbox/Mask/3D 标注、可见度/截断、夹爪专项实验。
5. **阶段 4 实现与验收**：随机化（先做已验证的药品/机器人姿态/观察动作随机化；补审光照/材质接口）、批量任务与失败恢复。
6. **阶段 5 实现与验收**：质量检查模块、YOLO Detection/Segmentation 导出、原始数据导出、批次报告。
7. **阶段 6 评估**：仅在核心链路稳定后再决定是否做 Web 界面。

---

## 11. 验证命令与证据约定

所有阶段交付都应提供可复跑脚本和机器可读日志，放在 `scripts/`（或 `vision_dataset_factory/cli.py`）与 `logs/`/`datasets/`：

```powershell
$py = '<MOTRIXSIM_ROOT>\.venv\Scripts\python.exe'
# 阶段 0 审计（已完成）
& $py '<PROJECT_ROOT>/03_matrix_pharmacy\scripts\phase0_audit_probe.py'
& $py '<PROJECT_ROOT>/03_matrix_pharmacy\scripts\phase0_seg_id_check.py'
& $py '<PROJECT_ROOT>/03_matrix_pharmacy\scripts\verify_phase0_minimal_capture.py'
# 阶段 1–5（待实现）应分别提供：
#   scripts/run_phase1_actions_demo.py
#   scripts/run_phase2_capture_demo.py
#   scripts/run_phase3_annotation_demo.py
#   scripts/run_phase4_batch_demo.py
#   scripts/run_phase5_quality_export_demo.py
```

验收报告必须明确区分：已运行测试验证 / 源码或配置确认未运行 / 尚未确认 / 需要新增配置或代码 / 不支持或限制；不得把未验证能力写成已完成。
