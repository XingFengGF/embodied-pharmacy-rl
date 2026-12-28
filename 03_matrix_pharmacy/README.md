# matrix_pharmacy — 药店仿真场景（MJCF）

> 产物根目录：`<PROJECT_ROOT>/03_matrix_pharmacy\`
> 当前进度：**阶段 0–3 已完成**；阶段 4（MATRiX `CustomWorld -CustomScene` 小样验证）、阶段 5（全量启动/.bat）、阶段 6（3DGS）**未做** —— 本机未安装 MATRiX 2.0 主程序（详见 `NOTES.md`），按用户决定先做到阶段 3。

## 1. 目录结构

```
matrix_pharmacy/
├─ README.md                 本文件
├─ NOTES.md                  阶段 0 环境核查 + 阶段 1 素材获取情况（含 Sketchfab 手动下载清单）
├─ CREDITS.md                素材来源 / 作者 / 许可证
├─ scene_meta.json           slot↔药品映射表（12 slots / 60 medicines），可直接喂数据生成脚本
├─ mjcf/
│  ├─ pharmacy_scene.xml     全量场景（60 个可交互药品 body，12 个 slot site，45 个静态碰撞 box + 60 个药品碰撞体）
│  ├─ pharmacy_with_g1.xml   全量场景 + Galbot G1 机器人（(0.90, 1.78) 朝 +Y，27 actuators，free 底盘）
│  └─ minimal_sample.xml     最小样例（地面+1 货架+3 药盒），留给阶段 4 验证用
├─ assets/
│  ├─ visual/                28 个视觉 OBJ + 28 个 MTL（全部世界坐标；药品网格为局部坐标）
│  │  └─ textures/           37 张 PNG 贴图，全部 ≤2K（含 18 种中文药盒 + 10 种中文药瓶）
│  └─ collision/             17 个碰撞体 OBJ（全为 box / cylinder 低模，绝无高面数视觉 mesh）
├─ raw/
│  ├─ grab3d_pharmacy_shelf_boxes/   Grab3D CC0 原始素材（glb/blend/LICENSE/metadata）
│  ├─ sketchfab_models.json          Sketchfab 候选模型元数据（uid/面数/许可证）
│  └─ sketchfab/                     （空）手动下载的 Sketchfab 模型放这里，见 NOTES.md §4.2
├─ scripts/                  可复现脚本（见 §7）
├─ renders/                  Blender Cycles 预览图（persp / top / shelf_closeup / decor_shelf）
├─ intermediate/             pharmacy_preview.blend（预览用场景，含药品实例）
├─ logs/                     build_assets.log / assets_report.json / motrixsim_load_check.json
└─ validation/               （空）阶段 4 证据目录，待 MATRiX 实机验证时写入
```

## 2. 坐标 / 单位约定

- 单位：**米**；**Z 轴向上**；右手系。
- 原点：**店面中心地面**（地面 z = 0）。
- 店面内部：X ∈ [-4.5, 4.5]，Y ∈ [-3.0, 3.0]，层高 2.8 m；入口门洞在前墙（-Y 侧）x ∈ [-1.0, 1.0]，高 2.2 m。
- **机器人/顾客在 -Y 侧**，货架正面朝 -Y；`front_dir = [0, -1, 0]`。
- 4 个交互货架靠后墙（+Y）排开，中心 x = -2.70 / -0.90 / +0.90 / +2.70，y = 2.70（占 y ∈ [2.45, 2.95]）。
- 每个货架 3 层层板，**层板上表面 z = 0.75 / 1.15 / 1.55**。
- Slot 锚点命名：`shelf_<货架:02d>_layer_<层:02d>`，共 12 个，例如 `shelf_01_layer_01`；MJCF 中同时是 `<site>`（绿色半透明小球，group 4），位置=层板上表面中心，`scene_meta.json` 里 `pos` 即世界坐标。
- 药品 body 原点在几何中心，`quat="1 0 0 0"`（直立，正面朝 -Y）。

## 3. 场景内容

| 项 | 数值 |
| --- | --- |
| 交互货架 | 4 个 `shelf_group_01..04`（1.6×0.5×2.0 m，白框 + 浅木层板） |
| Slot 锚点 | 12 个（4 货架 × 3 层），可用尺寸 [1.56, 0.46, 0.37~0.42] m |
| 可交互药品 | **60 个** = 40 `medicine_box` + 20 `medicine_bottle`，每层 5 个，全部 `free joint` 可抓取 |
| 药盒 | 0.10(X) × 0.025(Y) × 0.05(Z) m，质量 0.04 kg，18 种中文包装贴图（程序化生成、虚构厂名/批准文号，无真实品牌） |
| 药瓶 | 直径 0.04 m，高 0.10 m（瓶身 0.075 + 盖 0.025），质量 0.06 kg，10 种中文标签贴图 |
| 装饰货架 | 2 个 Grab3D `pharmacy-shelf-boxes`（1.512×0.458×2.27 m，17,496 面/个），贴左右墙，内部药品为烘焙装饰不可交互 |
| 柜台 | 1 个 `counter`（1.8×0.6×0.9 + 5 cm 台面 + 收银盒），位于 (-2.6, -1.7) |
| 药柜 | 1 个 `cabinet`（0.9×0.38×1.8，玻璃门 + 3 层隔板），贴右墙前端 |
| 其它 | floor / ceiling / 6 段墙体（含门洞）/ sign_pharmacy 招牌 / 3 块吸顶灯板 + 3 盏 `<light>` |

### 3.1 面数预算（`logs/assets_report.json`）

| 类别 | 三角面 |
| --- | --- |
| 2 个装饰货架（Grab3D，唯一的大件） | 17,496 × 2 = 34,992 |
| 4 个交互货架 | 96 × 4 = 384 |
| 柜台 / 药柜 / 招牌 / 灯 / 房间 | 36 + 120 + 12 + 36 + 72 |
| 药盒（18 变体）/ 药瓶（10 变体） | 12×18 + 176×10 = 1,976（实例复用网格） |
| 场景总三角面（按实例计） | 36,452 + 药品网格增量（18 药盒 + 10 药瓶变体）≈ **40,876** ≤ 150,000 ✅ |
| 单件最大 | 17,496 ≤ 50,000 ✅ |

贴图：19 张 PNG，最大 2048×2048（`decor_shelf_basecolor.png` 1.46 MB），其余 256–1536；项目总计约 24 MB（≪ 500 MB）。

## 4. 物理参数（`mjcf/pharmacy_scene.xml`）

- `<option timestep="0.002" gravity="0 0 -9.81" iterations="100"/>`
- 静态碰撞：`friction="0.9 0.005 0.0001"`，`solref="0.004 1"`，`solimp="0.95 0.99 0.001"`，`contype=1 conaffinity=1`，group 3
- 药品碰撞：`friction="0.8 0.005 0.0001"`，`solref="0.004 1"`，`solimp="0.95 0.99 0.001"`，`condim="4"`（含扭转摩擦，利于夹爪抓取）
- 药品关节：`<joint type="free" damping="0.001" frictionloss="0.0005"/>`（未焊死）
- 质量/惯量（显式 `<inertial>`，视觉 mesh `density="0"`，碰撞 geom 不贡献质量）：
  - 药盒 m=0.04 kg，diaginertia = 1.0417e-5 / 4.1667e-5 / 3.5417e-5 kg·m²
  - 药瓶 m=0.06 kg，diaginertia = 5.6e-5 / 5.6e-5 / 1.2e-5 kg·m²
- 碰撞几何：
  - 地面/墙体：薄 box；货架：2 侧板 + 背板 + 顶板 + 踢脚 + 每层一块 0.03 m 薄 box；柜台：3 box；药柜/装饰货架：1 box；药品：box(0.10×0.025×0.05) / cylinder(r=0.02, h=0.10)
  - **MJCF 碰撞直接用原生 box/cylinder 图元**（与 `assets/collision/*.obj` 的尺寸/位置一一对应；`assets/collision/` 的 OBJ 供其他管线/3DGS 路线/外部工具使用，避免 mesh 碰撞的凸性与精度问题）
- 视觉 geom 全部 `contype=0 conaffinity=0 group=2 density=0`，不参与碰撞。

## 5. scene_meta.json

顶层字段：`scene, version, mjcf, minimal_mjcf, units, up_axis, origin, axes, robot_side, store, shelf, slot_convention, physics, counts, yolo_classes, slots, medicines`。

- `slots[12]`：`name / shelf / layer / pos[3] / size[3] / top_z / front_dir / items[5] / item_classes{medicine_box, medicine_bottle} / item_details[]`
- `medicines[60]`：`name / class / variant / mesh / anchor / shelf / layer / slot / pos[3] / size[3] / mass / quat / graspable`；药盒另有 `barcode_local`（背面 +Y 的条码区域中心/尺寸，供 `barcode_region` 标签投影）
- `yolo_classes`：`["medicine_box", "medicine_bottle", "barcode_region", "storage_slot"]`（`storage_slot` 对应 `slots`；`barcode_region` 由药盒背面 `barcode_local` 给出）

## 6. 本地验证结果（MotrixSim SDK 1.0.0，非 MATRiX 验证）

`logs/motrixsim_load_check.json`：

- `minimal_sample.xml`：load 0.13 s，3 bodies / 17 geoms / 21 dofs；500 步（1 s 仿真）稳定，`max_dz=0, max_dxy=0`，94× 实时
- `pharmacy_scene.xml`：load 0.13 s，**60 bodies / 183 geoms / 12 sites / 420 dofs**；12/12 slot site、60/60 药品 body 名称全部找到；500 步稳定 `max_dz=0, max_dxy=0`，3.1× 实时；解析无 WARN（已去掉 motrixsim 不支持的 `material@specular`、`light@exponent`、`global@offwidth/offheight`）
- Blender Cycles 预览：`renders/scene_preview_persp.png`、`scene_preview_top.png`、`scene_preview_shelf_closeup.png`、`scene_preview_decor_shelf.png`
- 注意：本机 MotrixSim 的 headless `RenderApp` 出图只显示天空盒（用 SDK 自带 trivial 示例复现同样现象），属 headless 模式自身问题。
- **窗口查看器实机验证（2026-12-23）**：`mxview.exe mjcf\pharmacy_scene.xml --play` 打开 MotrixSim Editor 1.0.0，日志 `total 47 materials loaded` / `WorldModel and 1 instances spawned`、无资产报错；截图 `renders\motrixsim_viewer_shelves.png` 可见货架、层板、药盒/药瓶、柜台、招牌贴图全部正常渲染 → textured OBJ + PNG 在 MotrixSim 1.0.0 中可用。
- 窗口模式（CPU，同 `galbot_g1\launch_g1_gpu.py` 路径）冒烟：`scripts\preview_motrixsim_gui.py` 加载 `pharmacy_scene.xml`，30 帧正常退出（加载 0.49 s，30 帧 3.15 s）；`system_camera.capture()` 在窗口模式下返回 None，未拿到 GUI 截图。
- 本机实际环境：`<PROJECT_ROOT>/03_matrix_pharmacy sim` 下是 **MotrixSim + Galbot G1**（`galbot_g1\original|simulation`、`run_g1_cpu.bat`、`run_hello.bat`），**没有 zsibot MATRiX**（详见 `NOTES.md §3`）。

## 7. 复现步骤（脚本可重跑）

```powershell
# 1) 生成程序化贴图（系统 Python + Pillow）
python <PROJECT_ROOT>/03_matrix_pharmacy\scripts\gen_textures.py
# 2) Blender headless：烘焙 Grab3D 货架贴图、导出全部 visual/collision OBJ、渲染预览
& '<BLENDER_EXE>' --background --python '<PROJECT_ROOT>/03_matrix_pharmacy\scripts\build_assets.py'
# 3) 生成 MJCF + scene_meta.json
python <PROJECT_ROOT>/03_matrix_pharmacy\scripts\build_mjcf.py
# 4) （可选）用本机 MotrixSim 做加载+500 步稳定性自检
& '<MOTRIXSIM_ROOT>\.venv\Scripts\python.exe' '<PROJECT_ROOT>/03_matrix_pharmacy\scripts\check_scene_motrixsim.py'
```

布局参数唯一来源：`scripts/layout.py`（改尺寸/层高/药品分布后重跑 2–4 即可）。

### 本机查看（MotrixSim 查看器，已验证可加载）

```powershell
& '<MOTRIXSIM_ROOT>\.venv\Scripts\mxview.exe' '<PROJECT_ROOT>/03_matrix_pharmacy\mjcf\pharmacy_scene.xml' --play
```

## 8. 阶段 4/5 待办

1. 本机没有 MATRiX（只有 MotrixSim + Galbot G1）。可选的下一步：
   - 用本机 MotrixSim 窗口模式人工确认贴图/几何渲染效果（`preview_motrixsim_gui.py` 或 `mxview`）；
   - 把 `galbot_g1\simulation\galbot_one_golf.xml` 与 `mjcf\pharmacy_scene.xml` 合并（G1 放在 -Y 侧地面），做货架定位/抓取仿真；
   - 若以后装好 MATRiX 2.0：用 `mjcf/minimal_sample.xml` 走 `CustomWorld -CustomScene=<绝对路径>` 做最小样例验证（贴图/碰撞/日志/帧率/截图），证据存 `validation/`，通过后再启动全量并补 `.bat`（阶段 5）；不支持 textured mesh 时退回 box+贴图近似或 3DGS（阶段 6）。
2. MATRiX 启动命令模板（**未在本机验证**，来自任务书/官方文档描述，路径以实际安装为准）：

```bat
:: 在 MATRiX 安装根目录下（CustomWorld 启动配置）
UeSim.exe -UserDir="<MATRiX>\UeSim" -UeSimConfig="<MATRiX>\launch-CustomWorld.json" -CustomScene="<PROJECT_ROOT>/03_matrix_pharmacy\mjcf\minimal_sample.xml"
```

## 8.1 机器人交互（Galbot G1）

- 生成：`python scripts\build_scene_with_robot.py [robot_x robot_y]` → `mjcf/pharmacy_with_g1.xml`（默认机器人 (0.90, 1.78)，面向后墙货架 03；G1 网格已复制到 `assets\robots\galbot_g1\`）。
- 稳定性：`& '<MOTRIXSIM_ROOT>\.venv\Scripts\python.exe' scripts\test_robot_interaction.py settle` → 500 步稳定，60 个药品零位移。
- 交互：`... scripts\test_robot_grasp.py` → 右臂 IK 到达 `medicine_box_022`，夹爪接触并推动药盒约 1.4 cm（x 0.900→0.886），尚未稳定提起（dz=0）→ 药品物理可交互，抓取控制待调。
- 查看：`mxview.exe mjcf\pharmacy_with_g1.xml --play`。
- 传感器（`build_scene_with_robot.py` 生成，44 个 sensor + 3 个场景相机；验证脚本 `scripts\test_robot_sensors.py` → `logs\robot_sensors_test.json`，`ALL_OK=true`）：

| 类型 | 名称 | 安装位置（site/body） | 说明 |
| --- | --- | --- | --- |
| jointvel ×25 | `vel_leg_joint1..5` / `vel_head_joint1..2` / `vel_left_arm_joint1..7` / `vel_right_arm_joint1..7` / `vel_wheel1..4` | 各关节 | 原 G1 `<sensor>` 段恢复 |
| 加速度计/陀螺仪/速度计 | `imu_accel` / `imu_gyro` / `imu_velocimeter` | `imu_site` @ `torso_base_link` | site 轴对齐 base（X 前、Y 左、Z 上），静止读数 (0,0,9.81) |
| 激光雷达 | `mid360_lidar`（profile `mid360_profile`） | `lidar_site` @ `base_link` (0.235, 0, 0.2144) = chassis_lidar 位置 | 360°×32 线、-7°..52°、cutoff 40 m、10 Hz、`exclude=parentsubtree`；输出 distance+point（世界坐标），360×32×4 |
| 深度相机 ×3（raycast） | `head_camera_depth` / `left_wrist_camera_depth` / `right_wrist_camera_depth` | `head_camera_site` @ `head_link2` 镜头条；左右腕 `*_wrist_camera_link` | 64×48、fx=fy=50、cx=32、cy=24、near 0.05 / far 6、30 Hz，光学系 +Z 前 +X 右 +Y 下，输出 depth+point，64×48×4 |
| RGB 场景相机 ×3 | `head_camera` / `left_wrist_camera` / `right_wrist_camera` | 同上（`<camera>`，MuJoCo 约定 -Z 朝前） | 供 RenderApp / 查看器切换视角 |
| 触觉 ×4 | `left_gripper_r_touch` / `left_gripper_l_touch` / `right_gripper_r_touch` / `right_gripper_l_touch` | 各指尖 site（finger link 局部 (0.035,0,0)，球 r=8 mm） | 法向力 N，静止为 0 |
| 超声波 ×8（仿真） | `ultrasonic_front_left/front_right/left_left/left_right/back_left/back_right/right_left/right_right` | `ultrasonic_*_site` @ `base_link` 底盘周边 r=0.31 m、z=0.12 m，每侧 2 个探头 | 1×1 raycast 模拟近距测距：near 0.03 / far 3.0 m、10 Hz、`exclude=parentsubtree`；无回波返回 -1 |

  实测（静止 0.5 s）：25 路 jointvel max|v|=0.00045；`imu_accel`=(0,0,9.81)、gyro/vel≈0；`mid360_lidar` 命中 8421/11520（0.66–7.72 m）；头部深度 3072/3072 有效（0.48–0.95 m，正对货架 03）；腕部深度 2766/3072 有效（含自身夹爪约 10% 像素）；4 路 touch=0；8 路超声波 `front_left/right`≈0.90 m、`left_left/right_right`≈2.38 m、其余超 3 m 量程返回 -1。加传感器后 500 步 settle 仍稳定（0.74 s）、60 个药品零漂移。
  注意：MuJoCo 无法解析 motrixsim 专有的 `<lidar>`/`<raycastcamera>`，`test_robot_grasp.py` 里用 `load_mujoco_compat()` 去临时副本加载；motrixsim 不支持 MJCF 的 `cutoff`/`noise`/`user` 传感器属性。

## 8.2 YOLO 合成数据管线

- 采集：`& '<MOTRIXSIM_ROOT>\.venv\Scripts\python.exe' scripts\collect_sim_dataset.py --samples 2` → `sim_dataset/`（24 个机位 = 12 槽位 × 前视/俯视；每个 sample 前随机打乱 60 个药品在层板上的位置/朝向；RGB 相机 + id 分割相机自动出 bbox，按货架 4 划 val）。约 58 s 出 48 张。
- 增强：`python scripts\augment_yolo_dataset.py --copies 2`（亮度/对比度/色温/模糊/噪声/JPEG 重压缩，标签沿用；当前 train 108 / val 36 张，含 `aug*`）。
- 输出：`sim_dataset/data.yaml`（nc=2：`medicine_box` / `medicine_bottle`）、`collect_stats.json`、`_preview/`（带框预览）。
- 真照片替换入口：把真实包装照片放进 `raw\real_packaging\`，命名为 `box_01.jpg..box_18.jpg` / `bottle_01.jpg..bottle_10.jpg`（或任意 `box_*` / `bottle_*`），运行 `python scripts\apply_real_textures.py` 即可把照片合成进 6 面/标签贴图（同名覆盖，无需重建）；真实照片仍需用户自行提供（合法来源）。
- 现状说明：贴图为程序化中文包装（矢量风格），合成图适合做预训练/自动标注验证，与真实药店照片仍有域差距，建议少量真实照片微调。

## 8.3 Vision Dataset Factory 阶段 0 审计（2026-12-23）

- 审计文档：`docs/COLLECTOR_TECHNICAL_AUDIT.md`；实施计划：`docs/VISION_DATASET_FACTORY_IMPLEMENTATION_PLAN.md`。
- 可复跑脚本：
  - `scripts/phase0_audit_probe.py` → `logs/phase0_audit.json`
  - `scripts/phase0_seg_id_check.py` → `logs/phase0_seg_id_check.json`
  - `scripts/verify_phase0_minimal_capture.py` → `datasets/phase0_smoke/`、`logs/phase0_minimal_verify.json`
- 结论：机器人自带相机 RGB → GT Id 分割 → bbox → 叠加预览最小链路已跑通（`ok=true`）；关键限制：Id 图为 8-bit，geom id≥255 钳制为 255（本场景药品/环境安全，机器人夹爪受影响）；渲染首帧为暗帧需预热；新平台固定类别 ID 为 `0=medicine_bottle, 1=medicine_box, 2=medicine_cabinet(独立药柜+药品货架), 3=robot_gripper(左右合并)`（药品 ID 与旧 `sim_dataset/` 相反，旧数据隔离）。
- 4 类多目标 YOLO 演示：`scripts/verify_4class_capture.py`（复用 vdf_annotation.py）→ `datasets/yolo_demo_4class/`（images/labels/previews）、`logs/verify_4class_capture.json`（`ok=true`，含 3 个样本、4 类全覆盖、同帧多物体/多类别；夹爪 bbox 由 3D 视觉网格顶点投影裁剪得到）。

## 9. 已知问题 / 限制

1. **本机没有 MATRiX 2.0 主程序**：`<PROJECT_ROOT>/03_matrix_pharmacy sim` 实际是 MotrixSim（SDK 1.0.0 + `.venv`）+ `galbot_g1`（G1 机器人模型与启动脚本）+ `run_hello.bat` + `.caches` + `.workbuddy`；无 `UeSim.exe` / `-CustomScene` 入口（`.workbuddy` 日志明确记录“项目真身是 MotrixSim，不是 zsibot MATRiX，误下载已清理”）。本机 GPU 模式因显存不足不可用，CPU 模式正常。
2. **Sketchfab 模型未下载**（需登录/无 API token）：当前场景为「Grab3D 装饰货架 + 程序化交互货架/柜台/药柜/药品」；下载清单与期望文件名见 `NOTES.md §4.2`、`CREDITS.md §2`。拿到模型后可扩展 `build_assets.py` 处理（含 decimate 到 5 万面/件、烘焙单张 2K 贴图）。
3. 装饰货架（Grab3D）内部药品是模型自带装饰，不可交互；交互药品全部来自 60 个独立 free body。
4. 药盒/药瓶贴图为自绘通用标签（英文品类词 + 条码条纹），无任何真实药品品牌商标；`barcode_region` 仅作为 meta 中的几何区域，不含真实条码。
5. 本机 MotrixSim headless `RenderApp` 只输出天空盒（含 SDK 自带示例），故贴图渲染正确性未由本机渲染器证实，待 MATRiX 实机验证。
6. `scene_meta.json` 中 `slots[].pos` 是层板上表面中心的世界坐标（不是药盒中心）；抓取目标请用 `item_details[].pos` 或 `medicines[].pos`。
