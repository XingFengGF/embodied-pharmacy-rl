# NOTES — 阶段 0 环境核查记录

核查日期：2026-12-22（以本机实际文件为准）

## 1. 工作目录

| 项 | 实际路径 |
| --- | --- |
| 用户说的项目目录 `E:\具身智能项目\` | 本机实际为 `E:\具身智能项目、\`（末尾带中文顿号），本产物放在 `E:\具身智能项目、\matrix_pharmacy\` |
| 已有 YOLO 工作 | `E:\具身智能项目、\medicine_yolo\results\logs\merged_a_d\`（仅日志，本次未改动） |

## 2. 工具与版本

| 工具 | 版本 | 路径 | 备注 |
| --- | --- | --- | --- |
| Blender | 5.3.1（hash 6dba84d904e6, 2026-12-08） | `D:\Apps\Blender\blender.exe` | 用户要求 4.x headless；本机实际装的是 5.3.1，headless `--background --python` 已验证可用 |
| Python（系统） | 3.13.17 | `C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe` | 用于 Sketchfab/Grab3D 查询与 MJCF 生成脚本 |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB, 驱动 621.40；另有 AMD Radeon 610M | — | Blender Cycles 已识别 CUDA / OptiX / HIP 设备 |
| 操作系统 | Windows 11（10.0.26100），64 位 | — | PowerShell 5.1 |

## 3. 仿真环境实际情况（重要，2026-12-23 更新）

`D:\matrix sim\` 实际结构（用户确认 + 本机核查）：

```
D:\matrix sim\
├─ motrixsim\        MotrixSim 仓库 + .venv（CPU 模式验证通过）
├─ galbot_g1\        original / simulation / launch_g1_gpu.py / run_g1_cpu.bat / run_g1_gpu.bat
├─ run_hello.bat     一键运行默认示例（默认模型 = Galbot G1）
├─ .caches\          uv / python / warp / tmp 缓存
└─ .workbuddy\       工作日志（memory\2026-12-22.md）
```

- 据 `.workbuddy\memory\2026-12-22.md`：**本机项目真身是 MotrixSim（Motphys 物理仿真），不是 zsibot MATRiX（误下载已清理）**。
- `galbot_g1\original\` = GalaxyGeneralRobotics/galbot_one_golf_description（G1 机器人 URDF/MJCF/USD），`galbot_g1\simulation\` 为其 MJCF 拷贝 `galbot_one_golf.xml` + meshes。
- `galbot_g1\launch_g1_gpu.py`：`--cpu` 走 `import motrixsim as mx` + `RenderApp("warn")`（窗口模式），`--frames N` 可跑 N 帧后退出；`run_g1_cpu.bat` / `run_g1_gpu.bat` / `run_hello.bat` 用 `uv run --extra gpu python ...` 启动，缓存统一在 `D:\matrix sim\.caches`。
- 本机验证状态（来自工作日志）：CPU 模式通过（104 links / 77 joints / 27 actuators，60 帧）；**GPU 模式当前不可用**（Warp AOT preload 在 8GB 显存被向日葵 AweSun 占约 4.5GB 时 access violation）。
- `D:\matrix sim\motrixsim\` 是 **MotrixSim 文档/示例仓库 + 本地 .venv**：
  - `pyproject.toml`：`name = "motrixsim-docs"`，依赖 `motrixsim==1.0.0`、`mujoco>=4.0.0`（实际装的是 mujoco 4.0.1）。
  - `.venv\Scripts\` 里的可执行文件：`python.exe`(3.13.17)、`mxview.exe`、`mxpython.exe`、`acd.exe`、`mx-ibl-bake.exe`、`mujoco-studio.exe`、`mxlicense.exe` 等。
  - `mxview.exe --help`：`usage: mxview [-h] [--play] [model]` —— `Load a model and open the motrixsim viewer.`，`model` 可以是模型文件（MJCF/URDF/USD）或独立 OBJ/STL 网格；`--play` 直接进入播放态。
  - `mxpython.exe`：用 venv 环境执行一个 Python 脚本（`mxpython script.py`）。
- **没有找到 MATRiX 2.0 主程序**：全盘（D:/E:/C: 用户目录、Program Files、快捷方式、注册表卸载项）均未找到 `UeSim*.exe`、`MATRiX*.exe`、`CustomWorld`/`CustomScene`/`3DGSWorld` 字样或 `CustomWorldBundle.pak` 等 DLC 文件。
- 结论：本机实际可用的仿真运行时是 **MotrixSim SDK 1.0.0（CPU 模式）+ Galbot G1 模型**；任务书里 `-CustomScene=<MJCF>` 的 MATRiX `CustomWorld` 入口在本机不存在。
- 用户已确认：**先只做到阶段 3**（素材、Blender 处理、MJCF 编写）。
- 2026-12-23 补充验证：按 `galbot_g1\launch_g1_gpu.py` 的 CPU 路径（`mx.load_model` + `RenderApp("warn")`）跑 `scripts\preview_motrixsim_gui.py` 加载 `mjcf\pharmacy_scene.xml`，30 帧正常退出：加载 0.49 s，60 bodies / 183 geoms / 12 sites，30 帧 3.15 s（含窗口初始化）；`system_camera.capture()` 在窗口模式下返回 None（bevy 截图通道报 closed channel），未拿到 GUI 截图。
- 2026-12-23 机器人合并与交互测试：`scripts\build_scene_with_robot.py` 把 Galbot G1（`assets\robots\galbot_g1\`，从 `D:\matrix sim\galbot_g1\simulation` 复制，10.3 MB）合并进场景生成 `mjcf\pharmacy_with_g1.xml`（机器人位于 (0.90, 1.78)，朝向 +Y，yaw +90°，27 actuators，含 floating_base 与 4 个轮子速度执行器）。`scripts\test_robot_interaction.py settle`：500 步稳定、60 个药品零位移。`scripts\test_robot_grasp.py`：mujoco 做右臂 6-DOF IK + 路径避障，motrixsim CPU 执行——右臂到达 shelf_03_layer_01 的 `medicine_box_022` 并接触推动药盒约 1.4 cm（x 0.900→0.886），但未稳定提起（dz=0，夹爪/跟踪误差 3–4 cm），结论：**药品物理可交互，抓取控制需进一步调参**（`logs\robot_grasp_test.json`）。
- 2026-12-23 机器人传感器全量接入：`build_scene_with_robot.py` 在 `pharmacy_with_g1.xml` 中生成 36 个 sensor + 3 个场景相机——25 jointvel（恢复 G1 原 `<sensor>`）、IMU（`imu_site`@torso_base_link，accelerometer/gyro/velocimeter）、`mid360_lidar`（`lidar_site`@base_link (0.235,0,0.2144) 对应 chassis_lidar 位置，360×32、-7..52°、40 m、10 Hz、`exclude=parentsubtree`）、3 个 `raycastcamera` 深度相机（头部镜头条 (0.092,-0.049,0)@head_link2 与左右腕 camera link，64×48、30 Hz）、4 个指尖 `touch`（finger link (0.035,0,0)）。site 局部四元数用 mujoco `mju_mat2Quat` 按静止位姿反算（注意 motrixsim `get_pose` 四元数顺序为 xyzw）。`scripts\test_robot_sensors.py` 验证 `ALL_OK=true`（`logs\robot_sensors_test.json`）。另：motrixsim 专有 `<lidar>/<raycastcamera>` 会让 mujoco 解析失败，`test_robot_grasp.py` 增加 `load_mujoco_compat()` 去临时副本加载。
- 2026-12-23 贴图升级 + YOLO 数据管线：`gen_textures.py` 扩到 37 张（18 种中文药盒 + 10 种中文药瓶，含说明书摘要/条码/规格/虚构厂名与国药准字，仍为程序化矢量风格）；`layout.py` N_BOX_VARIANTS=18 / N_BOTTLE_VARIANTS=10，`build_mjcf.py` 改为按变体循环生成 MATERIALS/MESHES；Blender `build_assets.py` 重建 28 套药品 OBJ/MTL 与预览；`build_mjcf.py`+`build_scene_with_robot.py` 重建（60 药品/36 传感器/3 相机）；`check_scene_motrixsim.py` CHECK_OK、`check_deliverables.py` CONSISTENCY_OK。`collect_sim_dataset.py --samples 2` 采集 48 张（train 36 / val 12，box 319 / bottle 174 框），`augment_yolo_dataset.py --copies 2` 后 train 108 / val 36；新增 `apply_real_textures.py` 供真实包装照片一键替换贴图（`raw\real_packaging\`）。真实药品照片/ Sketchfab 模型仍需用户提供（raw 下无新下载）。
- 2026-12-23 窗口查看器实机验证：`mxview.exe mjcf\pharmacy_scene.xml --play` 打开 MotrixSim Editor 1.0.0（Vulkan 渲染走 RTX 5060，日志 `total 47 materials loaded` / `WorldModel and 1 instances spawned`，无资产加载错误）；桌面截图 `renders\motrixsim_viewer_shelves.png` 可见货架/层板/药盒/药瓶/柜台/招牌贴图全部正常渲染 → **textured OBJ mesh + PNG 贴图在 MotrixSim 1.0.0 查看器中可用**（此前 headless RenderApp 只出天空盒是 headless 模式自身问题）。
- 2026-12-23 GPU 复测（显存空闲 6760 MiB 时）：Warp 1.17.0 能识别 `cuda:0`（RTX 5060 Laptop，8 GiB，sm_120，CUDA 12.9 / Driver 13.5），自写 Warp JIT kernel 在 cuda:0 上运行成功；但 `import motrixsim.gpu` 仍失败——128 个模块 cubin 全部加载成功（204 次 load OK），随后 612 个 module/block_dim kernel 句柄查找全部 `access violation`（`AOT initialization failed: AOT preload failed for 204 module/block_dim pair(s)`），与显存无关；试过 `CUDA_MODULE_LOADING=EAGER`、`WARP_CACHE_PATH` 指到 `.caches\warp`、`warp.config.enable_mempool=False` 均无效；PyPI 镜像上 motrixsim 最新就是 1.0.0，warp-lang 被 pin 为 1.17.0，AOT cubin 覆盖 sm_80/86/89/120 且文件完整。结论：**GPU 物理后端是 motrixsim 1.0.0 AOT 预加载在本机（Win + sm_120 + Warp 1.17.0）的兼容性故障，用户侧无法绕过；渲染/查看器（wgpu）本身可用 GPU，物理仿真走 CPU。**

### 3.1 本机 MotrixSim 读取到的 MJCF 支持（来自本机文档与示例，非编造）

来源：`D:\matrix sim\motrixsim\docs\source\zh_CN\user_guide\...` 与 `examples\assets\store\`。

- 加载入口：`motrixsim.load_model(path)` 支持 MJCF / URDF / USD；查看器 `mxview <model.xml> [--play]` 或 `mx.viewer.launch(model, play=True)`；无头渲染用 `motrixsim.render.RenderApp(headless=True)`（`examples/viewer/headless.py`）。
- 几何体：`plane / hfield / sphere / capsule / cylinder / box / mesh / sdf`（mesh 需引用 `<asset><mesh>`）。
- 本机自带的 `examples/assets/store/scene.xml + store.xml` 就是「OBJ 视觉网格 + PNG 贴图 + 简化 box/cylinder 碰撞」的范例：
  - `<texture type="2d" name="..." file="./assets/xxx.png"/>`
  - `<material name="..." texture="..." specular="..." reflectance="..." metallic="..." roughness="..."/>`
  - `<mesh class="visual" name="V_xxx" file="./assets/xxx.obj"/>`
  - `<default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="2"/></default>`（纯视觉，不参与碰撞）
  - 碰撞用 `<default class="collision">` 里的 box/cylinder/mesh，`contype="1" conaffinity="1"`。
- 文档未提及 `CustomWorld`/`-CustomScene`（那是 MATRiX(UE) 外壳的参数，不在 motrixsim SDK 内）。

## 4. 阶段 1 素材获取情况

### 4.1 已自动下载（无需登录）

- Grab3D `pharmacy-shelf-boxes`（CC0-1.0，1.512×0.458×2.27 m，17,496 三角面，2K baseColor/roughness/metallic/normal，风格化药盒）
  - 来源页：https://grab3d.com/models/furniture/pharmacy-shelf-boxes/
  - 保存到：`raw\grab3d_pharmacy_shelf_boxes\`（glb / blend / obj.zip / LICENSE.txt / manifest.json / metadata.json）

### 4.2 需要手动下载（Sketchfab，需登录；本机无 SKETCHFAB_API_TOKEN）

Sketchfab 公共 API 已核实以下模型均为 `isDownloadable=true`、`CC Attribution (by)`，作者 vmmaniac（除 MIRIA 为 ricfoz）。
登录后打开模型页 → Download 3D Model → 选 **glTF** 或 **Original**，下载后按下表命名放到 `raw\sketchfab\`：

| 期望文件名（放 `raw\sketchfab\`） | 模型 | 作者 | uid | 面数 | 页面 |
| --- | --- | --- | --- | --- | --- |
| `farmacia_layout.zip` | Metaretail: Farmacia Layout | vmmaniac | d1159fb3d6844edb9a87db02a22bfafa | 373,661 | https://sketchfab.com/3d-models/none-d1159fb3d6844edb9a87db02a22bfafa |
| `visual_merchandising.zip` | Metaretail: Farmacia - Visual Merchandising | vmmaniac | ebf2eb9decc7460e9b04ff8aee6ddbc0 | 193,274 | https://sketchfab.com/3d-models/none-ebf2eb9decc7460e9b04ff8aee6ddbc0 |
| `linden_producto.zip` | Metaretail: Mueble Farmacia Linden PRODUCTO | vmmaniac | 58b545ded60f40af91918e323ead239c | 26,875 | https://sketchfab.com/3d-models/none-58b545ded60f40af91918e323ead239c |
| `farmacia_mobiliario.zip`（可选） | Metaretail: Farmacia mobiliario | vmmaniac | 5e2e0fbbb3ee4795b8d310b618380ce3 | 187,934 | https://sketchfab.com/3d-models/none-5e2e0fbbb3ee4795b8d310b618380ce3 |
| `miria_farma.zip`（可选） | 3D MIRIA FARMA SHOPPING | ricfoz | 2a0f4b0f6e144ad89fd021a1a339fa86 | 1,117,580 | https://sketchfab.com/3d-models/none-2a0f4b0f6e144ad89fd021a1a339fa86 |

若拿到 Sketchfab API token（OAuth token），也可直接运行：
`python scripts\sketchfab_download.py <token>`，脚本会把上述模型下载解压到 `raw\sketchfab\<name>\`。

## 5. 当前阶段状态

- [x] 阶段 0：环境核查（本文件）
- [x] 阶段 1：Grab3D `pharmacy-shelf-boxes` 已下载（CC0）；Sketchfab 5 个模型已给出页面直链/期望文件名，待用户手动下载（不阻塞阶段 2/3）
- [x] 阶段 2：Blender 处理完成 —— `scripts/gen_textures.py` 生成 19 张贴图（≤2K），`scripts/build_assets.py` 烘焙 Grab3D 货架为单张 2K baseColor、导出 28 个 visual OBJ+MTL 与 17 个 collision OBJ（全部 box/cylinder），并渲染 4 张预览图
- [x] 阶段 3：`scripts/build_mjcf.py` 生成 `mjcf/pharmacy_scene.xml`、`mjcf/minimal_sample.xml`、`scene_meta.json`（12 slots / 60 药品 = 40 盒 + 20 瓶）
- [x] 阶段 3 自检（本机 MotrixSim SDK 1.0.0，非 MATRiX）：`scripts/check_scene_motrixsim.py` 两个 MJCF 均加载成功、名称全匹配、500 步稳定（`logs/motrixsim_load_check.json`）
- [ ] 阶段 4：MATRiX `CustomWorld -CustomScene` 小样验证 —— 本机无 MATRiX 主程序，按用户决定先不做，待 MATRiX 装好后进行
- [ ] 阶段 5/6/7 剩余：启动 .bat（阶段 5）、3DGS 备选（阶段 6，可选）

### 5.1 本机 MotrixSim headless 渲染探测结果

- `motrixsim.render.RenderApp(headless=True)` 在本机可启动并出图，但只渲染出 `<texture type="skybox">` 渐变，几何体不出现；
- 用 SDK 自带的最小内联示例（plane + box + 定向光）复现同样现象 → 属本机渲染环境/适配问题，与我们的 MJCF/资产无关；
- 因此**贴图是否在仿真器中正确渲染**目前只能等 MATRiX 实机验证；当前视觉检查依据是 Blender Cycles 预览图（`renders/`）。
