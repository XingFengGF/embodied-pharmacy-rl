# Vision Dataset Factory — 阶段 0 技术审计（COLLECTOR_TECHNICAL_AUDIT）

- 审计日期：2026-12-23
- 审计对象：`<PROJECT_ROOT>/03_matrix_pharmacy\`（场景 `mjcf/pharmacy_with_g1.xml`）
- 运行环境：MotrixSim 1.0.0（`<MOTRIXSIM_ROOT>\.venv`，Python 3.13.17，CPU 物理后端）
- 审计原则：只记录本机实际运行或源码/配置可核实的事实；禁止虚构 API。
- 证据文件（均由本仓库脚本重新生成，可复跑）：
  - `logs/phase0_audit.json` ← `scripts/phase0_audit_probe.py`
  - `logs/phase0_seg_id_check.json` ← `scripts/phase0_seg_id_check.py`
  - `logs/phase0_minimal_verify.json` ← `scripts/verify_phase0_minimal_capture.py`
  - `datasets/phase0_smoke/sample_000001`、`sample_000002`（最小链路样本 + 预览图）

---

## 0. 结论摘要（先看这里）

| 项 | 状态 | 关键事实 |
|---|---|---|
| MotrixSim Python API / 加载场景 | 已运行验证 | `mx.load_model` / `msd.from_file` 正常；CPU 物理可用 |
| 机器人 3 个相机 `<camera>` | 已运行验证 | `head_camera`、`left_wrist_camera`、`right_wrist_camera` 均随机器人 link 运动，可离屏出 RGB 图 |
| 相机内参/外参/投影约定 | 已运行验证 | `get_camera_poses` 返回世界位姿 `[pos, quat_xyzw]`（MuJoCo 相机系 `+X 右 +Y 上 -Z 前`）；640×480、fovy=45° 时 `fx=fy=579.41, cx=320, cy=240`；3D→2D 投影与分割 bbox 中心误差均值 1.63 px、最大 2.41 px（4 个完整可见实例） |
| 机器人深度传感器 | 已运行验证 | 3 路 `raycastcamera` 64×48 输出 `depth(m)+point(world)`；头部与 RGB 相机对齐误差均值 0.0325 px、p95 0.053 px；腕部均值 0.21–0.26 px、p95 0.43–0.61 px（外参常数 4 位小数舍入造成） |
| 实例分割（Id 图） | 已运行验证，有限制 | `msd.Segmentation.Id` 可用，`render_id = geom_id + 1`，0 为背景；但输出是 **R8（0–255）**，id ≥255 被**钳制为 255**（合成 300 geom 实测：g254→255，g255+→255）。本场景 450 geom：药品 geom（64–183）和环境 geom（1–18）安全；索引 ≥254 的 196 个 geom（主要是机器人零部件）会冲突 |
| 机器人运动控制 | 已运行验证（有限制） | 底盘 4 轮速度执行器：对侧差速可前进/后退，同向可原地旋转约 105°/s（±5 rad/s 实测），**左右平移组合无运动**；机械臂/头部位置执行器跟踪准确；夹爪 1-DOF 可响应，但“ctrl 开/合方向”非线性、未标定 |
| 机器人实际采集 + 自动标注最小链路 | 已运行验证 | 头部相机 RGB → GT 分割 → 4 个药品实例 bbox → 叠加预览；机器人 `rotate_base` 后相机视角变化 32.71°、图像平均绝对差 21.6，证明“机器人运动真实影响相机视角” |
| 时间戳 | 部分确认 | `SceneData` 无全局 sim_time 字段；平台用 `step_count × 0.002 s` 记录；深度/激光雷达是带 `update_period` 的缓存帧，存在采样时刻与当前步位姿不一致的可能（官方文档明确提示） |
| 条形码 | 已确认当前不可用 | 40 个药盒的条码区域是程序化随机条纹，不是合法 EAN/UPC 码制；640×480 在 0.66 m 处仅约 61×19 px；环境无 cv2/pyzbar；本阶段不做识别模块 |
| 环境光照随机化 | 尚未确认 | 可通过 MJCF/MSD 改 light，但运行时随机化接口未审计 |
| 夹爪 Mask/Keypoints | 尚未确认 + 有平台限制 | 机器人 geom id 溢出 8-bit Id 图；需 Phase 3 专门验证替代方案，目前不能声称已可行 |

**总体判断：阶段 0 的核心采集链路（机器人自带相机采集 → 仿真真值生成 bbox → 叠加预览 → 预览落盘）已经跑通并有可复现脚本；允许进入阶段 1。** 但仍存在 4 个必须在后续阶段正面处理的问题：① 8-bit 分割 ID 钳制影响机器人自身（夹爪）Mask；② 腕部相机静止姿态看不到货架药品，且腕部 RGB/深度分辨率不一致；③ 可见度/截断比例尚未实现；④ 时间同步只能做到步级关联。

---

## 1. 仓库与可运行入口

### 1.1 现有目录（与本阶段相关）

| 路径 | 作用 |
|---|---|
| `mjcf/pharmacy_with_g1.xml` | 主场景：药房 + Galbot G1，60 个可交互药品 |
| `mjcf/pharmacy_scene.xml` | 无机器人静态场景 |
| `assets/robots/galbot_g1/` | G1 模型（MJCF + meshes） |
| `scene_meta.json` | 12 个 slot、60 个药品的几何/布局真值 |
| `scripts/build_scene_with_robot.py` | 合并场景 + 安装 36 个传感器 / 3 个相机 |
| `scripts/test_robot_sensors.py` | 36 传感器读取自检（`ALL_OK=true`） |
| `scripts/collect_sim_dataset.py` | **旧管线**：注入固定场景相机采集 YOLO 数据（见 §8.3，不属于新平台） |
| `scripts/phase0_audit_probe.py` | **本次新增**：阶段 0 能力审计脚本 |
| `scripts/phase0_seg_id_check.py` | **本次新增**：8-bit 分割 ID 钳制合成验证 |
| `scripts/verify_phase0_minimal_capture.py` | **本次新增**：最小可运行机器人观察 + 采集中间链路 |

### 1.2 运行命令

```powershell
$py = '<MOTRIXSIM_ROOT>\.venv\Scripts\python.exe'
& $py '<PROJECT_ROOT>/03_matrix_pharmacy\scripts\phase0_audit_probe.py'
& $py '<PROJECT_ROOT>/03_matrix_pharmacy\scripts\phase0_seg_id_check.py'
& $py '<PROJECT_ROOT>/03_matrix_pharmacy\scripts\verify_phase0_minimal_capture.py'
```

### 1.3 渲染环境更正

- 之前 `NOTES.md` 里“headless `RenderApp` 只出天空盒”的结论不准确。本次实测：使用 `msd.from_file` 构建模型、`RenderApp(headless=True)` 离屏渲染，机器人自身 `<camera>` 可以正常输出带贴图 RGB 图（`head_camera` 可见货架与药盒/药瓶）。
- 但**第 1 次 `render.sync` 后抓到的帧是不完整的暗帧**（实测 RGB 均值 46.8、std 1.8），连续同步 2 次以上才正常（均值 149.3、std 31.5，后续稳定）。因此采集前必须做画面预热 + 稳定性判定，不能 launch 后立即抓图。
- GPU 物理后端仍不可用（与 `NOTES.md` 一致），本审计全部使用 CPU 物理；离屏渲染走 Vulkan（RTX 5060）正常。

---

## 2. 模型结构审计

来自 `mx.load_model` 与 `logs/phase0_audit.json`：

| 项 | 数值 |
|---|---|
| MotrixSim | 1.0.0（`importlib.metadata`） |
| Python | 3.13.17 |
| bodies | 61（60 药品 + `base_link` 机器人本体） |
| links | 164（机器人 104 + 药品 60） |
| joints | 77 |
| actuators | 27 |
| sensors | 36 |
| geoms | 450 |
| timestep | 0.002 s（500 Hz） |
| cameras | 3（均在机器人 link 上） |

### 2.1 机器人自由度与执行器

| 组 | 数量 | 执行器类型 | 控制范围（关键） | 说明 |
|---|---:|---|---|---|
| `leg_joint1..5` | 5 | position | 见 XML | 5-DOF 升降/关节腿，本阶段观察任务暂不使用 |
| `head_joint1..2` | 2 | position | head1 ±1.5208；head2 −0.2143..0.4936 rad | 控制头部相机朝向，实测 ctrl=0.4 后相机位置/姿态变化 |
| `left/right_arm_joint1..7` | 14 | position | arm1 ±3.0043；arm2 ±1.6081；arm3/5 ±2.9170；arm4 左 −2.568..1.870 / 右 −1.870..2.568；arm6 左 −0.823..0.735 / 右 −0.735..0.823；arm7 ±1.5382 | 实测 ctrl=0.4、1 s 后关节到位 0.400，跟踪准确 |
| `left/right_gripper_joint` | 2 | position | 0..1.703 | 1-DOF 联动夹爪；**开合方向未标定**，见 §3.3 |
| `wheel1..4_joint` | 4 | velocity | ±42.935 rad/s，力限 ±17 N | 底盘 4 轮，详见 §3.1 |

- 关节状态读取：`model.get_joint(name).get_dof_pos(data)` / `get_dof_vel(data)`、`range`、`axis` 均可用。
- 关节速度传感器 25 路（`vel_*`）已接入，静止 max|v| ≈ 0.0036。
- 执行器控制限值可批量获取：`model.actuator_ctrl_limits` 形状 `(2, 27)`（行 0=min，行 1=max）。
- `data.reset(model)` 会同时复位 dof、执行器 ctrl，并把 `base_link` 复位到初始位姿（实测旋转后 reset：base 回到 (0.9, 1.78, 0.0338)、yaw 90°、wheel ctrl 0）。
- 复位/初始化也可找 `body.floatingbase.set_translation/set_rotation`（写回 `data.dof_pos`，需 `forward_kinematic`/`step` 后才更新 link 树）。

---

## 3. 机器人运动学与控制能力

### 3.1 底盘（4 轮 + 浮动基）

- `base_link` 下带 `<freejoint>`（`floatingbase`），`worldbody` 初始位姿 `(0.90, 1.78, 0.034366)`、yaw +90°（机器人局部 +X 朝世界 +Y，面向后墙货架）。
- 4 个轮子位于 base 局部 `(±0.176493, ±0.176493, 0.071834)`，轮体自身 yaw 分别为 −135° / −45° / +45° / +135°（45° 布局的全向轮结构），轮关节轴均为局部 X，铰链无位置限位。
- 实测（每次新建 `SceneData`、先 settle 150 步；局部位移是相对初始车头方向）：

| 试验 | wheel ctrl (1,2,3,4) | 时长 | 局部位移 (m) | 速度 | yaw 变化 |
|---|---|---:|---|---:|---:|
| 前进 | `[-5,-5,+5,+5]` | 1.0 s | `(+0.370, +0.011)` | 0.371 m/s | +0.7° |
| 后退 | `[+5,+5,-5,-5]` | 1.0 s | `(-0.634, +0.024)` | 0.634 m/s | −1.5° |
| 原地旋转 | `[+5,+5,+5,+5]` | 0.5 s | `(-0.006, -0.012)` | 0.026 m/s | **+52.6°** |
| 反向旋转 | `[-5,-5,-5,-5]` | 0.5 s | `(-0.008, +0.011)` | 0.027 m/s | **−52.7°** |
| 试探平移 | `[+5,-5,+5,-5]` | 0.5 s | `(0.000, 0.000)` | 0.000 m/s | 0.0° |

结论：
- **前进/后退/原地旋转可用**；前进与后退速度不对称（0.371 vs 0.634 m/s），说明轮地摩擦/45° 滚子方向导致正反向响应不同，阶段 1 必须用闭环（`base_link` 位姿反馈）而不是开环时间控制。
- 本次只试了一种平移组合就得到零位移，**不能据此判断底盘一定不支持全向平移**，也不能假设支持；在专门标定出正确的全向轮混控矩阵前，动作库**不启用左右平移**（与方案书 §5.3 一致）。
- 原地旋转 0.5 s 内位置漂移仅约 1.3 cm，适合作为“真实机器人观察动作”demo；长时间开环旋转会累积漂移。
- 轮速传感器 `vel_wheel1..4` 可读，实测设定 5 rad/s 时读数约 4.69–5.04，执行器速度跟踪基本到位。

### 3.2 机械臂与头部

- 双臂 7-DOF 位置执行器，静止初始全 0；实测 `right_arm_joint1 ctrl=0.4`，1 s 后实际位置 0.400，速度 0。
- 头部 2-DOF：`head_joint1 ctrl=0.4` 后，`head_camera` 世界位置由 `(0.8999, 1.9787, 0.9830)` 变为 `(0.8641, 1.9714, 0.9830)`，姿态四元数也随之变化；说明头部相机确实挂在链路末端。
- 腕部相机随机械臂运动：`right_arm_joint1` 动作后右腕相机世界位姿改变（见 `logs/phase0_audit.json`）。
- 现有 `scripts/test_robot_grasp.py` 已用 MuJoCo 做右臂 6-DOF IK + MotrixSim CPU 执行，能到达并推动目标药盒，说明机械臂 IK/位置控制链路在数值上可行（但抓取策略不在本阶段范围）。

### 3.3 夹爪（重要未解决项）

- 左右各 1 个位置执行器 `*_gripper_joint`，范围 0..1.703 rad；关节值可精确到位。
- 实测指尖 site（`*_gripper_r_touch_site` / `*_gripper_l_touch_site`）间距：

| ctrl | 关节位置 | 指尖 site 间距 (m) |
|---:|---:|---:|
| 0.0 | 0.0 | 0.0798 |
| 0.85 | 0.85 | 0.0525 |
| 1.703 | 1.703 | 0.0598 |

- 间距随 ctrl **非线性、非单调**（0 → 0.85 变小，0.85 → 1.703 又变大），且 2 指间距不能简单等同于夹爪开口宽度（四连杆机构 + site 局部朝向随手指转动）。
- 因此：**不能想当然认为 ctrl=0 是闭合、1.703 是张开**；`test_robot_grasp.py` 里“grip=1.0 闭夹”的假设没有经过标定，阶段 1 前需要用左右指尖几何沿夹爪开合轴投影重新标定“张开/闭合”对应 ctrl 区间。本阶段不依赖夹爪动作，不影响审计通过。

---

## 4. 相机、深度与坐标/时间约定

### 4.1 三个机器人相机（实际采集输入）

| camera | 父 link | 类型 | 静止世界位置 | 光轴方向（世界） | 备注 |
|---|---|---|---|---|---|
| `head_camera` | `head_link2` | `<camera>` | (0.900, 1.979, 0.983) | 近似 +Y（正对 3 号货架） | 静止可见 3 号货架 1 层 4 个药品 |
| `left_wrist_camera` | `left_wrist_camera_link` | `<camera>` | (−0.101, 1.947, 0.762) | (−0.930, −0.316, −0.186) | 光轴与“相机→TCP”夹角 0.0°；静止看向身体外侧/下方 |
| `right_wrist_camera` | `right_wrist_camera_link` | `<camera>` | (1.901, 1.947, 0.762) | (+0.930, −0.316, −0.186) | 同上；静止视野内没有药品，只有地板/墙面/自身夹爪 |

- 腕部相机在静止姿态下会看到自身夹爪与手臂（近距离），且看不到货架上的药品；要发挥腕部近距离观察作用，**必须结合机械臂动作**（阶段 1/2）。
- 相机配置必须在 `msd` 构建模型**之前**通过 `body.find_camera(name)` 设置 `render_target=msd.RenderTarget.Image`、`resolution=[W,H]`；`world.hierarchy.cameras` 对挂在机器人 body 下的相机返回空列表（0 个），不能只遍历它。
- 构建后 `model.cameras[i]` 是只读的：运行时修改 `segmentation` 抛 `AttributeError: ... not writable`。要给机器人相机做 GT 分割，必须在 build 前在 XML 中克隆同机位相机（见 §5）。

### 4.2 内参、外参、坐标约定（数值实测）

- 相机默认 `fovy=45°`（垂直视场）。640×480 下：`fy = (480/2)/tan(22.5°) = 579.4113`，`fx = fy`，`cx=320`，`cy=240`。
- `model.get_camera_poses(data)` 返回每相机 7 维：`[x, y, z, qx, qy, qz, qw]`（**xyzw**，世界系）。注意 MJCF XML 里的 `quat` 是 MuJoCo 的 **wxyz**，两者不要混用。
- 返回的姿态是 MuJoCo 相机坐标系：`+X 图像右`、`+Y 图像上`、`-Z 光轴向前`；投影公式：
  - `p_cam = R_cam^T (p_world - pos)`；`u = cx + fx * p_cam.x / (-p_cam.z)`；`v = cy - fy * p_cam.y / (-p_cam.z)`。
- 光学坐标系（文档要求的 `+X 右 +Y 下 +Z 前`）：`R_optical = R_cam · diag(1, -1, -1)`。raycast 传感器 site 使用的就是 optical 约定；已数值验证与 `<camera>` 共位共向。
- 世界坐标系（实际场景，不是通用假设）：右手系、Z 向上、单位米；
  **`+X` 沿货架排布方向、`+Y` 指向后墙货架、`+Z` 向上**（店面/世界系，静止机器人面向 +Y）。机器人 `base_link` 局部系为 `+X 前、+Y 左、+Z 上`，静止时 `world_from_base = Rz(+90°)`。元数据必须按实际写清原生轴定义，不能只把字段改成“x_forward”。
- 投影一致性验证（`logs/phase0_minimal_verify.json`）：对 4 个“3D 8 角点全在画面内且 bbox 面积比 0.55–1.5”的完整可见药品实例，将 3D 体心投影与分割 bbox 中心比较：均值 1.63 px、最大 2.41 px；投影 bbox 与分割 bbox 的 IoU 最小 0.704。**相机、内参、世界坐标约定自洽。**
- 部分遮挡/截断的实例（如静止时的 `medicine_bottle_013`）会出现 bbox 中心明显偏移（曾测到 29 px），因此不能只用“bbox 没贴图像边”判断完整可见，详见 §6.2。

### 4.3 深度传感器（raycastcamera）

| 传感器 | 挂载 site | 规格 | 静止实测 |
|---|---|---|---|
| `head_camera_depth` | `head_camera_site` @ `head_link2` | 64×48、fx=fy=50、cx=32、cy=24、near 0.05、far 6、30 Hz、returns=depth point、exclude=parentbody | 3072/3072 有效，0.481–0.951 m |
| `left_wrist_camera_depth` | `left_wrist_camera_site` @ `left_wrist_camera_link` | 同上 | 2766/3072 有效，0.050–5.56 m（含自身夹爪） |
| `right_wrist_camera_depth` | `right_wrist_camera_site` @ `right_wrist_camera_link` | 同上 | 2766/3072 有效，0.050–3.02 m |

- 布局：`get_sensor_value(name, data).reshape(48, 64, 4)`，`[...,0]` 为**光轴深度（米）**，`[...,1:4]` 为世界坐标命中点；行优先 `v*width+u`；未命中为 `-1`。
- 与 RGB 相机对齐（将命中世界点投影到同机位 RGB 相机，与传感器像素网格公式比较）：头部平均 0.0325 px / p95 0.053 px；左腕 0.2648 / 0.612；右腕 0.2099 / 0.428。腕部略大是因为 XML 中 site 四元数只保留了 4 位小数（如 0.9599），但均 <1 px，仍属共位共向。
- 当前 RGB 相机输出 640×480，深度传感器只有 64×48，**分辨率/内参不一致**，静态 RGB-D 像素级对齐需要按各自内参重投影，不能把深度图直接当 640×480 深度用。
- `msd.RaycastCameraSensor` Python 对象仅暴露 `name/site/projection/width/height/near/far/update_period/returns/exclude/include_geom_groups`，**未暴露 `intrinsics`**；若要在 Python 侧改成 640×480 且指定 fx/fy/cx/cy，目前需在 MJCF（或临时 XML）中改属性后重新构建（见实施计划）。
- 内存缓存风险：官方文档明确说明 `raycastcamera` 每 `update_period` 才更新，物理 step 中采样使用的是该步积分前的位姿；读取缓存不等于当前位姿对应的新观测。30 Hz 对应 16.67 个物理步（非整数步），相位会漂移。阶段 2 必须记录采样步号并设计同步策略。

### 4.4 渲染深度（备选）的实测限制

- 将头相机设为 `depth_only=True`、resolution 640×480、`znear=0.05`、`zfar=10`，输出 `(480, 640, 1) uint8`，全图只有 14 个不同取值（13–26）。
- 按官方 `view_z = near_plane / depth`（`depth=raw/255` 归一化值）换算，约对应 0.49–0.98 m，但 8-bit 量化在 0.5–1 m 量程内的深度台阶约 3–4 cm。**不能作为高精度主深度**；如需高分辨率深度，只用 raycastcamera 或未来验证 float 深度输出。

### 4.5 时间戳

- `SceneData` 没有全局仿真时间字段；可用的时间基准只有 `model.options.timestep = 0.002 s` 与调用步数。本平台约定：`timestamp = step_count × timestep`。
- 机器人状态（IMU/关节/触觉/关节速度传感器）在每步后可读；深度相机（30 Hz）与激光雷达（10 Hz，50 步）是周期缓存帧。无法声称所有传感器严格同步，只能记录同一采集 step 索引 + 各传感器自身 `update_period`（阶段 2 元数据里应带 `step_index`、`sensor_update_period`、`cache_lag_frames` 说明）。
- 渲染相机抓图是异步 `capture()` + `render.sync(wait=True)`，抓图发生在 RF 渲染线程，时间应以发起采集时的仿真 step 为准并记录。

---

## 5. 自动标注前置能力审计（Instance Segmentation）

### 5.1 可用性

- **已运行验证可用**：MotrixSim 1.0.0 的 `msd.RenderTarget.Image` + `msd.Segmentation.Id` 可输出单通道 R8 实例/几何 id 图。
- 配置方式（必须在 `world.build()` 之前）：
  `scene_cam.render_target = msd.RenderTarget.Image`；`scene_cam.resolution = [W,H]`；`scene_cam.segmentation = msd.Segmentation.Id`。
- 机器人机身相机要得到同机位 GT 分割，做法（已验证）：用 `xml.etree` 在临时 XML 副本中把 `head_camera` / `left_wrist_camera` / `right_wrist_camera` 各克隆一个 `<camera name="..._gt_seg">`（同 link、同 pos/quat），构建前只给 GT 相机开 `Segmentation.Id`。GT 相机是**标注辅助**，绝不能写进 `metadata.sensors[]` 冒充机器人传感器。
- 映射关系：`render_id = geom_id + 1`，0 为背景；`model.geom_names[render_id - 1]` 为 geom 名；`model.geoms[g].body.name` 可回到对象实例（药品对象）。同一对象不同 geom 用 body 名合并，不同对象保持独立 body 名。

### 5.2 8-bit 限制（必须写入平台设计）

合成验证（`scripts/phase0_seg_id_check.py`，300 个独立 box、1600×1200 Id 图）：

| geom 索引 | 期望 render_id | 实际像素值 |
|---:|---:|---:|
| 0 | 1 | 1 |
| 252 | 253 | 253 |
| 253 | 254 | 254 |
| 254 | 255 | 255 |
| 255 | 256 | **255** |
| 256 | 257 | **255** |
| 299 | 300 | **255** |

- 即 **id ≥ 255 被钳制为 255**（不是取模回绕）。`model.geom_names` 共有 450 个 geom：
  - 环境 `*_vis`：索引 0–17 → id 1–18，**安全**；
  - 药品 `medicine_*_vis`：索引 63–182 → id 64–183，**安全**；
  - 索引 ≥254 的 196 个 geom（机器人碰撞体/视觉 geom 为主）→ 在 Id 图中全部变成 255，**无法区分**；
  - 机器人其他 geom（索引 183–253）仍可区分。
- 因此：
  - 药品、药架、柜台、药柜、装饰货架等检测/分割目标的 GT 用当前 Id 图即可；
  - **夹爪 / 左右指 Mask 目前在 Id 图中会与所有机器人高索引 geom 混成 255**，在未找到替代方案前，不得声称夹爪 Mask 已可行；
  - 已知可行方向（阶段 3 验证）：调整 geom 顺序/精简机器人碰撞 geom 让所有需要 Mask 的视觉 geom 的索引 <254，或对 GT 使用独立的“仅含代理几何/低索引几何”的渲染模型变体（需要保持与物理模型同步状态），或基于 3D 几何 + 深度缓冲做可见性投影。均为**待验证方案**，不是已实现能力。

### 5.3 现有目标类别与 geom 映射（已运行验证）

- 静止头部相机 Id 图唯一 id：`13`（`shelf_group_03_vis`）、`126`、`128`、`130`、`138`，后四者对应 `medicine_box_021_vis`、`medicine_box_022_vis`、`medicine_bottle_012_vis`、`medicine_bottle_013_vis`。
  说明药品 id 都在 0–255 内，可安全映射；环境 `shelf_group_03_vis` 也安全。
- 每个药品 `body` 下有 2 个 geom：`medicine_xxx_vis`（视觉）+ `medicine_xxx_col`（碰撞）。渲染只会命中的 `_vis`；解析时按 `^(medicine_(box|bottle))_(\d+)_vis$` 提取实例名，并用 `body.name` 作为跨相机/跨样本稳定 `instance_id`。
- 环境类别候选映射（来自场景命名，需阶段 3 配置确认）：`medicine_shelf` ↔ `shelf_group_01..04_vis` / `decor_shelf_*_vis`；`workbench` ↔ `counter_vis`；`medicine_cabinet` ↔ `cabinet_vis`；`storage_slot` 来自 `scene_meta.json` 的 12 个 slot（不是渲染 geom）。
- 夹爪/机器人 link 命名稳定：`left/right_gripper_base_link`、`left_gripper_r/l_finger_link`、`left_gripper_r/l_knuckle_link`、`left/right_gripper_tcp_link`、`left/right_wrist_camera_link` 等；多个视觉 geom 按 link 名归并是可行的，但同上受 8-bit 钳制影响。

### 5.4 类别 ID 冲突（必须在阶段 1 前统一）

- 2026-12-24 需求确认：YOLO 检测使用 4 类固定 ID：**0 = `medicine_bottle`，1 = `medicine_box`，2 = `medicine_cabinet`（`cabinet_vis` + `shelf_group_01..04_vis`），3 = `robot_gripper`（左右夹爪本体的视觉几何合并为一类；原始标注仍保留 `left_gripper`/`right_gripper` 实例名）**。夹爪 bbox 通过 3D 视觉网格顶点投影裁剪到图像得到（因 8-bit Id 图钳制，不能直接按 Id 查表）；未做遮挡裁剪，这一限制记录在标注中。
- 药品类别映射：**0 = `medicine_bottle`，1 = `medicine_box`**。
- 旧脚本 `scripts/collect_sim_dataset.py` 与 `sim_dataset/data.yaml` 使用的是 **0 = `medicine_box`，1 = `medicine_bottle`**（相反）。
- 结论：平台实现必须使用新映射（`verify_phase0_minimal_capture.py` 已按新映射输出，`batch_meta.json` 记录 `0=medicine_bottle, 1=medicine_box`）；旧 `sim_dataset/` 仅作为历史合成预训练数据，不得直接混入新平台导出，若要复用必须重映射标签或重新生成。

### 5.5 可见度/截断（当前仅有像素统计，尚未实现比例）

- `verify_phase0_minimal_capture.py` 目前只输出分割像素数、`truncated_at_border`（bbox 贴边）、bbox xyxy 与投影一致性；`visible_ratio` / `truncation_ratio` 尚未计算。
- 实测反例：静止头部视图中 `medicine_bottle_013` 的可见像素只有 965，bbox `[302,2,337,39]` 面积明显小于该瓶 3D 投影面积（面积比 <0.55），且 3D 体心投影与可见 bbox 中心相差约 29 px——它被上方层板遮挡，但仍不贴图像边。说明**简单用“bbox 是否贴边”无法判定完整可见**。
- 方案书定义的分母（无遮挡时完整投影到图像范围内的像素数）需要“未遮挡投影 Mask”。在 MotrixSim 中可用手段尚未全部验证：
  - 已确认：Id 图可得到“可见像素”和实例集合；
  - 未确认：是否存在逐 geom 可见性过滤/单独渲染 pass 的 API（`partial_rendering` 只看到按 scene 实例的可见性切换，不是按 geom）；
  - 可行备选：用 3D 网格/包围盒解析投影生成“未遮挡投影 Mask”，再与 Id 图的可见像素相交计算 `visible_ratio = visible_pixels / unoccluded_projected_pixels_in_frame`；`truncation_ratio = out_of_frame_pixels / full_projected_pixels`。需在阶段 3 实现并验证精度。

---

## 6. 最小可运行链路验证结果

脚本：`scripts/verify_phase0_minimal_capture.py` → `logs/phase0_minimal_verify.json`（`ok = true`）。

### 6.1 采集内容与样本结构

输出 `datasets/phase0_smoke/`：

```text
datasets/phase0_smoke/
├─ batch_meta.json
├─ sample_000001/  （capture_action = observe_rest）
│  ├─ rgb/head.png                         (640×480, 机器人 head_camera 实际渲染)
│  ├─ depth/head.npy                       (48×64 float32, 深度米，来自 head_camera_depth)
│  ├─ segmentation/head_gt_seg_ids.png     (GT Id 图，标注辅助，不是机器人传感器)
│  ├─ annotations/instances.json           (4 个实例: instance_id/class_id/class_name/bbox xyxy/像素数/3D位姿/投影检查)
│  ├─ calibration/camera_calibration.json  (内参/外参/深度传感器信息)
│  ├─ robot_state/robot_state.json         (base 位姿、25 个关节 pos/vel、IMU、touch)
│  ├─ preview/head_overlay.jpg             (标注叠加预览)
│  ├─ preview/head_side_by_side.jpg        (原图 | 叠加并排)
│  └─ metadata.json                        (sensors[] 只记录实际机器人传感器 head_rgb / head_depth)
└─ sample_000002/  （capture_action = rotate_base，机器人真实转动后采集）
```

### 6.2 样本 1（静止观察）

- 4 个可见实例：`medicine_bottle_012`（class_id 0）、`medicine_bottle_013`（0，被层板部分遮挡，投影检查中标记 skipped）、`medicine_box_021`（1，左侧出画面 truncated）、`medicine_box_022`（1，完整）。
- 深度 `head_camera_depth`：3072 像素有效，0.4812–0.9514 m。
- 投影一致性（仅 3 个完整/未明显遮挡实例中满足条件的）：`medicine_bottle_012` 中心误差约 2.9 px，`medicine_box_022` 约 0.75 px；被遮挡的 `bottle_013` 29 px 被正确排除出检查集。

### 6.3 样本 2（真实机器人动作后）

- 动作 `rotate_base`：`wheel1..4` 速度 ctrl = +4.0 持续 0.5 s，再 0 持续 0.3 s。
  - 底盘 yaw 变化 **+43.96°**；位置漂移仅 `(0.0086, -0.0077, 0.0003)` m；
  - 头部相机视角方向变化 **32.71°**（位置变化 `(-0.1092, -0.0489, 0.0002)` m，随头部/躯干连杆运动）；
  - 与静止样本头部 RGB 平均绝对差 **21.6**（画面明显不同）。
  - 结论：机器人通过自身轮式执行器运动真实改变了自身相机视角，符合“禁止直接移动相机”的要求。
- 本帧可见 2 个实例：`medicine_bottle_011`、`medicine_box_021`；两实例投影检查中心误差 1.33 / 1.32 px。
- 整体投影检查（两次样本合计 4 个完整实例）：均值 1.63 px、最大 2.41 px、bbox IoU 最小 0.704 → `projection_ok = true`。

### 6.4 最小链路的边界

- 只验证了单相机（头部）RGB → 分割 Id → bbox → 叠加预览；腕部采集、夹爪标注、Mask 导出、Depth 与 RGB 融合、质量报告、YOLO 导出均尚未实现。
- 预览图不覆盖 `rgb/head.png`，符合方案书 §12。
- GT Id 图与 RGB 是分别抓取的两帧（同一采集 step 前后调用，物理未步进），不是严格同帧硬件曝光；后续需要固定“同 step 抓取 + 记录 step 索引”。

---

## 7. 其他传感器核对（`logs/robot_sensors_test.json` + `logs/phase0_audit.json`）

| 传感器 | API | 静止实测 | 状态 |
|---|---|---|---|
| `imu_accel/gyro/velocimeter` | `model.get_sensor_value(name, data)` | accel `(0.003, -0.001, 9.809)`，gyro≈0 | 已验证 |
| `mid360_lidar` | 同上，reshape `(360,32,4)` | 命中 8421/11520，距离 0.66–7.72 m | 已验证 |
| 25 路 `vel_*` | 同上，长度 1 标量 | max abs ≈ 0.0036 | 已验证 |
| 4 路 `touch` | 同上 | 静止为 0 | 已验证 |
| 3 路 `raycastcamera` | 同上，reshape `(48,64,4)` | 见 §4.3 | 已验证 |

- `<lidar>/<raycastcamera>` 为 MotrixSim 专有标签，MuJoCo 解析会失败；现有 `test_robot_grasp.py` 已用临时副本剥离这两个标签后再交给 MuJoCo。平台若用 MuJoCo 做 FK/IK 参考，需要保持同一兼容处理。

---

## 8. 条形码、旧管线与遗留物

### 8.1 条形码可行性（仅试扫，不实现）

- 40 个药盒在 `scene_meta.json` 中有 `barcode_local` 区域：背面 `+Y` 面，中心 `(0, 0.0125, -0.008)`，尺寸宽 0.07 m × 高 0.022 m（相对药盒 0.10×0.025×0.05 m）。
- 贴图由 `scripts/gen_textures.py` 的 `draw_barcode` 生成：随机宽度的黑条（宽 2/3/4/6 px + 随机间隔），没有 EAN-13/UPC/Code128 的起始/终止符、校验位或静区；下面数字是 `'6 9' + '0'*11` 的占位串（如 `6900000000000`）——**不是合法条码码制**，标准扫码器/解码库无法识别。
- 分辨率估算（640×480，fovy 45°，fx=579.4）：
  - 静止头部距 3 号货架药盒约 0.66 m：条码区域投影约 **61×19 px**，且条码在 +Y 背面，静止机器人从 −Y 侧只能看到正面；
  - 距离 0.20 m 约 203×64 px，距离 0.10 m 约 405×128 px。
  - 即使有合法码制，640×480 / 0.66 m 也不足以稳定解读；需要腕部近距离（<0.2 m）或更高分辨率。
- 环境检查：MotrixSim venv 中无 `cv2`、`pyzbar`、`torch`。
- 结论：**当前仿真药品的条码区域只能当作“视觉条纹纹理”，不能用于条码识别可行性验证**。后续若需要条码数据，必须先生成真实码制贴图并验证距离/角度/分辨率；不在本阶段范围。

### 8.2 物理交互

- 60 个药品均为独立 free joint body，500 步 settle 后 60 个药品零漂移（已有 `test_robot_interaction.py` / `test_robot_sensors.py` 验证）；药品可被机械臂推动（`test_robot_grasp.py`，约 1.4 cm 推动，但未稳定提起）。

### 8.3 旧 `collect_sim_dataset.py` 与新平台的关系（必须区分）

- 旧脚本通过向 `worldbody` 注入 24 对固定机位相机（12 槽位 × 俯视/正面）随机摆放药品并采集 YOLO 标签，**不使用机器人、不使用机器人自身相机、不执行机器人运动**，只为历史合成预训练生成过 `sim_dataset/`。
- 按新方案书 §1/§5.1，这类数据不能充当“机器人视觉数据”，不得作为新平台输入；旧脚本的类别映射（0=box，1=bottle）也与新规范相反。新平台代码不得复用旧脚本作为采集入口；旧 `sim_dataset/` 保留但隔离。
- 旧脚本中仍有参考价值的部分：Id 分割解析 `render_id = geom_id + 1`、`msd.RenderTarget.Image` + `Segmentation.Id` 配置、异步 capture 轮询模式。

---

## 9. 审计结论分类清单（按方案书 §14 要求）

### A. 已通过运行测试验证

1. MotrixSim 1.0.0 + Python 3.13.17 CPU 物理加载 `pharmacy_with_g1.xml`：61 bodies / 164 links / 77 joints / 27 actuators / 36 sensors / 450 geoms / dt=0.002。
2. 3 个机器人 `<camera>`（头 + 左右腕）离屏渲染 RGB 成功；相机随 link 运动；`get_camera_poses` 世界位姿可用；640×480 内参推导与投影自洽（均值 1.63 px、最大 2.41 px、IoU≥0.704）。
3. 3 路 `raycastcamera` 深度输出、与 RGB 相机对齐误差 <1 px；深度单位米、输出 `[depth, point_world_xyz]` 行优先。
4. 36 个传感器全部有读数（IMU、jointvel、lidar、depth、touch）。
5. `msd.Segmentation.Id` 可用；`render_id=geom_id+1`；8-bit 下 id≥255 钳制为 255（合成验证）；本场景药品/环境 geom id 均在安全范围。
6. 机器人运动控制：4 轮速度执行器、机械臂/头部位置执行器、夹爪 1-DOF 均可通过 `model.get_actuator(...).set_ctrl(data, ...)` 驱动；`data.reset(model)` 恢复初始状态与 ctrl。
7. 底盘：差速前进/后退、同向原地旋转实测可行；单一平移组合实测无运动。
8. 机器人头部相机采集 + GT 分割 → bbox → 叠加预览的最小链路完成；`rotate_base` 动作使头部相机视角变化 32.71°、图像差 21.6。
9. 头部/腕部深度与相机的外参/内参一致性；腕部相机光轴与 TCP 方向夹角 0.0°。

### B. 从源码或配置确认，但未运行验证

1. 机器人模型由 `build_scene_with_robot.py` 生成；`README.md`/`NOTES.md` 中的 36 传感器与 3 相机规格与 XML 一致。
2. `scene_meta.json` 的 12 slots / 60 药品 / 类别字段与场景一致（布局唯一来源 `scripts/layout.py`）。
3. 环境类别 geom 名到类别候选映射（`shelf_group_*_vis`、`decor_shelf_*_vis`、`counter_vis`、`cabinet_vis`）是命名约定；未逐一做正式标注配置验证。
4. 药盒条码区域 0.07×0.022 m 及 +Y 背面朝向来自 `scene_meta.json` 与 `gen_textures.py`；像素尺寸为几何计算值，未跑解码器（因不是合法码制）。
5. 腕部相机随机械臂改变外参：通过 `get_camera_poses` 在 `right_arm_joint1` 动作后观察到位姿变化；未做全关节空间外参精度标定。

### C. 尚未确认

1. `visible_ratio`、`truncation_ratio` 的准确实现路径（未遮挡投影 Mask 如何生成/验证）。
2. 夹爪/左右指 Mask 的可行替代方案（低位 geom 重排或独立 GT 渲染变体尚未试跑）。
3. 光照、材质、背景、货架布局随机化的运行时接口与稳定性（未审计 MotrixSim 运行时修改 light/material 的 API）。
4. 物理仿真确定性/同一随机种子可复现性（CPU 后端未做重复运行逐位比对）。
5. 腕部相机 RGB/Depth 分辨率对齐配置（640×480 raycast）与性能影响（增加像素后帧率未测）。
6. 深度噪声/模糊/曝光随机化是否支持（motrixsim 目前不支持 MJCF `noise`/`cutoff` 等传感器属性，见 README 8.1）。
7. `get_lidar_status` 的返回内容与扫描完成判定未用于采集时序。

### D. 需要新增配置或代码

1. 采集平台目录与核心模块（`simulation/`、`robot_control/`、`sensors/`、`capture/`、`annotation/`、`quality/`、`export/`）——尚未开始实现（本阶段只审计 + 最小验证脚本）。
2. 类别配置（固定 `0=medicine_bottle, 1=medicine_box`）、环境类别与导出开关配置。
3. 观测动作库封装（位置/速度闭环、超时、碰撞检查、稳定性判定、异常复位）。
4. GT 相机克隆与 8-bit 安全校验逻辑（平台级）；标注解析器与可见度/截断计算。
5. 样本 Metadata 规范化（`sensors[]` 只列机器人传感器；GT 相机单列 ground_truth 字段）及 QA/质量报告导出。
6. 条形码类真实码制贴图与近距离渲染验证（如未来需要）。

### E. 当前平台不支持或存在限制

1. 分割 Id 图只有 8 bit，id≥255 钳制为 255；450 geom 场景中 196 个高索引 geom 不可区分（机器人夹爪 Mask 受影响）。
2. 构建后的 `model.cameras[i]` 只读，运行时不能改 segmentation/depth_only；必须 build 前配置。
3. `msd.RaycastCameraSensor` 未暴露 intrinsics；要改内参/分辨率目前只能改 MJCF/临时 XML。
4. 渲染 `depth_only` 深度是 8-bit 量化 NDC，不适合做主深度。
5. 机器人头部 depth 当前 64×48，与 640×480 RGB 不同分辨率；wrist 静止看不到货架药品。
6. 夹爪 ctrl-开合关系未标定且非线性；当前不能直接用于“闭合/张开”语义动作。
7. 底盘 45° 轮布局下，已验证的开环动作只有差速前进/后退/原地旋转；平移混控矩阵未标定。
8. 场景无全局 sim_time API；深度/激光雷达有采样周期缓存，非严格同帧同步。
9. GPU 物理后端在本机不可用（MotrixSim 1.0.0 AOT/Warp 兼容性），只能用 CPU 物理；不影响离屏 GPU 渲染。
10. 无 cv2/pyzbar；仿真条码不是合法码制。

---

## 10. 对阶段 1 的放行结论与前置修正项

**放行阶段 1（机器人运动控制 MVP）**，但开始实现平台代码前必须先完成/遵守：

1. 固定新类别 ID 映射（0=medicine_bottle, 1=medicine_box），旧 `sim_dataset/` 不接入。
2. 动作库首版只启用：`observe_rest`、`rotate_base`、`move_forward`、`move_backward`、头部关节调整、双臂关节调整、`return_home`、`move_to_position`（以 base 位姿闭环为内环）；**不启用左右平移**，不把夹爪开合作为阶段 1 必需项（先标定方向）。
3. 所有采集前必须做至少 2–3 次 `render.sync` 预热 + 画面稳定性判定（首帧为暗帧）。
4. 机器人相机必须在 `msd` build 前配置；需要 Id 分割时用临时 XML 克隆 GT 相机；平台必须校验 `render_id < 255`（并明确 id==255 的像素不可用于实例映射）。
5. 机器人状态元数据必须包含 `step_count`、`sim_timestamp=step*dt`、`timestep`、传感器 `update_period`，不得声称严格硬件同步。
6. 相机坐标元数据必须写实际原生世界系（店面 Z-up、+Y 后墙）与机器人 base 系，以及 quaternion_order=xyzw（API）vs wxyz（XML）。
