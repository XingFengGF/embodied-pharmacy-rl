# T-03 感知精度评估报告模板（看板任务 T-03）

> 用途：记录 MotrixSim 药房乱堆场景下，双腕 RGB-D + YOLO 感知链路的 3D 定位精度、朝向精度、raycast 深度/形状拟合质量与双相机融合一致性。
> 数据来源：运行 `03_matrix_pharmacy/scripts/eval_perception_accuracy.py` 后自动生成的 `report.md` / `summary.json` / `episodes.jsonl`。
> 填写方式：本模板中的数值占位 `<待 Trae-Lenovo 机器运行后填入>` 可由 `report.md` 对应表格内容直接回填/合并；建议同时保留 `report.md` 原文作为附录。
> 约束：本评估只读 `env.gt` 与感知字段做诊断，不修改训练/环境逻辑，不写回任何仿真状态。

---

## 1. 目的

- 补齐 Sprint 0 审计指出的缺口：仓库内只有旧探针脚本（`_probe_eval.py` 等，位于网盘 `intermediate/`，未留存结果），**没有可复现的感知精度评估脚本与落盘报告**。
- 用固定种子、固定课程（curriculum 0/1/2）量化当前感知链路（`clutter_env.py` 的 `_perceive()` + `perception_yolo.py` 的 `WristPerception` / `obj_map` 融合）相对真值的三维误差与可用性，为后续策略诊断（感知 vs 控制 vs 奖励）与实机迁移提供基线。
- 评估范围：
  1. **GT 匹配**：`env.gt`（本回合 active 物体）vs 融合地图 `env.obj_map` 的 recall / 误检 / 漏检 / 位置误差（dx/dy/dz/xy/3D），按 curriculum × kind（box / bottle）分组；
  2. **朝向误差**：匹配物体的 `up` 夹角误差、`front` 水平方位角误差，并按 `front_conf` 分箱（<0.15 / 0.15–0.5 / >0.5）与 `n_pts≥4` 比例；
  3. **raycast 深度 / 形状拟合质量**：`env.last_depth_by_side` 的有效像素比例与深度范围、`front_conf`/`conf`/`n_pts` 分布、`top_z` 误差；
  4. **双相机融合一致性**：单腕（`env.perc_objects_by_side`，`miss==0` 的 live track）vs 融合 `obj_map` 的误差对比、两腕同时命中同一 GT 时的定位差、重复条目率、`seen_by` 分布；
  5. **失败样例**：漏检、大误差、高置信度 front 误差、误检等明细，便于定位。

---

## 2. 环境与版本

| 项 | 值 |
|---|---|
| 执行机器 | `<待 Trae-Lenovo 机器运行后填入>`（DESKTOP-FBEGD4N 本机无 motrixsim，仅做静态检查与自测） |
| 运行日期 | `<待 Trae-Lenovo 机器运行后填入>` |
| 代码分支 / commit | `switchboard/21a1f582`（T-03 新增 `03_matrix_pharmacy/scripts/eval_perception_accuracy.py`）；commit=`<待填>` |
| sim 环境 Python | `<待填>`（Python 3.13.x，motrixsim 1.0.0） |
| motrixsim / numpy / onnxruntime 版本 | `<待填>`（`summary.json.meta.versions`） |
| YOLO 权重 | `models/yolo/med4_det.torchscript`（GPU worker，clutter_ft5）或回退 CPU `models/yolo/med4_det.onnx`；实际使用：`<待填>` |
| 场景 / manifest | `03_matrix_pharmacy/mjcf/pharmacy_clutter.xml` / `pharmacy_clutter.json`（版本：`<待填>`） |
| 课程定义 | c0=2 盒；c1=4 盒；c2=4 盒+2 瓶（见 `clutter_env.py::_place_objects`） |
| 感知配置 | `use_perception=True`、`det_conf=0.15`、`perception_every=5`、`settle_frames=2`；YOLO ONNX=`<待填>` |
| 评估匹配口径 | kind 一致 + dxy≤80 mm + \|dz\|≤30 mm + 3D≤100 mm；贪心最近邻一对一 |
| 深度有效阈值 | `depth > 0.03 m`（`WristPerception.min_depth = 0.03`，raycast 深度 64×48） |

---

## 3. 运行命令与种子

```powershell
# 1) 在 Trae-Lenovo（motrixsim venv + GPU）上执行；输出目录必须新建，勿覆盖旧目录
$SIM_PY  = '<SIM_ROOT>\.venv\Scripts\python.exe'          # 按 01_文档/00_环境配置说明.md 填写
$PROJ    = '<本地 clone 路径>\03_matrix_pharmacy'          # 例如 D:\work\pharmacy\03_matrix_pharmacy
& $SIM_PY "$PROJ\scripts\eval_perception_accuracy.py" `
  --episodes 8 --curriculums 0,1,2 --seed-base 70000 --perception-every 5 --settle-frames 2 `
  --out-dir "$PROJ\logs\perception_eval_$(Get-Date -Format yyyyMMdd_HHmmss)"

# 2) 推荐加 --gpu-yolo（调用 train_clutter_rl.start_yolo_gpu 启动 CUDA worker，失败自动回退 CPU）
& $SIM_PY "$PROJ\scripts\eval_perception_accuracy.py" --episodes 8 --curriculums 0,1,2 `
  --seed-base 70000 --gpu-yolo --out-dir "$PROJ\logs\perception_eval_run1"

# 3) 已有 GPU worker 时可复用：--yolo-endpoint 127.0.0.1:47811

# 4) 静态检查 / 自测（任意 Python + numpy 即可，不需要 motrixsim）
python -m py_compile 03_matrix_pharmacy/scripts/eval_perception_accuracy.py
python 03_matrix_pharmacy/scripts/eval_perception_accuracy.py --help
python 03_matrix_pharmacy/scripts/eval_perception_accuracy.py --self-test
```

- 种子规则：每局 `seed = seed_base + curriculum*100 + 局序号`，默认 `seed_base=70000`，共 3×8=24 局（cur 0/1/2 各 8 局）。
- 输出目录（默认 `03_matrix_pharmacy/logs/perception_eval_<timestamp>/`，`logs/` 已在 `.gitignore` 中，不进 git）：
  - `episodes.jsonl`：每局/每实例明细（GT 行、融合误检行、单腕误检行、两腕 pair 行、深度行）
  - `summary.json`：结构化汇总（overall / by_curriculum / by_kind / by_curriculum_kind / single_wrist / inter_wrist / depth / failures / meta）
  - `report.md`：中文 Markdown 报告（与本模板章节一一对应，优先直接采用其内容）
- 本次实际使用的种子与局数：`<待填>`；实际运行命令（取 `summary.json.meta.run_cmd`）：`<待填>`。

---

## 4. 总览表

> 来源：`report.md` §1 / `summary.json.overall`。

| 指标 | 值 |
|---|---|
| 评估局数（成功 / 失败） | `<待 Trae-Lenovo 机器运行后填入>` |
| GT 物体总数 | `<待填>` |
| 融合地图条目（匹配 / 误检） | `<待填>` |
| recall / precision | `<待填>` |
| 漏检 / 误检 / 重复条目 | `<待填>` |
| dxy 误差 mm（mean / p50 / p90 / max） | `<待填>` |
| 3D 误差 mm（mean / p50 / p90 / max） | `<待填>` |
| dx / dy / dz mm（mean / std） | `<待填>` |
| \|dz\| mm（mean / p90 / max） | `<待填>` |
| \|top_z\| 误差 mm（mean / p90 / max） | `<待填>` |
| up 误差 °（mean / p50 / p90 / max） | `<待填>` |
| front 误差 °（全部匹配 / `front_conf>0.15`） | `<待填>` |
| `n_pts≥4` 比例（匹配物体） | `<待填>` |
| `front_conf` / `conf` / `n_pts`（p10 / p50 / p90） | `<待填>` |
| 两腕同时命中同一 GT 的 pair 数 / 两腕 3D 差 mean / p90 mm | `<待填>` |

---

## 5. 按 curriculum × kind 定位误差

> 来源：`report.md` §2 / `summary.json.by_curriculum`、`by_kind`、`by_curriculum_kind`。位置误差单位 mm。

| 组 | GT | 匹配 | recall | FP | precision | dxy mean | dxy p90 | 3D mean | 3D p90 | 3D max | dz mean | \|dz\| p90 | \|top\| mean | up° mean | front° mean | n_pts≥4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cur=0 全部 | `<待填>` | | | | | | | | | | | | | | | |
| cur=1 全部 | `<待填>` | | | | | | | | | | | | | | | |
| cur=2 全部 | `<待填>` | | | | | | | | | | | | | | | |
| 0/box | `<待填>` | | | | | | | | | | | | | | | |
| 1/box | `<待填>` | | | | | | | | | | | | | | | |
| 2/box | `<待填>` | | | | | | | | | | | | | | | |
| 2/bottle | `<待填>` | | | | | | | | | | | | | | | |
| 全部/box | `<待填>` | | | | | | | | | | | | | | | |
| 全部/bottle | `<待填>` | | | | | | | | | | | | | | | |

- 结论要点（`<待填>`）：哪个 curriculum/kind 的 recall 最低、误差最大；box 与 bottle 的差异（bottle 依赖圆柱拟合 + 高度 0.10 m，遮挡时更容易漏检/偏心）。
- 与旧探针口径对比（旧 `_probe_eval.py` 阈值 70 mm / \|dz\|<30 mm，仅 cur=1/2、seeds 1000–1007，无留存结果）：`<待填>`。

---

## 6. 朝向误差与 front_conf 分箱

> 来源：`report.md` §3 / `summary.json.overall.front_conf_bins`。朝向真值：`up_gt = R[:,2]`，`front_gt = -R[:,1]`；front 误差为 xy 平面无向方位角误差（0–180°）。

### 6.1 总体朝向误差

| 指标 | n | mean | p50 | p90 | max |
|---|---|---|---|---|---|
| up 误差 ° | | | | | |
| front 误差 °（全部） | | | | | |
| front 误差 °（`front_conf>0.15`） | | | | | |

### 6.2 按 front_conf 分箱（融合地图 front_conf）

| front_conf 分箱 | n | front mean° | front p90° | ≤15° 比例 | ≤30° 比例 | ≥90° 比例 | up mean° | n_pts≥4 |
|---|---|---|---|---|---|---|---|---|
| low (<0.15) | `<待填>` | | | | | | | |
| mid (0.15–0.5) | `<待填>` | | | | | | | |
| high (>0.5) | `<待填>` | | | | | | | |

### 6.3 按 curriculum 的 front_conf 分箱（front 误差 mean° / n）

| 课程 | low (<0.15) | mid (0.15–0.5) | high (>0.5) |
|---|---|---|---|
| cur=0 | `<待填>` | | |
| cur=1 | `<待填>` | | |
| cur=2 | `<待填>` | | |

- 可用性结论（`<待填>`）：环境 tracker 只在 `front_conf > 0.15` 时用新帧更新 front，`_held_onset` 也要求 `front_conf > 0.15` 才采用感知 front；低于 0.15 时 front 不可用于定向（策略 obs 中仍有 `front_conf` 与 `cos_front` 特征供判断）。
- 注意：`n_pts<4` 时 env 把检测置信度 ×0.6，视为形状拟合不可靠；`front` 在绿标被遮挡（低置信度）时保持默认/旧值。

---

## 7. raycast 深度与形状拟合质量

> 来源：`report.md` §4 / `summary.json.overall.depth`、`depth_near_gt`、`error`。

### 7.1 腕部 raycast 深度（`env.last_depth_by_side`，64×48）

| 课程 | 腕 | 局数 | 有效像素比 mean | 有效比 p10 | 有效比 p90 | d_min mm | d_p50 mm | d_p90 mm | d_max mm | YOLO raw dets/帧 | live tracks/帧 | 匹配 GT | FP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cur=0 | right | `<待填>` | | | | | | | | | | | |
| cur=0 | left | `<待填>` | | | | | | | | | | | |
| cur=1 | right | `<待填>` | | | | | | | | | | | |
| cur=1 | left | `<待填>` | | | | | | | | | | | |
| cur=2 | right | `<待填>` | | | | | | | | | | | |
| cur=2 | left | `<待填>` | | | | | | | | | | | |

- GT 中心投影附近（RGB 8 px 邻域）的有效 raycast 命中点数：有命中物体 `<待填>` / 总数 `<待填>`，点数 mean=`<待填>`，相机距离 mean=`<待填>` mm，世界 z mean=`<待填>` mm。
- 口径说明：depth 为 raycast 第 0 通道 `z`；`valid = z > 0.03`（与 `WristPerception.min_depth` 一致）；有效比仅反映腕部视野内命中场景（非天空/遮挡/过近）的像素比例。

### 7.2 形状拟合质量（匹配物体）

| 字段 | n | p10 | p50 | p90 | max | mean |
|---|---|---|---|---|---|---|
| front_conf | `<待填>` | | | | | |
| conf | `<待填>` | | | | | |
| n_pts | `<待填>` | | | | | |

- `n_pts≥4` 比例：`<待填>`。
- `top_z` 误差（mm，预测 − GT）：mean=`<待填>`，p90=`<待填>`，max=`<待填>`。
- 解读（`<待填>`）：64×48 深度在 0.5–0.8 m 处单像素约 10–16 mm，形状拟合（盒 = PCA 长轴 + 半厚偏移；瓶 = 固定半径 0.020 m 圆拟合 + 高度 0.10 m）误差受深度量化与遮挡影响。

---

## 8. 双相机融合一致性

> 来源：`report.md` §5 / `summary.json.overall.single_wrist`、`inter_wrist`、`seen_by`。

### 8.1 单腕 live track vs 融合 obj_map

| 来源 | recall | 匹配 n | FP | dxy mean | dxy p50 | dxy p90 | 3D mean | 3D p50 | 3D p90 | up° mean | front° mean | n_pts≥4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 融合 obj_map | `<待填>` | | | | | | | | | | | |
| 右腕单帧 live | `<待填>` | | | | | | | | | | | | |
| 左腕单帧 live | `<待填>` | | | | | | | | | | | | |

### 8.2 同一 GT 上融合 vs 单腕（仅比较两者都匹配的 GT）

| 比较 | 共同 GT | 融合 3D mean | 融合 3D p50 | 单腕 3D mean | 单腕 3D p50 | 融合更优 | 单腕更优 | 持平 | 3D 差均值(融合−单腕) |
|---|---|---|---|---|---|---|---|---|---|
| 融合 vs 右腕 | `<待填>` | | | | | | | | |
| 融合 vs 左腕 | `<待填>` | | | | | | | | |

### 8.3 两腕同时看到同一 GT 的一致性

| n_pairs | dxy mm（mean/p50/p90/max） | dz mm（mean/p50/p90/max） | 3D mm（mean/p50/p90/max） |
|---|---|---|---|
| `<待填>` | | | |

按 curriculum 的 pair 数与误差：`<待填>`。

### 8.4 seen_by 与重复条目

| 项 | 值 |
|---|---|
| `obj_map["seen_by"]` 分布（最后更新侧：right/left） | `<待填>` |
| 两腕 live track 同时命中（`tracks_seen_by`: both / right / left / none） | `<待填>` |
| 融合重复条目数 / 条目总数（重复率） | `<待填>` |
| 单腕列表内重复（同帧两 track 距离 <35 mm） | `<待填>` |

- 融合是否优于单腕（`<待填>`）：对比 8.2 的融合/单腕中位误差与“融合更优 / 单腕更优”计数；注意融合经过多帧中值（最多 5 帧）+ 同侧优先（`own_seen` TTL）逻辑，单腕是 reset 快照的单帧 live track，两者帧龄不同，结论应表述为“多帧+双腕整体效果”。
- 两腕一致性（`<待填>`）：两腕 3D 差 mean/p90 若大于 15–20 mm，说明远侧相机在斜视角下有偏置（`_update_obj_map` 已做同侧优先与最自信 front 保留）。

---

## 9. 失败样例与结论

### 9.1 失败样例（摘要，完整见 `summary.json.failures` 与 `episodes.jsonl`）

| 类型 | 数量 | 典型样例（cur / seed / obj / 数值） | 备注 |
|---|---|---|---|
| 漏检（GT 未匹配） | `<待填>` | | 是否附近有异类条目/被其他 GT 占用 |
| 定位大误差（3D > 20 mm） | `<待填>` | | 记录 dxy/dz/3D、n_pts、front_conf |
| 高置信度 front 误差（fc>0.15 且 >30°） | `<待填>` | | 可能绿标误检或对称歧义 |
| 误检（融合未匹配条目） | `<待填>` | | 含疑似重复对象与 `duplicate_of_gt` |
| up > 20° / \|top_z\| > 8 mm | `<待填>` | | 倒伏/堆叠/遮挡导致拟合异常 |

### 9.2 结论

1. 定位精度（`<待填>`）：融合地图 dxy mean / p90、3D mean / p90；是否满足抓取需求（盒 0.10×0.025×0.05 m、瓶 r=0.02 m，夹爪容差量级约 5–10 mm）。
2. 朝向可用性（`<待填>`）：`front_conf>0.15` 时 front 误差；低置信度占比与对策略定向的影响。
3. 深度/拟合瓶颈（`<待填>`）：有效像素比、`n_pts<4` 比例、bottle vs box 差异、`top_z` 误差。
4. 双腕融合（`<待填>`）：融合相对单腕的增益与重复条目率；是否存在左右腕偏置。
5. 失败归因（`<待填>`）：漏检/误检主要出现在哪些 kind、curriculum、遮挡位置（后排/相邻物）。

### 9.3 已知限制与风险

- **静态快照**：每局仅在 `reset(seed, curriculum)` 后采集（reset 内部一次 `_perceive()`，再按 `--settle-frames` 额外调用 `env._perceive()`，不推进物理），不覆盖抓取/搬运过程、运动模糊、夹爪附近误检（夹爪误检在策略运行中由 `robot_gripper` 类排除区域处理）。
- **深度分辨率**：raycast 64×48（fx=fy=50，cx=32，cy=24），单像素在 0.5–0.8 m 处约 10–16 mm；形状拟合精度受量化与遮挡限制。
- **字段依赖**：脚本只读 `env.gt / active / kind / half_h / obj_map / perc_objects_by_side / perc_raw_by_side / last_depth_by_side / last_rgb_by_side / perc[s] / bin_center / floor_top`；缺失字段跳过并记录在 `summary.json.meta.missing_fields`，不编造。
- **seen_by 近似**：`obj_map["seen_by"]` 是最后更新侧，不是“双腕同时可见”；“both” 用两腕 live track 同帧均匹配同一 GT 近似。
- **GT 朝向约定**：`front_gt = -R[:,1]`（与 perception_yolo / 旧探针一致）；若物体/场景绿标方向改变需同步修改 `gt_front()`。
- **YOLO 权重**：默认沿用环境配置（GPU worker 用 `med4_det.torchscript`，CPU 回退 `med4_det.onnx`，均为 clutter_ft5）；`clutter_ft6` 未部署。若切换权重需重跑本评估。
- **无 motrixsim 的本机**：只能执行 `--help` 与 `--self-test`（合成数据验证匹配/统计/报告写出），真实精度数值必须在 Trae-Lenovo 机器上运行获得。

---

## 10. 下一步建议

1. **用本报告数值校准策略诊断**：若低置信度 `front_conf<0.15` 占比高或 front 误差大，优先补绿标可见性/多帧融合策略，而不是先调 RL。
2. **对漏检/误检高发场景（如 c2 后排瓶/相邻盒）**：采集对应帧做 YOLO 错误分析，必要时评估部署 `clutter_ft6`（需独立评估后再切换）。
3. **扩展到动态感知评估**：在专家/随机动作轨迹中按步采样感知 vs GT（覆盖抓取中、搬运中、遮挡场景），补充当前静态快照未覆盖的部分。
4. **实机迁移前置**：本评估中相机位姿来自引擎 `get_camera_poses`（仿真真值），实机需改为关节编码器 FK + 手眼标定后复测同一指标体系。
5. **留存基线**：将每次运行的 `summary.json` / `report.md` 按日期归档到 `03_matrix_pharmacy/logs/perception_eval_*`（不进 git），并在本模板 §4–§9 中回填关键数值，形成可比较的感知精度基线。
