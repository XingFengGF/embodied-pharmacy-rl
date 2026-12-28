# Medicine YOLO — 药品取放机器人多类别视觉检测工程

基于 Ultralytics YOLO11 的四类别目标检测工程，服务于 MotrixSim 具身智能药品取放与收纳机器人。

**当前状态：工程框架 + 数据流水线已完成；已导入 269 张真实标注图片并划分 train/val/test（184/61/24），训练链路已通过 1-epoch 冒烟验证；尚未进行正式训练，尚不具备可用识别能力。** 本工程只负责检测，不含 OCR、条码解码、RGB-D 与机械臂控制。

## 1. 类别定义

| ID | 名称 | 说明 |
| --- | --- | --- |
| 0 | `medicine_box` | 药品纸盒包装 |
| 1 | `medicine_bottle` | 药瓶、药品塑料瓶 |
| 2 | `barcode_region` | 商品条码区域（含左右静区） |
| 3 | `storage_slot` | 收纳格：**每个独立格位**，第一版不标整个收纳架 |

标注规范见 `docs/数据标注规范.md`；统计与防泄漏划分说明见 `docs/数据集统计与划分说明.md`。

## 2. 目录结构

```
medicine_yolo/
├── 00_setup_env.bat          # 换电脑后第一步：本地安装/离线安装依赖
├── 01_start_training.bat     # 启动训练；有 last.pt 时自动续训
├── 01b_fresh_training.bat    # 忽略断点，从头训练
├── 02_pause_training.bat     # 安全暂停并保存断点
├── 03_monitor_training.bat   # 另开窗口实时监视
├── 04_live_camera.bat        # 训练完成后摄像头实时检测
├── 05_evaluate.bat           # held-out test 集评估
├── 06_export.bat             # 导出 ONNX
├── 07_fetch_cuda_wheels.bat  # 联网补下 CUDA 版 torch wheel（仅需一次）
├── 0_初始化环境.bat … 6_导出模型.bat  # 上面脚本的中文包装器，双击效果相同
├── configs/
│   ├── data.yaml             # 数据集与类别定义
│   └── train_config.yaml     # 基线训练参数（YOLO11s / 640 / 100 epochs / seed 42）
├── datasets/
│   ├── raw/<batch_id>/{images,labels}   # 原始素材，文件名 G<group>__<seq>.jpg
│   ├── images/{train,val,test}/         # 分组划分后的图片
│   └── labels/{train,val,test}/         # 分组划分后的 YOLO 标签
├── scripts/
│   ├── collect_data.py       # 真实图片/VOC XML/YOLO txt 导入
│   ├── generate_synthetic.py # 仿真风格合成数据（非真实药品数据）
│   ├── validate_dataset.py   # 数据质量校验与统计
│   ├── split_dataset.py      # 按场景/包装/批次整组划分，防数据泄漏
│   ├── train.py              # 训练（支持安全暂停 / 自动续训）
│   ├── evaluate.py           # 测试集分类别评估 + 速度/显存
│   ├── export.py             # ONNX / TensorRT 导出
│   └── monitor_training.ps1  # 实时监视器核心
├── inference/
│   ├── detector.py           # 统一 JSON 推理接口（无机械臂控制）
│   └── live_camera.py        # 摄像头实时识别
├── models/
│   ├── pretrained/           # yolo11s.pt / yolo11n.pt（离线可用）
│   ├── checkpoints/          # best.pt / last.pt / run_history.jsonl
│   └── exported/             # ONNX 等导出模型
├── results/
│   ├── metrics/              # dataset_stats.json / test_report.json / dataset_report.md
│   ├── curves/               # 混淆矩阵、PR 曲线、F1/P/R 曲线
│   ├── predictions/          # 预测可视化、摄像头抓拍
│   └── logs/                 # 训练日志、依赖安装日志、小样本试跑日志
├── runtime/                  # status.json / pause.flag / split_manifest.json
├── requirements.txt
└── wheels/                   # 离线 wheel（换电脑无需联网装依赖）
```

## 3. 换电脑使用（依赖全部跟随工程目录）

1. 把整个 `medicine_yolo/` 文件夹拷到新电脑（建议 NTFS，预留 ≥ 15 GB）。
2. 新电脑安装 **Python 3.12**（勾选 Add to PATH）。
3. 双击 `00_setup_env.bat`（或中文包装器 `0_初始化环境.bat`）：优先用 `wheels/` 离线安装，失败才回退清华镜像。
4. 脚本会打印 CUDA 可用性；若 `cuda_available=False`，在有网环境先运行一次 `07_fetch_cuda_wheels.bat` 补齐 CUDA 版 torch wheel。
5. 数据、权重、日志、配置都在同一文件夹内，无需额外路径配置。

> 依赖固定为 Python 3.12 / torch 2.6.0+cu124 / ultralytics 8.3.253 / opencv 4.11。
> 本机 `.venv` 已装好 CUDA 版 torch（`cuda_available=True`）；`wheels/` 中已放入 CUDA 版 torch 2.6.0+cu124 / torchvision 0.21.0+cu124 wheel（CPU 版已移除），
> 换电脑双击 `00_setup_env.bat` 即可离线装成 CUDA 版，无需联网。`07_fetch_cuda_wheels.bat` 保留作为需要重新拉取时的备用。
> 所有 bat/ps1 内容均为纯 ASCII，避免中文系统在 cmd 默认 GBK 代码页下乱码；每个 bat 结束前都会暂停窗口，不会闪退。

## 4. 日常操作（双击即可）

| 英文主脚本（中文包装器同名加数字前缀，如 `1_启动训练.bat`） | 作用 |
| --- | --- |
| `01_start_training.bat` | 首次训练从 `models/pretrained/yolo11s.pt` 开始；检测到 `models/checkpoints/last.pt` 时**自动续训**。可带参数，如 `01_start_training.bat --epochs 150` |
| `01b_fresh_training.bat` | 忽略已有断点从头训练（会覆盖旧 best/last.pt） |
| `02_pause_training.bat` | 创建 `runtime/pause.flag`，训练在当前 epoch 结束后保存 best.pt/last.pt（含优化器、EMA、epoch 状态）并正常退出；不会丢失进度 |
| `03_monitor_training.bat` | 独立窗口每 5 秒刷新：状态、epoch 进度、GPU 显存、检查点时间、数据集数量、最近日志；Ctrl+C 只退出监视，不影响训练 |
| `04_live_camera.bat` | 训练完成后调用 `best.pt` 做摄像头实时检测；`q` 退出、`p` 暂停、`s` 保存帧与 JSON |
| `05_evaluate.bat` | 用 held-out `test` 集评估，输出分类别指标、速度/FPS/显存、曲线与预测图 |
| `06_export.bat` | 导出 ONNX 到 `models/exported/` |

**暂停/续训流程**：训练中双击 `02_pause_training.bat`（或 `2_暂停训练.bat`）→ 等当前 epoch 结束（日志出现 `PAUSED`）→ 随时关电脑/离开 → 回来双击 `01_start_training.bat`（或 `1_启动训练.bat`），自动从 `last.pt` 续训。Ctrl+C 也会触发同样的安全暂停。

## 5. 数据流水线

```bash
# 1) 导入真实图片（labelImg XML 或已有 YOLO txt）；group 代表同一场景/包装/拍摄批次
.venv/Scripts/python.exe scripts/collect_data.py --src <图片目录> --batch real_20261222 --group 1 --xml-dir <VOC标签目录>

# 2) 生成仿真风格合成数据（随机位置/旋转/堆叠/遮挡/光照/视角，独立随机，非复制充数）
.venv/Scripts/python.exe scripts/generate_synthetic.py --out datasets/raw/synthetic --groups 20 --per-group 12 --seed 42

# 3) 按 group 整组划分 70/20/10，杜绝同场景相似帧跨集泄漏
.venv/Scripts/python.exe scripts/split_dataset.py --raw-dir datasets/raw --clean --seed 42

# 4) 质量校验（空标签/非法坐标/错误类别/异常框/重复图/跨集泄漏）
.venv/Scripts/python.exe scripts/validate_dataset.py --split all --strict
```

初始采集目标（非硬性门槛）：药盒 1500~2500、药瓶 1000~1500、条码 1500~2500、收纳格 1000~1500 个有效标注实例。

### 训练素材从哪来

**当前 `datasets/raw/` 已有 269 张真实标注图片（药盒 222 / 药瓶 37 / 条码 10），并已按类别分层划分到 train/val/test（184/61/24）；可直接开始训练，但样本量仍偏少，尤其条码仅 10 张、无 storage_slot 类，模型能力有限。**
完整采图/标注任务书（含可直接转交给其他 AI 的提示词）见 **`docs/图片采集要求.md`**。

> 数据划分使用 `scripts/split_stratified.py`（按类别分层，每类内部 70/20/10，不拆散 group）。原 `split_dataset.py` 在类别极度不均衡时会把稀缺类全推到 val/test，导致训练集缺类，故改用分层脚本。因药瓶/条码各自原本只有 1 个 group，已在 raw 内重新编号拆成多个 group（映射见 `runtime/regroup_mapping.json`，可逆）。

- **真实图片（主路线）**：自己拍摄或获取合规实拍商品图，用 LabelImg / CVAT 按 `docs/数据标注规范.md` 打框，按 `G<group_id>__<seq>.jpg` 命名放入 `datasets/raw/<batch_id>/{images,labels}/`，再用 `collect_data.py` 导入。真实素材可先暂存 `yolo识别模型/药品素材/`。
- **MotrixSim 渲染（后续接入）**：仿真场景就绪后从模拟器导出 RGB + 真值框，域匹配最好、标注零人工；预留接口为 `inference/detector.py` 的 JSON 输出。
- 工程内保留 `generate_synthetic.py` 仅作可选调试工具，**当前未使用合成数据，也不建议用合成图代替真实素材验收**。

## 6. 训练与实验

基线配置在 `configs/train_config.yaml`：YOLO11s、imgsz 640、epochs 100、batch 8（OOM 自动降到 4→2→1）、seed 42、预训练权重、保存 best.pt/last.pt、patience=0（不提前停止，便于暂停续训）。

建议实验（换电脑后运行）：
- `01_start_training.bat --model yolo11n.pt --name yolo11n_640` 对比轻量模型
- `01_start_training.bat --imgsz 960 --name yolo11s_960` 对比分辨率；重点看 `barcode_region` 小目标 AP
- 若 640 下条码检测不稳，优先做「检测后 ROI 裁剪 → 条码解码器」，不要直接扩大整个模型
- 遮挡分析可按测试条件把图片放入 `datasets/images/test/<条件名>/`，评估报告会按子目录分组统计

## 7. 部署接口

`inference/detector.py` 的 `MedicineDetector.detect(image, camera_params=None, timestamp=None)` 返回：

```json
{
  "timestamp": 0,
  "image_width": 640,
  "image_height": 480,
  "detections": [
    {"class_id": 0, "class_name": "medicine_box", "confidence": 0.95, "bbox": [100, 120, 300, 280]}
  ]
}
```

`camera_params` 存在时原样回传。YOLO 模块内不执行机械臂控制；MotrixSim 侧通过此 JSON 接口接入。

## 8. 当前不足与下一步

- 尚未正式训练：仅跑过 1-epoch 冒烟验证（链路打通，非有效模型）；需运行 `1_启动训练.bat` 完成正式训练。
- 数据偏少且不均衡：药盒 222 / 药瓶 37 / 条码 10 张，且完全缺少 `storage_slot`（收纳格）类；需按 `docs/图片采集要求.md` 补不同品牌药盒、药瓶、条码与收纳架实拍图。
- `yolo识别模型/药品素材/` 下有原始素材，已导入并标注 269 张到 `datasets/raw/`；如需扩充继续按采集要求追加。
- 8 类测试条件（普通/弱光/强反光/堆叠/遮挡/混合/角度距离/收纳格遮挡）需建独立 test 子目录后逐项评估。
- 推理速度/显存需在目标训练电脑上用 `05_evaluate.bat` 实测。

## 9. 版本与日志

- 环境与安装日志：`results/logs/env_install.log`、`results/logs/env_cuda_install.log`
- 训练配置/权重/版本记录：`configs/train_config.yaml`、`models/checkpoints/run_history.jsonl`
- 训练日志：`results/logs/run_*.log`；运行状态：`runtime/status.json`
- 数据集统计：`results/metrics/dataset_stats.json`、`results/metrics/dataset_report.md`
