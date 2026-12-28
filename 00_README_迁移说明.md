# 具身智能项目 · 网络盘归档说明

> 归档位置：`N:\具身智能项目\`（网络盘 `\\10.161.173.21\disk25`，Linux Samba 共享）
> 归档日期：2026-12-27
> 原则：**只放代码、场景、数据、模型与权重；不放 `.venv` / 缓存**。每台电脑的环境请按 [`01_文档/00_环境配置说明.md`](01_文档/00_环境配置说明.md) 自行创建。

---

## 1. 目录结构

```
N:\具身智能项目\
├─ 00_README_迁移说明.md          本文件（索引 + 验证结果 + 协作约定）
├─ 01_文档\
│   ├─ 00_环境配置说明.md          ★ 给其他电脑的 AI/协作者：如何重建 sim / yolo 两个环境、路径约定、运行命令
│   ├─ 02_其他电脑接入指南.md      ★ 新电脑接入全流程：git/node 安装、clone、join Switchboard Hub、各 AI 启动、排障
│   ├─ embodied_robotics_yolo_ppo_rgbd_jepa_mpc_execution_plan.md   执行计划（用户 2026-12-27 提供）
│   ├─ SPRINT0_AUDIT_20261227.md   Sprint 0 现状审计报告
│   ├─ CLUTTER_RL_TECHNICAL_DESIGN.md
│   ├─ COLLECTOR_TECHNICAL_AUDIT.md
│   └─ VISION_DATASET_FACTORY_IMPLEMENTATION_PLAN.md
├─ 02_仿真平台\
│   ├─ motrixsim\                 MotrixSim SDK 仓库（源码/文档/示例，含 .git；不含 .venv）
│   ├─ galbot_g1\                 Galbot G1 机器人模型与启动脚本
│   └─ run_hello.bat
├─ 03_matrix_pharmacy\            主工程（完整，见 §2）
├─ 04_medicine_yolo\              YOLO 训练/评估/导出工程（见 §2）
├─ 05_旧版medicine_yolo日志\      旧版 merged_a_d 日志/曲线（不含 per-epoch weights）
├─ 06_归档\
│   └─ models_yolo_motrix_datasets_20261226.zip   2026-12-26 快照包（1.58 GB）
└─ 07_switchboard\               多电脑 AI 协作（Switchboard）：裸仓库 pharmacy.git、Hub 数据 hub-data、启停脚本、协作说明（不进 git）
```

> 2026-12-27 新增：项目根目录已初始化为 **git 仓库**（`main` 分支，`.gitignore` 排除大数据/权重/日志/环境），并接入 **Switchboard** 多电脑协作。
> 2026-12-28 新增：其他电脑接入统一看 [`01_文档/02_其他电脑接入指南.md`](01_文档/02_其他电脑接入指南.md)（给 AI 直接执行）；Hub 地址与 join key 在 `07_switchboard/HUB_INFO.md`；详细原理/维护见 `07_switchboard/README_协作说明.md`。

---

## 2. 来源 → 目标 映射与内容

| 网盘目录 | 原机器来源 | 内容 | 处理 |
|---|---|---|---|
| `02_仿真平台/motrixsim` | `D:\matrix sim\motrixsim` | MotrixSim 1.0.0 文档/示例/源码 | 排除 `.venv`、`__pycache__` |
| `02_仿真平台/galbot_g1` | `D:\matrix sim\galbot_g1` | G1 机器人 URDF/MJCF/网格 + 启动脚本 | 排除 `__pycache__` |
| `03_matrix_pharmacy` | `E:\具身智能项目、\matrix_pharmacy` | 场景 MJCF、脚本、数据集、模型、日志、中间验证、文档 | 排除 `__pycache__`；1.58GB 快照 zip 移到 `06_归档` |
| `04_medicine_yolo` | `D:\具身智能项目、\medicine_yolo` | YOLO 训练脚本/配置/数据集/权重/日志/推理工具 | 排除 `.venv`、`wheels`、`results/logs/*/weights`、`__pycache__`；`pipeline/datasets` 与 `pipeline/raw_zips` 合并为 `pipeline/pipeline_datasets.zip` |
| `05_旧版medicine_yolo日志` | `E:\具身智能项目、\medicine_yolo\results` | `merged_a_d` 旧日志与曲线 | 排除 `weights` |
| `06_归档` | `E:\...\matrix_pharmacy\models_yolo_motrix_datasets_20261226.zip` | 2026-12-26 快照压缩包 | 原样保留 |

### 2.1 关键权重与模型（都在网盘上）

| 项 | 网盘路径 |
|---|---|
| 运行时 YOLO（= clutter_ft5 导出，当前训练/推理实际使用） | `03_matrix_pharmacy/models/yolo/med4_det.torchscript`、`med4_det.onnx` |
| 最新 YOLO 微调权重（clutter_ft6，val mAP50 0.994，尚未部署） | `04_medicine_yolo/models/checkpoints_clutter_ft6/best.pt`、`best.onnx` |
| 其他 YOLO 权重（4 类/分割/姿态/旧版） | `04_medicine_yolo/models/checkpoints_*`、`exported/` |
| PPO 最新 checkpoint | `03_matrix_pharmacy/logs/clutter_rl_run23/ckpt_ppo_latest.npz` |
| 乱堆抓取场景 | `03_matrix_pharmacy/mjcf/pharmacy_clutter.xml`、`pharmacy_clutter.json` |
| 训练数据集 | `03_matrix_pharmacy/datasets/`（clutter / 4 类 / 分割 / 姿态）、`04_medicine_yolo/datasets/`、`medicine_merged*/` |
| 原始下载数据（Roboflow 等） | `04_medicine_yolo/pipeline/pipeline_datasets.zip`（1.62 GB） |

---

## 3. 未上传内容及原因

| 未上传 | 大小 | 原因 |
|---|---|---|
| `D:\matrix sim\motrixsim\.venv` | ~1.5 GB | 环境不部署，按 `01_文档/00_环境配置说明.md` §2 重建 |
| `D:\具身智能项目、\medicine_yolo\.venv` | 6.9 GB | 环境不部署，按 §3 重建 |
| `D:\具身智能项目、\medicine_yolo\wheels` | 2.8 GB | CUDA 离线轮子缓存，可重新下载 |
| `results/logs/*/weights/*.pt` | ~29.2 GB | 每 epoch 中间 checkpoint；最终 best/last 已在 `04_medicine_yolo/models/checkpoints_*` 保留 |
| `D:\matrix sim\.caches`、`.workbuddy` | ~3 GB | 本机缓存/工作日志 |
| `**/__pycache__`、`*.pyc` | — | 可再生缓存 |
| `pipeline/datasets`、`pipeline/raw_zips` 原目录 | 2.5 GB / 28,793 files | 已打包为 `pipeline/pipeline_datasets.zip`（单文件，方便跨机拷贝） |

---

## 4. 迁移验证结果（2026-12-27）

用逐文件计数 + 字节数比对（源 vs 网盘）：

| 目录 | 源（文件数 / 大小） | 网盘（文件数 / 大小） | 结果 |
|---|---|---|---|
| `02_仿真平台/motrixsim` | 2,593 / 0.012 GB | 2,593 / 0.012 GB | MATCH |
| `02_仿真平台/galbot_g1` | 640 / 0.080 GB | 640 / 0.080 GB | MATCH |
| `03_matrix_pharmacy` | 43,793 / 1.636 GB | 43,793 / 1.636 GB | MATCH |
| `04_medicine_yolo` | 45,309 / 2.862 GB | 45,310 / 4.485 GB | MATCH（仅多 1 个 `pipeline/pipeline_datasets.zip`，1.62 GB） |
| `05_旧版medicine_yolo日志` | 19 / 0.006 GB | 19 / 0.006 GB | MATCH |

关键文件 SHA-256 前 16 位比对（源 = 网盘）：
- `med4_det.torchscript`：`2c84a6fb8e467a31` ✅
- `logs/clutter_rl_run23/ckpt_ppo_latest.npz`：`ca624b68d9c1f57b` ✅
- `mjcf/pharmacy_clutter.xml`：`0e9b59eb2d2cc27c` ✅
- `checkpoints_clutter_ft6/best.pt`：`678bd5453e32ba06` ✅

> 本机（原机器）文件**未被删除**，仍可继续在本地训练；网盘是整理后的共享副本。

---

## 5. 其他电脑如何协作（给协作者 / AI）

1. **先读** `01_文档/00_环境配置说明.md`，按 §2/§3 在本机创建两个独立 Python 环境（sim=3.13、yolo=3.12）。
2. **把网盘内容复制到本地 SSD 再跑**（SMB 上直接跑仿真/训练极慢）：
   ```powershell
   robocopy "N:\具身智能项目\03_matrix_pharmacy" "E:\具身智能项目、\matrix_pharmacy" /E /MT:16
   robocopy "N:\具身智能项目\04_medicine_yolo"   "D:\具身智能项目、\medicine_yolo"   /E /MT:16
   ```
3. **修改硬编码路径**（见环境说明 §5）：`scripts/train_clutter_rl.py` 的 yolo venv 路径、`datasets/yolo_clutter_all2.yaml` 的绝对路径。
4. **改动回传网盘**：只回传修改的目录（scripts / configs / models / logs），例如：
   ```powershell
   robocopy "<本地>\scripts" "N:\具身智能项目\03_matrix_pharmacy\scripts" /E /MT:8
   ```
   大文件/新权重放到对应 `models/` 或新 `logs/clutter_rl_runXX/`，**不要覆盖已有 run 目录**。
5. **版本管理建议**：当前工程没有 git。建议协作前先 `git init` 并提交一次基线（排除 datasets/logs/权重），或每次大改前在网盘建日期快照目录。

---

## 6. 当前状态提醒（来自 Sprint 0 审计）

- 只有专家脚本在 c0/c1/c2 全成功；BC/DAgger/PPO 学习策略闭环成功率仍为 0（最新 run23 为纯 PPO 续训，0 成功）。
- 运行时 YOLO 是 clutter_ft5；`clutter_ft6` 权重已上传但未部署，切换前请先做独立评估。
- 下一步建议见 `01_文档/SPRINT0_AUDIT_20261227.md` §9（先补 100 局固定评估、感知精度报告、YOLO 独立测试集，再清理 GT 泄漏/硬编码）。
