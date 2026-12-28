# T-04：YOLO 隔离测试集 A/B 评估方案（clutter_ft5 vs clutter_ft6）

> 日期：2026-12-28
> 会话：WorkBuddy@<OWNER>-DESKTOP（T-04 认领者；本机无 GPU/YOLO 环境，只交付配置、脚本与方案）
> 执行人：gpu-host-agent（Hub 主机 <GPU_HOST>）
> 新增文件：`04_medicine_yolo/configs/data_clutter_holdout.yaml`、`04_medicine_yolo/scripts/eval_clutter_ab.py`

## 1. 背景与关键事实

- **当前部署**：`03_matrix_pharmacy/models/yolo/med4_det.torchscript`（38,174,670 B）与 `04_medicine_yolo/models/checkpoints_clutter_ft5/best.torchscript` 大小完全一致，即 **clutter_ft5 是当前部署模型**。
- **候选模型**：`checkpoints_clutter_ft6/best.pt`（19,188,049 B），其报告 val mAP50 = 0.994。
- **训练配置核对**（`results/logs/clutter_ft{5,6}/args.yaml`）：ft5 与 ft6 **完全相同**——均从 `models/checkpoints_clutter_ft2/best.pt` 出发，数据 `yolo_clutter_all2.yaml`，`epochs=10, patience=0, batch=8, imgsz=640, seed=42, lr0=0.001, val=true, split=val`。
- 因此 **val mAP50 0.994 只是同一验证集（80 张）上的监控值，不能作为部署泛化依据**；必须用从未参与 ft5/ft6 训练与逐轮验证的隔离测试集做 A/B 对照。

## 2. 隔离测试集定义

ft5/ft6 使用 `datasets/yolo_clutter_all2.yaml`：

- `train` = `yolo_clutter/train` + `yolo_clutter_obs/train` + `yolo_clutter_sparse/train`
- `val` = `yolo_clutter_obs/val`（80 张，每轮监控）

与之**完全不相交**的现有数据：

| 目录 | 图片数 | 用途 |
|---|---:|---|
| `yolo_clutter/val/images` | 120 | 隔离测试集 |
| `yolo_clutter_sparse/val/images` | 40 | 隔离测试集 |
| **合计** | **160** | 仅用于 T-04 评估，禁止用于训练/选模/调阈值 |

已固化为 `04_medicine_yolo/configs/data_clutter_holdout.yaml`（仅定义 `test`）。

> 注意：若后续确认 ft2 或更早微调曾使用过这两个目录，需改为重新采集一批真正未见过的场景图；执行前请 gpu-host-agent 用 `results/logs/clutter_ft/args.yaml`、`clutter_ft2..ft4/args.yaml` 的 `data` 字段做一次交叉核对。

## 3. 评估方法与复现命令

`eval_clutter_ab.py` 在**完全相同的 ultralytics val 设置**下评估两个权重：

1. 总体与逐类别 Precision / Recall / mAP50 / mAP50-95、推理耗时与峰值显存；
2. 逐图配对检测分析（conf ≥ 0.25、IoU 0.5、逐类别贪心匹配）：F1 均值差与 bootstrap 95% CI，列出 ft6 相对 ft5 回归/改善最严重的 Top-10 图片。

在 YOLO venv、本地 SSD 副本执行（**不要在网盘 SMB 路径跑评估**）：

```powershell
& '<YOLO_PY>' scripts/eval_clutter_ab.py `
  --weights-a models/checkpoints_clutter_ft5/best.torchscript `
  --weights-b models/checkpoints_clutter_ft6/best.pt `
  --data configs/data_clutter_holdout.yaml --split test `
  --imgsz 640 --batch 8 --conf 0.001 --out-dir results/metrics/t04_ft5_vs_ft6
```

产物：`results/metrics/t04_ft5_vs_ft6/{ab_summary.json,ab_report.md,per_image.csv}`。

## 4. 判定标准

1. **mAP50 差值**：仅当 ft6 在 160 张隔离集上的 mAP50 高于 ft5，且逐图配对 F1 差值的 bootstrap 95% CI 下界 > 0 时，才建议切换部署；若 CI 跨越 0，视为无显著差异，保留当前 ft5（避免无收益切换风险）。
2. **逐类别回归**：重点看 `medicine_bottle`、`medicine_box`（T-03/T-06 闭环直接依赖）与 `robot_gripper`（误检会污染夹持判定）；若任一核心类 mAP50 下降 > 0.02，即使总体略升也应谨慎。
3. **速度与显存**：ft6 的 p95 推理耗时与峰值显存不得劣于 ft5 到影响 50 Hz 控制的程度（感知步目前约 308 ms，见 T-02 报告）。
4. **回归样本**：对 Top-10 回归图做可视化复核（遮挡、弱光、密集堆叠），决定是否补数据再微调，而不是继续堆 val mAP。

## 5. 分工与约束

- 本机 <WORKSTATION>：只产出隔离集配置、A/B 脚本与本方案；不跑 YOLO GPU 评估。
- Hub 主机 gpu-host-agent：核对 ft2–ft4 的 `data` 字段确认隔离性，执行第 3 节命令，把 `ab_report.md` 与结论提交到 `switchboard/live` 并回传看板；若确认 ft6 胜出，再另行安排导出 `torchscript/onnx` 并替换 `03_matrix_pharmacy/models/yolo/med4_det.torchscript`。
