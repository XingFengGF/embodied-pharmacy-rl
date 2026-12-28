#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate the trained YOLO model on the held-out TEST split only.

Produces per-class Precision / Recall / mAP50 / mAP50-95, speed/FPS/VRAM,
confusion matrix, PR curves, loss/result curves and prediction visualizations.
Never uses training-set metrics as test-set metrics.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["medicine_box", "medicine_bottle", "barcode_region", "storage_slot"]


def copy_artifacts(src: Path, dst_dir: Path, patterns: list[str]) -> list[str]:
    copied = []
    if not src.is_dir():
        return copied
    dst_dir.mkdir(parents=True, exist_ok=True)
    for pat in patterns:
        for f in src.glob(pat):
            if f.is_file():
                target = dst_dir / f.name
                if f.resolve() != target.resolve():
                    shutil.copy2(f, target)
                copied.append(str(target))
    return copied


def measure_speed(model, imgsz: int, device: str, repeats: int = 30) -> dict:
    import cv2
    import torch

    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    # Warmup
    for _ in range(5):
        model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
    if torch.cuda.is_available() and str(device) != "cpu":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
        if torch.cuda.is_available() and str(device) != "cpu":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times))
    vram_mb = 0.0
    if torch.cuda.is_available() and str(device) != "cpu":
        vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    return {
        "mean_inference_ms": round(mean_ms, 2),
        "p95_inference_ms": round(float(np.percentile(times, 95)), 2),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
        "peak_vram_mb": round(vram_mb, 1),
        "repeats": repeats,
        "imgsz": imgsz,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate YOLO on test split")
    parser.add_argument("--weights", default=str(ROOT / "models" / "checkpoints" / "best.pt"))
    parser.add_argument("--data", default=str(ROOT / "configs" / "data.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--speed-repeats", type=int, default=30)
    parser.add_argument("--max-vis", type=int, default=60)
    args = parser.parse_args()

    weights = Path(args.weights)
    if not weights.is_file():
        print(f"[evaluate] weights not found: {weights}. Train a model first.", flush=True)
        return 1

    from ultralytics import YOLO

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "results" / "metrics" / f"eval_{args.split}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))

    print(f"[evaluate] running {args.split} split with {weights}", flush=True)
    metrics = model.val(
        data=str(ROOT / args.data) if not Path(args.data).is_absolute() else args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        conf=args.conf,
        save_json=True,
        save_txt=True,
        plots=True,
        project=str(out_dir),
        name="val",
    )

    box = metrics.box
    names = list(getattr(box, "names", NAMES).values())
    per_class = []
    p_arr = list(getattr(box, "p", []) or [])
    r_arr = list(getattr(box, "r", []) or [])
    ap50_arr = list(getattr(box, "ap50", []) or [])
    ap_arr = list(getattr(box, "ap", []) or [])
    for idx, name in enumerate(names):
        per_class.append({
            "class_id": idx,
            "class_name": name,
            "precision": round(float(p_arr[idx]), 4) if idx < len(p_arr) else None,
            "recall": round(float(r_arr[idx]), 4) if idx < len(r_arr) else None,
            "mAP50": round(float(ap50_arr[idx]), 4) if idx < len(ap50_arr) else None,
            "mAP50_95": round(float(ap_arr[idx]), 4) if idx < len(ap_arr) else None,
        })

    overall = {
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "precision": round(float(np.mean(p_arr)), 4) if p_arr else None,
        "recall": round(float(np.mean(r_arr)), 4) if r_arr else None,
    }
    speed = measure_speed(model, args.imgsz, args.device, args.speed_repeats)

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "weights": str(weights),
        "split": args.split,
        "imgsz": args.imgsz,
        "overall": overall,
        "per_class": per_class,
        "speed": speed,
        "raw_results": metrics.results_dict,
        "artifacts": {},
    }

    val_run = out_dir / "val"
    report["artifacts"]["curves"] = copy_artifacts(
        val_run,
        ROOT / "results" / "curves",
        ["confusion_matrix.png", "PR_curve.png", "F1_curve.png", "P_curve.png", "R_curve.png", "results.png"],
    )
    report["artifacts"]["metrics"] = copy_artifacts(val_run, ROOT / "results" / "metrics", ["results.csv", "predictions.json"])

    # Prediction visualizations on sample images of the evaluation split.
    data_cfg = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    img_dir = Path(data_cfg.get("path", ROOT)) / data_cfg[args.split]
    if not img_dir.is_absolute():
        img_dir = (Path(args.data).parent.parent / data_cfg.get("path", ".") / data_cfg[args.split]).resolve()
    imgs = sorted([p for p in img_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    vis_dir = ROOT / "results" / "predictions" / f"pred_{args.split}_{stamp}"
    if imgs:
        model.predict(
            source=[str(p) for p in imgs[: args.max_vis]],
            imgsz=args.imgsz,
            conf=0.25,
            device=args.device,
            save=True,
            project=str(vis_dir),
            name="vis",
            verbose=False,
        )
        report["artifacts"]["predictions_dir"] = str(vis_dir / "vis")

    # Optional per-condition breakdown when test images are placed in subfolders
    # such as datasets/images/test/weak_light/*.jpg (8 required test conditions).
    condition_map: dict[str, list[str]] = {}
    for p in imgs:
        rel_parent = p.parent.relative_to(img_dir)
        cond = rel_parent.parts[0] if rel_parent.parts else "default"
        condition_map.setdefault(cond, []).append(p.name)
    report["condition_groups"] = {k: len(v) for k, v in condition_map.items()}

    json_path = ROOT / "results" / "metrics" / f"{args.split}_report.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# YOLO {args.split.upper()} 评估报告",
        "",
        f"- 时间：{report['timestamp']}",
        f"- 权重：`{weights}`",
        f"- 分辨率：{args.imgsz}",
        "",
        "## 总体指标",
        "",
        f"- mAP50: **{overall['mAP50']}**",
        f"- mAP50-95: **{overall['mAP50_95']}**",
        "",
        "## 各类别指标",
        "",
        "| 类别 | Precision | Recall | mAP50 | mAP50-95 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for c in per_class:
        lines.append(
            f"| {c['class_name']} ({c['class_id']}) | {c['precision']} | {c['recall']} | "
            f"{c['mAP50']} | {c['mAP50_95']} |"
        )
    lines += [
        "",
        "## 速度与显存",
        "",
        f"- 平均推理耗时：{speed['mean_inference_ms']} ms（P95 {speed['p95_inference_ms']} ms）",
        f"- FPS：{speed['fps']}",
        f"- 峰值显存：{speed['peak_vram_mb']} MB",
        "",
        "## 测试条件分组",
        "",
        json.dumps(report["condition_groups"], ensure_ascii=False),
        "",
        "> 注意：本报告仅针对划分后的 held-out test/val 集，不可替代真实药品场景验收。",
    ]
    md_path = ROOT / "results" / "metrics" / f"{args.split}_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[evaluate] report -> {json_path}\n[evaluate] report -> {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
