#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export trained YOLO weights to ONNX / TensorRT for deployment."""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Export YOLO model")
    parser.add_argument("--weights", default=str(ROOT / "models" / "checkpoints" / "best.pt"))
    parser.add_argument("--format", default="onnx", choices=["onnx", "engine", "torchscript"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--half", action="store_true")
    args = parser.parse_args()

    src = Path(args.weights)
    if not src.is_file():
        print(f"[export] weights not found: {src}", flush=True)
        return 1

    from ultralytics import YOLO

    out_dir = ROOT / "models" / "exported"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(src))
    exported = model.export(format=args.format, imgsz=args.imgsz, half=args.half, opset=17)
    exported_path = Path(exported)
    if exported_path.is_file():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dst = out_dir / f"{src.stem}_{stamp}{exported_path.suffix}"
        shutil.copy2(exported_path, dst)
        print(f"[export] saved -> {dst}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
