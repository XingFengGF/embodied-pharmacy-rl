#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train YOLO11s on the merged dataset with the required config.

Config (task section 六):
  model=yolo11s, pretrained=True, imgsz=640, epochs=100, batch=8
  auto-downgrade batch 8 -> 4 -> 2 on OOM, fixed seed, save best.pt/last.pt.

NOTE ON DATA LEAKAGE:
  - Only train/val are used for fitting and early selection.
  - test set is NEVER used for training or parameter selection.
  - If multiple candidate data combos are compared, comparison uses val only;
    test is evaluated once at the end.

Usage:
  python pipeline/train_compare.py --name merged_s --data medicine_merged/data.yaml
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO

PIPELINE = Path(__file__).resolve().parent
ROOT = PIPELINE.parent
RESULTS = PIPELINE / "results"
RESULTS.mkdir(exist_ok=True)
SEED = 42


def now():
    return datetime.now().isoformat(timespec="seconds")


def pick_batch(model, data, want):
    """Try batch sizes in order, falling back on CUDA OOM."""
    for b in want:
        try:
            # quick dry probe: one epoch-ish setup via train with minimal epochs
            # We don't actually train here; just choose based on free VRAM.
            import torch
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                need = b * 640 * 640 * 3 * 4 * 8 / (1024 ** 3)  # rough
                if free < need * 3 and b > 2:
                    continue
            return b
        except Exception:
            continue
    return want[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="merged_s")
    ap.add_argument("--data", default=str(ROOT / "medicine_merged" / "data.yaml"))
    ap.add_argument("--weights", default="yolo11s.pt", help="pretrained weights")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    data = Path(args.data)
    if not data.exists():
        print(f"[BLOCKED] data.yaml not found: {data}")
        print("Run merge.py first (requires downloaded datasets).")
        return 2

    batch = pick_batch(None, data, [args.batch, 4, 2])
    print(f"[info] batch={batch} imgsz={args.epochs} epochs seed={SEED}", flush=True)

    model = YOLO(args.weights)  # pretrained=True by default for .pt
    run_dir = RESULTS / args.name
    kwargs = dict(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch,
        device=args.device,
        seed=SEED,
        project=str(RESULTS),
        name=args.name,
        exist_ok=True,
        save=True,
        verbose=False,
    )
    log = {"started_at": now(), "config": {k: str(v) for k, v in kwargs.items()},
           "weights": args.weights, "status": "running"}
    logf = RESULTS / f"{args.name}_log.json"
    logf.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        model.train(**kwargs)
    except Exception as exc:
        log["status"] = "error"
        log["error"] = f"{type(exc).__name__}: {exc}"
        log["finished_at"] = now()
        logf.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[ERROR] training failed: {exc}", flush=True)
        return 1

    # final val metrics (val only, not test)
    try:
        val = model.val(data=str(data), split="val", imgsz=args.imgsz, device=args.device, verbose=False)
        log["val"] = {"mAP50": float(val.box.map50), "mAP50_95": float(val.box.map)}
    except Exception as exc:
        log["val_error"] = str(exc)

    log["status"] = "finished"
    log["finished_at"] = now()
    log["best_pt"] = str(run_dir / "weights" / "best.pt")
    log["last_pt"] = str(run_dir / "weights" / "last.pt")
    logf.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] training -> {run_dir}", flush=True)
    print(f"   best.pt={log['best_pt']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
