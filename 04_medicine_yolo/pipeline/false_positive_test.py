#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""False-positive / failure-mode专项 test on distractor images.

Task section 七: test images of people, white clothing, plain cartons,
plastic bottles, drink bottles, books/stationery, cluttered desks, stacked
boxes, mixed box+bottle. Report:
  - person false-positive rate
  - plain carton false-positive rate
  - plain bottle false-positive rate
  - medicine box miss rate
  - medicine bottle miss rate
Do NOT judge by mAP alone.

HOW TO USE:
  Put distractor images into pipeline/fp_test/<category>/ where <category> is
  one of the CATEGORIES below. For images that DO contain a real medicine
  box/bottle (e.g. stacked boxes, mixed), also place a same-named .txt label
  in a sibling labels/ dir (YOLO format, class 0=box, 1=bottle) so miss rate
  can be computed. Images without labels are treated as pure negatives for
  false-positive counting.

This script never fabricates results. Missing categories are reported as
"no images provided" and their rates are left as null.

Usage:
  python pipeline/fp_test.py --weights <path to best.pt>
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO

PIPELINE = Path(__file__).resolve().parent
FP_ROOT = PIPELINE / "fp_test"
OUT = PIPELINE / "results" / "false_positive_report.json"

CATEGORIES = {
    "person": "人物",
    "white_clothing": "白色衣服",
    "plain_carton": "普通纸盒",
    "plain_bottle": "普通塑料瓶",
    "drink_bottle": "饮料瓶",
    "books_stationery": "书籍文具",
    "cluttered_desk": "复杂桌面",
    "stacked_boxes": "多个药盒堆叠(需标注真值)",
    "mixed_box_bottle": "药盒药瓶混摆(需标注真值)",
}

# categories that are pure negatives (no valid medicine target expected)
NEGATIVE_CATS = {"person", "white_clothing", "plain_carton", "plain_bottle",
                 "drink_bottle", "books_stationery", "cluttered_desk"}


def now():
    return datetime.now().isoformat(timespec="seconds")


def load_gt(img: Path):
    """Look for a sibling labels/<stem>.txt (YOLO 0=box,1=bottle)."""
    lbl = img.parent.parent / "labels" / (img.stem + ".txt")
    if not lbl.exists():
        return None
    boxes = []
    for line in lbl.read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.strip().split()
        if len(p) >= 5:
            try:
                boxes.append((int(p[0]), list(map(float, p[1:5]))))
            except ValueError:
                pass
    return boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True, help="best.pt to evaluate")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        print(f"[BLOCKED] weights not found: {weights}")
        return 2

    model = YOLO(str(weights))
    report = {"tested_at": now(), "weights": str(weights),
              "conf": args.conf, "categories": {}, "summary": {}}

    any_images = False
    for cat, cn in CATEGORIES.items():
        d = FP_ROOT / cat
        imgs = sorted([p for p in d.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]) if d.exists() else []
        entry = {"name_cn": cn, "image_count": len(imgs)}
        if not imgs:
            entry["status"] = "no_images_provided"
            entry["rate"] = None
            report["categories"][cat] = entry
            continue
        any_images = True
        fp = 0  # negative cat: any detection counts as FP
        gt_boxes = 0
        hits = 0
        details = []
        for img in imgs:
            res = model.predict(str(img), conf=args.conf, imgsz=args.imgsz,
                                device=args.device, verbose=False)[0]
            ndet = len(res.boxes) if res.boxes is not None else 0
            gt = load_gt(img)
            if cat in NEGATIVE_CATS or gt is None:
                if ndet > 0:
                    fp += 1
                details.append({"image": img.name, "detections": ndet, "gt": None})
            else:
                gt_boxes += len(gt)
                # simple success: at least one detection of each present class
                det_cls = set()
                if res.boxes is not None:
                    det_cls = {int(c) for c in res.boxes.cls.cpu().numpy()}
                hit = all(c in det_cls for c in {g[0] for g in gt})
                if hit:
                    hits += 1
                details.append({"image": img.name, "detections": ndet,
                                "gt_classes": [g[0] for g in gt], "hit": hit})
        entry["details"] = details
        if cat in NEGATIVE_CATS:
            entry["false_positive_rate"] = round(fp / len(imgs), 4)
            entry["false_positive_images"] = fp
        else:
            entry["images_with_all_targets_detected"] = hits
            entry["image_recall"] = round(hits / len(imgs), 4) if imgs else None
        report["categories"][cat] = entry

    if not any_images:
        print("[INFO] no distractor images found under pipeline/fp_test/")
        print("Please place test images per the category folders, then rerun.")
        report["summary"]["status"] = "no_test_images"
    else:
        def rate(cat):
            v = report["categories"].get(cat, {})
            return v.get("false_positive_rate", v.get("image_recall"))
        report["summary"] = {
            "person_false_positive_rate": rate("person"),
            "plain_carton_false_positive_rate": rate("plain_carton"),
            "plain_bottle_false_positive_rate": rate("plain_bottle"),
            "medicine_box_miss_rate": (None if rate("stacked_boxes") is None
                                       else round(1 - rate("stacked_boxes"), 4)),
            "medicine_bottle_miss_rate": (None if rate("mixed_box_bottle") is None
                                          else round(1 - rate("mixed_box_bottle"), 4)),
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] report -> {OUT}")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
