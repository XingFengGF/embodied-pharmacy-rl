# -*- coding: utf-8 -*-
"""Remap the old real-photo dataset to the new 4-class layout for fine-tuning.

Old classes: 0=medicine_box, 1=medicine_bottle, 2=barcode_region, 3=storage_slot
New classes: 0=medicine_bottle, 1=medicine_box, 2=medicine_cabinet, 3=robot_gripper

Only old box (<-> new 1) and old bottle (<-> new 0) annotations are kept.
Barcode-only / storage-slot-only images are skipped. Old split boundaries are
preserved (group-safe) so real images stay traceable.
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(r"<PROJECT_ROOT>/04_medicine_yolo")
SRC_IMG = ROOT / "datasets" / "images"
SRC_LBL = ROOT / "datasets" / "labels"
DST = ROOT / "datasets" / "real_newclass"
REMAP = {"0": "1", "1": "0"}

if DST.exists():
    shutil.rmtree(DST)

stats = {}
for split in ("train", "val", "test"):
    out_img = DST / "images" / split
    out_lbl = DST / "labels" / split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)
    kept = 0
    skipped_empty = 0
    counts: dict[str, int] = {}
    dropped_lines = 0
    for img in sorted((SRC_IMG / split).glob("*")):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        lbl = SRC_LBL / split / (img.stem + ".txt")
        new_lines = []
        if lbl.is_file():
            for line in lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                old_cls = parts[0]
                if old_cls in REMAP:
                    new_cls = REMAP[old_cls]
                    new_lines.append(" ".join([new_cls] + parts[1:]))
                    counts[new_cls] = counts.get(new_cls, 0) + 1
                else:
                    dropped_lines += 1
        if not new_lines:
            skipped_empty += 1
            continue
        shutil.copy2(img, out_img / img.name)
        (out_lbl / (img.stem + ".txt")).write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        kept += 1
    stats[split] = {"kept_images": kept, "skipped_no_box_or_bottle": skipped_empty,
                    "dropped_barcode_or_slot_lines": dropped_lines, "class_instances": counts}

print(stats)
print("output:", DST)
