# -*- coding: utf-8 -*-
"""Remap the full old real-photo dataset (medicine_merged_v2, 7355 images) to the new 4-class layout."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(r"<PROJECT_ROOT>/04_medicine_yolo")
SRC = ROOT / "medicine_merged_v2"
DST = ROOT / "datasets" / "real_full_newclass"
REMAP = {"0": "1", "1": "0"}  # old 0 box -> new 1, old 1 bottle -> new 0

if DST.exists():
    shutil.rmtree(DST)

summary = {}
for split in ("train", "val", "test"):
    out_img = DST / "images" / split
    out_lbl = DST / "labels" / split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)
    kept = 0
    skipped = 0
    counts: dict[str, int] = {}
    dropped = 0
    for img in sorted((SRC / "images" / split).glob("*")):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        lbl = SRC / "labels" / split / (img.stem + ".txt")
        new_lines = []
        if lbl.is_file():
            for line in lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                old = parts[0]
                if old in REMAP:
                    new = REMAP[old]
                    new_lines.append(" ".join([new] + parts[1:]))
                    counts[new] = counts.get(new, 0) + 1
                else:
                    dropped += 1
        if not new_lines:
            skipped += 1
            continue
        dst_img = out_img / img.name
        try:
            os.link(img, dst_img)
        except OSError:
            shutil.copy2(img, dst_img)
        (out_lbl / (img.stem + ".txt")).write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        kept += 1
    summary[split] = {"kept": kept, "skipped_empty": skipped, "dropped_other": dropped, "classes": counts}

print(summary)
print("output:", DST)
