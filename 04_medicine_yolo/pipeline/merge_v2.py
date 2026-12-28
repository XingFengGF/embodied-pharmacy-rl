#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build medicine_merged_v2 = A (medicine box) + F/G (real medicine bottles).

Why v2:
  - The old merged set (v1) got its 162 "bottle" boxes from dataset D, whose
    images actually show white square boxes / chargers, not medicine bottles.
    D is dropped completely.
  - F (radhikaramireddy96-gmail-com/medicine-bottle-ah3u2) and
    G (s-workspace-gfchf/medicine-bottle-ldasr) are verified real medicine
    bottles (white/orange pill bottles, amber glass bottles). They are added
    as class 1 (medicine_bottle) with the Roboflow original splits.

Mapping:
  F / G original classes -> single class 'medicine_bottle' -> new id 1
  (source labels may be bbox or polygon; polygon -> axis-aligned bbox).

Output: medicine_merged_v2/{images,labels}/{train,val,test}, data.yaml
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "pipeline"
SRC_V1 = ROOT / "medicine_merged"
OUT = ROOT / "medicine_merged_v2"
SPLITS = ("train", "val", "test")

# New bottle datasets: key -> (dataset dir under pipeline/datasets, split map)
NEW_BOTTLE = {
    "F": PIPELINE / "datasets" / "F_medicine-bottle-ah3u2",
    "G": PIPELINE / "datasets" / "G_medicine-bottle-ldasr",
}
SPLIT_MAP = {"train": "train", "valid": "val", "test": "test"}


def parse_line(line: str):
    """Return list of [xc, yc, w, h] for one YOLO label line, or None.

    Accepts bbox (class + 4) and polygon (class + even >= 6 coords).
    """
    p = line.strip().split()
    if len(p) < 2:
        return None
    nums = [float(x) for x in p[1:]]
    if len(nums) == 4:
        return nums
    if len(nums) >= 6 and len(nums) % 2 == 0:
        xs, ys = nums[0::2], nums[1::2]
        return [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
                max(xs) - min(xs), max(ys) - min(ys)]
    return None


def add_bottle_dataset(key: str, src: Path, stats: Counter):
    added_imgs = 0
    added_boxes = 0
    for src_split, out_split in SPLIT_MAP.items():
        img_dir = src / src_split / "images"
        lbl_dir = src / src_split / "labels"
        if not img_dir.is_dir():
            print(f"[WARN] missing {img_dir}")
            continue
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                continue
            lbl = lbl_dir / (img.stem + ".txt")
            if not lbl.is_file():
                continue
            out_lines = []
            for line in lbl.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                bb = parse_line(line)
                if bb is None:
                    stats["malformed_skipped"] += 1
                    continue
                out_lines.append("1 " + " ".join(f"{v:.6f}" for v in bb))
            if not out_lines:
                stats["empty_label_skipped"] += 1
                continue
            md5 = hashlib.md5(img.read_bytes()).hexdigest()[:10]
            new_name = f"{key}_{md5}{img.suffix.lower()}"
            dst_img = OUT / "images" / out_split / new_name
            dst_lbl = OUT / "labels" / out_split / (Path(new_name).stem + ".txt")
            # avoid duplicate md5 collisions inside same split
            if dst_img.exists():
                dst_img = OUT / "images" / out_split / f"{key}_{md5}_{added_imgs}{img.suffix.lower()}"
                dst_lbl = OUT / "labels" / out_split / (dst_img.stem + ".txt")
            shutil.copy2(img, dst_img)
            dst_lbl.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            stats[f"{key}_boxes"] += len(out_lines)
            added_imgs += 1
            added_boxes += len(out_lines)
    print(f"[{key}] added {added_imgs} images / {added_boxes} bottle boxes")
    stats[f"{key}_images"] = added_imgs


def main():
    if not SRC_V1.is_dir():
        print("[BLOCKED] medicine_merged missing")
        return 2
    if OUT.exists():
        print(f"[INFO] removing old {OUT}")
        shutil.rmtree(OUT)
    for sp in SPLITS:
        (OUT / "images" / sp).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / sp).mkdir(parents=True, exist_ok=True)

    stats = Counter()
    # 1) copy A-only files from v1 (skip D_ = fake bottles)
    for sp in SPLITS:
        for img in sorted((SRC_V1 / "images" / sp).iterdir()):
            if not img.is_file():
                continue
            if img.name.startswith("D_"):
                stats["dropped_D_images"] += 1
                continue
            lbl = SRC_V1 / "labels" / sp / (img.stem + ".txt")
            if not lbl.is_file():
                stats["missing_label"] += 1
                continue
            shutil.copy2(img, OUT / "images" / sp / img.name)
            shutil.copy2(lbl, OUT / "labels" / sp / lbl.name)
            stats[f"copied_{sp}"] += 1
    print(f"[A] copied from v1: { {sp: stats[f'copied_{sp}'] for sp in SPLITS} }, dropped D images={stats['dropped_D_images']}")

    # 2) add F, G real bottles
    for key, src in NEW_BOTTLE.items():
        if not src.is_dir():
            print(f"[BLOCKED] dataset dir missing: {src}")
            return 3
        add_bottle_dataset(key, src, stats)

    # 3) recount per split
    counts = {}
    for sp in SPLITS:
        c = Counter()
        for lbl in (OUT / "labels" / sp).glob("*.txt"):
            for line in lbl.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip():
                    c[line.split()[0]] += 1
        counts[sp] = dict(c)
        print(f"[count] {sp}: {dict(c)} images={len(list((OUT / 'images' / sp).iterdir()))}")

    # 4) data.yaml (absolute path to avoid ultralytics resolving against cwd)
    txt = (
        f"path: {OUT.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "nc: 2\n"
        "name<LOCAL_PATH>"
        "  0: medicine_box\n"
        "  1: medicine_bottle\n"
    )
    (OUT / "data.yaml").write_text(txt, encoding="utf-8")
    print(f"[DONE] {OUT}")
    print("data.yam<LOCAL_PATH>" + txt)

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "sources": {
            "A": "medicine_merged v1 (A_ medicine box only, D_ dropped)",
            "F": "radhikaramireddy96-gmail-com/medicine-bottle-ah3u2 v4",
            "G": "s-workspace-gfchf/medicine-bottle-ldasr v1",
        },
        "box_counts": counts,
        "stats": dict(stats),
    }
    (OUT / "dataset_metadata_v2.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
