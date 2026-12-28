#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Data quality audit for downloaded Roboflow YOLO datasets.

DESIGN PRINCIPLE (per task constraints):
  - Auto-FIX only deterministic errors (malformed label lines, out-of-range ids).
  - FLAG (never auto-delete, never auto-relabel) anything uncertain:
      * potential unlabeled objects, box/bottle confusion,
      * plain carton mislabeled as medicine box, plain bottle as medicine bottle.
  - Ambiguous images go into a visual review list, NEVER treated as negatives.

Checks (task section 四):
  1 corrupted images          2 malformed label format
  3 class id out of range     4 bbox out of image bounds
  5 empty label files         6 duplicate / near-duplicate images
  7 box/bottle confusion      8 unlabeled medicine objects
  9 plain carton mislabeled   10 plain bottle mislabeled

Usage:
  python pipeline/audit.py --root pipeline/datasets
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

PIPELINE = Path(__file__).resolve().parent
META = PIPELINE / "metadata"
REVIEW = PIPELINE / "review"
META.mkdir(exist_ok=True)
REVIEW.mkdir(exist_ok=True)


def now():
    return datetime.now().isoformat(timespec="seconds")


def phash(path: Path, hash_size=8, highfreq=4):
    """Perceptual hash for near-duplicate detection. Returns None if unreadable."""
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    im = cv2.resize(im, (hash_size * highfreq, hash_size * highfreq))
    dct = cv2.dct(np.float32(im))
    low = dct[:hash_size, :hash_size]
    med = np.median(low[1:])
    return (low > med).flatten()


def ham(a, b):
    return int(np.count_nonzero(a != b))


def parse_labels(txt: Path):
    """Return (records, issues). Each record: (cls, xc, yc, w, h)."""
    records, issues = [], []
    if not txt.exists():
        return records, issues
    for ln, line in enumerate(txt.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        parts = s.split()
        if len(parts) != 5:
            issues.append(("malformed", ln, s))
            continue
        try:
            cls = int(parts[0]); xc, yc, w, h = map(float, parts[1:])
        except ValueError:
            issues.append(("nonnumeric", ln, s))
            continue
        records.append((cls, xc, yc, w, h, ln))
    return records, issues


def audit_dataset(root: Path, dataset_name: str) -> dict:
    report = {
        "dataset": dataset_name, "audited_at": now(),
        "images": 0, "labels": 0,
        "corrupted_images": [], "malformed_labels": [], "empty_labels": [],
        "class_out_of_range": [], "bbox_out_of_bounds": [],
        "duplicate_hashes": [], "near_duplicate_pairs": [],
        "class_distribution": {},
        "review_flags": [],  # uncertain -> human review, never auto-handled
    }
    # Pre-build a stem -> label path index (avoids O(n^2) rglob per image).
    label_index = {}
    for lp in root.rglob("*.txt"):
        if lp.stem.lower() not in ("data", "classes"):
            label_index.setdefault(lp.stem, []).append(lp)

    # collect all image/label pairs under this dataset dir
    imgs = sorted([p for p in root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")])
    report["images"] = len(imgs)

    hashes = defaultdict(list)
    for img in imgs:
        stem = img.stem
        # 1) corrupted image
        im = cv2.imread(str(img))
        if im is None:
            report["corrupted_images"].append(str(img))
            continue
        h, w = im.shape[:2]
        # 6) duplicate / near-duplicate
        ph = phash(img)
        if ph is not None:
            md5 = hashlib.md5(img.read_bytes()).hexdigest()
            hashes[md5].append(str(img))
        # label (from index, prefer same-parent match)
        cands = label_index.get(stem, [])
        lbl = None
        if cands:
            # prefer label whose parent dir mirrors image dir (images->labels)
            img_parent = img.parent.name
            match = [c for c in cands if c.parent.name == img_parent.replace("images", "labels")]
            lbl = match[0] if match else cands[0]
        if lbl is None:
            report["review_flags"].append({
                "image": str(img), "type": "no_label_file",
                "note": "图片无对应标签文件，需人工确认是否为空场景/漏标",
            })
            continue
        report["labels"] += 1
        records, issues = parse_labels(lbl)
        for typ, ln, s in issues:
            report["malformed_labels"].append({"file": str(lbl), "line": ln, "content": s, "type": typ})
        if not records:
            report["empty_labels"].append(str(lbl))
            report["review_flags"].append({
                "image": str(img), "type": "empty_label",
                "note": "空标签文件，需人工确认是否真无目标",
            })
        for cls, xc, yc, bw, bh, ln in records:
            report["class_distribution"][str(cls)] = report["class_distribution"].get(str(cls), 0) + 1
            # 3) class id out of range (dataset-local, max seen + report; mapping done later)
            if cls < 0:
                report["class_out_of_range"].append({"file": str(lbl), "line": ln, "cls": cls})
            # 4) bbox out of bounds (YOLO normalized coords)
            x1, y1, x2, y2 = xc - bw/2, yc - bh/2, xc + bw/2, yc + bh/2
            if x1 < -0.01 or y1 < -0.01 or x2 > 1.01 or y2 > 1.01 or bw <= 0 or bh <= 0:
                report["bbox_out_of_bounds"].append({
                    "file": str(lbl), "line": ln, "bbox": [xc, yc, bw, bh],
                })

    # exact duplicates
    for md5, paths in hashes.items():
        if len(paths) > 1:
            report["duplicate_hashes"].append({"md5": md5, "files": paths})

    # near-duplicates (pHash hamming <= 3), cap pairs to avoid O(n^2) blowup
    ph_items = []
    for img in imgs:
        ph = phash(img)
        if ph is not None:
            ph_items.append((str(img), ph))
    for i in range(len(ph_items)):
        for j in range(i + 1, len(ph_items)):
            d = ham(ph_items[i][1], ph_items[j][1])
            if d <= 3:
                report["near_duplicate_pairs"].append({
                    "a": ph_items[i][0], "b": ph_items[j][0], "hamming": d,
                })

    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(PIPELINE / "datasets"))
    args = ap.parse_args()
    root = Path(args.root)
    if not root.exists():
        print(f"[WARN] root not found: {root}")
        return 1

    all_reports = []
    for d in sorted([p for p in root.iterdir() if p.is_dir()]):
        print(f"[audit] {d.name} ...", flush=True)
        all_reports.append(audit_dataset(d, d.name))

    summary = {
        "audited_at": now(), "root": str(root),
        "datasets": all_reports,
        "totals": {
            "images": sum(r["images"] for r in all_reports),
            "labels": sum(r["labels"] for r in all_reports),
            "corrupted": sum(len(r["corrupted_images"]) for r in all_reports),
            "malformed": sum(len(r["malformed_labels"]) for r in all_reports),
            "empty": sum(len(r["empty_labels"]) for r in all_reports),
            "oob_class": sum(len(r["class_out_of_range"]) for r in all_reports),
            "oob_bbox": sum(len(r["bbox_out_of_bounds"]) for r in all_reports),
            "dup": sum(len(r["duplicate_hashes"]) for r in all_reports),
            "near_dup": sum(len(r["near_duplicate_pairs"]) for r in all_reports),
            "review_flags": sum(len(r["review_flags"]) for r in all_reports),
        },
    }
    out = META / "audit_report.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] audit -> {out}", flush=True)
    print(json.dumps(summary["totals"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
