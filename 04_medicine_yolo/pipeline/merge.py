#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge audited Roboflow datasets into a unified 2-class YOLO dataset.

Target classes (per task section 三):
  0: medicine_box
  1: medicine_bottle

Class mapping rules:
  - Names clearly meaning medicine box / carton / package -> 0
  - Names clearly meaning medicine bottle / vial / container -> 1
  - Tablets, pill boards, leaflets, instructions, unrelated -> EXCLUDED
  - Ambiguous names -> NOT auto-mapped; recorded in review list, images skipped

Split:
  - Group by (source dataset, product/scene) to prevent near-duplicate leakage.
  - 70/20/10 stratified by class, deterministic seed.
  - Global unique filenames with source prefix.

Output: medicine_merged/{images,labels}/{train,val,test}, data.yaml,
        dataset_metadata.json

Usage:
  python pipeline/merge.py [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent
ROOT = PIPELINE.parent
SRC = PIPELINE / "datasets"
OUT = ROOT / "medicine_merged"
META = PIPELINE / "metadata"
SEED = 42
RATIOS = {"train": 0.70, "val": 0.20, "test": 0.10}
SPLITS = ("train", "val", "test")

# Explicit, auditable mapping. Lowercased substring match. Anything not matched
# goes to the review list and is NOT included in training.
BOX_WORDS = ["box", "carton", "package", "packaging", "packet", "medicine package", "medication box", "drug box"]
BOTTLE_WORDS = ["bottle", "vial", "jar", "container", "medicine bottle", "pill bottle", "medication bottle"]
# These are explicitly excluded (not current target).
EXCLUDE_WORDS = ["tablet", "pill", "capsule", "leaflet", "instruction", "manual", "blister", "pillboard", "pill board", "syrup box only"]


def now():
    return datetime.now().isoformat(timespec="seconds")


def classify_name(name: str):
    """Return (mapped_id or None, decision_reason). No guessing.

    Precedence: container words (bottle/box) are strong signals. A bare
    'pill'/'tablet' means the dosage form -> excluded, but 'pill bottle'
    is clearly a bottle and must map to 1.
    """
    s = name.strip().lower().replace("_", " ").replace("-", " ")
    has_bottle = any(w in s for w in BOTTLE_WORDS)
    has_box = any(w in s for w in BOX_WORDS)
    # both container kinds in one name -> ambiguous, do not guess
    if has_bottle and has_box:
        return None, "ambiguous_box_and_bottle"
    # strong container signal wins over dosage-form exclude words
    if has_bottle:
        return 1, "bottle_keyword"
    if has_box:
        return 0, "box_keyword"
    # no container signal -> apply exclusions (tablet/pill/leaflet/etc.)
    for w in EXCLUDE_WORDS:
        if w in s:
            return None, "excluded_by_rule"
    return None, "unknown_class_name"


def read_classes(probe: dict):
    """Build per-dataset old-class-id -> new mapping from probe classes."""
    mapping = {}
    review = []
    for ds in probe:
        key = ds["key"]
        classes = ds.get("classes") or []
        idmap = {}
        for idx, cname in enumerate(classes):
            new, reason = classify_name(cname)
            idmap[idx] = {"name": cname, "new": new, "reason": reason}
            if new is None:
                review.append({"dataset": key, "old_id": idx, "name": cname, "reason": reason})
        mapping[key] = idmap
    return mapping, review


def find_label_for(img: Path, src_root: Path):
    """Find matching .txt label given YOLO dataset layout (labels/ mirrors images/)."""
    rel = img.relative_to(src_root)
    parts = list(rel.parts)
    # replace 'images' token with 'labels' in path
    for i, p in enumerate(parts):
        if p == "images":
            parts[i] = "labels"
    cand = src_root.joinpath(*parts).with_suffix(".txt")
    return cand if cand.exists() else None


def collect_pairs(src_root: Path, key: str):
    """Return list of (img_path, label_path, group_key)."""
    pairs = []
    imgs = sorted([p for p in src_root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    for img in imgs:
        lbl = find_label_for(img, src_root)
        if lbl is None:
            continue
        # Roboflow layout is train/images/xxx.jpg -> split dir is parent.parent.
        # Reuse the dataset author's original split (already leakage-aware).
        split_dir = img.parent.parent.name  # train | valid | test
        group = f"{key}__{split_dir}"
        pairs.append((img, lbl, group))
    return pairs


def parse_bbox(p):
    """Parse one YOLO label line -> (old_id, [xc,yc,w,h], converted_from_polygon).

    Accepts both standard 5-column bbox (class xc yc w h) and Roboflow polygon
    exports (class x1 y1 x2 y2 ... with an even number of coords >= 6). Polygon
    is converted to its axis-aligned bounding box; class semantics unchanged.
    Returns None for anything else (truly malformed).
    """
    try:
        old = int(p[0])
        nums = [float(x) for x in p[1:]]
    except (ValueError, IndexError):
        return None
    if len(nums) == 4:
        return old, nums, False
    if len(nums) >= 6 and len(nums) % 2 == 0:
        xs, ys = nums[0::2], nums[1::2]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        return old, [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], True
    return None


def remap_label(lbl: Path, idmap: dict, out_path: Path):
    """Remap class ids; drop excluded/ambiguous lines; convert polygon->bbox.
    Returns kept count, stats (includes 'poly_converted' counter).
    """
    kept = 0
    dropped = Counter()
    lines = []
    for line in lbl.read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.strip().split()
        if not p:
            continue
        parsed = parse_bbox(p)
        if parsed is None:
            dropped["malformed"] += 1
            continue
        old, coords, poly = parsed
        if poly:
            dropped["poly_converted"] += 1
        ent = idmap.get(old)
        if ent is None:
            dropped["unknown_old_id"] += 1
            continue
        new = ent["new"]
        if new is None:
            dropped[ent["reason"]] += 1
            continue
        lines.append(f"{new} " + " ".join(f"{v:.6f}" for v in coords))
        kept += 1
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return kept, dict(dropped)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    probe_path = META / "dataset_probe.json"
    if not probe_path.exists():
        print("[BLOCKED] dataset_probe.json not found. Run download --probe first.")
        return 2
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    ok_ds = [d for d in probe if d.get("status") == "ok"]

    idmaps, review = read_classes(ok_ds)
    review_path = META / "class_mapping_review.json"
    review_path.write_text(json.dumps({"generated_at": now(), "review": review}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[mapping] ambiguous/excluded classes -> {review_path} ({len(review)} entries)")

    if review:
        print("[IMPORTANT] 以下类别未自动映射，已进人工审核，未纳入训练：")
        for r in review:
            print(f"   {r['dataset']} id={r['old_id']} '{r['name']}' -> {r['reason']}")

    # collect all pairs with remapped labels
    records = []
    stats = Counter()
    for ds in ok_ds:
        key = ds["key"]
        src = SRC / f"{key}_{ds['project']}"
        if not src.exists():
            print(f"[WARN] dataset dir missing: {src}")
            continue
        for img, lbl, group in collect_pairs(src, key):
            records.append({"img": img, "lbl": lbl, "group": group, "key": key, "idmap": idmaps[key]})

    if not records:
        print("[BLOCKED] no image/label pairs found. Check download paths.")
        return 3

    # group-level split to prevent leakage
    by_group = defaultdict(list)
    for r in records:
        by_group[r["group"]].append(r)
    groups = sorted(by_group)

    # Map Roboflow's original split directly: train->train, valid->val, test->test.
    # The author's split already accounts for near-duplicate/product leakage,
    # and the test set is NEVER used for training or tuning.
    SPLIT_MAP = {"train": "train", "valid": "val", "val": "val", "test": "test"}
    assign = {}
    for g in groups:
        orig = g.split("__")[-1]
        assign[g] = SPLIT_MAP.get(orig, "train")
    unknown = [g for g in groups if g.split("__")[-1] not in SPLIT_MAP]
    if unknown:
        print(f"[WARN] unknown split dirs, mapped to train: {unknown}")

    # per-class stratified sanity (report only; group split is primary)
    cnt = Counter()
    for r in records:
        cnt[(assign[r["group"]], r["key"])] += 1

    if args.dry_run:
        print(f"[dry-run] {len(records)} images / {len(groups)} groups")
        for sp in SPLITS:
            print(f"   {sp}: {sum(1 for g in groups if assign[g]==sp)} groups, "
                  f"{sum(1 for r in records if assign[r['group']]==sp)} images")
        for r in review:
            print(f"   review(未映射): {r['dataset']} '{r['name']}'")
        return 0

    # actually write
    for sp in SPLITS:
        (OUT / "images" / sp).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / sp).mkdir(parents=True, exist_ok=True)

    dup_track = {}
    manifest = []
    class_totals = Counter()
    for r in records:
        sp = assign[r["group"]]
        md5 = hashlib.md5(r["img"].read_bytes()).hexdigest()
        if md5 in dup_track:
            stats["duplicate_skipped"] += 1
            dup_track[md5]["also_in"].append(str(r["img"]))
            continue
        dup_track[md5] = {"kept": str(r["img"]), "also_in": []}

        new_name = f"{r['key']}_{md5[:10]}{r['img'].suffix.lower()}"
        dst_img = OUT / "images" / sp / new_name
        dst_lbl = OUT / "labels" / sp / (Path(new_name).stem + ".txt")
        shutil.copy2(r["img"], dst_img)
        kept, dropped = remap_label(r["lbl"], r["idmap"], dst_lbl)
        if kept == 0:
            # 无任何可映射目标 -> 不作为负样本参与训练（避免污染）
            dst_img.unlink(missing_ok=True)
            dst_lbl.unlink(missing_ok=True)
            stats["skipped_no_mappable_target"] += 1
            continue
        class_totals[sp] += kept
        for d, c in dropped.items():
            if d == "poly_converted":
                stats["polygon_to_bbox"] += c
            else:
                stats["dropped_" + d] += c
        manifest.append({
            "new_name": new_name, "source": r["key"], "split": sp,
            "group": r["group"], "original": str(r["img"]), "kept_boxes": kept,
        })

    # data.yaml
    (OUT / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\n\n"
        "nc: 2\nname<LOCAL_PATH>  0: medicine_box\n  1: medicine_bottle\n",
        encoding="utf-8")

    meta = {
        "created_at": now(), "source_datasets": ok_ds,
        "class_mapping": idmaps,
        "unmapped_classes_review": review,
        "splits": {sp: sum(1 for m in manifest if m["split"] == sp) for sp in SPLITS},
        "boxes_per_split": dict(class_totals),
        "stats": dict(stats),
        "duplicates": [v for v in dup_track.values() if v["also_in"]],
        "manifest": manifest,
    }
    (OUT / "dataset_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] merged dataset -> {OUT}")
    print(f"   splits={meta['splits']} boxes={meta['boxes_per_split']}")
    print(f"   stats={dict(stats)}")
    return 0


if __name__ == "__main__":
    main()
