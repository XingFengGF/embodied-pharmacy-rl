#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert Roboflow polygon annotations to standard YOLO bbox format.

Roboflow's "yolov11" export sometimes keeps polygons:
    class x1 y1 x2 y2 x3 y3 ...   (even count of coords > 4)
Standard YOLO detection needs:
    class xc yc w h               (exactly 4 coords)

Conversion: take the axis-aligned bounding box of the polygon (min/max of
x and y), then write center/size. Class id is preserved. This is a lossless
enclosure for detection purposes.

The script records every converted file and never modifies originals in place
unless --apply is given; it writes to a parallel *_bbox directory.

Usage:
  python pipeline/poly_to_bbox.py --src pipeline/datasets/D_medicine-bottle-bdfhz
                                  --dst pipeline/datasets/D_medicine-bottle-bdfhz_bbox
  python pipeline/poly_to_bbox.py --all   # convert all A/B/D
"""
from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent
META = PIPELINE / "metadata"


def convert_line(line: str):
    """Return (bbox_line, was_poly) or (None, False) if invalid."""
    p = line.strip().split()
    if len(p) < 5:
        return None, False
    try:
        cls = int(float(p[0]))
        nums = [float(x) for x in p[1:]]
    except ValueError:
        return None, False
    if len(nums) == 4:
        return f"{cls} " + " ".join(f"{x:.6f}" for x in nums), False
    if len(nums) % 2 != 0 or len(nums) < 6:
        return None, False
    xs = nums[0::2]
    ys = nums[1::2]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    xc, yc = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = x2 - x1, y2 - y1
    return f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}", True


def convert_dataset(src: Path, dst: Path):
    stats = {"images": 0, "labels": 0, "bbox": 0, "poly_converted": 0, "invalid": 0}
    if dst.exists():
        shutil.rmtree(dst)
    # copy images + yaml, convert labels
    for item in src.rglob("*"):
        if item.is_dir():
            continue
        rel = item.relative_to(src)
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if item.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".yaml", ".zip"):
            shutil.copy2(item, out)
            if item.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                stats["images"] += 1
        elif item.suffix.lower() == ".txt" and "labels" in item.parts:
            stats["labels"] += 1
            lines = []
            for line in item.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                conv, was_poly = convert_line(line)
                if conv is None:
                    stats["invalid"] += 1
                    continue
                lines.append(conv)
                if was_poly:
                    stats["poly_converted"] += 1
                else:
                    stats["bbox"] += 1
            out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src")
    ap.add_argument("--dst")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    pairs = []
    if args.all:
        for d in sorted((PIPELINE / "datasets").iterdir()):
            if d.is_dir() and not d.name.endswith("_bbox"):
                pairs.append((d, d.parent / (d.name + "_bbox")))
    elif args.src and args.dst:
        pairs.append((Path(args.src), Path(args.dst)))
    else:
        ap.error("provide --src/--dst or --all")

    results = {}
    for src, dst in pairs:
        if not src.exists():
            print(f"[skip] {src} not found")
            continue
        st = convert_dataset(src, dst)
        results[src.name] = st
        print(f"[convert] {src.name} -> {dst.name}: {st}", flush=True)

    META.mkdir(exist_ok=True)
    out = META / "poly_conversion.json"
    out.write_text(__import__("json").dumps(
        {"converted_at": datetime.now().isoformat(timespec="seconds"), "datasets": results},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] {out}")


if __name__ == "__main__":
    main()
