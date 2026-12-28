#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a visual review board for uncertain images flagged by audit.py.

The board overlays existing YOLO boxes and labels so a human can decide:
  - box/bottle confusion, unlabeled medicine objects,
  - plain carton mislabeled as medicine box, plain bottle as medicine bottle.
This script NEVER changes labels or deletes images. It only visualizes.

Usage:
  python pipeline/make_review_board.py
Output: pipeline/review/review_board_*.jpg (contact sheets with index labels)
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

PIPELINE = Path(__file__).resolve().parent
META = PIPELINE / "metadata"
REVIEW = PIPELINE / "review"
REVIEW.mkdir(exist_ok=True)

# class id -> name, will be refined once real dataset classes are known
DEFAULT_NAMES = {0: "box", 1: "bottle"}
COLORS = [(0, 200, 255), (255, 180, 0), (0, 255, 120), (255, 80, 200), (200, 200, 200)]


def draw_one(img_path: Path, names: dict):
    im = cv2.imread(str(img_path))
    if im is None:
        return None
    h, w = im.shape[:2]
    lbl = next((p for p in img_path.parents[0].rglob(img_path.stem + ".txt")), None)
    if lbl is None:
        # search dataset dir broadly
        for c in img_path.parents:
            cand = c / "labels" / (img_path.stem + ".txt")
            if cand.exists():
                lbl = cand; break
    if lbl and lbl.exists():
        for line in lbl.read_text(encoding="utf-8", errors="replace").splitlines():
            p = line.strip().split()
            if len(p) != 5:
                continue
            try:
                cls = int(p[0]); xc, yc, bw, bh = map(float, p[1:])
            except ValueError:
                continue
            x1, y1 = int((xc - bw/2) * w), int((yc - bh/2) * h)
            x2, y2 = int((xc + bw/2) * w), int((yc + bh/2) * h)
            color = COLORS[cls % len(COLORS)]
            cv2.rectangle(im, (x1, y1), (x2, y2), color, 2)
            cv2.putText(im, str(names.get(cls, cls)), (x1, max(16, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return im


def make_board(items, out_path: Path, names: dict, cols=4, cell=(320, 240)):
    thumbs = []
    for idx, (img_path, note) in enumerate(items):
        im = draw_one(img_path, names)
        if im is None:
            continue
        im = cv2.resize(im, cell)
        cv2.rectangle(im, (0, 0), (cell[0], 26), (0, 0, 0), -1)
        cv2.putText(im, f"#{idx} {note}", (4, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        thumbs.append((idx, im))
    if not thumbs:
        return False
    rows = (len(thumbs) + cols - 1) // cols
    board = np.full((rows * cell[1], cols * cell[0], 3), 30, dtype=np.uint8)
    for k, (idx, im) in enumerate(thumbs):
        r, c = divmod(k, cols)
        board[r*cell[1]:(r+1)*cell[1], c*cell[0]:(c+1)*cell[0]] = im
    cv2.imwrite(str(out_path), board)
    return True


def main():
    audit = META / "audit_report.json"
    if not audit.exists():
        print("[WARN] run audit.py first")
        return 1
    data = json.loads(audit.read_text(encoding="utf-8"))

    # gather review candidates: empty labels + near-duplicates + no-label images
    items = []
    for ds in data.get("datasets", []):
        for f in ds.get("empty_labels", []):
            items.append((Path(f), "EMPTY"))
        for f in ds.get("corrupted_images", []):
            items.append((Path(f), "CORRUPT"))
        for p in ds.get("near_duplicate_pairs", [])[:50]:
            items.append((Path(p["a"]), f"NEAR_DUP d={p['hamming']}"))
        for rf in ds.get("review_flags", [])[:50]:
            items.append((Path(rf["image"]), rf["type"]))

    # dedupe by path
    seen = set(); uniq = []
    for p, note in items:
        if str(p) in seen or not p.exists():
            continue
        seen.add(str(p)); uniq.append((p, note))

    if not uniq:
        print("[INFO] no review candidates flagged")
        return 0

    # chunk into boards of 32
    names = DEFAULT_NAMES
    for ci in range(0, len(uniq), 32):
        chunk = uniq[ci:ci+32]
        out = REVIEW / f"review_board_{ci//32+1:02d}.jpg"
        ok = make_board(chunk, out, names)
        print(f"[board] {out} ({len(chunk)} images) ok={ok}")

    idx = REVIEW / "review_index.json"
    idx.write_text(json.dumps(
        [{"index": i, "path": str(p), "flag": n} for i, (p, n) in enumerate(uniq)],
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[index] {idx}")
    return 0


if __name__ == "__main__":
    main()
