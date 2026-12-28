# -*- coding: utf-8 -*-
"""Export YOLO-Seg (polygon) and YOLO-Pose (gripper keypoints) datasets from the
cleaned v2 simulation batch, using GT segmentation IDs and gripper keypoints."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

V1 = Path(r"<PROJECT_ROOT>/03_matrix_pharmacy\datasets\yolo_4class_batch_2000")
V2 = Path(r"<PROJECT_ROOT>/03_matrix_pharmacy\datasets\yolo_4class_batch_2000_v2")
SEG_OUT = Path(r"<PROJECT_ROOT>/03_matrix_pharmacy\datasets\seg_4class_v2")
POSE_OUT = Path(r"<PROJECT_ROOT>/03_matrix_pharmacy\datasets\pose_gripper_v2")

KPT_NAMES = ["base", "r_knuckle", "r_inner_knuckle", "r_finger", "r_tip",
             "l_knuckle", "l_inner_knuckle", "l_finger", "l_tip", "tcp"]
SEG_CLASSES = {0: "medicine_bottle", 1: "medicine_box", 2: "medicine_cabinet"}

def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0

def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)

def main():
    for root in (SEG_OUT, POSE_OUT):
        if root.exists():
            shutil.rmtree(root)
        for sub in ("images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test"):
            (root / sub).mkdir(parents=True, exist_ok=True)

    stats = {"seg_images": 0, "seg_polygons": {}, "pose_images": 0, "pose_instances": 0, "samples": {}}
    for split in ("train", "val", "test"):
        img_dir = V2 / "images" / split
        lbl_dir = V2 / "labels" / split
        for img_path in sorted(img_dir.glob("*.jpg")):
            sid = img_path.stem
            ann_path = V1 / "annotations" / (sid + ".json")
            seg_path = V1 / "gt_seg" / (sid + "_ids.png")
            if not ann_path.is_file() or not seg_path.is_file():
                continue
            ann = json.load(open(ann_path, encoding="utf-8"))
            W = int(ann.get("camera_intrinsics", {}).get("width", 640))
            H = int(ann.get("camera_intrinsics", {}).get("height", 480))
            seg = cv2.imdecode(np.fromfile(str(seg_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if seg is not None and seg.ndim == 3:
                seg = seg[..., 0]
            lines = [l.split() for l in (lbl_dir / (sid + ".txt")).read_text(encoding="utf-8").splitlines() if l.strip()]
            # ---------- seg labels ----------
            seg_lines = []
            for parts in lines:
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                if cid == 3:
                    continue
                cx, cy, bw, bh = map(float, parts[1:])
                box = [(cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H]
                best, best_iou = None, 0.0
                for it in ann.get("instances", []):
                    if int(it["class_id"]) != cid:
                        continue
                    v = iou(box, it["bbox_xyxy"])
                    if v > best_iou:
                        best, best_iou = it, v
                if best is None or best_iou < 0.5 or best.get("geom_id") is None or seg is None:
                    continue
                geom_id = int(best["geom_id"])
                m = (seg == (geom_id + 1)).astype(np.uint8)
                if m.sum() < 30:
                    continue
                cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in cnts:
                    if cv2.contourArea(cnt) < 25:
                        continue
                    peri = cv2.arcLength(cnt, True)
                    eps = max(1.0, 0.0015 * peri)
                    poly = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
                    if len(poly) < 3:
                        continue
                    coords = []
                    for x, y in poly:
                        coords.extend([max(0.0, min(1.0, x / W)), max(0.0, min(1.0, y / H))])
                    seg_lines.append("%d " % cid + " ".join("%.5f" % v for v in coords))
                    stats["seg_polygons"][SEG_CLASSES[cid]] = stats["seg_polygons"].get(SEG_CLASSES[cid], 0) + 1
            if seg_lines:
                link_or_copy(img_path, SEG_OUT / "images" / split / img_path.name)
                (SEG_OUT / "labels" / split / (sid + ".txt")).write_text("\n".join(seg_lines) + "\n", encoding="utf-8")
                stats["seg_images"] += 1
            # ---------- pose labels (gripper only) ----------
            pose_lines = []
            g_anns = [it for it in ann.get("instances", []) if int(it["class_id"]) == 3]
            for parts in lines:
                if len(parts) != 5 or int(parts[0]) != 3:
                    continue
                cx, cy, bw, bh = map(float, parts[1:])
                box = [(cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H]
                best = None
                best_iou = 0.0
                for it in g_anns:
                    v = iou(box, it["bbox_xyxy"])
                    if v > best_iou:
                        best, best_iou = it, v
                if best is None or best_iou < 0.5:
                    continue
                x1, y1, x2, y2 = [max(0.0, min(1.0, box[0] / W)), max(0.0, min(1.0, box[1] / H)),
                                   max(0.0, min(1.0, box[2] / W)), max(0.0, min(1.0, box[3] / H))]
                kp = {k["name"]: k for k in best.get("keypoints", [])}
                kpt_vals = []
                for name in KPT_NAMES:
                    n = kp.get(name)
                    if n is None:
                        kpt_vals.extend([0.0, 0.0, 0])
                        continue
                    u, v = n.get("uv", [0.0, 0.0])
                    vis = bool(n.get("visible")) and bool(n.get("in_frame")) and 0 <= u < W and 0 <= v < H
                    if vis:
                        kpt_vals.extend([max(0.0, min(1.0, u / W)), max(0.0, min(1.0, v / H)), 2])
                    else:
                        kpt_vals.extend([0.0, 0.0, 0])
                pose_lines.append("0 %.6f %.6f %.6f %.6f " % ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
                                  + " ".join("%.5f %.5f %d" % (kpt_vals[i], kpt_vals[i + 1], int(kpt_vals[i + 2])) for i in range(0, len(kpt_vals), 3)))
            if pose_lines:
                link_or_copy(img_path, POSE_OUT / "images" / split / img_path.name)
                (POSE_OUT / "labels" / split / (sid + ".txt")).write_text("\n".join(pose_lines) + "\n", encoding="utf-8")
                stats["pose_images"] += 1
                stats["pose_instances"] += len(pose_lines)

    (SEG_OUT / "data.yaml").write_text(f"""path: {SEG_OUT.as_posix()}
train: images/train
val: images/val
test: images/test
nc: 3
names:
  0: medicine_bottle
  1: medicine_box
  2: medicine_cabinet
""", encoding="utf-8")
    (POSE_OUT / "data.yaml").write_text(f"""path: {POSE_OUT.as_posix()}
train: images/train
val: images/val
test: images/test
nc: 1
names:
  0: robot_gripper
kpt_shape: [10, 3]
flip_idx: [0, 5, 6, 7, 8, 1, 2, 3, 4, 9]
""", encoding="utf-8")
    stats["seg_splits"] = {sp: len(list((SEG_OUT / "images" / sp).glob("*.jpg"))) for sp in ("train", "val", "test")}
    stats["pose_splits"] = {sp: len(list((POSE_OUT / "images" / sp).glob("*.jpg"))) for sp in ("train", "val", "test")}
    print(json.dumps(stats, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
