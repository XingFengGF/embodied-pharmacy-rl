# -*- coding: utf-8 -*-
"""Build an improved simulation dataset (v2) from the existing 2000-image batch:
- label audit filtering (drop tiny/sliver/border-noise medicine boxes, de-duplicate cabinet boxes)
- realistic photometric/camera degradation on train split (lighting/color/blur/noise/JPEG/vignette)
- deterministic seed, clean val/test for fair evaluation
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np

SRC = Path(r"<PROJECT_ROOT>/03_matrix_pharmacy\datasets\yolo_4class_batch_2000")
DST = Path(r"<PROJECT_ROOT>/03_matrix_pharmacy\datasets\yolo_4class_batch_2000_v2")
CLASS_NAMES = ["medicine_bottle", "medicine_box", "medicine_cabinet", "robot_gripper"]

# audit thresholds
MIN_PIXELS_MED = 180
MIN_AREA_MED = 0.0012
MIN_ASPECT_MED = 0.20
MAX_ASPECT_MED = 5.0
SMALL_BORDER_AREA = 0.0030

def keep_instance(it: dict, W: int, H: int) -> bool:
    c = int(it["class_id"])
    x1, y1, x2, y2 = [float(v) for v in it["bbox_xyxy"]]
    w, h = x2 - x1, y2 - y1
    if w <= 1 or h <= 1:
        return False
    area = (w * h) / (W * H)
    aspect = w / max(1.0, h)
    px = int(it.get("pixel_count", 0) or 0)
    border = bool(it.get("truncated_at_border")) or x1 <= 1 or y1 <= 1 or x2 >= W - 1 or y2 >= H - 1
    if c in (0, 1):
        if px and px < MIN_PIXELS_MED:
            return False
        if area < MIN_AREA_MED:
            return False
        if aspect < MIN_ASPECT_MED or aspect > MAX_ASPECT_MED:
            return False
        if border and area < SMALL_BORDER_AREA:
            return False
        return True
    if c == 2:
        return area >= 0.02 and px >= 64
    if c == 3:
        return area >= 0.01 and (px == 0 or px >= 20)
    return False

def yolo_line(it: dict, W: int, H: int) -> str:
    x1, y1, x2, y2 = [float(v) for v in it["bbox_xyxy"]]
    x1, x2 = max(0.0, min(W, x1)), max(0.0, min(W, x2))
    y1, y2 = max(0.0, min(H, y1)), max(0.0, min(H, y2))
    return "%d %.6f %.6f %.6f %.6f" % (
        int(it["class_id"]), (x1 + x2) / 2 / W, (y1 + y2) / 2 / H,
        (x2 - x1) / W, (y2 - y1) / H)

def augment(img: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = img.astype(np.float32) / 255.0
    # brightness / contrast / gamma
    bright = float(rng.uniform(0.78, 1.28))
    contrast = float(rng.uniform(0.82, 1.22))
    gamma = float(rng.uniform(0.78, 1.32))
    x = np.clip((x - 0.5) * contrast + 0.5, 0, 1) * bright
    x = np.clip(x, 0, 1) ** gamma
    # white-balance / color temperature shift
    x[..., 2] *= float(rng.uniform(0.88, 1.14))  # R
    x[..., 1] *= float(rng.uniform(0.94, 1.06))
    x[..., 0] *= float(rng.uniform(0.88, 1.14))  # B
    # saturation
    gray = (0.299 * x[..., 2] + 0.587 * x[..., 1] + 0.114 * x[..., 0])[..., None]
    sat = float(rng.uniform(0.72, 1.28))
    x = np.clip(gray + (x - gray) * sat, 0, 1)
    out = np.clip(x * 255.0, 0, 255).astype(np.uint8)
    # blur
    r = rng.random()
    if r < 0.16:  # motion blur
        k = int(rng.integers(5, 10))
        kern = np.zeros((k, k), np.float32)
        if rng.random() < 0.5:
            kern[k // 2, :] = 1.0
        else:
            np.fill_diagonal(kern, 1.0)
        kern /= kern.sum()
        out = cv2.filter2D(out, -1, kern)
    elif r < 0.42:  # gaussian blur
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), float(rng.uniform(0.4, 1.1)))
    # noise
    if rng.random() < 0.65:
        sigma = float(rng.uniform(1.5, 7.0))
        noise = rng.normal(0, sigma, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    # mild vignette
    if rng.random() < 0.30:
        h, w = out.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = w / 2.0, h / 2.0
        rr = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
        v = np.clip(1.0 - float(rng.uniform(0.10, 0.28)) * rr ** 2, 0.55, 1.0)[..., None]
        out = np.clip(out.astype(np.float32) * v, 0, 255).astype(np.uint8)
    # JPEG recompress
    if rng.random() < 0.80:
        q = int(rng.integers(55, 92))
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out

def main():
    if DST.exists():
        shutil.rmtree(DST)
    for sub in ("images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test"):
        (DST / sub).mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader((SRC / "manifest.csv").open(encoding="utf-8-sig")))
    kept_labels = {0: 0, 1: 0, 2: 0, 3: 0}
    dropped = {0: 0, 1: 0, 2: 0, 3: 0}
    kept_images = 0
    empty_after_filter = 0
    samples = []
    for row in rows:
        sid = row["sample_id"]
        split = row["split"]
        ann_path = SRC / "annotations" / (sid + ".json")
        if not ann_path.is_file():
            continue
        ann = json.load(open(ann_path, encoding="utf-8"))
        W = int(ann.get("camera_intrinsics", {}).get("width", 640))
        H = int(ann.get("camera_intrinsics", {}).get("height", 480))
        # de-duplicate heavily overlapping cabinet boxes (keep largest)
        insts = ann.get("instances", [])
        med_ok = []
        cab = []
        other = []
        for it in insts:
            c = int(it["class_id"])
            ok = keep_instance(it, W, H)
            if not ok:
                dropped[c] = dropped.get(c, 0) + 1
                continue
            if c == 2:
                cab.append(it)
            elif c == 0 or c == 1:
                med_ok.append(it)
            else:
                other.append(it)
        # keep at most one cabinet per overlapping cluster (IoU > 0.85)
        cab_keep = []
        for it in sorted(cab, key=lambda z: -(z["bbox_xyxy"][2]-z["bbox_xyxy"][0])*(z["bbox_xyxy"][3]-z["bbox_xyxy"][1])):
            x1, y1, x2, y2 = it["bbox_xyxy"]
            dup = False
            for k in cab_keep:
                a1, b1, a2, b2 = k["bbox_xyxy"]
                ix1, iy1 = max(x1, a1), max(y1, b1)
                ix2, iy2 = min(x2, a2), min(y2, b2)
                inter = max(0.0, ix2-ix1) * max(0.0, iy2-iy1)
                union = (x2-x1)*(y2-y1) + (a2-a1)*(b2-b1) - inter
                if union > 0 and inter/union > 0.85:
                    dup = True
                    break
            if not dup:
                cab_keep.append(it)
        # drop bottle/box labels that touch border with tiny visible fraction already filtered;
        # require at least one medicine remains in sample
        if len(med_ok) == 0:
            empty_after_filter += 1
            for it in insts:
                c = int(it["class_id"])
                if c in (0, 1):
                    # already counted as dropped; if it was kept earlier, count as drop too
                    pass
            continue
        lines = [yolo_line(it, W, H) for it in (med_ok + cab_keep + other)]
        for it in med_ok + cab_keep + other:
            kept_labels[int(it["class_id"])] += 1
        src_img = SRC / row["image"]
        img = cv2.imdecode(np.fromfile(str(src_img), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        out_img = DST / row["image"]
        out_lbl = DST / row["label"]
        out_img.parent.mkdir(parents=True, exist_ok=True)
        out_lbl.parent.mkdir(parents=True, exist_ok=True)
        if split == "train":
            h = int(hashlib.sha1(sid.encode()).hexdigest()[:8], 16)
            # keep ~15% clean, augment rest
            if (h % 100) < 85:
                img = augment(img, h)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        buf.tofile(str(out_img))
        out_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
        kept_images += 1
        samples.append((sid, split, row["view"], len(med_ok), len(cab_keep), len(other)))

    summary = {
        "source": str(SRC), "output": str(DST),
        "kept_images": kept_images,
        "dropped_images_empty_after_filter": empty_after_filter,
        "kept_instances": {CLASS_NAMES[k]: v for k, v in kept_labels.items()},
        "dropped_instances": {CLASS_NAMES[k]: v for k, v in dropped.items()},
        "splits": {sp: sum(1 for s in samples if s[1] == sp) for sp in ("train", "val", "test")},
        "class_balance_note": "both bottle/box filtered for tiny/sliver noise; train augmented photometrically; val/test clean",
    }
    json.dump(summary, open(DST / "dataset_summary_v2.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    # data.yaml
    yaml_text = f"""path: {DST.as_posix()}
train: images/train
val: images/val
test: images/test
nc: 4
names:
  0: medicine_bottle
  1: medicine_box
  2: medicine_cabinet
  3: robot_gripper
"""
    (DST / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
