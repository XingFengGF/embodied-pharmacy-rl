# -*- coding: utf-8 -*-
"""Build domain-adapted v3 segmentation and gripper-pose datasets.

Changes vs v2:
  - SEG: sim v2 hardlinks + photometrically degraded sim copies + 259 real photos
    with GrabCut pseudo masks (boxes -> rotated rect, bottles -> hull contour) +
    real shelf frames as empty-label negatives (suppresses cabinet false positives).
  - POSE: pose v2 hardlinks + photometric copies + real/sim-head/shelf negatives
    (empty labels) so the model stops firing on real scenes without a gripper.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

E_ROOT = Path(r"<PROJECT_ROOT>/03_matrix_pharmacy\datasets")
D_ROOT = Path(r"<PROJECT_ROOT>/04_medicine_yolo")
SEG_V2 = E_ROOT / "seg_4class_v2"
POSE_V2 = E_ROOT / "pose_gripper_v2"
SEG_OUT = E_ROOT / "seg_4class_v3"
POSE_OUT = E_ROOT / "pose_gripper_v3"
REAL = D_ROOT / "datasets" / "real_newclass"
SHELF_FRAMES = D_ROOT / "results" / "predictions" / "live_seg_pose"
V2_DET = E_ROOT / "yolo_4class_batch_2000_v2"


def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def imread_u(path: Path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_u(path: Path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if ok:
        buf.tofile(str(path))


def augment_image(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    if rng.random() < 0.55:
        scale = float(rng.uniform(0.55, 0.95))
        small = cv2.resize(out, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-12, 12)) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.55, 1.45), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(0.6, 1.4), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    gamma = float(rng.uniform(0.65, 1.6))
    lut = ((np.arange(256) / 255.0) ** gamma * 255).astype(np.uint8)
    out = cv2.LUT(out, lut)
    out = cv2.convertScaleAbs(out, alpha=float(rng.uniform(0.75, 1.3)), beta=float(rng.uniform(-30, 30)))
    if rng.random() < 0.55:
        k = int(rng.choice([3, 5, 7, 9]))
        if rng.random() < 0.4:
            kernel = np.zeros((k, k), dtype=np.float32)
            kernel[k // 2, :] = 1.0 / k
            out = cv2.filter2D(out, -1, kernel)
        else:
            out = cv2.GaussianBlur(out, (k, k), float(rng.uniform(0.2, 2.0)))
    if rng.random() < 0.6:
        noise = rng.normal(0.0, float(rng.uniform(3, 13)), out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        vig = np.clip(1.0 - rng.uniform(0.15, 0.45) * d ** 2, 0.35, 1.0)[..., None]
        out = np.clip(out.astype(np.float32) * vig, 0, 255).astype(np.uint8)
    q = int(rng.uniform(28, 86))
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
    if ok:
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out


def real_polygons(img: np.ndarray, boxes: list[tuple[int, list[float]]]):
    """Turn real detection boxes into seg polygons via GrabCut."""
    h, w = img.shape[:2]
    out = []
    for cid, vals in boxes:
        cx, cy, bw, bh = vals
        x1 = max(0, int((cx - bw / 2) * w))
        y1 = max(0, int((cy - bh / 2) * h))
        x2 = min(w, int((cx + bw / 2) * w))
        y2 = min(h, int((cy + bh / 2) * h))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        pad = 3
        rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
        rx2, ry2 = min(w, x2 + pad), min(h, y2 + pad)
        roi = img[ry1:ry2, rx1:rx2]
        mask = np.zeros(roi.shape[:2], dtype=np.uint8)
        bg = np.zeros((1, 65), np.float64)
        fg = np.zeros((1, 65), np.float64)
        fallback = False
        try:
            cv2.grabCut(roi, mask, (x1 - rx1, y1 - ry1, max(1, x2 - x1), max(1, y2 - y1)), bg, fg, 4, cv2.GC_INIT_WITH_RECT)
            m = np.where((mask == 2) | (mask == 0), 0, 1).astype(np.uint8)
            if m.sum() < 0.15 * m.size:
                fallback = True
        except Exception:
            m = np.ones(roi.shape[:2], dtype=np.uint8)
            fallback = True
        if cid == 1 and not fallback:
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                fallback = True
            else:
                c0 = max(cnts, key=cv2.contourArea) + np.array([[[rx1, ry1]]])
                if cv2.contourArea(c0) < 0.2 * (x2 - x1) * (y2 - y1):
                    fallback = True
                else:
                    rect = cv2.minAreaRect(c0)
                    poly = cv2.boxPoints(rect)
                    ra = abs(cv2.contourArea(c0))
                    if cv2.contourArea(poly.astype(np.float32)) > 1.8 * max(1.0, ra):
                        fallback = True
                    else:
                        pts = [(min(w - 1, max(0, float(px))), min(h - 1, max(0, float(py)))) for px, py in poly]
                        out.append((cid, pts))
        if cid == 0 and not fallback:
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                c0 = max(cnts, key=cv2.contourArea) + np.array([[[rx1, ry1]]])
                if cv2.contourArea(c0) >= 0.15 * (x2 - x1) * (y2 - y1):
                    hull = cv2.convexHull(c0)
                    poly = cv2.approxPolyDP(hull, 0.008 * cv2.arcLength(hull, True), True).reshape(-1, 2)
                    if len(poly) >= 3:
                        pts = [(min(w - 1, max(0, float(px))), min(h - 1, max(0, float(py)))) for px, py in poly]
                        out.append((cid, pts))
                        continue
            fallback = True
        if fallback:
            pts = [(float(x1), float(y1)), (float(x2), float(y1)), (float(x2), float(y2)), (float(x1), float(y2))]
            out.append((cid, pts))
    return out


def boxes_from_label(path: Path):
    boxes = []
    if not path.is_file():
        return boxes
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        try:
            cid = int(float(p[0]))
            vals = [float(v) for v in p[1:]]
        except Exception:
            continue
        if cid in (0, 1):
            boxes.append((cid, vals))
    return boxes


def write_seg_label(path: Path, img_w: int, img_h: int, polys):
    lines = []
    for cid, pts in polys:
        if len(pts) < 3:
            continue
        coords = []
        for x, y in pts:
            coords.extend([max(0.0, min(1.0, x / img_w)), max(0.0, min(1.0, y / img_h))])
        lines.append(f"{cid} " + " ".join(f"{v:.5f}" for v in coords))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def main():
    rng = np.random.default_rng(20261224)
    for root in (SEG_OUT, POSE_OUT):
        if root.exists():
            shutil.rmtree(root)
        for sub in ("images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test"):
            (root / sub).mkdir(parents=True, exist_ok=True)

    stats = {
        "seg": {"sim": {}, "sim_aug": 0, "real": {}, "neg_shelf": 0},
        "pose": {"sim": {}, "sim_aug": 0, "neg_real": 0, "neg_head": 0, "neg_shelf": 0},
    }

    # ---------------- SEG ----------------
    for split in ("train", "val", "test"):
        img_dir = SEG_V2 / "images" / split
        lbl_dir = SEG_V2 / "labels" / split
        names = sorted(p.name for p in img_dir.glob("*.jpg"))
        stats["seg"]["sim"][split] = len(names)
        for name in names:
            link_or_copy(img_dir / name, SEG_OUT / "images" / split / name)
            link_or_copy(lbl_dir / (Path(name).stem + ".txt"), SEG_OUT / "labels" / split / (Path(name).stem + ".txt"))

    # photometric copies of sim train (50%, deterministic selection)
    sim_train = sorted((SEG_V2 / "images" / "train").glob("*.jpg"))
    for idx, p in enumerate(sim_train):
        if idx % 2 != 0:
            continue
        img = imread_u(p)
        if img is None:
            continue
        aug = augment_image(img, rng)
        out_name = f"{p.stem}_aug.jpg"
        imwrite_u(SEG_OUT / "images" / "train" / out_name, aug)
        src_lbl = SEG_V2 / "labels" / "train" / f"{p.stem}.txt"
        link_or_copy(src_lbl, SEG_OUT / "labels" / "train" / f"{p.stem}_aug.txt")
        stats["seg"]["sim_aug"] += 1

    # real photos -> pseudo seg labels
    for split in ("train", "val", "test"):
        img_dir = REAL / "images" / split
        lbl_dir = REAL / "labels" / split
        cnt = 0
        for p in sorted(img_dir.glob("*")):
            if not p.is_file():
                continue
            img = imread_u(p)
            if img is None:
                continue
            h, w = img.shape[:2]
            boxes = boxes_from_label(lbl_dir / (p.stem + ".txt"))
            polys = real_polygons(img, boxes)
            out_name = f"real_{p.stem}.jpg"
            copy_dst = SEG_OUT / "images" / split / out_name
            imwrite_u(copy_dst, img)
            write_seg_label(SEG_OUT / "labels" / split / (Path(out_name).stem + ".txt"), w, h, polys)
            cnt += 1
            if split == "train":
                aug = augment_image(img, rng)
                aug_name = f"real_{p.stem}_aug.jpg"
                imwrite_u(SEG_OUT / "images" / "train" / aug_name, aug)
                write_seg_label(SEG_OUT / "labels" / "train" / (Path(aug_name).stem + ".txt"), w, h, polys)
        stats["seg"]["real"][split] = cnt

    # real shelf frames as empty negatives (cabinet false-positive suppression)
    if SHELF_FRAMES.is_dir():
        frames = []
        for p in sorted(SHELF_FRAMES.glob("frame_*.png")):
            img = imread_u(p)
            if img is None:
                continue
            if img.mean() < 10:
                continue
            frames.append((p, img))
        # keep the visible shelf frames only (camera 1 shots)
        frames = [f for f in frames if f[1].mean() > 25][:3]
        for i, (p, img) in enumerate(frames):
            for k in range(3):
                aug = img if k == 0 else augment_image(img, rng)
                name = f"neg_shelf_{i}_{k}.jpg"
                imwrite_u(SEG_OUT / "images" / "train" / name, aug)
                (SEG_OUT / "labels" / "train" / (Path(name).stem + ".txt")).write_text("", encoding="utf-8")
                stats["seg"]["neg_shelf"] += 1

    # ---------------- POSE ----------------
    for split in ("train", "val", "test"):
        img_dir = POSE_V2 / "images" / split
        lbl_dir = POSE_V2 / "labels" / split
        names = sorted(p.name for p in img_dir.glob("*.jpg"))
        stats["pose"]["sim"][split] = len(names)
        for name in names:
            link_or_copy(img_dir / name, POSE_OUT / "images" / split / name)
            link_or_copy(lbl_dir / (Path(name).stem + ".txt"), POSE_OUT / "labels" / split / (Path(name).stem + ".txt"))

    # photometric copies of pose train (~55%)
    pose_train = sorted((POSE_V2 / "images" / "train").glob("*.jpg"))
    for idx, p in enumerate(pose_train):
        if idx % 2 != 0:
            continue
        img = imread_u(p)
        if img is None:
            continue
        aug = augment_image(img, rng)
        out_name = f"{p.stem}_aug.jpg"
        imwrite_u(POSE_OUT / "images" / "train" / out_name, aug)
        link_or_copy(POSE_V2 / "labels" / "train" / f"{p.stem}.txt", POSE_OUT / "labels" / "train" / f"{p.stem}_aug.txt")
        stats["pose"]["sim_aug"] += 1

    # negative: real tabletop photos (no gripper)
    for p in sorted((REAL / "images" / "train").glob("*")):
        if not p.is_file():
            continue
        img = imread_u(p)
        if img is None:
            continue
        name = f"neg_real_{p.stem}.jpg"
        imwrite_u(POSE_OUT / "images" / "train" / name, img)
        (POSE_OUT / "labels" / "train" / (Path(name).stem + ".txt")).write_text("", encoding="utf-8")
        stats["pose"]["neg_real"] += 1

    # negative: simulation head views (no gripper in frame)
    added = 0
    for p in sorted((V2_DET / "images" / "train").glob("*.jpg")):
        if "head" not in p.stem:
            continue
        lp = V2_DET / "labels" / "train" / f"{p.stem}.txt"
        if not lp.is_file():
            continue
        has_gripper = any(l.split() and int(float(l.split()[0])) == 3 for l in lp.read_text(encoding="utf-8").splitlines() if l.strip())
        if has_gripper:
            continue
        name = f"neg_head_{p.stem}.jpg"
        link_or_copy(p, POSE_OUT / "images" / "train" / name)
        (POSE_OUT / "labels" / "train" / (Path(name).stem + ".txt")).write_text("", encoding="utf-8")
        added += 1
        if added >= 200:
            break
    stats["pose"]["neg_head"] = added

    # negative: real shelf frames
    if SHELF_FRAMES.is_dir():
        for i, p in enumerate(sorted(SHELF_FRAMES.glob("frame_*.png"))):
            img = imread_u(p)
            if img is None or img.mean() < 10:
                continue
            name = f"neg_shelf_{i}.jpg"
            imwrite_u(POSE_OUT / "images" / "train" / name, img)
            (POSE_OUT / "labels" / "train" / (Path(name).stem + ".txt")).write_text("", encoding="utf-8")
            stats["pose"]["neg_shelf"] += 1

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
    stats["seg"]["splits"] = {sp: len(list((SEG_OUT / "images" / sp).glob("*.jpg"))) for sp in ("train", "val", "test")}
    stats["pose"]["splits"] = {sp: len(list((POSE_OUT / "images" / sp).glob("*.jpg"))) for sp in ("train", "val", "test")}
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
