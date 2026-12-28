# -*- coding: utf-8 -*-
"""Add a labeled real webcam frame (plus augmented copies) to the v3 seg
dataset so the outline model adapts to the blurry close-up shelf scene."""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

E_ROOT = Path(r"<PROJECT_ROOT>/03_matrix_pharmacy\datasets")
SRC = E_ROOT / "seg_4class_v3"
DST = E_ROOT / "seg_4class_v3b"
FRAME_A = Path(r"<PROJECT_ROOT>/04_medicine_yolo\results\predictions\live_seg_pose_real\frame_20261224_191557_324563.png")
CROP_TOP = 36
N_AUG = 40


def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def imread_u(p: Path):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_u(p: Path, img, q=88):
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if ok:
        buf.tofile(str(p))


def grab_poly(img, x1, y1, x2, y2):
    h, w = img.shape[:2]
    pad = 2
    rx1, ry1, rx2, ry2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
    roi = img[ry1:ry2, rx1:rx2]
    mask = np.zeros(roi.shape[:2], np.uint8)
    bg = np.zeros((1, 65), np.float64)
    fg = np.zeros((1, 65), np.float64)
    cv2.grabCut(roi, mask, (x1 - rx1, y1 - ry1, max(1, x2 - x1), max(1, y2 - y1)), bg, fg, 4, cv2.GC_INIT_WITH_RECT)
    m = np.where((mask == 2) | (mask == 0), 0, 1).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea) + np.array([[[rx1, ry1]]])
    rect = cv2.minAreaRect(c)
    return cv2.boxPoints(rect).astype(np.float32)


def augment_geom(img, polys, rng):
    h, w = img.shape[:2]
    ang = float(rng.uniform(-9, 9))
    scale = float(rng.uniform(0.85, 1.18))
    tx = float(rng.uniform(-45, 45))
    ty = float(rng.uniform(-35, 35))
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    out = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    new_polys = []
    for cid, pts in polys:
        pts = np.asarray(pts, dtype=np.float32)
        ones = np.ones((len(pts), 1), dtype=np.float32)
        tp = np.hstack([pts, ones]) @ M.T
        tp[:, 0] = np.clip(tp[:, 0], 0, w - 1)
        tp[:, 1] = np.clip(tp[:, 1], 0, h - 1)
        if abs(cv2.contourArea(np.ascontiguousarray(tp).reshape(-1, 1, 2).astype(np.float32))) >= 400:
            new_polys.append((cid, tp))
    if rng.random() < 0.5:
        out = out[:, ::-1].copy()
        flipped = []
        for cid, pts in new_polys:
            fp = pts.copy()
            fp[:, 0] = (w - 1) - fp[:, 0]
            flipped.append((cid, fp))
        new_polys = flipped
    return out, new_polys


def photometric(img, rng):
    out = img.copy()
    h, w = out.shape[:2]
    if rng.random() < 0.6:
        s = float(rng.uniform(0.6, 0.95))
        small = cv2.resize(out, (max(32, int(w * s)), max(32, int(h * s))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.6, 1.4), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(0.65, 1.35), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    out = cv2.convertScaleAbs(out, alpha=float(rng.uniform(0.8, 1.25)), beta=float(rng.uniform(-25, 25)))
    if rng.random() < 0.6:
        k = int(rng.choice([3, 5, 7]))
        out = cv2.GaussianBlur(out, (k, k), float(rng.uniform(0.3, 2.0)))
    if rng.random() < 0.5:
        noise = rng.normal(0, float(rng.uniform(3, 10)), out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    q = int(rng.uniform(35, 88))
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
    if ok:
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out


def write_label(path: Path, w: int, h: int, polys):
    lines = []
    for cid, pts in polys:
        if len(pts) < 3:
            continue
        coords = []
        for x, y in np.asarray(pts).reshape(-1, 2):
            coords.extend([max(0.0, min(1.0, float(x) / w)), max(0.0, min(1.0, float(y) / h))])
        lines.append(f"{cid} " + " ".join(f"{v:.5f}" for v in coords))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    if DST.exists():
        shutil.rmtree(DST)
    for sub in ("images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test"):
        (DST / sub).mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        for p in (SRC / "images" / split).glob("*.jpg"):
            link_or_copy(p, DST / "images" / split / p.name)
        for p in (SRC / "labels" / split).glob("*.txt"):
            link_or_copy(p, DST / "labels" / split / p.name)

    full = imread_u(FRAME_A)
    if full is None:
        raise RuntimeError(f"cannot read {FRAME_A}")
    img = full[CROP_TOP:, :, :].copy()
    h, w = img.shape[:2]
    p1 = grab_poly(full, 112, 242, 322, 428)
    p2 = grab_poly(full, 345, 90, 640, 472)
    p1[:, 1] -= CROP_TOP
    p2[:, 1] -= CROP_TOP
    polys = [(1, p1), (1, p2)]

    imwrite_u(DST / "images/train" / "webcam_A.jpg", img, q=92)
    write_label(DST / "labels/train" / "webcam_A.txt", w, h, polys)

    rng = np.random.default_rng(20261225)
    for i in range(N_AUG):
        g, gp = augment_geom(img, polys, rng)
        g = photometric(g, rng)
        name = f"webcam_A_aug{i:02d}"
        imwrite_u(DST / "images/train" / f"{name}.jpg", g)
        write_label(DST / "labels/train" / f"{name}.txt", w, h, gp)

    (DST / "data.yaml").write_text(f"""path: {DST.as_posix()}
train: images/train
val: images/val
test: images/test
nc: 3
names:
  0: medicine_bottle
  1: medicine_box
  2: medicine_cabinet
""", encoding="utf-8")
    stats = {
        "added_webcam": 1 + N_AUG,
        "splits": {sp: len(list((DST / "images" / sp).glob("*.jpg"))) for sp in ("train", "val", "test")},
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
