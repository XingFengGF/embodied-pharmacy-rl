# -*- coding: utf-8 -*-
"""Run the trained 2000-image YOLO model on frames rendered from the MotrixSim pharmacy scene."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--weights", default=r"<PROJECT_ROOT>/04_medicine_yolo\models\checkpoints_2000\best.pt")
parser.add_argument("--out-dir", default=r"<PROJECT_ROOT>/03_matrix_pharmacy\datasets\yolo_demo_4class\predictions_2000")
args = parser.parse_args()

SIM_DIR = Path(r"<PROJECT_ROOT>/03_matrix_pharmacy\datasets\yolo_demo_4class")
IMG_DIR = SIM_DIR / "images"
OUT_DIR = Path(args.out_dir)
WEIGHTS = Path(args.weights)

COLORS = {
    "medicine_bottle": (0, 255, 0),
    "medicine_box": (0, 0, 255),
    "medicine_cabinet": (255, 120, 0),
    "robot_gripper": (0, 165, 255),
}

model = YOLO(str(WEIGHTS))
names = model.names
OUT_DIR.mkdir(parents=True, exist_ok=True)

images = sorted(IMG_DIR.glob("*.png"))
if not images:
    print("No simulation images found:", IMG_DIR)
    sys.exit(1)

tiles = []
for img_path in images:
    img = cv2.imread(str(img_path))
    res = model.predict(img, imgsz=640, conf=0.25, device=0, verbose=False)[0]
    vis = img.copy()
    dets = []
    if res.boxes is not None:
        for box in res.boxes:
            cid = int(box.cls.item())
            name = names.get(cid, str(cid))
            conf = float(box.conf.item())
            x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
            color = COLORS.get(name, (255, 255, 255))
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label = f"{name} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            ty = max(th + 6, y1)
            cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 8, ty), color, -1)
            cv2.putText(vis, label, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
            dets.append((name, round(conf, 3)))
    title = f"{img_path.stem} | det={len(dets)}"
    cv2.putText(vis, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
    cv2.putText(vis, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    out_path = OUT_DIR / f"{img_path.stem}_pred.jpg"
    cv2.imwrite(str(out_path), vis)
    print(f"{img_path.name}: {dets}")
    tiles.append(cv2.resize(vis, (640, 480)))

sheet = np.zeros((480 * len(tiles), 640, 3), dtype=np.uint8)
for i, tile in enumerate(tiles):
    sheet[i * 480 : (i + 1) * 480, :640] = tile
sheet_path = OUT_DIR / "sim_yolo_predictions_sheet.jpg"
cv2.imwrite(str(sheet_path), sheet)
print("sheet:", sheet_path)
