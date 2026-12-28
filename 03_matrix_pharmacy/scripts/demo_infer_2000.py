# -*- coding: utf-8 -*-
"""Run the trained 4-class YOLO on held-out simulated camera test images and build a preview sheet."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(r"<PROJECT_ROOT>/04_medicine_yolo")
DATA = Path(r"<PROJECT_ROOT>/03_matrix_pharmacy\datasets\yolo_4class_batch_2000")
OUT = ROOT / "results" / "predictions" / "demo_2000"
WEIGHTS = ROOT / "models" / "checkpoints_2000" / "best.pt"

COLORS = {
    "medicine_bottle": (0, 255, 0),
    "medicine_box": (0, 0, 255),
    "medicine_cabinet": (255, 120, 0),
    "robot_gripper": (0, 165, 255),
}

rows = list(csv.DictReader((DATA / "manifest.csv").open(encoding="utf-8-sig")))
test_rows = [r for r in rows if r["split"] == "test"]

# Pick diverse samples: up to 2 per lighting, mixing head and wrist views
selected = []
seen_light = {}
for r in test_rows:
    key = r["lighting"]
    if seen_light.get(key, 0) >= 2:
        continue
    selected.append(r)
    seen_light[key] = seen_light.get(key, 0) + 1
# ensure both head and wrist views are represented
for want in ("head", "wrist_left", "wrist_right"):
    if sum(1 for r in selected if r["view"] == want) < 2:
        for r in test_rows:
            if r["view"] == want and r not in selected:
                selected.append(r)
                break
selected = selected[:12]

model = YOLO(str(WEIGHTS))
names = model.names
OUT.mkdir(parents=True, exist_ok=True)
tiles = []
total_det = 0
class_counts: dict[str, int] = {}

for idx, r in enumerate(selected):
    img_path = DATA / r["image"]
    img = cv2.imread(str(img_path))
    res = model.predict(img, imgsz=640, conf=0.25, device=0, verbose=False)[0]
    vis = img.copy()
    dets = 0
    if res.boxes is not None:
        for box in res.boxes:
            cid = int(box.cls.item())
            name = names.get(cid, str(cid))
            conf = float(box.conf.item())
            x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
            color = COLORS.get(name, (255, 255, 255))
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label = f"{name} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            ty = max(th + 4, y1)
            cv2.rectangle(vis, (x1, ty - th - 4), (x1 + tw + 6, ty), color, -1)
            cv2.putText(vis, label, (x1 + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
            dets += 1
            class_counts[name] = class_counts.get(name, 0) + 1
    total_det += dets
    title = f"{r['sample_id']} | det={dets}"
    cv2.putText(vis, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
    cv2.putText(vis, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.imwrite(str(OUT / f"{r['sample_id']}_pred.jpg"), vis)
    tiles.append((title, cv2.resize(vis, (480, 360))))

cols, rows_n = 3, 4
cell_w, cell_h = 480, 360
sheet = np.zeros((cell_h * rows_n, cell_w * cols, 3), dtype=np.uint8)
for i, (title, tile) in enumerate(tiles[: cols * rows_n]):
    rr, cc = divmod(i, cols)
    sheet[rr * cell_h : (rr + 1) * cell_h, cc * cell_w : (cc + 1) * cell_w] = tile
sheet_path = OUT / "demo_2000_contact_sheet.jpg"
cv2.imwrite(str(sheet_path), sheet)
print("selected:", len(selected), "total_det:", total_det, "classes:", class_counts)
print("sheet:", sheet_path)
print("images saved in:", OUT)
