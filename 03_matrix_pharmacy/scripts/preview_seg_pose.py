# -*- coding: utf-8 -*-
"""Preview the segmentation (outline) model and the gripper pose (point+line
skeleton) model on the simulation demo frames."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

SEG_CLASSES = {0: "medicine_bottle", 1: "medicine_box", 2: "medicine_cabinet"}
SEG_COLORS = {
    0: (0, 255, 0),
    1: (0, 0, 255),
    2: (255, 120, 0),
}
KPT_NAMES = ["base", "r_knuckle", "r_inner_knuckle", "r_finger", "r_tip",
             "l_knuckle", "l_inner_knuckle", "l_finger", "l_tip", "tcp"]
EDGES = [
    ("base", "r_knuckle"), ("base", "r_inner_knuckle"), ("r_inner_knuckle", "r_finger"), ("r_finger", "r_tip"),
    ("base", "l_knuckle"), ("base", "l_inner_knuckle"), ("l_inner_knuckle", "l_finger"), ("l_finger", "l_tip"),
]


def imread(path: Path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite(path: Path, img) -> None:
    ok, buf = cv2.imencode(".jpg", img)
    if ok:
        buf.tofile(str(path))


def draw_seg(img, res):
    vis = img.copy()
    names = res.names
    dets = []
    if res.masks is not None and res.boxes is not None:
        masks = res.masks.data.cpu().numpy()
        for i, box in enumerate(res.boxes):
            cid = int(box.cls.item())
            conf = float(box.conf.item())
            name = names.get(cid, str(cid))
            color = SEG_COLORS.get(cid, (255, 255, 255))
            m = cv2.resize(masks[i], (vis.shape[1], vis.shape[0]), interpolation=cv2.INTER_NEAREST) > 0.5
            layer = np.zeros_like(vis)
            layer[m] = color
            vis = cv2.addWeighted(vis, 1.0, layer, 0.28, 0, vis)
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, color, 2)
            x1, y1 = int(box.xyxy[0][0]), int(box.xyxy[0][1])
            label = f"{name} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty = max(th + 4, y1)
            cv2.rectangle(vis, (x1, ty - th - 4), (x1 + tw + 6, ty), color, -1)
            cv2.putText(vis, label, (x1 + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            dets.append((name, round(conf, 3)))
    return vis, dets


def draw_pose(img, res):
    vis = img.copy()
    dets = []
    if res.keypoints is None or res.boxes is None:
        return vis, dets
    xys = res.keypoints.xy.cpu().numpy()
    confs = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else np.ones(xys.shape[:2])
    for i, box in enumerate(res.boxes):
        conf = float(box.conf.item())
        pts = xys[i]
        cfs = confs[i]
        dets.append((round(conf, 3), int((cfs > 0.25).sum())))
        for a, b in EDGES:
            ia, ib = KPT_NAMES.index(a), KPT_NAMES.index(b)
            if cfs[ia] < 0.25 or cfs[ib] < 0.25:
                continue
            p1 = (int(round(pts[ia][0])), int(round(pts[ia][1])))
            p2 = (int(round(pts[ib][0])), int(round(pts[ib][1])))
            if p1 == (0, 0) or p2 == (0, 0):
                continue
            cv2.line(vis, p1, p2, (255, 255, 255), 5)
            cv2.line(vis, p1, p2, (0, 140, 255), 3)
        for k, name in enumerate(KPT_NAMES):
            if cfs[k] < 0.25:
                continue
            u, v = int(round(pts[k][0])), int(round(pts[k][1]))
            if u == 0 and v == 0:
                continue
            if name == "tcp":
                r, col = 5, (255, 255, 255)
            elif name.endswith("_tip"):
                r, col = 4, (60, 60, 255)
            elif name.endswith("inner_knuckle"):
                r, col = 3, (255, 220, 0)
            else:
                r, col = 4, (0, 190, 255)
            cv2.circle(vis, (u, v), r + 2, (20, 20, 20), -1)
            cv2.circle(vis, (u, v), r, col, -1)
        (tw, th), _ = cv2.getTextSize(f"gripper {conf:.2f}", cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis, (6, 6), (6 + tw + 8, 6 + th + 8), (0, 140, 255), -1)
        cv2.putText(vis, f"gripper {conf:.2f}", (10, 6 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return vis, dets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seg-weights", default=r"<PROJECT_ROOT>/04_medicine_yolo\models\checkpoints_seg_v3b\best.pt")
    parser.add_argument("--pose-weights", default=r"<PROJECT_ROOT>/04_medicine_yolo\models\checkpoints_pose_v3\best.pt")
    parser.add_argument("--img-dir", default=r"<PROJECT_ROOT>/03_matrix_pharmacy\datasets\yolo_demo_4class\images")
    parser.add_argument("--out-dir", default=r"<PROJECT_ROOT>/03_matrix_pharmacy\datasets\yolo_demo_4class\predictions_seg_pose")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    img_dir = Path(args.img_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seg_model = YOLO(args.seg_weights)
    pose_model = YOLO(args.pose_weights)

    for img_path in sorted(img_dir.glob("*.png")):
        img = imread(img_path)
        if img is None:
            continue
        is_wrist = "wrist" in img_path.stem
        seg_res = seg_model.predict(img, imgsz=640, conf=args.conf, device=0, verbose=False)[0]
        vis_seg, seg_dets = draw_seg(img, seg_res)
        cv2.putText(vis_seg, f"{img_path.stem} | SEG det={len(seg_dets)}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(vis_seg, f"{img_path.stem} | SEG det={len(seg_dets)}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        imwrite(out_dir / f"{img_path.stem}_seg.jpg", vis_seg)
        print(f"{img_path.name} SEG: {seg_dets}")

        if is_wrist:
            pose_res = pose_model.predict(img, imgsz=640, conf=args.conf, device=0, verbose=False)[0]
            vis_pose, pose_dets = draw_pose(img, pose_res)
            cv2.putText(vis_pose, f"{img_path.stem} | POSE visible_kpts={pose_dets}", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(vis_pose, f"{img_path.stem} | POSE visible_kpts={pose_dets}", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            imwrite(out_dir / f"{img_path.stem}_pose.jpg", vis_pose)
            imwrite(out_dir / f"{img_path.stem}_seg_pose_side.jpg", np.hstack([vis_seg, vis_pose]))
            print(f"{img_path.name} POSE: {pose_dets}")
        else:
            imwrite(out_dir / f"{img_path.stem}_seg_pose_side.jpg", np.hstack([vis_seg, vis_seg]))


if __name__ == "__main__":
    main()
