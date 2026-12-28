#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Live camera / single-frame inference with the segmentation (outline) model
and the gripper pose (point+line skeleton) model.

Controls (interactive mode):
  q / ESC : quit
  p       : pause / resume
  s       : save raw frame + annotated image + JSON result
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SEG_COLORS = {0: (0, 255, 0), 1: (0, 0, 255), 2: (255, 120, 0)}
KPT_NAMES = ["base", "r_knuckle", "r_inner_knuckle", "r_finger", "r_tip",
             "l_knuckle", "l_inner_knuckle", "l_finger", "l_tip", "tcp"]
EDGES = [
    ("base", "r_knuckle"), ("base", "r_inner_knuckle"), ("r_inner_knuckle", "r_finger"), ("r_finger", "r_tip"),
    ("base", "l_knuckle"), ("base", "l_inner_knuckle"), ("l_inner_knuckle", "l_finger"), ("l_finger", "l_tip"),
]


def draw_seg(vis: np.ndarray, res, conf: float):
    dets = []
    if res.masks is None or res.boxes is None:
        return vis, dets
    names = res.names
    masks = res.masks.data.cpu().numpy()
    h, w = vis.shape[:2]
    for i, box in enumerate(res.boxes):
        score = float(box.conf.item())
        if score < conf:
            continue
        cid = int(box.cls.item())
        name = names.get(cid, str(cid))
        color = SEG_COLORS.get(cid, (255, 255, 255))
        m = cv2.resize(masks[i], (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
        layer = np.zeros_like(vis)
        layer[m] = color
        vis = cv2.addWeighted(vis, 1.0, layer, 0.25, 0, vis)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, color, 2)
        x1, y1 = int(box.xyxy[0][0]), int(box.xyxy[0][1])
        label = f"{name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 4, y1)
        cv2.rectangle(vis, (x1, ty - th - 4), (x1 + tw + 6, ty), color, -1)
        cv2.putText(vis, label, (x1 + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        polygons = []
        for c in cnts:
            if cv2.contourArea(c) < 10:
                continue
            poly = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2)
            if len(poly) >= 3:
                polygons.append(poly.tolist())
        dets.append({
            "class_id": cid,
            "class_name": name,
            "confidence": round(score, 4),
            "bbox_xyxy": [round(float(v), 1) for v in box.xyxy[0].tolist()],
            "polygons": polygons,
        })
    return vis, dets


def draw_pose(vis: np.ndarray, res, conf: float, kpt_conf: float):
    poses = []
    if res.keypoints is None or res.boxes is None:
        return vis, poses
    xys = res.keypoints.xy.cpu().numpy()
    cfs = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else np.ones(xys.shape[:2])
    for i, box in enumerate(res.boxes):
        score = float(box.conf.item())
        if score < conf:
            continue
        pts = xys[i]
        kc = cfs[i]
        visible = {}
        for k, name in enumerate(KPT_NAMES):
            u, v = float(pts[k][0]), float(pts[k][1])
            c = float(kc[k])
            visible[name] = bool(c >= kpt_conf and not (u == 0.0 and v == 0.0))
        for a, b in EDGES:
            if not (visible[a] and visible[b]):
                continue
            p1 = (int(round(pts[KPT_NAMES.index(a)][0])), int(round(pts[KPT_NAMES.index(a)][1])))
            p2 = (int(round(pts[KPT_NAMES.index(b)][0])), int(round(pts[KPT_NAMES.index(b)][1])))
            cv2.line(vis, p1, p2, (255, 255, 255), 5)
            cv2.line(vis, p1, p2, (0, 140, 255), 3)
        for k, name in enumerate(KPT_NAMES):
            if not visible[name]:
                continue
            u, v = int(round(pts[k][0])), int(round(pts[k][1]))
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
        label = f"gripper {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis, (6, 6), (6 + tw + 8, 6 + th + 8), (0, 140, 255), -1)
        cv2.putText(vis, label, (10, 6 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        poses.append({
            "class_id": int(box.cls.item()),
            "class_name": "robot_gripper",
            "confidence": round(score, 4),
            "bbox_xyxy": [round(float(v), 1) for v in box.xyxy[0].tolist()],
            "keypoints": [
                {
                    "name": name,
                    "x": round(float(pts[k][0]), 1),
                    "y": round(float(pts[k][1]), 1),
                    "confidence": round(float(kc[k]), 4),
                    "visible": visible[name],
                }
                for k, name in enumerate(KPT_NAMES)
            ],
            "skeleton_edges": [list(e) for e in EDGES],
        })
    return vis, poses


def annotate(frame, seg_model, pose_model, args):
    seg_res = seg_model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
    pose_res = pose_model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
    vis, seg_dets = draw_seg(frame.copy(), seg_res, args.conf)
    vis, pose_dets = draw_pose(vis, pose_res, args.conf, args.kpt_conf)
    return vis, seg_dets, pose_dets


def save_result(save_dir: Path, frame, vis, seg_dets, pose_dets, ts: str):
    save_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_dir / f"frame_{ts}.png"), frame)
    cv2.imwrite(str(save_dir / f"annotated_{ts}.jpg"), vis)
    payload = {
        "timestamp": ts,
        "segments": seg_dets,
        "poses": pose_dets,
    }
    (save_dir / f"result_{ts}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Live camera segmentation + gripper pose inference")
    parser.add_argument("--seg-weights", default=str(ROOT / "models" / "checkpoints_seg_v3b" / "best.pt"))
    parser.add_argument("--pose-weights", default=str(ROOT / "models" / "checkpoints_pose_v3" / "best.pt"))
    parser.add_argument("--image", default=None, help="run once on a saved image instead of camera")
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--kpt-conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--save-dir", default=str(ROOT / "results" / "predictions" / "live_seg_pose"))
    parser.add_argument("--snapshot", type=int, default=0, help="grab N frames, save results and exit (no window)")
    parser.add_argument("--snapshot-every", type=int, default=10, help="frame interval between snapshots")
    args = parser.parse_args()

    for p in (args.seg_weights, args.pose_weights):
        if not Path(p).is_file():
            print(f"[live_seg_pose] weights not found: {p}", flush=True)
            return 1

    try:
        seg_model = YOLO(args.seg_weights)
        pose_model = YOLO(args.pose_weights)
    except Exception as exc:  # noqa: BLE001
        print(f"[live_seg_pose] failed to load models: {exc}", flush=True)
        return 1

    save_dir = Path(args.save_dir)

    if args.image:
        img = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[live_seg_pose] cannot read image: {args.image}", flush=True)
            return 1
        vis, seg_dets, pose_dets = annotate(img, seg_model, pose_model, args)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        save_result(save_dir, img, vis, seg_dets, pose_dets, ts)
        print(f"[live_seg_pose] seg={len(seg_dets)} pose={len(pose_dets)} -> {save_dir}", flush=True)
        return 0

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"[live_seg_pose] cannot open camera index={args.camera}", flush=True)
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("[live_seg_pose] running: q quit / p pause / s save", flush=True)
    paused = False
    last = None
    smooth_fps = 0.0
    sent = 0
    frame_idx = 0
    try:
        while True:
            if args.snapshot:
                if sent >= args.snapshot:
                    break
            key = -1
            if not args.snapshot:
                key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("p"):
                paused = not paused
                print("[live_seg_pose]", "PAUSED" if paused else "RESUMED", flush=True)
            if key == ord("s") and last is not None:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                save_result(save_dir, last[0], last[1], last[2], last[3], ts)
                print(f"[live_seg_pose] saved -> {save_dir / ('frame_' + ts + '.png')}", flush=True)
            if paused and last is not None:
                if not args.snapshot:
                    cv2.imshow("Medicine Seg + Pose Live", last[1])
                continue

            ok, frame = cap.read()
            if not ok:
                print("[live_seg_pose] failed to read camera frame", flush=True)
                break
            frame_idx += 1
            t0 = time.perf_counter()
            vis, seg_dets, pose_dets = annotate(frame, seg_model, pose_model, args)
            dt = time.perf_counter() - t0
            fps = 1.0 / dt if dt > 0 else 0.0
            smooth_fps = fps if smooth_fps == 0.0 else 0.85 * smooth_fps + 0.15 * fps
            hud = (f"FPS {smooth_fps:.1f} | seg {len(seg_dets)} | pose {len(pose_dets)} | "
                   "q quit | p pause | s save")
            cv2.putText(vis, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            last = (frame.copy(), vis, seg_dets, pose_dets)
            if args.snapshot and (sent == 0 or frame_idx % max(1, args.snapshot_every) == 0):
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                save_result(save_dir, frame, vis, seg_dets, pose_dets, ts)
                sent += 1
                print(f"[live_seg_pose] snapshot {sent}/{args.snapshot}: seg={len(seg_dets)} pose={len(pose_dets)} -> {save_dir / ('annotated_' + ts + '.jpg')}", flush=True)
            if not args.snapshot:
                cv2.imshow("Medicine Seg + Pose Live", vis)
    finally:
        cap.release()
        if not args.snapshot:
            cv2.destroyAllWindows()
    print("[live_seg_pose] exited", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
