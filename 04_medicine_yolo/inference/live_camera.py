#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Live webcam medicine detection using the trained YOLO model.

Controls:
  q / ESC : quit
  p       : pause / resume the video display
  s       : save current frame + JSON detection result to results/predictions/live/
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from detector import CLASS_NAMES, MedicineDetector  # noqa: E402

COLORS = {
    "medicine_bottle": (0, 255, 0),
    "medicine_box": (0, 0, 255),
    "medicine_cabinet": (255, 120, 0),
    "robot_gripper": (0, 165, 255),
    "barcode_region": (0, 255, 120),
    "storage_slot": (255, 80, 200),
}


def draw_detections(frame: np.ndarray, payload: dict, fps: float) -> np.ndarray:
    for det in payload["detections"]:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        color = COLORS.get(det["class_name"], (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{det['class_name']} {det['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 8, ty), color, -1)
        cv2.putText(frame, label, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    hud = f"FPS {fps:.1f} | det {len(payload['detections'])} | q quit | p pause | s save"
    cv2.putText(frame, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return frame


def list_cameras(limit: int = 10) -> list[int]:
    """Probe camera indices 0..limit-1 and print the ones that can be opened."""
    found: list[int] = []
    print("[live_camera] Scanning cameras 0-%d ..." % (limit - 1), flush=True)
    cv2.setLogLevel(0)  # silence DSHOW backend warnings during probe
    try:
        for i in range(limit):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                name = ""
                get_name = getattr(cv2, "CAP_PROP_DEVICE_NAME", None)
                if get_name is not None:
                    try:
                        name = str(cap.get(get_name) or "").strip()
                    except Exception:
                        name = ""
                print("  [%d] %dx%d%s" % (i, w, h, ("  " + name) if name else ""), flush=True)
                found.append(i)
            cap.release()
    finally:
        cv2.setLogLevel(2)  # restore default logging
    if not found:
        print("  (no camera found)", flush=True)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Live camera YOLO medicine detection")
    parser.add_argument("--weights", default=str(ROOT / "models" / "checkpoints" / "best.pt"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--save-dir", default=str(ROOT / "results" / "predictions" / "live"))
    parser.add_argument("--list-cameras", action="store_true", help="list available cameras and exit")
    parser.add_argument("--camera-limit", type=int, default=10, help="max camera index to probe")
    args = parser.parse_args()

    if args.list_cameras:
        list_cameras(args.camera_limit)
        return 0

    try:
        detector = MedicineDetector(
            weights=args.weights, conf=args.conf, imgsz=args.imgsz, device=args.device
        )
    except FileNotFoundError as exc:
        print(f"[live_camera] {exc}", flush=True)
        print("[live_camera] 请先运行 1_启动训练.bat 完成训练，或传入 --weights 指定权重。", flush=True)
        return 1

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"[live_camera] 无法打开摄像头 index={args.camera}", flush=True)
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    print("[live_camera] 运行中：q 退出 / p 暂停 / s 保存当前帧与 JSON", flush=True)

    paused = False
    last_frame = None
    last_payload = None
    smooth_fps = 0.0
    try:
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("p"):
                paused = not paused
                print("[live_camera]", "PAUSED" if paused else "RESUMED", flush=True)
            if key == ord("s") and last_frame is not None:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                cv2.imwrite(str(save_dir / f"frame_{ts}.jpg"), last_frame)
                (save_dir / f"detect_{ts}.json").write_text(
                    json.dumps(last_payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(f"[live_camera] saved -> {save_dir / f'frame_{ts}.jpg'}", flush=True)
            if paused and last_frame is not None:
                cv2.imshow("Medicine YOLO Live", draw_detections(last_frame.copy(), last_payload, smooth_fps))
                continue

            ok, frame = cap.read()
            if not ok:
                print("[live_camera] 读取摄像头帧失败", flush=True)
                break
            t0 = time.perf_counter()
            payload = detector.detect(frame, timestamp=time.time())
            dt = time.perf_counter() - t0
            fps = 1.0 / dt if dt > 0 else 0.0
            smooth_fps = fps if smooth_fps == 0.0 else 0.85 * smooth_fps + 0.15 * fps
            last_frame, last_payload = frame, payload
            cv2.imshow("Medicine YOLO Live", draw_detections(frame.copy(), payload, smooth_fps))
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("[live_camera] 已退出", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
