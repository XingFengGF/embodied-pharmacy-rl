#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified YOLO detection interface for the medicine pick-and-place robot.

Input: RGB/BGR image (numpy ndarray, path or bytes), optional camera params, timestamp.
Output: JSON-serializable dict with class_id, class_name, confidence, bbox [x1,y1,x2,y2],
        detection timestamp, and image size.

This module performs detection ONLY. It never decodes barcodes, runs OCR,
or issues any robot/arm control commands.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

CLASS_NAMES = ["medicine_bottle", "medicine_box", "medicine_cabinet", "robot_gripper"]


class MedicineDetector:
    """Thread-safe-ish wrapper around an Ultralytics YOLO detection model."""

    def __init__(
        self,
        weights: str | Path | None = None,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        device: str | int = 0,
    ) -> None:
        from ultralytics import YOLO

        if weights is None:
            weights = Path(__file__).resolve().parents[1] / "models" / "checkpoints" / "best.pt"
        self.weights = Path(weights)
        if not self.weights.is_file():
            raise FileNotFoundError(
                f"YOLO weights not found: {self.weights}. "
                "Train the model first or pass --weights explicitly."
            )
        self.model = YOLO(str(self.weights))
        names = getattr(self.model, "names", None)
        if isinstance(names, dict) and names:
            self.class_names = [str(names[k]) for k in sorted(names)]
        elif isinstance(names, (list, tuple)) and names:
            self.class_names = [str(n) for n in names]
        else:
            self.class_names = list(CLASS_NAMES)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device

    @staticmethod
    def _to_bgr(src: Any) -> np.ndarray:
        import cv2

        if isinstance(src, (str, Path)):
            img = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"cannot read image: {src}")
            return img
        if isinstance(src, (bytes, bytearray)):
            arr = np.frombuffer(src, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("cannot decode image bytes")
            return img
        if isinstance(src, np.ndarray):
            return src
        raise TypeError(f"unsupported image type: {type(src)}")

    def detect(
        self,
        image: Any,
        camera_params: dict | None = None,
        timestamp: float | None = None,
    ) -> dict:
        """Run detection and return the standard JSON structure."""
        img = self._to_bgr(image)
        h, w = img.shape[:2]
        det_ts = time.time() if timestamp is None else float(timestamp)
        results = self.model.predict(
            source=img,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        detections = []
        if results:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    cls_id = int(box.cls.item())
                    xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
                    detections.append({
                        "class_id": cls_id,
                        "class_name": self.class_names[cls_id] if cls_id < len(self.class_names) else str(cls_id),
                        "confidence": round(float(box.conf.item()), 4),
                        "bbox": xyxy,
                    })
        out = {
            "timestamp": det_ts,
            "image_width": int(w),
            "image_height": int(h),
            "detections": detections,
        }
        if camera_params is not None:
            out["camera_params"] = camera_params
        return out


def detect_once(image: Any, weights: str | Path | None = None, **kwargs) -> dict:
    return MedicineDetector(weights=weights, **kwargs).detect(image)
