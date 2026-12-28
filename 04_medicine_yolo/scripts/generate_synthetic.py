#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成「仿真风格」的药品取放场景图像与 YOLO 标签（模拟 MotrixSim 场景，非真实数据）。

设计要点：
- 仅使用标准库 + numpy + cv2，不依赖任何深度学习框架或第三方数据增强库。
- 以 group（场景分组）为单位共享包装款式、收纳架结构与背景风格，组内每张图独立随机
  生成摆放、旋转、遮挡、光照、相机距离与俯视角，禁止复制/复用同一张图像。
- 四类标签严格遵循 docs/数据标注规范.md：
    0=medicine_box, 1=medicine_bottle, 2=barcode_region, 3=storage_slot
- barcode_region 在物体局部坐标系中绘制「条码条空 + 左右静区」，随物体旋转与全局相机
  透视变换同步变换；被后续物体/架体挡板遮挡超过阈值或过小不可辨认时自动剔除该条码框。
- storage_slot 按每个独立格口单独标注，不标整个收纳架。
- 输出布局：--out/images/G<group_id>__<seq>.jpg 与 --out/labels/G<group_id>__<seq>.txt
  例如 --out datasets/raw/synthetic 时，对应 batch_id=synthetic 的 raw 布局。

运行示例（路径含中文逗号时必须加双引号）：
    python "<PROJECT_ROOT>/04_medicine_yolo/scripts/generate_synthetic.py" --smoke
    python "<PROJECT_ROOT>/04_medicine_yolo/scripts/generate_synthetic.py" \
        --out "<PROJECT_ROOT>/04_medicine_yolo/datasets/raw/synthetic" \
        --groups 20 --per-group 12 --seed 42 --imgsz 640x480
"""

from __future__ import annotations

import argparse
import hashlib
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

# 固定类别映射，与训练配置和标注规范保持一致
CLASS_NAMES = {
    0: "medicine_box",
    1: "medicine_bottle",
    2: "barcode_region",
    3: "storage_slot",
}

# 遮挡剔除阈值：条码可见率低于 (1 - BARCODE_OCCLUDE_MAX) 时不标该条码框
BARCODE_OCCLUDE_MAX = 0.35
# 格口可见率低于该值时不标该格位
SLOT_VISIBLE_MIN = 0.35

# 生成药盒/药瓶文字用的 ASCII 词库（OpenCV 默认字体不支持中文）
_TITLE_WORDS = ["MED", "RX", "CARE", "TABLET", "CAPSULE", "HEALTH", "VIT", "CURE", "PHARM"]
_STRENGTH_WORDS = ["10mg", "20mg", "50mg", "100mg", "250mg", "500mg"]


def parse_imgsz(text: str) -> tuple[int, int]:
    """解析 WxH 形式的图像尺寸，返回 (width, height)。"""
    for sep in ("x", "X", ",", "*"):
        if sep in text:
            parts = text.split(sep)
            if len(parts) == 2:
                w, h = int(parts[0].strip()), int(parts[1].strip())
                if w >= 160 and h >= 120:
                    return w, h
    raise argparse.ArgumentTypeError("--imgsz 需要形如 640x480 且不小于 160x120")


def np_generator(rng: random.Random) -> np.random.Generator:
    """从标准库 Random 派生独立的 NumPy 随机数生成器，保证整体可复现。"""
    return np.random.default_rng(rng.randint(0, 2 ** 32 - 1))


def rounded_rect(img: np.ndarray, pt1: tuple[int, int], pt2: tuple[int, int],
                 radius: int, color, thickness: int = -1) -> None:
    """在 img 上绘制圆角矩形（同时用于 BGR 图与单通道 alpha 掩膜）。"""
    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])
    if x2 <= x1 or y2 <= y1:
        return
    r = max(0, min(int(radius), (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, thickness)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, thickness)
    if r > 0:
        for cx, cy in ((x1 + r, y1 + r), (x2 - r - 1, y1 + r),
                       (x1 + r, y2 - r - 1), (x2 - r - 1, y2 - r - 1)):
            cv2.circle(img, (cx, cy), r, color, thickness, lineType=cv2.LINE_AA)


def draw_barcode(canvas: np.ndarray, x: int, y: int, w: int, h: int,
                 rng: random.Random) -> tuple[int, int, int, int]:
    """在局部画布上绘制一维条码（含左右静区），返回包含静区的完整条码矩形。

    静区宽度取条码总宽度的约 12%（>= 4 个模块宽度），上下紧贴条码符号。
    """
    x, y, w, h = int(x), int(y), int(w), int(h)
    w, h = max(24, w), max(14, h)
    # 白色底（含静区）
    cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), (248, 248, 248), -1)
    quiet = max(4, int(round(w * 0.12)))  # 左右静区各 >= 12% 总宽
    bars_left = x + quiet
    bars_right = x + w - quiet
    digit_h = max(0, int(h * 0.20)) if h >= 26 else 0
    top = y + max(1, int(h * 0.05))
    bottom = y + h - digit_h - max(1, int(h * 0.05))
    if bottom <= top:
        bottom = y + h - 1
    # 随机模块宽度与条空序列，模拟 EAN/Code128 类条码
    module = max(1, int(round((bars_right - bars_left) / 95.0)))
    pos = bars_left
    while pos < bars_right:
        mw = rng.choice([1, 1, 2, 2, 3]) * module
        is_bar = rng.random() < 0.52
        if is_bar:
            cv2.rectangle(canvas, (pos, top), (min(pos + mw - 1, bars_right - 1), bottom),
                          (18, 18, 18), -1)
        pos += mw + (module if rng.random() < 0.25 else 0)
    # 两端保护条，增强条码可辨识的视觉特征
    for guard_x in (bars_left, bars_right - module - 1):
        cv2.rectangle(canvas, (guard_x, top), (guard_x + module, bottom), (15, 15, 15), -1)
    if digit_h >= 8:
        digits = "".join(str(rng.randint(0, 9)) for _ in range(rng.randint(6, 10)))
        cv2.putText(canvas, digits, (x + quiet, y + h - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.25, digit_h / 28.0),
                    (35, 35, 35), 1, cv2.LINE_AA)
    return (x, y, w, h)


def make_group_spec(rng: random.Random) -> dict:
    """构造一个场景分组的固定「配方」：包装款式、收纳架结构、背景与光照基调。

    同一 group 内所有帧共享这些物理属性，体现「同一场景/同一实物包装来源/同一拍摄批次」。
    """
    box_styles = []
    for _ in range(rng.randint(2, 3)):
        hue = rng.choice(["blue", "green", "red", "amber", "violet", "teal", "white"])
        palette = {
            "blue": ((190, 145, 95), (235, 215, 180), (60, 55, 45)),
            "green": ((135, 175, 105), (220, 235, 210), (45, 55, 40)),
            "red": ((85, 95, 175), (225, 215, 230), (50, 45, 55)),
            "amber": ((85, 165, 215), (235, 225, 195), (55, 50, 40)),
            "violet": ((175, 125, 185), (232, 220, 240), (55, 45, 60)),
            "teal": ((165, 175, 120), (215, 235, 235), (40, 55, 55)),
            "white": ((225, 225, 220), (240, 240, 240), (55, 55, 55)),
        }[hue]
        box_styles.append({
            "base": palette[0],
            "accent": palette[1],
            "text": palette[2],
            "w": rng.randint(78, 132),
            "h": rng.randint(115, 190),
            "title": rng.choice(_TITLE_WORDS),
            "strength": rng.choice(_STRENGTH_WORDS),
        })

    bottle_styles = []
    for _ in range(rng.randint(2, 3)):
        body = rng.choice([(235, 235, 230), (70, 130, 185), (110, 95, 85),
                           (205, 215, 220), (90, 165, 140)])
        cap = rng.choice([(225, 225, 225), (60, 60, 70), (80, 145, 210), (200, 90, 80)])
        bottle_styles.append({
            "body": body,
            "cap": cap,
            "label": rng.choice([(245, 245, 242), (235, 242, 248), (248, 238, 225)]),
            "accent": rng.choice([(180, 140, 80), (95, 150, 200), (100, 170, 120)]),
            "w": rng.randint(52, 84),
            "h": rng.randint(125, 205),
            "taper": rng.random() < 0.45,
            "title": rng.choice(_TITLE_WORDS),
        })

    has_rack = rng.random() < 0.82
    rack = None
    if has_rack:
        rack = {
            "rows": rng.randint(1, 3),
            "cols": rng.randint(2, 4),
            "cell_w": rng.randint(95, 145),
            "cell_h": rng.randint(90, 135),
            "frame_color": rng.choice([(185, 185, 185), (150, 155, 160),
                                       (205, 200, 190), (120, 130, 140)]),
            "back_color": rng.choice([(225, 225, 222), (205, 210, 212),
                                      (230, 222, 208), (190, 198, 200)]),
        }

    return {
        "bg_base": rng.choice([(215, 218, 222), (195, 200, 205), (225, 220, 210),
                               (180, 190, 185), (205, 198, 190)]),
        "bg_style": rng.choice(["table", "clinic", "shelf"]),
        "box_styles": box_styles,
        "bottle_styles": bottle_styles,
        "rack": rack,
        "light_base": rng.uniform(0.88, 1.12),
        "tint": tuple(rng.uniform(0.96, 1.04) for _ in range(3)),
        "glare_prob": rng.uniform(0.15, 0.65),
        "weak_light_prob": rng.uniform(0.10, 0.40),
    }


def make_background(rng: random.Random, group: dict, w: int, h: int) -> np.ndarray:
    """生成带纹理与明暗渐变的桌面/操作台背景。"""
    base = np.array(group["bg_base"], dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 1.0 + 0.08 * (xx / max(1, w) - 0.5) + 0.06 * (yy / max(1, h) - 0.5)
    npr = np_generator(rng)
    noise = npr.normal(0.0, 2.5, size=(h, w, 1)).astype(np.float32)
    img = base.reshape(1, 1, 3) * grad[..., None] + noise
    if group["bg_style"] == "table":
        # 轻微木纹/拉丝条纹
        stripes = np.sin(yy * 0.18 + rng.uniform(0, 6.28)) * 2.5
        img += stripes[..., None]
    elif group["bg_style"] == "clinic":
        # 淡网格手术垫/操作垫
        grid = ((xx.astype(np.int32) % 40 < 2) | (yy.astype(np.int32) % 40 < 2)).astype(np.float32)
        img -= grid[..., None] * 6.0
    else:
        # 磨砂金属台面
        img += npr.normal(0.0, 3.0, size=(h, w, 1)).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_box(rng: random.Random, style: dict) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]:
    """在局部坐标系生成药盒正面图与 alpha 掩膜，返回 (bgr, alpha, [条码矩形])。"""
    w, h = style["w"], style["h"]
    side = max(7, int(w * 0.11))  # 左侧立体侧边
    canvas = np.full((h, w, 3), style["base"], dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.uint8)
    rounded_rect(alpha, (0, 0), (w - 1, h - 1), 5, 255)
    # 侧边压暗，模拟盒子厚度
    cv2.rectangle(canvas, (0, 0), (side, h - 1),
                  tuple(max(0, int(c * 0.74)) for c in style["base"]), -1)
    # 顶部色带与文字块
    band_h = max(16, int(h * 0.18))
    cv2.rectangle(canvas, (side, 0), (w - 1, band_h), style["accent"], -1)
    cv2.putText(canvas, style["title"], (side + 5, int(band_h * 0.72)),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.35, w / 190.0), style["text"], 1, cv2.LINE_AA)
    # 正面说明文字色块
    line_y = band_h + int(h * 0.08)
    for i in range(rng.randint(2, 4)):
        lw = rng.randint(int((w - side) * 0.35), int((w - side) * 0.80))
        cv2.rectangle(canvas, (side + 6, line_y), (side + 6 + lw, line_y + 4),
                      style["text"], -1)
        line_y += 9
    cv2.putText(canvas, style["strength"], (side + 6, int(h * 0.56)),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.28, w / 230.0), style["text"], 1, cv2.LINE_AA)
    # 一条装饰色块，增加款式差异
    cy = int(h * 0.62)
    cv2.rectangle(canvas, (side + 6, cy), (w - 8, cy + 6),
                  tuple(max(0, int(c * 0.85)) for c in style["accent"]), -1)
    # 底部条码（含左右静区）
    bw = max(44, int((w - side) * 0.76))
    bh = max(20, int(h * 0.16))
    bx = side + (w - side - bw) // 2
    by = h - bh - max(5, int(h * 0.04))
    barcode_rect = draw_barcode(canvas, bx, by, bw, bh, rng)
    # 圆角外轮廓裁切 alpha
    rounded_rect(alpha, (0, 0), (w - 1, h - 1), 5, 255)  # 覆盖条码绘制时的越界（若有）
    return canvas, alpha, [barcode_rect]


def make_bottle(rng: random.Random, style: dict) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]:
    """在局部坐标系生成药瓶（瓶盖+瓶肩+瓶身+标签+条码）与 alpha 掩膜。"""
    w, h = style["w"], style["h"]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.uint8)
    cap_h = max(14, int(h * 0.13))
    cap_w = int(w * 0.72)
    cx = w // 2
    # 瓶盖
    rounded_rect(canvas, (cx - cap_w // 2, 1), (cx + cap_w // 2, cap_h),
                 max(3, cap_w // 9), style["cap"])
    rounded_rect(alpha, (cx - cap_w // 2, 1), (cx + cap_w // 2, cap_h),
                 max(3, cap_w // 9), 255)
    for gx in range(cx - cap_w // 2 + 4, cx + cap_w // 2 - 2, 5):
        cv2.line(canvas, (gx, 3), (gx, cap_h - 2),
                 tuple(max(0, int(c * 0.70)) for c in style["cap"]), 1)
    # 瓶颈与瓶肩
    neck_w = int(w * 0.58)
    body_w = int(w * 0.92)
    shoulder_top = cap_h + max(4, int(h * 0.05))
    shoulder_bot = shoulder_top + max(8, int(h * 0.08))
    pts = np.array([
        [cx - neck_w // 2, shoulder_top], [cx + neck_w // 2, shoulder_top],
        [cx + body_w // 2, shoulder_bot], [cx - body_w // 2, shoulder_bot],
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [pts], style["body"])
    cv2.fillPoly(alpha, [pts], 255)
    # 瓶身
    rounded_rect(canvas, (cx - body_w // 2, shoulder_bot - 3),
                 (cx + body_w // 2, h - 2), max(6, w // 5), style["body"])
    rounded_rect(alpha, (cx - body_w // 2, shoulder_bot - 3),
                 (cx + body_w // 2, h - 2), max(6, w // 5), 255)
    # 瓶身高光/阴影条，模拟圆柱体
    cv2.rectangle(canvas, (cx - body_w // 2 + 4, shoulder_bot + 4),
                  (cx - body_w // 2 + 10, h - 6),
                  tuple(min(255, int(c * 1.15)) for c in style["body"]), -1)
    cv2.rectangle(canvas, (cx + body_w // 2 - 10, shoulder_bot + 4),
                  (cx + body_w // 2 - 4, h - 6),
                  tuple(int(c * 0.82) for c in style["body"]), -1)
    # 标签带
    label_top = max(shoulder_bot + 6, int(h * 0.36))
    label_bot = min(h - 6, int(h * 0.86))
    label_w = int(body_w * 0.84)
    lx1, lx2 = cx - label_w // 2, cx + label_w // 2
    rounded_rect(canvas, (lx1, label_top), (lx2, label_bot), 3, style["label"])
    cv2.rectangle(canvas, (lx1, label_top), (lx2, label_top + max(4, int(h * 0.035))),
                  style["accent"], -1)
    cv2.putText(canvas, style["title"], (lx1 + 4, label_top + max(16, int(h * 0.11))),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.28, w / 210.0), (45, 45, 48), 1, cv2.LINE_AA)
    for k in range(2):
        ty = label_top + max(22, int(h * 0.15)) + k * 8
        cv2.rectangle(canvas, (lx1 + 4, ty), (lx1 + 4 + rng.randint(12, label_w - 10), ty + 3),
                      (80, 80, 85), -1)
    # 标签上的条码（含静区）
    bw = max(38, int(label_w * 0.80))
    bh = max(18, int(h * 0.11))
    bx = cx - bw // 2
    by = label_bot - bh - 4
    if by < label_top + 30:
        by = label_top + 30
    barcode_rect = draw_barcode(canvas, bx, by, bw, bh, rng)
    return canvas, alpha, [barcode_rect]


def paste_rotated(scene: np.ndarray, local_bgr: np.ndarray, local_alpha: np.ndarray,
                  center: tuple[float, float], angle: float, scale: float):
    """将局部物体旋转、缩放并淡入到 scene，返回 (完整变换矩阵, 场景级二值掩膜)。"""
    h, w = local_bgr.shape[:2]
    sh, sw = scene.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(1, 4, 2)
    rc = cv2.transform(corners, M)[0]
    min_x, min_y = np.floor(rc.min(axis=0)).astype(int)
    max_x, max_y = np.ceil(rc.max(axis=0)).astype(int)
    out_w, out_h = max(2, int(max_x - min_x) + 2), max(2, int(max_y - min_y) + 2)
    M[0, 2] += -min_x + 1
    M[1, 2] += -min_y + 1
    rot_bgr = cv2.warpAffine(local_bgr, M, (out_w, out_h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    rot_alpha = cv2.warpAffine(local_alpha, M, (out_w, out_h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    tl_x = int(round(center[0] - out_w / 2.0))
    tl_y = int(round(center[1] - out_h / 2.0))
    x0, y0 = max(0, tl_x), max(0, tl_y)
    x1, y1 = min(sw, tl_x + out_w), min(sh, tl_y + out_h)
    if x1 <= x0 or y1 <= y0:
        return None
    sx0, sy0 = x0 - tl_x, y0 - tl_y
    sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
    a = (rot_alpha[sy0:sy1, sx0:sx1].astype(np.float32) / 255.0)[..., None]
    roi = scene[y0:y1, x0:x1].astype(np.float32)
    fg = rot_bgr[sy0:sy1, sx0:sx1].astype(np.float32)
    scene[y0:y1, x0:x1] = np.clip(roi * (1.0 - a) + fg * a, 0, 255).astype(np.uint8)
    full_mask = np.zeros((sh, sw), dtype=np.uint8)
    full_mask[y0:y1, x0:x1] = (rot_alpha[sy0:sy1, sx0:sx1] > 20).astype(np.uint8)
    M_full = M.copy()
    M_full[:, 2] += [tl_x, tl_y]
    return M_full, full_mask


def rect_to_quad(rect: tuple[int, int, int, int], M: np.ndarray) -> np.ndarray:
    """用仿射矩阵把局部矩形四角变换到场景坐标，返回 4x2 浮点数组。"""
    x, y, w, h = rect
    pts = np.float32([[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]])
    return cv2.transform(pts, M)[0]


def draw_rack(scene: np.ndarray, rng: random.Random, rack: dict
              ) -> tuple[list[tuple[int, int, int, int]], np.ndarray, tuple[int, int, int]]:
    """绘制多格收纳架背板与隔板，返回 (格口矩形列表, 前挡板掩膜, 框架颜色)。"""
    h, w = scene.shape[:2]
    rows, cols = rack["rows"], rack["cols"]
    cw, ch = rack["cell_w"], rack["cell_h"]
    frame = max(5, int(min(cw, ch) * 0.075))
    rw, rh = cols * cw + (cols + 1) * frame, rows * ch + (rows + 1) * frame
    # 缩放以适应画面
    max_w, max_h = int(w * 0.72), int(h * 0.68)
    if rw > max_w or rh > max_h:
        s = min(max_w / rw, max_h / rh)
        cw, ch, frame = max(55, int(cw * s)), max(55, int(ch * s)), max(4, int(frame * s))
        rw, rh = cols * cw + (cols + 1) * frame, rows * ch + (rows + 1) * frame
    ox = max(4, min(w - rw - 4, int((w - rw) / 2) + rng.randint(-w // 14, w // 14)))
    oy = max(4, min(h - rh - 4, int(h * 0.10) + rng.randint(0, max(1, int(h * 0.08)))))
    frame_color = rack["frame_color"]
    back_color = rack["back_color"]
    # 外框与每个格口背板
    cv2.rectangle(scene, (ox, oy), (ox + rw, oy + rh), frame_color, -1)
    slots = []
    for r in range(rows):
        for c in range(cols):
            x0 = ox + frame + c * (cw + frame)
            y0 = oy + frame + r * (ch + frame)
            x1, y1 = x0 + cw, y0 + ch
            cv2.rectangle(scene, (x0, y0), (x1, y1), back_color, -1)
            # 格口内部顶部阴影，突出深度
            shade = tuple(max(0, int(v * 0.84)) for v in back_color)
            cv2.rectangle(scene, (x0, y0), (x1, y0 + max(4, int(ch * 0.14))), shade, -1)
            slots.append((x0, y0, x1, y1))
    # 前置挡板/前缘（在物体之后绘制，形成真实遮挡），并记录为遮挡掩膜
    lip_mask = np.zeros((h, w), dtype=np.uint8)
    lip_h = max(3, int(frame * 0.55))
    for r in range(rows):
        y0 = oy + frame + r * (ch + frame) + ch - lip_h
        y1 = y0 + lip_h + max(1, frame // 3)
        cv2.rectangle(lip_mask, (ox, y0), (ox + rw, y1), 255, -1)
    div_w = max(2, int(frame * 0.42))
    for c in range(1, cols):
        x0 = ox + frame + c * (cw + frame) - div_w // 2
        cv2.rectangle(lip_mask, (x0, oy), (x0 + div_w, oy + rh), 255, -1)
    return slots, lip_mask, frame_color


def draw_shadow(scene: np.ndarray, center: tuple[float, float],
                rx: float, ry: float, rng: random.Random) -> None:
    """在物体下方绘制柔和投影。"""
    sh, sw = scene.shape[:2]
    layer = np.zeros((sh, sw), dtype=np.uint8)
    off_x = rng.uniform(-8, 8)
    off_y = rng.uniform(4, 14)
    cv2.ellipse(layer, (int(center[0] + off_x), int(center[1] + off_y)),
                (max(6, int(rx)), max(4, int(ry))), 0, 0, 360, 90, -1)
    blur = cv2.GaussianBlur(layer, (0, 0), sigmaX=max(3.0, rx * 0.22))
    a = (blur.astype(np.float32) / 255.0)[..., None] * 0.42
    scene[:] = np.clip(scene.astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)


def make_camera_homography(rng: random.Random, w: int, h: int) -> np.ndarray:
    """构造模拟相机距离与俯视角的透视变换矩阵。"""
    scale = rng.uniform(0.80, 1.16)
    pitch = rng.uniform(0.68, 1.0)  # 俯视角压缩纵向
    shear = rng.uniform(-0.10, 0.10)
    yaw = math.radians(rng.uniform(-4.0, 4.0))
    dx, dy = rng.uniform(-w * 0.05, w * 0.05), rng.uniform(-h * 0.04, h * 0.04)
    cos_a, sin_a = math.cos(yaw), math.sin(yaw)

    def tf(x: float, y: float) -> list[float]:
        u, v = (x - w / 2.0) * scale, (y - h / 2.0) * scale * pitch
        u += shear * v
        return [w / 2.0 + u * cos_a - v * sin_a + dx,
                h / 2.0 + u * sin_a + v * cos_a + dy]

    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([tf(0, 0), tf(w, 0), tf(w, h), tf(0, h)])
    return cv2.getPerspectiveTransform(src, dst)


def apply_lighting(img: np.ndarray, rng: random.Random, group: dict) -> np.ndarray:
    """叠加亮度/伽马/色温/方向光/暗角/反光/噪声/轻微模糊，模拟真实拍摄条件。"""
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    weak = rng.random() < group["weak_light_prob"]
    brightness = group["light_base"] * (rng.uniform(0.52, 0.75) if weak else rng.uniform(0.88, 1.18))
    gamma = rng.uniform(1.15, 1.55) if weak else rng.uniform(0.85, 1.15)
    lut = np.clip((np.arange(256, dtype=np.float32) / 255.0) ** gamma * 255.0 * brightness,
                  0, 255).astype(np.uint8)
    out = cv2.LUT(out.astype(np.uint8), lut).astype(np.float32)
    tint = np.array(group["tint"], dtype=np.float32) * np.array(
        [rng.uniform(0.96, 1.04), rng.uniform(0.96, 1.04), rng.uniform(0.96, 1.04)],
        dtype=np.float32)
    out *= tint.reshape(1, 1, 3)
    # 方向光渐变
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = rng.uniform(0, math.pi * 2)
    axis = (xx / max(1, w)) * math.cos(angle) + (yy / max(1, h)) * math.sin(angle)
    out *= (1.0 + rng.uniform(0.05, 0.22) * (axis - 0.5))[..., None]
    # 暗角
    dist = np.sqrt(((xx - w / 2.0) / (w / 2.0)) ** 2 + ((yy - h / 2.0) / (h / 2.0)) ** 2)
    out *= np.clip(1.0 - rng.uniform(0.05, 0.22) * (dist ** 2), 0.6, 1.0)[..., None]
    # 强反光光斑
    if rng.random() < group["glare_prob"]:
        glare = np.zeros((h, w), dtype=np.float32)
        gx = rng.randint(w // 8, 7 * w // 8)
        gy = rng.randint(h // 8, 7 * h // 8)
        cv2.ellipse(glare, (gx, gy), (rng.randint(25, 90), rng.randint(12, 45)),
                    rng.randint(0, 180), 0, 360, 1.0, -1)
        glare = cv2.GaussianBlur(glare, (0, 0), sigmaX=rng.uniform(8, 22))
        out += glare[..., None] * rng.uniform(35, 95)
    # 高斯噪声（弱光更明显）
    sigma = rng.uniform(6.0, 13.0) if weak else rng.uniform(1.5, 5.0)
    out += np_generator(rng).normal(0.0, sigma, size=(h, w, 1)).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.28:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=rng.uniform(0.4, 1.0))
    return out


def quad_bbox(quad: np.ndarray) -> tuple[float, float, float, float]:
    """由四点多边形求轴对齐外接矩形 (xmin, ymin, xmax, ymax)。"""
    return (float(quad[:, 0].min()), float(quad[:, 1].min()),
            float(quad[:, 0].max()), float(quad[:, 1].max()))


def clamp_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int
              ) -> tuple[float, float, float, float] | None:
    """裁切到图像范围内并过滤退化框。"""
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(w), x2), min(float(h), y2)
    if x2 - x1 <= 1.0 or y2 - y1 <= 1.0:
        return None
    return x1, y1, x2, y2


def generate_frame(rng: random.Random, group: dict, w: int, h: int):
    """独立随机生成一帧仿真场景，返回 (BGR 图像, [(class_id, x1,y1,x2,y2), ...])。"""
    scene = make_background(rng, group, w, h)
    slots, lip_mask, frame_color = ([], None, None)
    if group["rack"] is not None:
        slots, lip_mask, frame_color = draw_rack(scene, rng, group["rack"])

    # 物体清单：每个元素记录类别、可见掩膜来源、条码多边形与渲染顺序
    objects = []
    n_obj = rng.randint(3, 7) if slots else rng.randint(3, 6)
    for _ in range(n_obj):
        is_box = rng.random() < 0.55
        style = rng.choice(group["box_styles"] if is_box else group["bottle_styles"])
        local_bgr, local_alpha, barcode_rects = (make_box(rng, style) if is_box
                                                 else make_bottle(rng, style))
        lh, lw = local_bgr.shape[:2]
        scale = rng.uniform(0.75, 1.18)
        # 约 55% 物体放入收纳格中，其余放在桌面
        if slots and rng.random() < 0.55:
            sx0, sy0, sx1, sy1 = rng.choice(slots)
            sw, sh = sx1 - sx0, sy1 - sy0
            fit = min(1.0, (sw * 0.78) / (lw * scale), (sh * 0.80) / (lh * scale))
            scale *= fit
            cx = (sx0 + sx1) / 2.0 + rng.uniform(-sw * 0.10, sw * 0.10)
            cy = (sy0 + sy1) / 2.0 + rng.uniform(-sh * 0.08, sh * 0.08)
        else:
            cx = rng.uniform(lw * scale * 0.45, w - lw * scale * 0.45)
            cy = rng.uniform(lh * scale * 0.45, h - lh * scale * 0.45)
        angle = rng.uniform(-42.0, 42.0)
        draw_shadow(scene, (cx, cy), lw * scale * 0.40, lh * scale * 0.14, rng)
        pasted = paste_rotated(scene, local_bgr, local_alpha, (cx, cy), angle, scale)
        if pasted is None:
            continue
        M_full, obj_mask = pasted
        barcodes = [rect_to_quad(r, M_full) for r in barcode_rects]
        objects.append({
            "class_id": 0 if is_box else 1,
            "mask": obj_mask,
            "barcodes": barcodes,
            "depth": cy,
            "size": (lw * scale, lh * scale),
        })

    # 架体前挡板绘制在物体之后，形成对药品与条码的遮挡
    if lip_mask is not None:
        a = (lip_mask.astype(np.float32) / 255.0)[..., None]
        scene[:] = np.clip(scene.astype(np.float32) * (1.0 - a) +
                           np.array(frame_color, dtype=np.float32).reshape(1, 1, 3) * a,
                           0, 255).astype(np.uint8)

    # 按从后到前的顺序累计「后续遮挡掩膜」，用于精确判定可见框与遮挡
    later_cover = lip_mask.copy() if lip_mask is not None else np.zeros((h, w), dtype=np.uint8)
    keep = []  # (class_id, mask_or_quad, kind)
    for obj in reversed(sorted(objects, key=lambda o: o["depth"])):
        visible = (obj["mask"] > 0) & (later_cover == 0)
        if visible.sum() >= 0.15 * max(1, int((obj["mask"] > 0).sum())):
            keep.append(("obj", obj["class_id"], visible))
        # 条码遮挡判定：被后续物体/挡板覆盖 > 35% 则不标
        for quad in obj["barcodes"]:
            poly = np.round(quad).astype(np.int32)
            bc_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(bc_mask, poly, 1)
            bc_area = int(bc_mask.sum())
            if bc_area == 0:
                continue
            bx1, by1, bx2, by2 = quad_bbox(quad)
            if (bx2 - bx1) < 24 or (by2 - by1) < 8:
                continue  # 过小不可辨认
            covered = int((bc_mask & (later_cover > 0)).sum())
            if covered / bc_area > BARCODE_OCCLUDE_MAX:
                continue
            keep.append(("barcode", 2, quad))
        later_cover |= (obj["mask"] > 0).astype(np.uint8)

    # 格口标注：可见开口比例 >= 阈值才标 storage_slot（不标整架）
    if slots:
        cover = (later_cover > 0) | (lip_mask > 0)
        for (x0, y0, x1, y1) in slots:
            slot_mask = np.zeros((h, w), dtype=np.uint8)
            slot_mask[y0:y1, x0:x1] = 1
            area = int(slot_mask.sum())
            visible_ratio = 1.0 - int((slot_mask & cover).sum()) / max(1, area)
            if visible_ratio >= SLOT_VISIBLE_MIN and (x1 - x0) >= 35 and (y1 - y0) >= 30:
                keep.append(("slot", 3, (float(x0), float(y0), float(x1), float(y1))))

    # 相机透视/俯视角变换，并对所有标签框同步做透视变换
    H = make_camera_homography(rng, w, h)
    scene = cv2.warpPerspective(scene, H, (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
    labels = []
    for kind, cid, payload in keep:
        if kind == "obj":
            ys, xs = np.where(payload)
            if xs.size == 0:
                continue
            quad = np.float32([[xs.min(), ys.min()], [xs.max(), ys.min()],
                               [xs.max(), ys.max()], [xs.min(), ys.max()]])
        elif kind == "barcode":
            quad = np.float32(payload)
        else:
            x0, y0, x1, y1 = payload
            quad = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        warped = cv2.perspectiveTransform(quad.reshape(-1, 1, 2), H).reshape(4, 2)
        box = clamp_box(*quad_bbox(warped), w, h)
        if box is None:
            continue
        bw, bh = box[2] - box[0], box[3] - box[1]
        if cid in (0, 1, 3):
            if bw < w * 0.02 or bh < h * 0.02:
                continue
        elif cid == 2:
            if bw < w * 0.03 or bh < h * 0.012:
                continue
        labels.append((cid, *box))

    scene = apply_lighting(scene, rng, group)
    return scene, labels


def format_yolo(labels: list[tuple[int, float, float, float, float]], w: int, h: int) -> str:
    """将场景坐标框转为归一化 YOLO 标签文本，按 class_id 与 x_center 排序。"""
    lines = []
    for cid, x1, y1, x2, y2 in labels:
        xc = (x1 + x2) / (2.0 * w)
        yc = (y1 + y2) / (2.0 * h)
        bw = (x2 - x1) / float(w)
        bh = (y2 - y1) / float(h)
        xc, yc = min(1.0, max(0.0, xc)), min(1.0, max(0.0, yc))
        bw, bh = min(1.0, max(0.0, bw)), min(1.0, max(0.0, bh))
        lines.append((cid, xc, f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"))
    lines.sort(key=lambda t: (t[0], t[1]))
    return "".join(t[2] + "\n" for t in lines)


def scan_existing(out_dir: Path) -> tuple[set[str], dict[int, int]]:
    """扫描输出目录已有图片哈希与各分组最大序号，支持断点续跑与去重。"""
    hashes: set[str] = set()
    seq_map: dict[int, int] = {}
    images_dir = out_dir / "images"
    if not images_dir.is_dir():
        return hashes, seq_map
    for p in sorted(images_dir.glob("G*__*.jpg")):
        stem = p.stem
        try:
            g_part, seq_part = stem.split("__", 1)
            gid = int(g_part[1:])
            seq = int(seq_part)
        except (ValueError, IndexError):
            continue
        seq_map[gid] = max(seq_map.get(gid, 0), seq)
        try:
            hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())
        except OSError:
            pass
    return hashes, seq_map


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="生成仿真风格的药品取放场景图像与 YOLO 标签（模拟 MotrixSim，非真实数据）")
    ap.add_argument("--out", default="datasets/raw/synthetic",
                    help="输出根目录，其下生成 images/ 与 labels/（默认 datasets/raw/synthetic）")
    ap.add_argument("--groups", type=int, default=6, help="场景分组数（默认 6）")
    ap.add_argument("--per-group", type=int, default=8, help="每组生成的图像数（默认 8）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    ap.add_argument("--imgsz", type=parse_imgsz, default=(640, 480),
                    help="输出图像尺寸 WxH（默认 640x480）")
    ap.add_argument("--smoke", action="store_true",
                    help="端到端试跑模式：固定 6 组、每组 4 张，共 24 张")
    args = ap.parse_args(argv)

    groups = 6 if args.smoke else args.groups
    per_group = 4 if args.smoke else args.per_group
    if groups < 1 or per_group < 1:
        ap.error("--groups 与 --per-group 必须 >= 1")
    w, h = args.imgsz
    out_dir = Path(args.out)
    img_dir, lbl_dir = out_dir / "images", out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes, seq_map = scan_existing(out_dir)
    master = random.Random(args.seed)
    class_counts = {cid: 0 for cid in CLASS_NAMES}
    written, dup_skipped, total_images = 0, 0, 0

    for gid in range(1, groups + 1):
        group_rng = random.Random(master.randint(0, 2 ** 31 - 1))
        group = make_group_spec(group_rng)
        seq = seq_map.get(gid, 0)
        for _ in range(per_group):
            frame_seed = group_rng.randint(0, 2 ** 31 - 1)
            for attempt in range(6):
                frng = random.Random(frame_seed if attempt == 0 else master.randint(0, 2 ** 31 - 1))
                image, labels = generate_frame(frng, group, w, h)
                ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if not ok:
                    continue
                raw = buf.tobytes()
                digest = hashlib.sha256(raw).hexdigest()
                if digest in seen_hashes:
                    dup_skipped += 1
                    continue
                seen_hashes.add(digest)
                seq += 1
                stem = f"G{gid}__{seq:04d}"
                (img_dir / f"{stem}.jpg").write_bytes(raw)
                (lbl_dir / f"{stem}.txt").write_text(format_yolo(labels, w, h), encoding="utf-8")
                for cid, *_ in labels:
                    class_counts[cid] += 1
                written += 1
                total_images += 1
                break
            else:
                print(f"[警告] 分组 G{gid} 连续 6 次生成重复图像，已跳过该帧", file=sys.stderr)

    seq_map[gid] = seq if groups else 0
    print("=" * 56)
    print("仿真数据生成完成（模拟 MotrixSim 场景，非真实采集数据）")
    print(f"输出目录      : {out_dir}")
    print(f"图像尺寸      : {w}x{h}   seed={args.seed}")
    if args.smoke:
        print("运行模式      : --smoke（6 组 × 4 张 = 24 张）")
    print(f"场景分组数    : {groups}")
    print(f"本次新生成    : {written} 张（去重跳过 {dup_skipped} 次）")
    print(f"唯一图像 hash : {len(seen_hashes)}（含目录内已有图像，SHA256 无重复）")
    print("各类实例数    :")
    for cid, name in CLASS_NAMES.items():
        print(f"  {cid}={name:<18} {class_counts[cid]}")
    print("=" * 56)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
