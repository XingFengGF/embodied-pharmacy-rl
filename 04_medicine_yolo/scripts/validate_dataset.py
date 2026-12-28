#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YOLO 药品取放视觉数据集质量校验与统计脚本。

用法示例：
    python scripts/validate_dataset.py --split all
    python scripts/validate_dataset.py --split train --strict
    python scripts/validate_dataset.py --split all --root <项目根目录> \
        --json-out <stats.json> --md-out <report.md>

仅依赖标准库；numpy / cv2 为可选增强（cv2 可用时额外做整图解码完整性校验）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

CLASS_NAMES = {
    0: "medicine_box",
    1: "medicine_bottle",
    2: "barcode_region",
    3: "storage_slot",
}
VALID_CLASS_IDS = set(CLASS_NAMES)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 校验阈值
EPS = 1e-6
MIN_AREA = 0.0002
MAX_AREA = 0.95
MAX_ASPECT = 20.0
MIN_ASPECT = 0.05
BARCODE_MAX_ASPECT = 100.0   # barcode_region 细长条码，放宽长宽比
BARCODE_MIN_ASPECT = 0.01
SMALL_OBJECT_AREA = 0.02     # barcode_region 小目标判定阈值
DUP_IOU = 0.90               # 重复 / 高度重叠框 IoU 阈值

# 问题类型 -> (严重级别, 中文说明)
ISSUE_TYPES = {
    "label_parse_error": ("error", "标签格式错误（字段数不为 5 / 类别非整数等）"),
    "invalid_class": ("error", "错误类别 ID（不在 0..3）"),
    "invalid_coord": ("error", "非法坐标（非数字 / NaN / Inf / 超出 [0,1] / 框越界）"),
    "invalid_size": ("error", "宽高 <= 0"),
    "abnormal_area": ("error", "异常面积（< 0.0002 或 > 0.95）"),
    "abnormal_aspect": ("error", "极端长宽比（> 20 或 < 0.05；barcode_region 放宽）"),
    "duplicate_box": ("error", "重复 / 高度重叠框（IoU >= 0.90）"),
    "image_label_mismatch": ("error", "图片与标签不匹配（缺失其中一方）"),
    "corrupt_image": ("error", "损坏图片（文件头非法 / 解码失败 / 尺寸为 0）"),
    "cross_split_group_leak": ("error", "跨 split 分组泄漏（同一 group 出现在多个 split）"),
    "empty_label": ("info", "空标签文件（允许作为背景图，单独计数）"),
    "duplicate_hash": ("warning", "图片内容哈希重复（可能重复采集或跨 split 泄漏）"),
}
ERROR_TYPES = {k for k, (sev, _) in ISSUE_TYPES.items() if sev == "error"}

# 可选依赖探测
try:
    import cv2  # type: ignore
except Exception:
    cv2 = None
try:
    import numpy as np  # type: ignore
except Exception:
    np = None

SOF_MARKERS = set(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #

def get_group_id(stem: str, fallback: str) -> str:
    """取双下划线之前的分组 ID；无双下划线则退回父目录名。"""
    return stem.split("__", 1)[0] if "__" in stem else fallback


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """标准库解析 JPEG 头，返回 (width, height)。"""
    if len(data) < 4 or data[0:2] != b"\xff\xd8":
        return None
    i = 2
    n = len(data)
    while i + 4 <= n:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        if i + 2 > n:
            break
        seg_len = int.from_bytes(data[i:i + 2], "big")
        if seg_len < 2 or i + seg_len > n:
            return None
        if marker in SOF_MARKERS:
            if seg_len < 8:
                return None
            h = int.from_bytes(data[i + 3:i + 5], "big")
            w = int.from_bytes(data[i + 5:i + 7], "big")
            return (w, h) if w > 0 and h > 0 else None
        i += seg_len
    return None


def png_size(data: bytes) -> tuple[int, int] | None:
    """标准库解析 PNG IHDR，返回 (width, height)。"""
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    if data[12:16] != b"IHDR":
        return None
    w = int.from_bytes(data[16:20], "big")
    h = int.from_bytes(data[20:24], "big")
    return (w, h) if w > 0 and h > 0 else None


def read_image_header(path: Path) -> tuple[int, int] | None:
    """只读文件头校验图片尺寸；不做全文件解码。"""
    try:
        size = path.stat().st_size
        if size <= 0:
            return None
        head_len = min(size, 262144)  # JPEG EXIF/ICC 可能较大
        with path.open("rb") as f:
            data = f.read(head_len)
        ext = path.suffix.lower()
        if ext in (".jpg", ".jpeg"):
            dims = jpeg_size(data)
            if dims is None:
                return None
            # 检查结尾 EOI 标记（允许少量尾部填充）
            with path.open("rb") as f:
                if size > 64:
                    f.seek(max(0, size - 64))
                    tail = f.read()
                else:
                    tail = data
            if b"\xff\xd9" not in tail:
                return None
            return dims
        if ext == ".png":
            dims = png_size(data)
            if dims is None:
                return None
            with path.open("rb") as f:
                if size > 64:
                    f.seek(max(0, size - 64))
                    tail = f.read()
                else:
                    tail = data
            if b"IEND" not in tail:
                return None
            return dims
        # 其他格式：只要文件非空即交由 cv2 判定
        return (0, 0)
    except OSError:
        return None


def cv2_decode_ok(path: Path) -> bool:
    """cv2 可用时做全图解码校验；返回 False 表示损坏。"""
    if cv2 is None:
        return True
    try:
        if np is not None:
            buf = np.fromfile(str(path), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        else:
            img = cv2.imread(str(path))
        return img is not None
    except Exception:
        return False


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """输入为 (x_center, y_center, w, h)，归一化坐标。"""
    ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2
    ax2, ay2 = a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2
    bx2, by2 = b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def finite_number(token: str) -> float | None:
    try:
        v = float(token)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def empty_class_stats() -> dict[str, Any]:
    return {
        "count": 0,
        "avg_area": 0.0,
        "min_width": None,
        "max_width": None,
        "min_height": None,
        "max_height": None,
        "small_object_count": 0,
        "small_object_ratio": 0.0,
    }


def empty_split_stat() -> dict[str, Any]:
    return {
        "image_count": 0,
        "label_count": 0,
        "group_count": 0,
        "groups": [],
        "empty_label_images": 0,
        "total_instances": 0,
        "instances_by_class": {str(c): 0 for c in sorted(CLASS_NAMES)},
        "class_stats": {str(c): empty_class_stats() for c in sorted(CLASS_NAMES)},
        "barcode_small_object_ratio": 0.0,
        "issue_count": 0,
        "issues_by_type": {},
    }


def add_issue(issues: list[dict[str, Any]], split: str, file: str,
              issue_type: str, message: str, line: int | None = None) -> None:
    severity, _ = ISSUE_TYPES[issue_type]
    issues.append({
        "split": split,
        "file": file,
        "line": line,
        "type": issue_type,
        "severity": severity,
        "message": message,
    })


# --------------------------------------------------------------------------- #
# 数据采集
# --------------------------------------------------------------------------- #

def collect_split(root: Path, split: str) -> list[tuple[Path, Path, str]]:
    """返回 [(image_path, label_path, group_id), ...]，按路径排序。"""
    datasets = root / "datasets"
    pairs: list[tuple[Path, Path, str]] = []
    if split == "raw":
        raw_root = datasets / "raw"
        if not raw_root.is_dir():
            return pairs
        for batch in sorted(p for p in raw_root.iterdir() if p.is_dir()):
            img_dir = batch / "images"
            lbl_dir = batch / "labels"
            if not img_dir.is_dir():
                continue
            for img in sorted(img_dir.iterdir()):
                if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
                    continue
                lbl = lbl_dir / (img.stem + ".txt")
                pairs.append((img, lbl, get_group_id(img.stem, batch.name)))
    else:
        img_dir = datasets / "images" / split
        lbl_dir = datasets / "labels" / split
        if not img_dir.is_dir():
            return pairs
        for img in sorted(img_dir.iterdir()):
            if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl = lbl_dir / (img.stem + ".txt")
            pairs.append((img, lbl, get_group_id(img.stem, img_dir.name)))
    return pairs


# --------------------------------------------------------------------------- #
# 校验主流程
# --------------------------------------------------------------------------- #

def validate_split(root: Path, split: str, issues: list[dict[str, Any]],
                   hash_map: dict[str, list[str]]) -> dict[str, Any]:
    stat = empty_split_stat()
    pairs = collect_split(root, split)
    groups: set[str] = set()
    # 每个类别用于累计宽高/面积统计的中间量
    sum_area: dict[int, float] = defaultdict(float)
    min_w: dict[int, float] = {}
    max_w: dict[int, float] = {}
    min_h: dict[int, float] = {}
    max_h: dict[int, float] = {}
    small_count: dict[int, int] = defaultdict(int)

    for img, lbl, group in pairs:
        rel_img = os.path.relpath(img, root).replace("\\", "/")
        rel_lbl = os.path.relpath(lbl, root).replace("\\", "/")
        stat["image_count"] += 1
        groups.add(group)

        # 1. 图片完整性 + 哈希
        dims = read_image_header(img)
        if dims is None or not cv2_decode_ok(img):
            add_issue(issues, split, rel_img, "corrupt_image",
                      "图片文件头非法、截断或 cv2 解码失败")
        h = sha256_file(img)
        hash_map.setdefault(h, []).append(f"{split}:{rel_img}")

        # 2. 图片-标签匹配
        if not lbl.is_file():
            add_issue(issues, split, rel_img, "image_label_mismatch",
                      f"缺少对应标签文件 {rel_lbl}")
            continue
        stat["label_count"] += 1

        try:
            raw_bytes = lbl.read_bytes()
            text = raw_bytes.decode("utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            add_issue(issues, split, rel_lbl, "label_parse_error",
                      f"标签读取或 UTF-8 解码失败：{exc}")
            continue

        lines = [(no, line.strip()) for no, line in enumerate(text.splitlines(), 1)
                 if line.strip()]
        if not lines:
            stat["empty_label_images"] += 1
            add_issue(issues, split, rel_lbl, "empty_label",
                      "空标签文件（按背景图处理，允许存在）")
            continue

        boxes: list[tuple[int, tuple[float, float, float, float], int]] = []
        for line_no, line in lines:
            parts = line.split()
            if len(parts) != 5:
                add_issue(issues, split, rel_lbl, "label_parse_error",
                          f"应为 5 个字段，实际 {len(parts)} 个：{line[:80]}", line_no)
                continue
            cid_raw, *coord_raw = parts
            try:
                cid = int(cid_raw)
                if str(cid) != cid_raw.lstrip("+"):
                    raise ValueError("类别 ID 必须为整数")
            except ValueError:
                add_issue(issues, split, rel_lbl, "invalid_class",
                          f"非法类别 ID：{cid_raw}", line_no)
                continue
            if cid not in VALID_CLASS_IDS:
                add_issue(issues, split, rel_lbl, "invalid_class",
                          f"类别 ID {cid} 不在 0..3", line_no)
                continue

            vals = [finite_number(t) for t in coord_raw]
            if any(v is None for v in vals):
                add_issue(issues, split, rel_lbl, "invalid_coord",
                          f"坐标含非数字 / NaN / Inf：{line[:80]}", line_no)
                continue
            x, y, w, h = vals  # type: ignore[misc]
            if any(abs(v) > 1.0 + EPS for v in (x, y, w, h)):
                add_issue(issues, split, rel_lbl, "invalid_coord",
                          f"坐标超出 [0,1]：{line[:80]}", line_no)
                continue
            if w <= 0 or h <= 0:
                add_issue(issues, split, rel_lbl, "invalid_size",
                          f"宽或高 <= 0：w={w:.6g}, h={h:.6g}", line_no)
                continue
            x1, x2 = x - w / 2, x + w / 2
            y1, y2 = y - h / 2, y + h / 2
            if x1 < -EPS or x2 > 1.0 + EPS or y1 < -EPS or y2 > 1.0 + EPS:
                add_issue(issues, split, rel_lbl, "invalid_coord",
                          f"框越界：x∈[{x1:.5f},{x2:.5f}], y∈[{y1:.5f},{y2:.5f}]", line_no)
                continue

            area = w * h
            if area < MIN_AREA:
                add_issue(issues, split, rel_lbl, "abnormal_area",
                          f"面积过小 {area:.6f} < {MIN_AREA}", line_no)
            elif area > MAX_AREA:
                add_issue(issues, split, rel_lbl, "abnormal_area",
                          f"面积过大 {area:.6f} > {MAX_AREA}", line_no)

            aspect = w / h
            max_asp = BARCODE_MAX_ASPECT if cid == 2 else MAX_ASPECT
            min_asp = BARCODE_MIN_ASPECT if cid == 2 else MIN_ASPECT
            if aspect > max_asp or aspect < min_asp:
                add_issue(issues, split, rel_lbl, "abnormal_aspect",
                          f"极端长宽比 {aspect:.3g}（允许 [{min_asp:g},{max_asp:g}]）", line_no)

            boxes.append((cid, (x, y, w, h), line_no))

            # 统计
            stat["total_instances"] += 1
            stat["instances_by_class"][str(cid)] += 1
            sum_area[cid] += area
            min_w[cid] = min(min_w[cid], w) if cid in min_w else w
            max_w[cid] = max(max_w[cid], w) if cid in max_w else w
            min_h[cid] = min(min_h[cid], h) if cid in min_h else h
            max_h[cid] = max(max_h[cid], h) if cid in max_h else h
            if cid == 2 and area < SMALL_OBJECT_AREA:
                small_count[2] += 1
                small_count[-1] += 1  # 用于分母（仅 barcode）

        # 3. 重复 / 高度重叠框
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                ov = iou(boxes[i][1], boxes[j][1])
                if ov >= DUP_IOU:
                    add_issue(issues, split, rel_lbl, "duplicate_box",
                              f"第 {boxes[i][2]} 行与第 {boxes[j][2]} 行高度重叠 "
                              f"(IoU={ov:.3f})", boxes[j][2])

    # 4. 孤立标签文件（无对应图片）
    img_stems = {img.stem for img, _, _ in pairs}
    if split == "raw":
        raw_root = root / "datasets" / "raw"
        if raw_root.is_dir():
            for batch in sorted(p for p in raw_root.iterdir() if p.is_dir()):
                lbl_dir = batch / "labels"
                if not lbl_dir.is_dir():
                    continue
                cur_stems = {img.stem for img, _, _ in pairs
                             if img.parent.parent.name == batch.name}
                for lbl in sorted(lbl_dir.iterdir()):
                    if lbl.is_file() and lbl.suffix.lower() == ".txt" and lbl.stem not in cur_stems:
                        add_issue(issues, split,
                                  os.path.relpath(lbl, root).replace("\\", "/"),
                                  "image_label_mismatch", "存在标签文件但缺少对应图片")
    else:
        lbl_dir = root / "datasets" / "labels" / split
        if lbl_dir.is_dir():
            for lbl in sorted(lbl_dir.iterdir()):
                if lbl.is_file() and lbl.suffix.lower() == ".txt" and lbl.stem not in img_stems:
                    add_issue(issues, split,
                              os.path.relpath(lbl, root).replace("\\", "/"),
                              "image_label_mismatch", "存在标签文件但缺少对应图片")

    # 汇总每类统计
    for cid in sorted(CLASS_NAMES):
        c = stat["class_stats"][str(cid)]
        cnt = stat["instances_by_class"][str(cid)]
        c["count"] = cnt
        c["avg_area"] = round(sum_area[cid] / cnt, 6) if cnt else 0.0
        c["min_width"] = round(min_w[cid], 6) if cid in min_w else None
        c["max_width"] = round(max_w[cid], 6) if cid in max_w else None
        c["min_height"] = round(min_h[cid], 6) if cid in min_h else None
        c["max_height"] = round(max_h[cid], 6) if cid in max_h else None
        c["small_object_count"] = small_count[2] if cid == 2 else 0
        c["small_object_ratio"] = (
            round(small_count[2] / cnt, 6) if cid == 2 and cnt else 0.0
        )
    stat["barcode_small_object_ratio"] = stat["class_stats"]["2"]["small_object_ratio"]
    stat["groups"] = sorted(groups)
    stat["group_count"] = len(groups)
    stat["issue_count"] = sum(1 for it in issues if it["split"] == split)
    stat["issues_by_type"] = dict(sorted(
        Counter(it["type"] for it in issues if it["split"] == split).items()
    ))
    return stat


def merge_overall(splits_stats: dict[str, dict[str, Any]]) -> dict[str, Any]:
    overall = empty_split_stat()
    all_groups: set[str] = set()
    sum_area: dict[int, float] = defaultdict(float)
    min_w: dict[int, float] = {}
    max_w: dict[int, float] = {}
    min_h: dict[int, float] = {}
    max_h: dict[int, float] = {}
    for st in splits_stats.values():
        overall["image_count"] += st["image_count"]
        overall["label_count"] += st["label_count"]
        overall["empty_label_images"] += st["empty_label_images"]
        overall["total_instances"] += st["total_instances"]
        overall["issue_count"] += st["issue_count"]
        all_groups.update(st["groups"])
        for k, v in st["issues_by_type"].items():
            overall["issues_by_type"][k] = overall["issues_by_type"].get(k, 0) + v
        for cid_s, cnt in st["instances_by_class"].items():
            overall["instances_by_class"][cid_s] += cnt
            cid = int(cid_s)
            cs = st["class_stats"][cid_s]
            sum_area[cid] += cs["avg_area"] * cnt
            for key, dmin, dmax in (("min_width", min_w, max_w), ("min_height", min_h, max_h)):
                val = cs[key]
                if val is not None:
                    dmin[cid] = min(dmin[cid], val) if cid in dmin else val
                    dmax[cid] = max(dmax[cid], val) if cid in dmax else val
    for cid in sorted(CLASS_NAMES):
        c = overall["class_stats"][str(cid)]
        cnt = overall["instances_by_class"][str(cid)]
        c["count"] = cnt
        c["avg_area"] = round(sum_area[cid] / cnt, 6) if cnt else 0.0
        c["min_width"] = round(min_w[cid], 6) if cid in min_w else None
        c["max_width"] = round(max_w[cid], 6) if cid in max_w else None
        c["min_height"] = round(min_h[cid], 6) if cid in min_h else None
        c["max_height"] = round(max_h[cid], 6) if cid in max_h else None
        if cid == 2:
            c["small_object_count"] = sum(
                st["class_stats"]["2"]["small_object_count"] for st in splits_stats.values()
            )
            c["small_object_ratio"] = round(c["small_object_count"] / cnt, 6) if cnt else 0.0
    overall["barcode_small_object_ratio"] = overall["class_stats"]["2"]["small_object_ratio"]
    overall["groups"] = sorted(all_groups)
    overall["group_count"] = len(all_groups)
    return overall


def check_leakage(splits_stats: dict[str, dict[str, Any]],
                  issues: list[dict[str, Any]]) -> dict[str, Any]:
    """当同时校验 train/val/test 时检查跨 split 的 group 泄漏。"""
    check_names = [s for s in ("train", "val", "test") if s in splits_stats]
    owner: dict[str, list[str]] = defaultdict(list)
    for s in check_names:
        for g in splits_stats[s]["groups"]:
            owner[g].append(s)
    overlaps = {g: ss for g, ss in sorted(owner.items()) if len(ss) > 1}
    for g, ss in overlaps.items():
        add_issue(issues, "all", f"group:{g}", "cross_split_group_leak",
                  f"分组 {g} 同时出现在 {', '.join(ss)}，存在数据泄漏")
    return {"checked_splits": check_names, "passed": not overlaps,
            "overlapping_groups": overlaps}


# --------------------------------------------------------------------------- #
# 报告输出
# --------------------------------------------------------------------------- #

def build_markdown(result: dict[str, Any], max_listed: int = 50) -> str:
    overall = result["overall"]
    lines = [
        "# 数据集质量校验与统计报告",
        "",
        f"- 生成时间：{result['generated_at']}",
        f"- 校验范围：`{result['split']}`",
        f"- 项目根目录：`{result['root']}`",
        f"- 类别定义："
        + "，".join(f"{k}={v}" for k, v in result["class_names"].items()),
        f"- 总体结论：**{'通过（无错误）' if result['error_count'] == 0 else '发现 ' + str(result['error_count']) + ' 个错误'}**"
        f"（问题总数 {overall['issue_count']}，其中 info/警告 "
        f"{overall['issue_count'] - result['error_count']}）",
        "",
        "## 1. 总览统计",
        "",
        "| 指标 | 数值 |",
        "| --- | ---: |",
        f"| 图片数 | {overall['image_count']} |",
        f"| 标签文件数 | {overall['label_count']} |",
        f"| 分组数（group_id） | {overall['group_count']} |",
        f"| 总实例数 | {overall['total_instances']} |",
        f"| 空标签图（背景图） | {overall['empty_label_images']} |",
        f"| barcode_region 小目标占比（面积 < {SMALL_OBJECT_AREA}） | {overall['barcode_small_object_ratio']:.2%} |",
        f"| 问题总数 | {overall['issue_count']} |",
        "",
        "## 2. 各划分（split）统计与类别分布",
        "",
    ]
    for split, st in result["splits"].items():
        dist = "，".join(f"{CLASS_NAMES[int(k)]}={v}" for k, v in st["instances_by_class"].items())
        lines += [
            f"### {split}",
            "",
            f"图片数 {st['image_count']}｜标签数 {st['label_count']}｜分组数 "
            f"{st['group_count']}｜实例数 {st['total_instances']}｜空标签图 "
            f"{st['empty_label_images']}｜问题数 {st['issue_count']}",
            "",
            f"类别分布：{dist}",
            "",
        ]
    lines += ["## 3. 各类别实例数与框几何统计（归一化坐标）", "",
              "| 类别 | 实例数 | 平均面积 | 最小宽 | 最大宽 | 最小高 | 最大高 | 小目标数(面积<0.02) | 小目标占比 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for cid in sorted(CLASS_NAMES):
        c = overall["class_stats"][str(cid)]
        fmt = lambda v: "-" if v is None else f"{v:.5f}"
        lines.append(
            f"| {cid}={CLASS_NAMES[cid]} | {c['count']} | {c['avg_area']:.6f} | "
            f"{fmt(c['min_width'])} | {fmt(c['max_width'])} | {fmt(c['min_height'])} | "
            f"{fmt(c['max_height'])} | {c['small_object_count']} | {c['small_object_ratio']:.2%} |"
        )
    lines += ["", "## 4. 检查项汇总", "", "| 检查项 | 级别 | 数量 | 说明 |",
              "| --- | --- | ---: | --- |"]
    for k, (sev, desc) in ISSUE_TYPES.items():
        cnt = overall["issues_by_type"].get(k, 0)
        lines.append(f"| `{k}` | {sev} | {cnt} | {desc} |")

    leak = result.get("leakage")
    if leak is not None:
        lines += ["", f"跨 split 分组泄漏检查：{'通过' if leak['passed'] else '未通过'}"]
        if not leak["passed"]:
            lines.append("泄漏分组：" + ", ".join(leak["overlapping_groups"].keys()))

    dup_hashes = result["duplicate_hashes"]
    lines += ["", f"## 5. 重复图片哈希（共 {len(dup_hashes)} 组）", ""]
    if dup_hashes:
        for item in dup_hashes[:20]:
            lines.append(f"- `{item['hash'][:16]}…`：{', '.join(item['files'])}")
        if len(dup_hashes) > 20:
            lines.append(f"- 其余 {len(dup_hashes) - 20} 组详见 JSON 报告")
    else:
        lines.append("未发现重复图片内容。")

    lines += ["", f"## 6. 问题清单（前 {min(len(result['issues']), max_listed)} 条 / 共 {len(result['issues'])} 条）", ""]
    if result["issues"]:
        lines += ["| split | 级别 | 类型 | 文件 | 行号 | 说明 |",
                  "| --- | --- | --- | --- | ---: | --- |"]
        for it in result["issues"][:max_listed]:
            file_s = it["file"].replace("|", "\\|")
            msg_s = str(it["message"]).replace("|", "\\|")
            lines.append(f"| {it['split']} | {it['severity']} | `{it['type']}` | "
                         f"{file_s} | {it['line'] or '-'} | {msg_s} |")
        if result["issues_truncated"]:
            lines.append("")
            lines.append(f"> 问题明细已截断至前 {max_listed} 条，完整计数见第 4 节与 JSON 报告。")
    else:
        lines.append("无问题。")

    lines += [
        "",
        "## 7. 解读提示",
        "",
        "- 空标签图按背景图允许存在，仅单独计数；若背景图占比过高，建议检查采集与标注流程。",
        "- `duplicate_hash` 为警告，可能来自同场景连拍；若跨 split 出现重复内容，需重点排查泄漏。",
        "- 数据量目标（药盒 1500~2500、药瓶 1000~1500、条码 1500~2500、收纳格 1000~1500 实例）"
        "是规划参考，非硬性门槛；先保证标注正确与分组无泄漏，再逐步扩量。",
        "- `barcode_region` 为细长小目标，长宽比阈值已放宽，并以归一化面积 < 0.02 统计小目标占比。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="YOLO 药品取放视觉数据集质量校验与统计")
    parser.add_argument("--split", default="all", choices=["all", "raw", "train", "val", "test"],
                        help="校验范围，默认 all（同时校验 raw 与 train/val/test）")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="项目根目录，默认脚本所在 scripts 的上一级")
    parser.add_argument("--json-out", type=Path, default=None,
                        help="结构化统计 JSON 输出路径，默认 results/metrics/dataset_stats.json")
    parser.add_argument("--md-out", type=Path, default=None,
                        help="中文 Markdown 报告输出路径，默认 results/metrics/dataset_report.md")
    parser.add_argument("--max-issues", type=int, default=500,
                        help="JSON/Markdown 中保留的问题明细上限，默认 500")
    parser.add_argument("--strict", action="store_true",
                        help="存在 error 级问题时以非零退出码结束")
    args = parser.parse_args()

    root = args.root.resolve()
    json_out = (args.json_out or root / "results" / "metrics" / "dataset_stats.json").resolve()
    md_out = (args.md_out or root / "results" / "metrics" / "dataset_report.md").resolve()

    splits = ["raw", "train", "val", "test"] if args.split == "all" else [args.split]
    issues: list[dict[str, Any]] = []
    hash_map: dict[str, list[str]] = defaultdict(list)
    splits_stats: dict[str, dict[str, Any]] = {}
    for sp in splits:
        splits_stats[sp] = validate_split(root, sp, issues, hash_map)

    # raw 与 train/val/test 之间的同一文件复制属正常现象，不计为重复；
    # 仅报告原始素材内部重复、划分结果内部重复或跨 split 的内容重复。
    duplicate_hashes = []
    for h, files in sorted(hash_map.items()):
        if len(files) <= 1:
            continue
        raw_files = [f for f in files if f.startswith("raw:")]
        split_files = [f for f in files if not f.startswith("raw:")]
        if len(raw_files) == 1 and len(split_files) == 1:
            continue
        duplicate_hashes.append({"hash": h, "count": len(files), "files": files})
    for item in duplicate_hashes:
        add_issue(issues, "all", item["files"][0], "duplicate_hash",
                  f"相同图片内容出现 {item['count']} 次：" + ", ".join(item["files"]))

    leakage = None
    if args.split == "all" or set(splits) >= {"train", "val", "test"}:
        leakage = check_leakage(splits_stats, issues)

    overall = merge_overall(splits_stats)
    overall["issue_count"] = len(issues)
    overall["issues_by_type"] = dict(sorted(Counter(it["type"] for it in issues).items()))
    error_count = sum(1 for it in issues if it["severity"] == "error")

    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "root": str(root).replace("\\", "/"),
        "split": args.split,
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "thresholds": {
            "min_area": MIN_AREA, "max_area": MAX_AREA,
            "max_aspect": MAX_ASPECT, "min_aspect": MIN_ASPECT,
            "barcode_max_aspect": BARCODE_MAX_ASPECT, "barcode_min_aspect": BARCODE_MIN_ASPECT,
            "barcode_small_object_area": SMALL_OBJECT_AREA,
            "duplicate_iou": DUP_IOU,
        },
        "cv2_decode_enabled": cv2 is not None and np is not None,
        "overall": overall,
        "splits": splits_stats,
        "duplicate_hashes": duplicate_hashes,
        "leakage": leakage,
        "error_count": error_count,
        "issues_truncated": len(issues) > args.max_issues,
        "issues": issues[:args.max_issues],
    }

    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md_out.write_text(build_markdown(result), encoding="utf-8")

    # 标准输出可读摘要
    print("=" * 68)
    print(f"数据集校验报告  范围: {args.split}  时间: {result['generated_at']}")
    print("=" * 68)
    print(f"图片数: {overall['image_count']}   标签数: {overall['label_count']}   "
          f"分组数: {overall['group_count']}   实例数: {overall['total_instances']}")
    print(f"空标签图(背景): {overall['empty_label_images']}   "
          f"barcode 小目标占比: {overall['barcode_small_object_ratio']:.2%}")
    print("-" * 68)
    for cid in sorted(CLASS_NAMES):
        c = overall["class_stats"][str(cid)]
        dist = " / ".join(f"{sp}:{splits_stats[sp]['instances_by_class'][str(cid)]}"
                          for sp in splits)
        print(f"  {cid} {CLASS_NAMES[cid]:<16} 实例 {c['count']:>6}  平均面积 "
              f"{c['avg_area']:.5f}  [{dist}]")
    print("-" * 68)
    for sp, st in splits_stats.items():
        print(f"  [{sp:<5}] 图片 {st['image_count']:>6}  分组 {st['group_count']:>5}  "
              f"实例 {st['total_instances']:>6}  问题 {st['issue_count']:>5}")
    print("-" * 68)
    print(f"问题总数: {len(issues)}（错误 {error_count}，"
          f"警告/提示 {len(issues) - error_count}）")
    if overall["issues_by_type"]:
        print("分类统计: " + ", ".join(f"{k}={v}" for k, v in overall["issues_by_type"].items()))
    if leakage is not None:
        print("跨 split 分组泄漏检查: " + ("通过" if leakage["passed"] else "未通过"))
    for it in issues[:20]:
        print(f"  [{it['severity']}] {it['type']} @ {it['file']}"
              + (f":{it['line']}" if it['line'] else "") + f" -> {it['message']}")
    if len(issues) > 20:
        print(f"  ... 其余 {len(issues) - 20} 条详见报告")
    print("-" * 68)
    print(f"JSON: {json_out}")
    print(f"MD:   {md_out}")
    print("结论: " + ("校验通过" if error_count == 0 else f"发现 {error_count} 个错误"))
    print("=" * 68)

    if args.strict and error_count > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
