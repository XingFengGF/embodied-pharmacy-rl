#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导入真实图片与人工标注到 raw 数据集布局（严格按 group 分组、SHA256 去重、绝不伪造标签）。

支持三种导入方式：
1. 目录批量导入：--src <图片目录> --batch <batch_id> --group <group_id>
   可选 --label-dir / --xml-dir 提供同名 YOLO txt 或 Pascal VOC XML 标注。
2. 单张图片导入：--src <图片文件> --batch <batch_id> --group <group_id> [--label-dir ...]
3. CSV 清单导入：--manifest <csv 路径>，列 image_path, group, [label_path]
   label_path 可为 Pascal VOC .xml 或 YOLO .txt；group 列覆盖 --group。

输出布局（共享约定）：
    <out>/<batch_id>/images/G<group_id>__<seq>.jpg
    <out>/<batch_id>/labels/G<group_id>__<seq>.txt
默认 --out datasets/raw，即 datasets/raw/<batch_id>/images/...
若 --out 的末级目录名与 --batch 相同，则直接视作 batch 目录，避免重复嵌套。

标签处理：
- Pascal VOC XML 按固定类别映射转换为 YOLO 归一化格式（5 列、6 位小数、UTF-8）。
- 已有 YOLO txt 经合法性校验后原样规范化复制。
- 未找到标注文件时默认跳过该图片；仅当显式传入 --allow-empty-label 时才写入空 txt。
- 图片按原始字节 SHA256 去重，扫描 <out> 下已有图片，避免跨批次重复入库。

运行示例（路径含中文逗号时必须加双引号）：
    python "<PROJECT_ROOT>/04_medicine_yolo/scripts/collect_data.py" \
        --src "<LOCAL_PATH>" --batch real_20261222 --group 1 \
        --xml-dir "<LOCAL_PATH>" --out "<PROJECT_ROOT>/04_medicine_yolo/datasets/raw"
    python "<PROJECT_ROOT>/04_medicine_yolo/scripts/collect_data.py" \
        --manifest "<LOCAL_PATH>" --batch real_20261222
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

# 固定类别映射（顺序即 class_id），与 docs/数据标注规范.md 一致
CLASS_NAMES = {
    0: "medicine_box",
    1: "medicine_bottle",
    2: "barcode_region",
    3: "storage_slot",
}
# XML 中 <name> 到 class_id 的映射（大小写不敏感，附少量中文别名）
XML_NAME_TO_ID = {}
for _cid, _name in CLASS_NAMES.items():
    XML_NAME_TO_ID[_name.lower()] = _cid
XML_NAME_TO_ID.update({
    "药盒": 0, "药品纸盒": 0, "药瓶": 1, "塑料瓶": 1,
    "条码": 2, "条形码": 2, "条码区域": 2,
    "收纳格": 3, "格位": 3, "收纳格位": 3,
})
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def sha256_file(path: Path) -> str:
    """计算文件原始字节的 SHA256。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_group(value: str) -> str:
    """规范化 group_id：允许 'G1' / 'g01' / '001' / '1'，统一为纯数字字符串。"""
    s = str(value).strip()
    if s[:1] in ("G", "g"):
        s = s[1:]
    if not s.isdigit():
        raise ValueError(f"非法 group_id: {value!r}（需为数字，可带 G 前缀）")
    return str(int(s))


def read_image_size(path: Path) -> tuple[int, int] | None:
    """用 cv2 读取图像宽高，用于 XML 缺少 <size> 时的换算。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    return w, h


def xml_to_yolo(xml_path: Path, width: int, height: int) -> tuple[list[tuple[int, float, float, float, float]], int]:
    """解析 Pascal VOC XML 为归一化 YOLO 标签；返回 (标签列表, 未知类别数)。"""
    tree = ET.parse(str(xml_path))
    root = tree.getroot()
    size = root.find("size")
    if size is not None:
        w_el, h_el = size.find("width"), size.find("height")
        if w_el is not None and h_el is not None:
            try:
                width, height = int(float(w_el.text)), int(float(h_el.text))
            except (TypeError, ValueError):
                pass
    if width <= 0 or height <= 0:
        return [], 0
    boxes, unknown = [], 0
    for obj in root.findall("object"):
        name_el = obj.find("name")
        bb = obj.find("bndbox")
        if name_el is None or name_el.text is None or bb is None:
            continue
        cid = XML_NAME_TO_ID.get(name_el.text.strip().lower())
        if cid is None:
            unknown += 1
            print(f"  [警告] {xml_path.name}: 未知类别 '{name_el.text.strip()}'，已跳过该框（不猜测类别）")
            continue
        try:
            xmin = float(bb.findtext("xmin"))
            ymin = float(bb.findtext("ymin"))
            xmax = float(bb.findtext("xmax"))
            ymax = float(bb.findtext("ymax"))
        except (TypeError, ValueError):
            continue
        xmin, xmax = sorted((xmin, xmax))
        ymin, ymax = sorted((ymin, ymax))
        xmin, ymin = max(0.0, xmin), max(0.0, ymin)
        xmax, ymax = min(float(width), xmax), min(float(height), ymax)
        bw, bh = xmax - xmin, ymax - ymin
        if bw <= 0 or bh <= 0:
            continue
        xc = (xmin + xmax) / (2.0 * width)
        yc = (ymin + ymax) / (2.0 * height)
        boxes.append((cid, xc, yc, bw / width, bh / height))
    return boxes, unknown


def parse_yolo_txt(txt_path: Path) -> tuple[list[tuple[int, float, float, float, float]], int]:
    """校验并解析已有 YOLO txt；返回 (合法标签列表, 非法行数)。"""
    boxes, bad = [], 0
    for raw_line in txt_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 5:
            bad += 1
            continue
        try:
            cid = int(parts[0])
            xc, yc, bw, bh = (float(v) for v in parts[1:])
        except ValueError:
            bad += 1
            continue
        if cid not in CLASS_NAMES or not all(np.isfinite(v) for v in (xc, yc, bw, bh)):
            bad += 1
            continue
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            bad += 1
            continue
        boxes.append((cid, xc, yc, bw, bh))
    return boxes, bad


def format_yolo_lines(boxes: list[tuple[int, float, float, float, float]]) -> str:
    """输出规范化 YOLO 标签文本，按 class_id、x_center 排序。"""
    ordered = sorted(boxes, key=lambda b: (b[0], b[1]))
    return "".join(
        f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n" for cid, xc, yc, bw, bh in ordered
    )


def find_label_for_image(img_path: Path, label_dir: Path | None,
                         xml_dir: Path | None) -> Path | None:
    """按图片 stem 在指定目录中查找同名 .xml / .txt 标注。"""
    stem = img_path.stem
    candidates = []
    if xml_dir is not None:
        candidates.extend([xml_dir / f"{stem}.xml", xml_dir / f"{stem}.XML"])
    if label_dir is not None:
        candidates.extend([label_dir / f"{stem}.xml", label_dir / f"{stem}.XML",
                           label_dir / f"{stem}.txt", label_dir / f"{stem}.TXT"])
    for c in candidates:
        if c.is_file():
            return c
    return None


def scan_existing_hashes(root: Path) -> set[str]:
    """扫描 raw 根目录已有图片，构建 SHA256 集合以跨批次去重。"""
    hashes: set[str] = set()
    if not root.is_dir():
        return hashes
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            try:
                hashes.add(sha256_file(p))
            except OSError:
                pass
    return hashes


def next_seq(images_dir: Path, group: str) -> int:
    """返回该分组下一个可用序号（从 1 开始）。"""
    best = 0
    prefix = f"G{group}__"
    if images_dir.is_dir():
        for p in images_dir.glob(f"{prefix}*"):
            tail = p.stem[len(prefix):]
            if tail.isdigit():
                best = max(best, int(tail))
    return best + 1


def iter_source_images(src: Path, recursive: bool) -> list[Path]:
    """枚举源图片（jpg/jpeg/png），按路径排序保证可复现。"""
    if src.is_file():
        return [src] if src.suffix.lower() in IMAGE_EXTS else []
    if not src.is_dir():
        return []
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in src.glob(pattern)
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="导入真实图片与标注（LabelImg XML / YOLO txt）到 raw 布局，SHA256 去重")
    ap.add_argument("--src", help="源图片目录或单张图片路径")
    ap.add_argument("--batch", default="collected", help="批次 ID（默认 collected）")
    ap.add_argument("--group", default="1", help="分组 ID，如 1 / G01（默认 1）")
    ap.add_argument("--out", default="datasets/raw",
                    help="raw 根目录（默认 datasets/raw），输出 <out>/<batch>/{images,labels}")
    ap.add_argument("--label-dir", help="同名 YOLO txt / Pascal VOC XML 标注目录")
    ap.add_argument("--xml-dir", help="同名 Pascal VOC XML 标注目录（优先于 --label-dir）")
    ap.add_argument("--manifest", help="CSV 清单：image_path, group, [label_path]")
    ap.add_argument("--recursive", action="store_true", help="递归扫描 --src 子目录")
    ap.add_argument("--allow-empty-label", action="store_true",
                    help="无对应标注文件时导入图片并写空 txt（默认跳过，绝不伪造标签）")
    args = ap.parse_args(argv)

    if not args.manifest and not args.src:
        ap.error("必须提供 --src 或 --manifest")
    if args.manifest and not Path(args.manifest).is_file():
        ap.error(f"清单文件不存在: {args.manifest}")
    if args.src and not Path(args.src).exists():
        ap.error(f"源路径不存在: {args.src}")

    batch = args.batch.strip()
    if not batch or "/" in batch or "\\" in batch:
        ap.error("--batch 不能为空且不能包含路径分隔符")
    raw_root = Path(args.out)
    batch_dir = raw_root if raw_root.name == batch else raw_root / batch
    img_dir, lbl_dir = batch_dir / "images", batch_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes = scan_existing_hashes(raw_root)
    label_dir = Path(args.label_dir) if args.label_dir else None
    xml_dir = Path(args.xml_dir) if args.xml_dir else None
    if label_dir and not label_dir.is_dir():
        ap.error(f"--label-dir 不存在: {label_dir}")
    if xml_dir and not xml_dir.is_dir():
        ap.error(f"--xml-dir 不存在: {xml_dir}")

    # 构造待导入任务列表：(图片路径, group_id, 显式标注文件路径或 None)
    tasks: list[tuple[Path, str, Path | None]] = []
    if args.manifest:
        manifest_path = Path(args.manifest)
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            required = {"image_path", "group"}
            if not reader.fieldnames or not required.issubset({c.strip() for c in reader.fieldnames}):
                ap.error(f"CSV 必须包含列: {', '.join(sorted(required))}")
            for row in reader:
                clean = {k.strip(): (v.strip() if isinstance(v, str) else "") for k, v in row.items() if k}
                img_raw, grp_raw = clean.get("image_path", ""), clean.get("group", "")
                if not img_raw or not grp_raw:
                    print(f"[警告] 清单中存在空 image_path/group 行，已跳过: {clean}")
                    continue
                p = Path(img_raw)
                if not p.is_absolute():
                    p = (manifest_path.parent / p).resolve()
                lb_raw = clean.get("label_path", "")
                lb = None
                if lb_raw:
                    lb = Path(lb_raw)
                    if not lb.is_absolute():
                        lb = (manifest_path.parent / lb).resolve()
                tasks.append((p, normalize_group(grp_raw), lb))
    else:
        default_group = normalize_group(args.group)
        for p in iter_source_images(Path(args.src), args.recursive):
            tasks.append((p, default_group, None))

    stats = {
        "scanned": len(tasks), "imported": 0, "dup": 0, "missing": 0,
        "invalid": 0, "xml": 0, "txt": 0, "empty": 0,
        "unknown_classes": 0, "bad_lines": 0,
    }
    class_counts = {cid: 0 for cid in CLASS_NAMES}
    groups_seen: set[str] = set()
    seq_cache: dict[str, int] = {}

    for img_path, group, explicit_label in tasks:
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            stats["invalid"] += 1
            print(f"[警告] 图片不存在或格式不支持，跳过: {img_path}")
            continue
        digest = sha256_file(img_path)
        if digest in seen_hashes:
            stats["dup"] += 1
            continue
        # 定位标注文件：显式指定优先，其次按目录同名匹配
        label_path = explicit_label
        if label_path is not None and not label_path.is_file():
            print(f"[警告] 清单指定的标注文件不存在: {label_path}")
            label_path = None
        if label_path is None and (label_dir or xml_dir):
            label_path = find_label_for_image(img_path, label_dir, xml_dir)
        if label_path is None:
            if not args.allow_empty_label:
                stats["missing"] += 1
                print(f"[警告] 无标注且未开启 --allow-empty-label，跳过: {img_path.name}")
                continue
            boxes = []
            stats["empty"] += 1
        elif label_path.suffix.lower() == ".xml":
            dims = read_image_size(img_path)
            boxes, unknown = xml_to_yolo(label_path, dims[0] if dims else 0, dims[1] if dims else 0)
            stats["xml"] += 1
            stats["unknown_classes"] += unknown
        elif label_path.suffix.lower() == ".txt":
            boxes, bad = parse_yolo_txt(label_path)
            stats["txt"] += 1
            stats["bad_lines"] += bad
            if bad:
                print(f"[警告] {label_path.name}: 跳过 {bad} 行非法 YOLO 标签")
        else:
            stats["invalid"] += 1
            print(f"[警告] 不支持的标注格式，跳过: {label_path}")
            continue

        if group not in seq_cache:
            seq_cache[group] = next_seq(img_dir, group)
        seq = seq_cache[group]
        seq_cache[group] = seq + 1
        stem = f"G{group}__{seq:04d}"
        dst_img = img_dir / f"{stem}.jpg"
        dst_lbl = lbl_dir / f"{stem}.txt"
        # 统一以 jpg 归档：读取后以高质量 JPEG 写出，保证图像内容不丢失且后缀一致
        data = np.fromfile(str(img_path), dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            stats["invalid"] += 1
            print(f"[警告] 图像解码失败，跳过: {img_path}")
            continue
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            stats["invalid"] += 1
            print(f"[警告] 图像编码失败，跳过: {img_path}")
            continue
        final_digest = hashlib.sha256(buf.tobytes()).hexdigest()
        if final_digest in seen_hashes:
            stats["dup"] += 1
            continue
        dst_img.write_bytes(buf.tobytes())
        dst_lbl.write_text(format_yolo_lines(boxes), encoding="utf-8")
        # 同时记录源文件与归档后字节的 hash，防止同字节副本绕过去重
        seen_hashes.add(digest)
        seen_hashes.add(final_digest)
        for cid, *_ in boxes:
            class_counts[cid] += 1
        groups_seen.add(group)
        stats["imported"] += 1

    print("=" * 56)
    print("真实数据导入完成")
    print(f"输出目录      : {batch_dir}")
    print(f"扫描条目      : {stats['scanned']}")
    print(f"成功导入      : {stats['imported']} 张（分组 {len(groups_seen)} 个: "
          f"{', '.join('G' + g for g in sorted(groups_seen, key=int)) or '无'}）")
    print(f"重复跳过      : {stats['dup']}（SHA256 去重）")
    print(f"缺标注跳过    : {stats['missing']}（绝不伪造标签；空标注导入 {stats['empty']} 张）")
    print(f"异常跳过      : {stats['invalid']}  未知类别框 {stats['unknown_classes']}  "
          f"非法标签行 {stats['bad_lines']}")
    print(f"标注来源      : Pascal VOC XML {stats['xml']} 份，YOLO txt {stats['txt']} 份")
    print("各类实例数    :")
    for cid, name in CLASS_NAMES.items():
        print(f"  {cid}={name:<18} {class_counts[cid]}")
    print("=" * 56)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
