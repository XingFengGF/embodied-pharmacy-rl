#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按 group_id 整组划分 YOLO 数据集（防泄漏），仅使用 Python 标准库。

原始素材目录约定：
    datasets/raw/<batch_id>/images/G<group_id>__<seq>.jpg
    datasets/raw/<batch_id>/labels/G<group_id>__<seq>.txt

输出目录约定：
    datasets/images/{train,val,test}/<原文件名>
    datasets/labels/{train,val,test}/<原文件名>
    runtime/split_manifest.json

用法示例：
    python scripts/split_dataset.py --seed 42
    python scripts/split_dataset.py --train 0.7 --val 0.2 --clean
    python scripts/split_dataset.py --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

CLASS_NAMES = {0: "medicine_box", 1: "medicine_bottle", 2: "barcode_region", 3: "storage_slot"}
VALID_CLASS_IDS = set(CLASS_NAMES)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def get_group_id(stem: str, fallback: str) -> str:
    """双下划线之前的分组 ID；若无 '__' 则使用父目录名（batch_id）。"""
    return stem.split("__", 1)[0] if "__" in stem else fallback


def parse_class_counts(label_path: Path) -> tuple[dict[int, int], list[str]]:
    """统计标签文件中各合法类别的实例数，并返回警告列表。"""
    counts: dict[int, int] = defaultdict(int)
    warnings: list[str] = []
    try:
        text = label_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        warnings.append(f"{label_path.name}: 标签读取失败 {exc}")
        return counts, warnings
    for no, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            warnings.append(f"{label_path.name}:{no}: 字段数不为 5，已忽略")
            continue
        try:
            cid = int(parts[0])
        except ValueError:
            warnings.append(f"{label_path.name}:{no}: 非法类别 ID {parts[0]}，已忽略")
            continue
        if cid in VALID_CLASS_IDS:
            counts[cid] += 1
        else:
            warnings.append(f"{label_path.name}:{no}: 类别 ID {cid} 不在 0..3，已忽略")
    return dict(counts), warnings


def collect_raw(root: Path, raw_dir: Path) -> tuple[dict[str, list[tuple[Path, Path]]], list[str]]:
    """收集 raw/<batch_id>/images 下的图片及其标签，按 group_id 归并。"""
    groups: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    warnings: list[str] = []
    if not raw_dir.is_dir():
        return groups, [f"原始素材目录不存在：{raw_dir}"]
    batches = sorted(p for p in raw_dir.iterdir() if p.is_dir())
    if not batches:
        return groups, [f"原始素材目录下没有 batch 子目录：{raw_dir}"]
    for batch in batches:
        img_dir = batch / "images"
        lbl_dir = batch / "labels"
        if not img_dir.is_dir():
            continue
        for img in sorted(img_dir.iterdir()):
            if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl = lbl_dir / (img.stem + ".txt")
            if not lbl.is_file():
                warnings.append(f"缺少标签文件，跳过：{os.path.relpath(lbl, root)}")
                continue
            gid = get_group_id(img.stem, batch.name)
            groups[gid].append((img, lbl))
    return groups, warnings


def target_group_counts(total: int, train: float, val: float, test: float) -> dict[str, int]:
    n_train = int(round(total * train))
    n_val = int(round(total * val))
    n_test = total - n_train - n_val
    # 小样本时保证各 split 尽可能非空
    if total >= 3:
        for sp in SPLITS:
            cnt = {"train": n_train, "val": n_val, "test": n_test}[sp]
            if cnt <= 0 and (train if sp == "train" else val if sp == "val" else test) > 0:
                donor = max(SPLITS, key=lambda s: {"train": n_train, "val": n_val, "test": n_test}[s])
                if donor != sp and {"train": n_train, "val": n_val, "test": n_test}[donor] > 1:
                    if sp == "train":
                        n_train += 1
                    elif sp == "val":
                        n_val += 1
                    else:
                        n_test += 1
                    if donor == "train":
                        n_train -= 1
                    elif donor == "val":
                        n_val -= 1
                    else:
                        n_test -= 1
    return {"train": n_train, "val": n_val, "test": n_test}


def balance_score(split_cls: dict[str, Counter], global_class: dict[int, int],
                  ratios: dict[str, float]) -> float:
    """评分越低越好：类别比例接近目标 + 尽量让四类在每个 split 均有分布。"""
    score = 0.0
    for sp in SPLITS:
        cls_totals = split_cls[sp]
        total = sum(cls_totals.values())
        for cid in sorted(CLASS_NAMES):
            prop = cls_totals[cid] / total if total else 0.0
            score += (prop - ratios[sp]) ** 2
            if cls_totals[cid] == 0 and global_class.get(cid, 0) > 0:
                score += 10.0  # 强惩罚：尽量保证四类在每个 split 都有分布
    return score


def apply_swap(split_cls: dict[str, Counter], a: str, b: str,
               ga: str, gb: str, group_counts: dict[str, dict[int, int]]) -> None:
    """增量更新两个 split 的类别计数（交换 ga 与 gb）。"""
    for cid, cnt in group_counts[ga].items():
        split_cls[a][cid] -= cnt
        split_cls[b][cid] += cnt
    for cid, cnt in group_counts[gb].items():
        split_cls[b][cid] -= cnt
        split_cls[a][cid] += cnt


def assign_groups(group_ids: list[str], group_counts: dict[str, dict[int, int]],
                  ratios: dict[str, float], seed: int) -> dict[str, list[str]]:
    """固定种子确定性洗牌 + 保持每组规模的交换优化，绝不拆散同一 group。"""
    rng = random.Random(seed)
    ordered = sorted(group_ids)
    rng.shuffle(ordered)
    targets = target_group_counts(len(ordered), ratios["train"], ratios["val"], ratios["test"])
    assignment: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    cursor = 0
    for sp in SPLITS:
        assignment[sp] = ordered[cursor:cursor + targets[sp]]
        cursor += targets[sp]

    global_class = Counter()
    split_cls: dict[str, Counter] = {sp: Counter() for sp in SPLITS}
    for gid in ordered:
        for cid, cnt in group_counts[gid].items():
            global_class[cid] += cnt
    for sp in SPLITS:
        for gid in assignment[sp]:
            split_cls[sp].update(group_counts[gid])

    best = balance_score(split_cls, global_class, ratios)
    # 确定性交换候选：在不改变各 split 组数的前提下优化类别覆盖与比例
    max_attempts = min(30000, max(2000, len(ordered) * 20))
    for _ in range(max_attempts):
        a, b = rng.sample(SPLITS, 2)
        if not assignment[a] or not assignment[b]:
            continue
        ia = rng.randrange(len(assignment[a]))
        ib = rng.randrange(len(assignment[b]))
        ga, gb = assignment[a][ia], assignment[b][ib]
        apply_swap(split_cls, a, b, ga, gb, group_counts)
        cur = balance_score(split_cls, global_class, ratios)
        if cur + 1e-12 < best:
            best = cur
            assignment[a][ia], assignment[b][ib] = gb, ga
        else:
            apply_swap(split_cls, a, b, gb, ga, group_counts)
    for sp in SPLITS:
        assignment[sp].sort()
    return assignment


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_no_leakage(out_images: Path, out_labels: Path, root: Path) -> tuple[dict[str, set[str]], dict[str, Any]]:
    """从实际输出目录复核 group 集合互不相交、图片标签一一对应、无跨 split 重复文件。"""
    split_groups: dict[str, set[str]] = {}
    hash_owner: dict[str, list[str]] = defaultdict(list)
    issues: list[str] = []
    for sp in SPLITS:
        img_dir = out_images / sp
        lbl_dir = out_labels / sp
        if not img_dir.is_dir():
            split_groups[sp] = set()
            issues.append(f"缺少输出图片目录：{img_dir}")
            continue
        groups: set[str] = set()
        for img in sorted(img_dir.iterdir()):
            if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
                continue
            groups.add(get_group_id(img.stem, sp))
            if not (lbl_dir / (img.stem + ".txt")).is_file():
                issues.append(f"{sp}: 缺少标签 {os.path.relpath(lbl_dir / (img.stem + '.txt'), root)}")
            hash_owner[sha256_file(img)].append(f"{sp}/{img.name}")
        split_groups[sp] = groups

    overlaps: dict[str, list[str]] = {}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            common = sorted(split_groups.get(a, set()) & split_groups.get(b, set()))
            if common:
                overlaps[f"{a}∩{b}"] = common
                issues.append(f"分组泄漏 {a} 与 {b} 共享 group: {', '.join(common[:20])}")
    cross_hash = {h: files for h, files in hash_owner.items()
                  if len({f.split("/", 1)[0] for f in files}) > 1}
    if cross_hash:
        issues.append(f"发现 {len(cross_hash)} 个跨 split 的相同图片内容（哈希重复）")
    return split_groups, {"passed": not issues, "overlaps": overlaps,
                          "cross_split_duplicate_hashes": len(cross_hash), "issues": issues}


def clean_dirs(out_images: Path, out_labels: Path) -> int:
    removed = 0
    for sp in SPLITS:
        for base in (out_images / sp, out_labels / sp):
            if not base.is_dir():
                continue
            for item in base.iterdir():
                if item.is_file():
                    item.unlink()
                    removed += 1
    return removed


def main() -> int:
    parser = argparse.ArgumentParser(description="按 group_id 整组划分 YOLO 数据集（防泄漏）")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="项目根目录，默认 scripts 的上一级")
    parser.add_argument("--raw-dir", type=Path, default=None,
                        help="原始素材目录，默认 datasets/raw（相对 --root）")
    parser.add_argument("--out-images-dir", type=Path, default=None,
                        help="输出图片根目录，默认 datasets/images")
    parser.add_argument("--out-labels-dir", type=Path, default=None,
                        help="输出标签根目录，默认 datasets/labels")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="清单输出路径，默认 runtime/split_manifest.json")
    parser.add_argument("--train", type=float, default=0.7, help="训练集比例，默认 0.7")
    parser.add_argument("--val", type=float, default=0.2, help="验证集比例，默认 0.2")
    parser.add_argument("--seed", type=int, default=42, help="确定性洗牌种子，默认 42")
    parser.add_argument("--clean", action="store_true", help="划分前清空目标 split 目录中的文件")
    parser.add_argument("--dry-run", action="store_true", help="仅输出划分计划，不复制文件、不写清单")
    args = parser.parse_args()

    root = args.root.resolve()
    def resolve_path(value: Path | None, default: str) -> Path:
        p = value if value is not None else Path(default)
        return (p if p.is_absolute() else root / p).resolve()

    raw_dir = resolve_path(args.raw_dir, "datasets/raw")
    out_images = resolve_path(args.out_images_dir, "datasets/images")
    out_labels = resolve_path(args.out_labels_dir, "datasets/labels")
    manifest_path = resolve_path(args.manifest, "runtime/split_manifest.json")

    test = 1.0 - args.train - args.val
    ratios = {"train": args.train, "val": args.val, "test": test}
    if any(v < 0 for v in ratios.values()) or not (0 < args.train < 1 and 0 < args.val < 1) or test <= 0:
        print("错误：比例参数非法，需满足 train>0、val>0、train+val<1", file=sys.stderr)
        return 2

    groups, warnings = collect_raw(root, raw_dir)
    for w in warnings[:30]:
        print(f"[警告] {w}")
    if len(warnings) > 30:
        print(f"[警告] 另有 {len(warnings) - 30} 条警告")
    if not groups:
        print(f"错误：在 {raw_dir} 下未找到可用图片-标签对，请先生成原始数据。", file=sys.stderr)
        return 1

    group_counts: dict[str, dict[int, int]] = {}
    for gid, pairs in groups.items():
        total = Counter()
        for _, lbl in pairs:
            cnts, w = parse_class_counts(lbl)
            warnings.extend(w)
            total.update(cnts)
        group_counts[gid] = dict(total)

    assignment = assign_groups(sorted(groups.keys()), group_counts, ratios, args.seed)

    # 划分前防泄漏校验（基于计划）
    owners: dict[str, list[str]] = defaultdict(list)
    for sp in SPLITS:
        for gid in assignment[sp]:
            owners[gid].append(sp)
    planned_leaks = {g: ss for g, ss in owners.items() if len(ss) > 1}
    if planned_leaks:
        print(f"错误：划分计划存在分组泄漏：{list(planned_leaks.items())[:10]}", file=sys.stderr)
        return 1

    def split_summary(sp: str) -> dict[str, Any]:
        gids = assignment[sp]
        cls = Counter()
        n_img = 0
        for gid in gids:
            n_img += len(groups[gid])
            for cid, cnt in group_counts[gid].items():
                cls[cid] += cnt
        return {
            "group_count": len(gids),
            "image_count": n_img,
            "instances_by_class": {str(c): cls.get(c, 0) for c in sorted(CLASS_NAMES)},
            "total_instances": sum(cls.values()),
            "groups": gids,
        }

    summaries = {sp: split_summary(sp) for sp in SPLITS}

    print("=" * 64)
    print(f"分组确定性划分（seed={args.seed}）  目标比例 "
          f"train={args.train:.2f} / val={args.val:.2f} / test={test:.2f}")
    print("=" * 64)
    print(f"分组总数: {len(groups)}  图片总数: {sum(len(v) for v in groups.values())}")
    for sp in SPLITS:
        s = summaries[sp]
        dist = "，".join(f"{CLASS_NAMES[int(k)]}={v}" for k, v in s["instances_by_class"].items())
        print(f"  [{sp:<5}] groups={s['group_count']:<5} images={s['image_count']:<6} "
              f"instances={s['total_instances']:<6} ({dist})")
    print("=" * 64)

    if args.dry_run:
        print("dry-run：未复制文件、未写入清单。")
        return 0

    if args.clean:
        removed = clean_dirs(out_images, out_labels)
        print(f"--clean：已清理目标 split 目录中的 {removed} 个文件")

    for sp in SPLITS:
        (out_images / sp).mkdir(parents=True, exist_ok=True)
        (out_labels / sp).mkdir(parents=True, exist_ok=True)
        copied = 0
        for gid in assignment[sp]:
            for img, lbl in groups[gid]:
                shutil.copy2(img, out_images / sp / img.name)
                shutil.copy2(lbl, out_labels / sp / lbl.name)
                copied += 1
        print(f"已复制 {sp}: {copied} 对图片-标签")

    # 划分后复核（基于实际输出文件）
    _, check = verify_no_leakage(out_images, out_labels, root)
    if not check["passed"]:
        print("错误：输出目录防泄漏复核未通过：", file=sys.stderr)
        for msg in check["issues"]:
            print("  - " + msg, file=sys.stderr)
        return 1

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "ratios": {k: round(v, 6) for k, v in ratios.items()},
        "root": str(root).replace("\\", "/"),
        "raw_dir": str(raw_dir).replace("\\", "/"),
        "group_count": len(groups),
        "image_count": sum(len(v) for v in groups.values()),
        "group_assignment": {gid: next(sp for sp in SPLITS if gid in assignment[sp])
                             for gid in sorted(groups.keys())},
        "splits": summaries,
        "leakage_check": check,
        "warnings": warnings[:200],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("防泄漏复核：通过（train/val/test 的 group 集合互不相交，无跨 split 重复图片）")
    print(f"清单: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
