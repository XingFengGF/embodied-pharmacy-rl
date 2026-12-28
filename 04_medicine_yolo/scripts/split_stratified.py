"""按类别分层的确定性划分，保证 train/val/test 每类都有足够实例。

与 split_dataset.py 的区别：后者按 group 数量比例盲目分配 + 类别平衡评分，
在类别极度不均衡（药盒 263 / 药瓶 47 / 条码 10）时会把稀缺类全推到 val/test，
导致训练集学不到稀缺类。本脚本按"每个类别内部按 70/20/10 分 group"来划分。

用法：python scripts/split_stratified.py [--dry-run]
"""
import argparse
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "datasets" / "raw"
OUT_IMG = ROOT / "datasets" / "images"
OUT_LBL = ROOT / "datasets" / "labels"
MANIFEST = ROOT / "runtime" / "split_manifest.json"
SPLITS = ("train", "val", "test")
RATIOS = {"train": 0.7, "val": 0.2, "test": 0.1}
SEED = 42


def group_id(stem: str, fallback: str) -> str:
    return stem.split("__", 1)[0] if "__" in stem else fallback


def collect():
    """返回 groups[gid] = [(img, lbl)], 以及 gclass[gid] = 主类别。"""
    groups = {}
    for batch in sorted(RAW.iterdir()):
        if not batch.is_dir():
            continue
        img_dir, lbl_dir = batch / "images", batch / "labels"
        if not img_dir.is_dir():
            continue
        for img in sorted(img_dir.glob("*.jpg")):
            lbl = lbl_dir / (img.stem + ".txt")
            if not lbl.is_file():
                print(f"[WARN] 缺标签: {img}", file=sys.stderr)
                continue
            gid = f"{batch.name}__{group_id(img.stem, batch.name)}"
            groups.setdefault(gid, []).append((img, lbl))
    return groups


def main_class(pairs):
    c = Counter()
    for _, lbl in pairs:
        for line in lbl.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            parts = line.split()
            if parts:
                try:
                    c[int(float(parts[0]))] += 1
                except ValueError:
                    pass
    return c.most_common(1)[0][0] if c else -1, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    groups = collect()
    info = {g: main_class(p) for g, p in groups.items()}

    # 按主类别分层
    by_cls = {}
    for g, (mc, _) in info.items():
        by_cls.setdefault(mc, []).append(g)

    rng = random.Random(SEED)
    assign = {sp: [] for sp in SPLITS}
    for cid in sorted(by_cls):
        gids = sorted(by_cls[cid])
        rng.shuffle(gids)  # 确定性随机
        n = len(gids)
        n_train = max(1, round(n * RATIOS["train"])) if n >= 3 else n
        n_val = max(1, round(n * RATIOS["val"])) if n >= 5 else 0
        n_val = min(n_val, n - n_train)
        n_test = n - n_train - n_val
        assign["train"].extend(gids[:n_train])
        assign["val"].extend(gids[n_train:n_train + n_val])
        assign["test"].extend(gids[n_train + n_val:])

    # 统计每 split 每类实例
    stats = {sp: Counter() for sp in SPLITS}
    img_counts = {sp: 0 for sp in SPLITS}
    for sp in SPLITS:
        for g in assign[sp]:
            img_counts[sp] += len(groups[g])
            stats[sp].update(info[g][1])

    print("=" * 68)
    print("按类别分层划分（每类内部 70/20/10，不拆散 group）")
    print("=" * 68)
    for sp in SPLITS:
        detail = "，".join(f"{c}={n}" for c, n in sorted(stats[sp].items()))
        print(f"  [{sp:5s}] groups={len(assign[sp]):2d}  images={img_counts[sp]:3d}  instances={sum(stats[sp].values()):3d}  ({detail})")
    print("=" * 68)

    # 校验：每类在每个 split 都有实例（除 storage_slot 本就为 0）
    problem = []
    for cid in sorted(by_cls):
        for sp in SPLITS:
            if stats[sp].get(cid, 0) == 0:
                problem.append(f"类别{cid} 在 {sp} 无实例")
    if problem:
        print("[WARN] " + "; ".join(problem))
    else:
        print("[OK] 所有类别在 train/val/test 均有实例")

    if args.dry_run:
        print("dry-run：未复制文件、未写入清单。")
        return 0

    for sp in SPLITS:
        (OUT_IMG / sp).mkdir(parents=True, exist_ok=True)
        (OUT_LBL / sp).mkdir(parents=True, exist_ok=True)
        for g in assign[sp]:
            for img, lbl in groups[g]:
                shutil.copy2(img, OUT_IMG / sp / img.name)
                shutil.copy2(lbl, OUT_LBL / sp / lbl.name)

    manifest = {
        "seed": SEED, "ratios": RATIOS, "stratified_by_class": True,
        "assign": {sp: assign[sp] for sp in SPLITS},
        "stats": {sp: dict(stats[sp]) for sp in SPLITS},
        "image_counts": img_counts,
        "total_images": sum(img_counts.values()),
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"清单: {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
