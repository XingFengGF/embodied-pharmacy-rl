#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""从 MotrixSim 的药店场景自动采集 YOLO 训练数据（RGB + id-color 分割自动标注）。

思路：
  - 为每个槽位（shelf_XX_layer_YY）生成一对同机位相机：rgb 相机（出彩色图）和 seg 相机（出 id-color 图）。
  - 每张图前随机打乱药品在层板上的位置/朝向（floating base 位姿），再让物理静置若干步。
  - 用分割图的 id 反查 geom 名称（id-1 -> model.geom_names），得到 medicine_box / medicine_bottle 的可见像素，
    取外接矩形作为 YOLO bbox（天然处理遮挡/裁剪，无需人工标注、也无需相机内外参）。
  - 按槽位所属货架划分 train / val（默认 4 号货架作为 val，训练时模型没见过该货架视角）。

运行（用 motrixsim 的 venv，CPU 无头渲染，不会弹窗）：
  "<MOTRIXSIM_ROOT>\.venv\Scripts\python.exe" scripts\collect_sim_dataset.py --samples 3

输出（默认 <PROJECT_ROOT>/03_matrix_pharmacy\sim_dataset）：
  images/train/*.jpg  images/val/*.jpg  labels/train/*.txt  labels/val/*.txt
  data.yaml  collect_stats.json  _preview/*.jpg
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJ = Path(__file__).resolve().parents[1]
META_PATH = PROJ / "scene_meta.json"

CLASS_NAMES = {0: "medicine_box", 1: "medicine_bottle"}


# ----------------------------------------------------------------------------- geometry helpers
def look_at_xyaxes(pos, target):
    """Camera pose in MJCF form: xyaxes (right xyz + up xyz); camera looks along -z."""
    p = np.asarray(pos, dtype=float)
    f = np.asarray(target, dtype=float) - p
    f /= np.linalg.norm(f)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(f, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up_cam = np.cross(right, f)
    return " ".join(f"{v:.6f}" for v in (*right, *up_cam))


def build_views(meta, fovy=58.0):
    """每个槽位两个机位：俯视（overhead）和正面（front）。"""
    views = []
    for slot in meta["slots"]:
        sx, sy, sz = slot["pos"]
        name = slot["name"]
        views.append({
            "name": f"{name}_overhead",
            "slot": name,
            "shelf": int(slot["shelf"]),
            "pos": (sx, sy - 1.00, sz + 1.00),
            "target": (sx, sy + 0.02, sz + 0.04),
            "fovy": fovy,
        })
        views.append({
            "name": f"{name}_front",
            "slot": name,
            "shelf": int(slot["shelf"]),
            "pos": (sx, sy - 0.98, sz + 0.16),
            "target": (sx, sy, sz + 0.04),
            "fovy": fovy,
        })
    return views


def inject_cameras(xml_path: Path, views, tmp_path: Path):
    """在 worldbody 开头插入 rgb/seg 相机对，写出临时 xml（相对资源路径需与原 xml 同目录）。"""
    txt = xml_path.read_text(encoding="utf-8")
    marker = "<worldbody>"
    if marker not in txt:
        raise RuntimeError(f"no {marker} in {xml_path}")
    lines = ["\n    <!-- auto-collect cameras (rgb/seg pairs) -->"]
    for i, v in enumerate(views):
        xy = look_at_xyaxes(v["pos"], v["target"])
        pose = f'pos="{v["pos"][0]:.4f} {v["pos"][1]:.4f} {v["pos"][2]:.4f}" xyaxes="{xy}" fovy="{v["fovy"]}"'
        lines.append(f'    <camera name="v{i:02d}_rgb" {pose} />')
        lines.append(f'    <camera name="v{i:02d}_seg" {pose} />')
    txt = txt.replace(marker, marker + "\n".join(lines), 1)
    tmp_path.write_text(txt, encoding="utf-8")


# ----------------------------------------------------------------------------- randomization
def yaw_quat(yaw_rad):
    return [0.0, 0.0, math.sin(yaw_rad / 2.0), math.cos(yaw_rad / 2.0)]  # [x, y, z, w]


def randomize_medicines(model, data, meta, rng):
    """把 60 个药品随机摆回各自的层板上：位置/朝向随机，允许露出背面（条码面）。"""
    med_by_name = {m["name"]: m for m in meta["medicines"]}
    for slot in meta["slots"]:
        sx, sy, _sz = slot["pos"]
        top_z = slot["top_z"]
        usable_w, usable_d = slot["size"][0], slot["size"][1]
        for item in slot["items"]:
            info = med_by_name[item]
            hx, hy, hz = info["size"][0] / 2.0, info["size"][1] / 2.0, info["size"][2] / 2.0
            margin = 0.02
            x = sx + rng.uniform(-(usable_w / 2 - hx - margin), (usable_w / 2 - hx - margin))
            y = sy + rng.uniform(-(usable_d / 2 - hy - margin), (usable_d / 2 - hy - margin))
            yaw = rng.uniform(-30.0, 30.0)
            if rng.random() < 0.30:
                yaw += 180.0
            body = model.get_body(item)
            fb = body.floatingbase
            fb.set_translation(data, [x, y, top_z + hz + 0.0015])
            fb.set_rotation(data, yaw_quat(math.radians(yaw)))


# ----------------------------------------------------------------------------- capture
def capture_pixels(render, idx, data, is_seg, tries=4):
    """异步 capture：轮询 task.state 直到非 pending，再取图；并校验内容避免拿到空白帧。"""
    last_err = None
    for _ in range(tries):
        try:
            task = render.get_camera(idx).capture()
            px = None
            for _ in range(240):
                render.sync(data)
                if getattr(task, "state", "done") != "pending":
                    img = task.take_image()
                    if img is not None:
                        px = np.asarray(img.pixels)
                    break
            if px is None:
                continue
            if is_seg:
                if px.ndim == 3:
                    px = px[..., 0]
                if len(np.unique(px)) > 1:
                    return px.astype(np.int32)
            else:
                rgb = px[..., :3]
                if float(rgb.std()) > 3.0 and len(np.unique(rgb.reshape(-1, 3), axis=0)) > 200:
                    return np.ascontiguousarray(rgb)
        except Exception as e:  # noqa: BLE001
            last_err = e
        for _ in range(4):
            render.sync(data)
    raise RuntimeError(f"capture failed camera={idx} seg={is_seg} last_err={last_err}")


def parse_seg(seg_id, geom_names):
    """分割 id -> [(cls, x1, y1, x2, y2, geom_name)] 只保留药品的可见实例。"""
    boxes = []
    for v in np.unique(seg_id):
        v = int(v)
        if v <= 0:
            continue
        g = v - 1  # 渲染 id = geom_id + 1
        if not (0 <= g < len(geom_names)):
            continue
        name = geom_names[g]
        if not (name.startswith("medicine_") and name.endswith("_vis")):
            continue
        cls = 0 if name.startswith("medicine_box") else 1
        ys, xs = np.where(seg_id == v)
        if xs.size < 16:
            continue
        x1, x2, y1, y2 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        if (x2 - x1) < 3 or (y2 - y1) < 3:
            continue
        boxes.append((cls, x1, y1, x2, y2, name))
    return boxes


def to_yolo_lines(boxes, width, height):
    lines = []
    for cls, x1, y1, x2, y2, _name in boxes:
        # 像素中心坐标 -> 归一化，注意 cv/渲染坐标：像素 i 覆盖 [i, i+1)
        cx = ((x1 + x2 + 1) / 2.0) / width
        cy = ((y1 + y2 + 1) / 2.0) / height
        bw = (x2 - x1 + 1) / width
        bh = (y2 - y1 + 1) / height
        cx = min(max(cx, 0.0), 1.0)
        cy = min(max(cy, 0.0), 1.0)
        bw = min(max(bw, 0.0), 1.0)
        bh = min(max(bh, 0.0), 1.0)
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def draw_preview(rgb, boxes):
    img = rgb.copy().astype(np.float32)
    colors = {0: np.array([255, 40, 40], dtype=np.float32), 1: np.array([40, 200, 60], dtype=np.float32)}
    for cls, x1, y1, x2, y2, _n in boxes:
        col = colors[cls]
        img[y1:y2 + 1, x1:x2 + 1] = 0.55 * img[y1:y2 + 1, x1:x2 + 1] + 0.45 * col
        img[max(0, y1 - 1):y1 + 1, x1:x2 + 1] = col
        img[y2:y2 + 2, x1:x2 + 1] = col
        img[y1:y2 + 1, max(0, x1 - 1):x1 + 1] = col
        img[y1:y2 + 1, x2:x2 + 2] = col
    return np.clip(img, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Auto-collect YOLO dataset from MotrixSim pharmacy scene")
    ap.add_argument("--xml", default=str(PROJ / "mjcf" / "pharmacy_scene.xml"))
    ap.add_argument("--out", default=str(PROJ / "sim_dataset"))
    ap.add_argument("--samples", type=int, default=60, help="随机摆放的次数（每次覆盖全部机位）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--res", nargs=2, type=int, default=[640, 480], metavar=("W", "H"))
    ap.add_argument("--fovy", type=float, default=58.0)
    ap.add_argument("--val-shelves", default="4", help="作为 val 的货架号，逗号分隔；'none' 表示不分 val")
    ap.add_argument("--max-views", type=int, default=0, help="调试用：只取前 N 个机位")
    ap.add_argument("--preview", type=int, default=12, help="保存带框预览图的张数")
    ap.add_argument("--no-randomize", action="store_true", help="不随机摆放（原场景静置状态）")
    args = ap.parse_args()

    xml_path = Path(args.xml).resolve()
    out = Path(args.out).resolve()
    res_w, res_h = args.res
    val_shelves = set() if args.val_shelves.lower() == "none" else {
        int(x) for x in args.val_shelves.split(",") if x.strip()
    }

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    views = build_views(meta, fovy=args.fovy)
    if args.max_views:
        views = views[: args.max_views]

    # 清空旧输出中的 images/labels/preview（避免与上次采集混在一起）
    for sub in ("images", "labels", "_preview"):
        p = out / sub
        if p.exists():
            shutil.rmtree(p)
    for sub in ("images/train", "images/val", "labels/train", "labels/val", "_preview"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    import motrixsim as mx  # noqa: PLC0415  (motrixsim venv only)
    from motrixsim import SceneData, msd, step  # noqa: PLC0415
    from motrixsim.render import RenderApp  # noqa: PLC0415

    tmp_xml = xml_path.parent / "_collect_tmp.xml"
    inject_cameras(xml_path, views, tmp_xml)

    t0 = time.time()
    try:
        world = msd.from_file(str(tmp_xml))
        hcam_names = [c.name for c in world.hierarchy.cameras]
        assert len(hcam_names) == 2 * len(views), f"camera count {len(hcam_names)} != {2 * len(views)}"
        for i in range(len(views)):
            assert hcam_names[2 * i] == f"v{i:02d}_rgb" and hcam_names[2 * i + 1] == f"v{i:02d}_seg", hcam_names[:4]
        for idx, cam in enumerate(world.hierarchy.cameras):
            cam.render_target = msd.RenderTarget.Image
            cam.resolution = [res_w, res_h]
            if idx % 2 == 1:
                cam.segmentation = msd.Segmentation.Id
        model = world.build()
        geom_names = list(model.geom_names)

        stats = {"images": {"train": 0, "val": 0}, "boxes": {"train": {0: 0, 1: 0}, "val": {0: 0, 1: 0}},
                 "empty_images": 0, "views": [v["name"] for v in views], "res": [res_w, res_h],
                 "samples": args.samples, "seed": args.seed}
        preview_left = args.preview
        rng = random.Random(args.seed)

        with RenderApp(headless=True) as render:
            render.launch(model)
            data = SceneData(model)
            for _ in range(10):
                step(model, data)
            for _ in range(8):
                render.sync(data)

            for s in range(max(1, args.samples)):
                if not args.no_randomize:
                    randomize_medicines(model, data, meta, rng)
                    for _ in range(25):
                        step(model, data)
                for vi, v in enumerate(views):
                    split = "val" if v["shelf"] in val_shelves else "train"
                    rgb = capture_pixels(render, 2 * vi, data, is_seg=False)
                    seg = capture_pixels(render, 2 * vi + 1, data, is_seg=True)
                    boxes = parse_seg(seg, geom_names)

                    stem = f"sim_{v['name']}_{s:04d}"
                    Image.fromarray(rgb).save(out / "images" / split / f"{stem}.jpg", quality=94)
                    lines = to_yolo_lines(boxes, res_w, res_h)
                    (out / "labels" / split / f"{stem}.txt").write_text(
                        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

                    stats["images"][split] += 1
                    if not boxes:
                        stats["empty_images"] += 1
                    for cls, *_ in boxes:
                        stats["boxes"][split][cls] += 1
                    if preview_left > 0:
                        Image.fromarray(draw_preview(rgb, boxes)).save(out / "_preview" / f"{stem}.jpg", quality=90)
                        preview_left -= 1
                if (s + 1) % 5 == 0 or s == 0:
                    print(f"[collect] sample {s + 1}/{args.samples}  elapsed {time.time() - t0:.1f}s  "
                          f"train={stats['images']['train']} val={stats['images']['val']}", flush=True)
    finally:
        try:
            tmp_xml.unlink()
        except OSError:
            pass

    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 2\n"
        "name<LOCAL_PATH>"
        "  0: medicine_box\n"
        "  1: medicine_bottle\n",
        encoding="utf-8",
    )
    stats["elapsed_s"] = round(time.time() - t0, 1)
    (out / "collect_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[collect] done in {stats['elapsed_s']}s  images={stats['images']}  boxes={stats['boxes']}  "
          f"empty={stats['empty_images']}  -> {out}")


if __name__ == "__main__":
    main()
