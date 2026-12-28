#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-04: A/B evaluation of clutter_ft5 (deployed) vs clutter_ft6 on an isolated test split.

Both weights are evaluated with the exact same ultralytics val settings on a test split
that never participated in ft5/ft6 training or epoch-wise validation
(configs/data_clutter_holdout.yaml, 160 images). In addition to overall/per-class mAP,
the script performs a paired per-image detection comparison (IoU 0.5, same conf threshold)
with a bootstrap 95% CI on the F1 difference and lists the largest regressions.

Run on the Hub host with YOLO GPU environment (NOT on the no-GPU machine, NOT over SMB):

  & '<YOLO_PY>' scripts/eval_clutter_ab.py `
    --weights-a models/checkpoints_clutter_ft5/best.torchscript `
    --weights-b models/checkpoints_clutter_ft6/best.pt `
    --data configs/data_clutter_holdout.yaml --out-dir results/metrics/t04_ft5_vs_ft6
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _box_xyxy(b):
    b = list(b)
    if len(b) != 4:
        return None
    x, y, w, h = map(float, b)
    if w <= x or h <= y:  # xyxy convention
        return (x, y, max(x, w), max(y, h))
    return (x, y, x + w, y + h)


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0


def _load_coco_json(path: Path):
    if not path.is_file():
        return []
    obj = json.loads(path.read_text(encoding='utf-8'))
    if isinstance(obj, dict):
        obj = obj.get('annotations', obj.get('predictions', []))
    return obj if isinstance(obj, list) else []


def _per_image_scores(preds, gts, conf, iou_thr=0.5):
    """Greedy per-image, per-class TP/FP/FN at a fixed confidence threshold."""
    by_img_gt, by_img_pred = {}, {}
    for a in gts:
        bb = _box_xyxy(a.get('bbox') or a.get('box') or [])
        if bb is None:
            continue
        by_img_gt.setdefault(str(a.get('image_id')), []).append((int(a.get('category_id', 0)), bb))
    for a in preds:
        sc = float(a.get('score', 1.0))
        if sc < conf:
            continue
        bb = _box_xyxy(a.get('bbox') or a.get('box') or [])
        if bb is None:
            continue
        by_img_pred.setdefault(str(a.get('image_id')), []).append(
            (int(a.get('category_id', 0)), bb, sc))
    scores = {}
    for img_id in set(by_img_gt) | set(by_img_pred):
        g = by_img_gt.get(img_id, [])
        p = sorted(by_img_pred.get(img_id, []), key=lambda x: -x[2])
        tp = fp = 0
        used = set()
        for cat, bb, _ in p:
            best = None
            for j, (gc, gbb) in enumerate(g):
                if j in used or gc != cat:
                    continue
                iou = _iou(bb, gbb)
                if iou >= iou_thr and (best is None or iou > best[0]):
                    best = (iou, j)
            if best is not None:
                tp += 1
                used.add(best[1])
            else:
                fp += 1
        fn = max(0, len(g) - tp)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 1e-9 else 0.0
        scores[img_id] = {'tp': tp, 'fp': fp, 'fn': fn, 'precision': prec,
                          'recall': rec, 'f1': f1}
    return scores


def _bootstrap_ci(diffs, n_boot=2000, seed=0):
    d = np.asarray(diffs, dtype=float)
    if len(d) < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return {'mean': round(float(d.mean()), 4),
            'ci_low': round(float(np.percentile(means, 2.5)), 4),
            'ci_high': round(float(np.percentile(means, 97.5)), 4),
            'n': len(d)}


def _measure_speed(model, imgsz, device, repeats):
    import cv2
    import torch
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(5):
        model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
    if torch.cuda.is_available() and str(device) != 'cpu':
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
        if torch.cuda.is_available() and str(device) != 'cpu':
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {'mean_inference_ms': round(float(np.mean(times)), 2),
            'p95_inference_ms': round(float(np.percentile(times, 95)), 2),
            'peak_vram_mb': round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 1)
            if torch.cuda.is_available() and str(device) != 'cpu' else 0.0}


def _eval_one(tag, weights, args):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    out = Path(args.out_dir) / tag
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    metrics = model.val(
        data=str(args.data), split=args.split, imgsz=args.imgsz, batch=args.batch,
        device=args.device, conf=args.conf, save_json=True, save_txt=True, plots=True,
        project=str(out), name='val',
    )
    box = metrics.box
    p_arr = list(getattr(box, 'p', []) or [])
    r_arr = list(getattr(box, 'r', []) or [])
    ap50_arr = list(getattr(box, 'ap50', []) or [])
    ap_arr = list(getattr(box, 'ap', []) or [])
    names = list(getattr(box, 'names', {}).values())
    per_class = [{'class_id': i, 'class_name': n,
                  'precision': round(float(p_arr[i]), 4) if i < len(p_arr) else None,
                  'recall': round(float(r_arr[i]), 4) if i < len(r_arr) else None,
                  'mAP50': round(float(ap50_arr[i]), 4) if i < len(ap50_arr) else None,
                  'mAP50_95': round(float(ap_arr[i]), 4) if i < len(ap_arr) else None}
                 for i, n in enumerate(names)]
    res = {
        'tag': tag, 'weights': str(weights), 'split': args.split,
        'elapsed_s': round(time.time() - t0, 1),
        'overall': {'mAP50': round(float(box.map50), 4),
                    'mAP50_95': round(float(box.map), 4),
                    'precision': round(float(np.mean(p_arr)), 4) if p_arr else None,
                    'recall': round(float(np.mean(r_arr)), 4) if r_arr else None},
        'per_class': per_class,
        'speed': _measure_speed(model, args.imgsz, args.device, args.speed_repeats),
        'val_dir': str(out / 'val'),
    }
    return res, model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights-a', required=True, help='deployed model (clutter_ft5)')
    ap.add_argument('--weights-b', required=True, help='candidate model (clutter_ft6)')
    ap.add_argument('--data', default=str(ROOT / 'configs' / 'data_clutter_holdout.yaml'))
    ap.add_argument('--split', default='test', choices=['test', 'val'])
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--device', default='0')
    ap.add_argument('--conf', type=float, default=0.001, help='ultralytics val conf')
    ap.add_argument('--paired-conf', type=float, default=0.25, help='conf for paired F1 analysis')
    ap.add_argument('--speed-repeats', type=int, default=30)
    ap.add_argument('--out-dir', default=str(ROOT / 'results' / 'metrics' / 't04_ab'))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print('[t04] out_dir =', out_dir, flush=True)
    res_a, _ = _eval_one('ft5_a', args.weights_a, args)
    res_b, _ = _eval_one('ft6_b', args.weights_b, args)
    print('[t04] A mAP50=%.4f  B mAP50=%.4f' % (
        res_a['overall']['mAP50'], res_b['overall']['mAP50']), flush=True)

    paired = None
    try:
        pa = _load_coco_json(Path(res_a['val_dir']) / 'predictions.json')
        pb = _load_coco_json(Path(res_b['val_dir']) / 'predictions.json')
        gta = _load_coco_json(Path(res_a['val_dir']) / 'gt.json')
        gtb = _load_coco_json(Path(res_b['val_dir']) / 'gt.json')
        if pa and pb and gta and gtb:
            sa = _per_image_scores(pa, gta, args.paired_conf)
            sb = _per_image_scores(pb, gtb, args.paired_conf)
            common = sorted(set(sa) & set(sb))
            diffs = [sb[k]['f1'] - sa[k]['f1'] for k in common]
            paired = {'conf': args.paired_conf, 'images': len(common),
                      'f1_a_mean': round(float(np.mean([sa[k]['f1'] for k in common])), 4),
                      'f1_b_mean': round(float(np.mean([sb[k]['f1'] for k in common])), 4),
                      'delta_f1': _bootstrap_ci(diffs)}
            with open(out_dir / 'per_image.csv', 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(['image_id', 'f1_a', 'f1_b', 'delta_f1', 'tp_a', 'fp_a', 'fn_a',
                            'tp_b', 'fp_b', 'fn_b'])
                rows = []
                for k in common:
                    a, b = sa[k], sb[k]
                    d = b['f1'] - a['f1']
                    w.writerow([k, round(a['f1'], 4), round(b['f1'], 4), round(d, 4),
                                a['tp'], a['fp'], a['fn'], b['tp'], b['fp'], b['fn']])
                    rows.append((d, k))
                rows.sort()
                paired['top_regressions'] = [{'image_id': k, 'delta_f1': round(d, 4)}
                                             for d, k in rows[:10]]
                paired['top_improvements'] = [{'image_id': k, 'delta_f1': round(d, 4)}
                                              for d, k in rows[-10:][::-1]]
        else:
            paired = {'warning': 'predictions.json / gt.json incomplete; paired analysis skipped'}
    except Exception as exc:
        paired = {'warning': 'paired analysis failed: %r' % (exc,)}

    summary = {'timestamp': datetime.now().isoformat(timespec='seconds'),
               'task': 'T-04', 'data': str(args.data), 'split': args.split,
               'imgsz': args.imgsz, 'conf': args.conf,
               'A': res_a, 'B': res_b, 'paired': paired}
    (out_dir / 'ab_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    lines = ['# T-04 YOLO 隔离测试集 A/B 报告', '',
             '- 时间：%s' % summary['timestamp'],
             '- 数据：`%s`（split=%s）' % (args.data, args.split),
             '- A（当前部署 ft5）：`%s`' % args.weights_a,
             '- B（候选 ft6）：`%s`' % args.weights_b, '',
             '| 指标 | A (ft5) | B (ft6) | Δ(B−A) |',
             '| --- | ---: | ---: | ---: |']
    for k, label in [('mAP50', 'mAP50'), ('mAP50_95', 'mAP50-95'),
                     ('precision', 'Precision'), ('recall', 'Recall')]:
        va, vb = res_a['overall'][k], res_b['overall'][k]
        d = None if va is None or vb is None else round(vb - va, 4)
        lines.append('| %s | %s | %s | %s |' % (label, va, vb, d))
    lines += ['', '## 逐类别 mAP50', '',
              '| 类别 | A | B | Δ |', '| --- | ---: | ---: | ---: |']
    for ca, cb in zip(res_a['per_class'], res_b['per_class']):
        va, vb = ca['mAP50'], cb['mAP50']
        d = None if va is None or vb is None else round(vb - va, 4)
        lines.append('| %s | %s | %s | %s |' % (ca['class_name'], va, vb, d))
    lines += ['', '## 速度与显存', '',
              '- A：%.2f ms（p95 %.2f ms，峰值 %.1f MB）' % (
                  res_a['speed']['mean_inference_ms'], res_a['speed']['p95_inference_ms'],
                  res_a['speed']['peak_vram_mb']),
              '- B：%.2f ms（p95 %.2f ms，峰值 %.1f MB）' % (
                  res_b['speed']['mean_inference_ms'], res_b['speed']['p95_inference_ms'],
                  res_b['speed']['peak_vram_mb']),
              '', '## 逐图配对 F1（conf ≥ %.2f）' % args.paired_conf, '',
              '```json', json.dumps(paired, ensure_ascii=False, indent=2), '```']
    (out_dir / 'ab_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('[t04] done -> %s' % out_dir, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
