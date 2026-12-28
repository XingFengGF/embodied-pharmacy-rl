# -*- coding: utf-8 -*-
r"""Photometric augmentation for the auto-collected YOLO dataset (Pillow only, system Python).

Reads  <dataset>/images/{train,val}/*.jpg  + matching labels, writes augmented copies
       <dataset>/images/{train,val}/aug_*.jpg + <dataset>/labels/{train,val}/aug_*.txt
Each source image gets N augmented variants: brightness / contrast / color temperature /
Gaussian blur / sensor noise / JPEG re-compression, combined randomly.

Run:  python scripts\augment_yolo_dataset.py [--dataset sim_dataset] [--copies 2] [--seed 7]
"""
import os, sys, json, random, argparse
from PIL import Image, ImageEnhance, ImageFilter


def augment(img, rng):
    img = img.convert('RGB')
    # brightness & contrast
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.75, 1.25))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.25))
    # color temperature: scale R/B channels slightly
    r, g, b = img.split()
    kr, kb = rng.uniform(0.92, 1.08), rng.uniform(0.92, 1.08)
    r = r.point(lambda v: min(255, int(v * kr)))
    b = b.point(lambda v: min(255, int(v * kb)))
    img = Image.merge('RGB', (r, g, b))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.85, 1.15))
    # gaussian blur (motion/defocus)
    if rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.1)))
    # sensor noise
    if rng.random() < 0.8:
        n = Image.effect_noise(img.size, rng.uniform(6, 18)).convert('L')
        img = Image.blend(img, Image.merge('RGB', (n, n, n)), rng.uniform(0.04, 0.12))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'sim_dataset'))
    ap.add_argument('--copies', type=int, default=2)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--quality', type=int, default=85)
    args = ap.parse_args()
    ds = os.path.abspath(args.dataset)
    rng = random.Random(args.seed)
    stats = {}
    for split in ('train', 'val'):
        idir = os.path.join(ds, 'images', split)
        ldir = os.path.join(ds, 'labels', split)
        # drop old augmented copies to keep runs idempotent
        for f in os.listdir(idir):
            if f.startswith('aug_'):
                os.remove(os.path.join(idir, f))
        for f in os.listdir(ldir):
            if f.startswith('aug_'):
                os.remove(os.path.join(ldir, f))
        srcs = sorted(f for f in os.listdir(idir) if f.endswith('.jpg') and not f.startswith('aug_'))
        n = 0
        for f in srcs:
            stem = os.path.splitext(f)[0]
            lbl = os.path.join(ldir, stem + '.txt')
            if not os.path.exists(lbl):
                continue
            img = Image.open(os.path.join(idir, f))
            for k in range(args.copies):
                out = augment(img, rng)
                astem = 'aug%d_%s' % (k, stem)
                out.save(os.path.join(idir, astem + '.jpg'), quality=args.quality)
                with open(lbl, 'r', encoding='utf-8') as fi, open(os.path.join(ldir, astem + '.txt'), 'w', encoding='utf-8') as fo:
                    fo.write(fi.read())
                n += 1
        stats[split] = {'source': len(srcs), 'augmented': n}
    print('AUGMENT_OK', json.dumps(stats))


if __name__ == '__main__':
    main()
