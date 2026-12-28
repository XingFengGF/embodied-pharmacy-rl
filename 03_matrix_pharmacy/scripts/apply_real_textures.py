# -*- coding: utf-8 -*-
r"""Replace procedural medicine textures with REAL packaging photos.

Put your photos (jpg/png, well-lit, straight-on, packaging fills most of the frame) into
    raw/real_packaging/
and name them either:
    box_01.jpg ... box_18.jpg        (maps to medicine_box_XX.png)
    bottle_01.jpg ... bottle_10.jpg  (maps to medicine_bottle_XX.png)
or just any name with a `box_` / `bottle_` prefix (assigned to the next free variant).

Run:  python scripts\apply_real_textures.py
Then overwrite happens in place (same filenames + UV layout), no rebuild needed.
Re-running gen_textures.py would overwrite them again, so keep your photos.

Box atlas layout (1536x1024, 3 cols x 2 rows, each cell 512x512):
    row0: front | back | left      row1: right | top | bottom
Bottle atlas (1024x512): two label panels at x=36..488 and x=536..988, y=84..436;
    cap color patch at u 0.925..0.995, v 0.895..0.985 (image rows ~0.895H..0.985H).
"""
import os, sys
from PIL import Image, ImageDraw, ImageFilter

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(PROJ, 'assets', 'visual', 'textures')
SRC = os.path.join(PROJ, 'raw', 'real_packaging')


def cover(img, w, h):
    """resize + center-crop to fill (w, h)."""
    iw, ih = img.size
    k = max(w / iw, h / ih)
    img = img.resize((max(1, int(iw * k + 0.5)), max(1, int(ih * k + 0.5))), Image.LANCZOS)
    x = (img.size[0] - w) // 2
    y = (img.size[1] - h) // 2
    return img.crop((x, y, x + w, y + h))


def avg_color(img):
    small = img.resize((1, 1), Image.BILINEAR).getpixel((0, 0))
    return small[:3]


def make_box_atlas(photo):
    W, H, CW, CH = 1536, 1024, 512, 512
    atlas = Image.new('RGB', (W, H), (245, 245, 242))
    p = cover(photo.convert('RGB'), CW, CH)
    base = avg_color(p)
    # front: photo as-is
    atlas.paste(p, (0, 0))
    # back / sides: blurred+darkened photo (still looks printed, keeps color identity)
    soft = p.filter(ImageFilter.GaussianBlur(18))
    soft = Image.blend(soft, Image.new('RGB', (CW, CH), base), 0.35)
    for c, r in ((1, 0), (2, 0), (0, 1)):
        atlas.paste(soft, (c * CW, r * CH))
    # top: photo with slight zoom; bottom: solid tint + small barcode strip
    atlas.paste(cover(photo.convert('RGB'), CW, CH), (1 * CW, 1 * CH))
    tint = Image.new('RGB', (CW, CH), tuple(int(v * 0.92) for v in base))
    d = ImageDraw.Draw(tint)
    import random
    random.seed(5)
    bx = 90
    while bx < CW - 90:
        wbar = random.choice([2, 3, 4, 6])
        d.rectangle([bx, 360, bx + wbar, 440], fill=(30, 30, 34))
        bx += wbar + random.choice([2, 3, 4])
    atlas.paste(tint, (2 * CW, 1 * CH))
    return atlas


def make_bottle_atlas(photo):
    W, H = 1024, 512
    p = cover(photo.convert('RGB'), 452, 352)
    base = avg_color(p)
    plastic = tuple(min(255, int(v * 0.35 + 255 * 0.65)) for v in base)
    atlas = Image.new('RGB', (W, H), plastic)
    for px in (36, 536):
        atlas.paste(p, (px, 84))
    d = ImageDraw.Draw(atlas)
    d.rectangle([int(0.925 * W), int(0.895 * H), int(0.995 * W), int(0.985 * H)], fill=base)
    return atlas


def main():
    if not os.path.isdir(SRC):
        os.makedirs(SRC, exist_ok=True)
        print('NO_PHOTOS: put real packaging photos into', SRC)
        return
    files = sorted(f for f in os.listdir(SRC) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')))
    if not files:
        print('NO_PHOTOS: put real packaging photos into', SRC)
        return
    done = []
    next_box, next_bottle = 1, 1
    for f in files:
        low = f.lower()
        stem = os.path.splitext(f)[0]
        img = Image.open(os.path.join(SRC, f))
        if low.startswith('bottle_'):
            try:
                idx = int(''.join(ch for ch in stem.split('_', 1)[1] if ch.isdigit()))
            except ValueError:
                idx = next_bottle
            idx = max(1, min(10, idx))
            next_bottle = idx + 1
            out = make_bottle_atlas(img)
            name = 'medicine_bottle_%02d.png' % idx
        elif low.startswith('box_'):
            try:
                idx = int(''.join(ch for ch in stem.split('_', 1)[1] if ch.isdigit()))
            except ValueError:
                idx = next_box
            idx = max(1, min(18, idx))
            next_box = idx + 1
            out = make_box_atlas(img)
            name = 'medicine_box_%02d.png' % idx
        else:
            continue
        out.save(os.path.join(TEX, name))
        done.append((f, name))
    print('APPLIED %d real packaging photos:' % len(done))
    for a, b in done:
        print('  %-24s -> %s' % (a, b))
    if not done:
        print('  (no file started with box_ or bottle_)')


if __name__ == '__main__':
    main()
