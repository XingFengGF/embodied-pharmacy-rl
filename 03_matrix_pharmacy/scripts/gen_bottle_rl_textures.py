# -*- coding: utf-8 -*-
"""Generate RL-phase medicine-bottle textures with an unambiguous FRONT face.

Bottle body UV mapping (see build_assets.py append_cylinder / OBJ analysis):
    u = (angle mod 360) / 360 with angle = atan2(y, x) in the bottle body frame
    => u = 0.75 is local -Y (the FRONT face, facing the customer / outward from shelf)
       u = 0.25 is local +Y (the BACK face)
       u = 0.00 / 0.50 are the two side seams (local +X / -X)

The original textures (gen_textures.py) painted two identical labels side by side, so
front/back could not be told apart. Here the front half carries the main label and the
back half carries an instructions/barcode panel, so "front faces outward" is a real,
observable material property in the simulation and in the live viewer window.

Output: assets/visual/textures/rl_bottle_01.png .. rl_bottle_10.png
Run:  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts/gen_bottle_rl_textures.py
"""
from __future__ import annotations

import math
import os
import sys

from PIL import Image, ImageDraw

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)
import gen_textures as gt

OUT = os.path.join(PROJ, 'assets', 'visual', 'textures')


def make_front_panel(img, px, cn, en, spec, badge, accent, maker, appr):
    """Main product label centred at pixel column px (u = px / W)."""
    W = 1024
    d = ImageDraw.Draw(img)
    x0, x1 = px - 226, px + 226
    gt.panel(img, [x0, 84, x1, 436], 18, (253, 253, 251), outline=gt.shade(accent, 0.85), width=5)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([x0 + 14, 98, x1 - 14, 186], 12, fill=accent)
    gt.text_center(d, (x0 + 24, 102, x1 - 24, 182), cn, gt.F_CN, (255, 255, 255), max_h=58, start=66)
    gt.text_center(d, (x0 + 24, 194, x1 - 24, 232), en, gt.F_BOLD, accent, max_h=28, start=32)
    pill, ppos = gt.draw_pill(d, px, 272, 118, 44, accent, (248, 248, 246), angle=-25)
    img.paste(pill, ppos, pill)
    d = ImageDraw.Draw(img)
    gt.text_center(d, (x0 + 24, 304, x1 - 24, 350), '规格：' + spec, gt.F_CN_REG, (52, 56, 64), max_h=36, start=40)
    gt.text_center(d, (x0 + 24, 356, x1 - 24, 398), maker, gt.F_CN_REG, (110, 114, 120), max_h=28, start=32)
    gt.text_center(d, (x0 + 24, 400, x1 - 24, 430), appr, gt.F_CN_REG, (140, 144, 150), max_h=22, start=24)
    bcol = gt.badge_color(badge)
    d.rounded_rectangle([x1 - 104, 90, x1 - 12, 134], 8, fill=(255, 255, 255), outline=bcol, width=3)
    gt.text_center(d, (x1 - 100, 94, x1 - 16, 130), badge, gt.F_CN, bcol, max_h=28, start=32)
    # explicit FRONT tag so the front is unambiguous even at a glance
    d.rounded_rectangle([x0 + 14, 402, x0 + 118, 430], 6, fill=(20, 150, 80))
    gt.text_center(d, (x0 + 16, 404, x0 + 116, 428), '正面 FRONT', gt.F_CN, (255, 255, 255), max_h=20, start=22)


def make_back_panel(img, px, cn, accent, vi):
    """Instructions + barcode panel centred at pixel column px (u = px / W)."""
    d = ImageDraw.Draw(img)
    x0, x1 = px - 226, px + 226
    gt.panel(img, [x0, 84, x1, 436], 18, (250, 250, 248), outline=gt.shade(accent, 0.6), width=4)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([x0 + 16, 98, x1 - 16, 150], 10, fill=gt.shade(accent, 0.35))
    gt.text_center(d, (x0 + 24, 102, x1 - 24, 146), '说明书摘要  BACK', gt.F_CN, (255, 255, 255), max_h=34, start=38)
    lines = [
        '【成份】本品主要成分为' + cn[:4] + '。',
        '【性状】本品为澄清液体。',
        '【适应症】用于缓解相关症状。',
        '【用法用量】口服，一次10mL，',
        '一日3次，或遵医嘱。',
        '【贮藏】密封，置阴凉干燥处。',
    ]
    yy = 164
    for ln in lines:
        d.text((x0 + 28, yy), ln, font=gt.font(gt.F_CN_REG, 22), fill=(66, 70, 78))
        yy += 32
    gt.draw_barcode(d, (x0 + 46, 356, x1 - 46, 420), 100 + vi,
                    '6 9%05d %05d' % (10000 + vi * 377, 20000 + vi * 911))


def gen_rl_bottles():
    W, H = 1024, 512
    for vi, (cn, en, spec, badge, plastic, accent, mi) in enumerate(gt.BOTTLE_VARIANTS, 1):
        maker = gt.MAKERS[mi]
        appr = '国药准字H%08d' % (20000000 + vi * 6151 + 87)
        img = gt.vgrad((W, H), gt.shade(plastic, 1.02), gt.shade(plastic, 0.95))
        # side bands (u = 0 and u = 0.5, the two +-X sides): plastic with thin accent seam
        d = ImageDraw.Draw(img)
        for sx in (0, 512, 1024):
            d.line([(sx, 0), (sx, H)], fill=gt.shade(accent, 0.75), width=4)
        # FRONT at u = 0.75 -> local -Y (faces outward when bottle yaw = 0)
        make_front_panel(img, int(0.75 * W), cn, en, spec, badge, accent, maker, appr)
        # BACK at u = 0.25 -> local +Y
        make_back_panel(img, int(0.25 * W), cn, accent, vi)
        # cap colour patch: u 0.925..0.995, v 0.895..0.985 (image rows)
        d = ImageDraw.Draw(img)
        d.rectangle([int(0.925 * W), int(0.895 * H), int(0.995 * W), int(0.985 * H)], fill=accent)
        for x in range(int(0.925 * W) + 4, int(0.995 * W), 10):
            d.line([(x, int(0.895 * H) + 4), (x, int(0.985 * H) - 4)], fill=gt.shade(accent, 1.18), width=2)
        # mild cylinder shading (bright at u = 0.5, slightly darker at u = 0)
        shade_mask = Image.new('L', (W, 1))
        for x in range(W):
            shade_mask.putpixel((x, 0), int(255 * (0.88 + 0.12 * abs(math.sin(x / W * math.pi)))))
        shade_mask = shade_mask.resize((W, H))
        img = Image.composite(img, Image.new('RGB', (W, H), (30, 30, 30)), shade_mask)
        img = gt.add_noise(img, 2, 80 + vi)
        img.save(os.path.join(OUT, 'rl_bottle_%02d.png' % vi))


if __name__ == '__main__':
    gen_rl_bottles()
    print('RL_BOTTLE_TEXTURES_OK')
