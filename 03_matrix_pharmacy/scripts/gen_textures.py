# -*- coding: utf-8 -*-
"""Generate all procedural textures (<=2K PNG) for the pharmacy scene with Pillow.

Run with system Python (needs Pillow):
    python scripts/gen_textures.py
Outputs to assets/visual/textures/.
"""
import os, math, random
from PIL import Image, ImageDraw, ImageFont, ImageFilter

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJ, 'assets', 'visual', 'textures')
os.makedirs(OUT, exist_ok=True)

FONT_DIR = r'C:\Windows\Fonts'
F_BOLD = os.path.join(FONT_DIR, 'arialbd.ttf')
F_REG = os.path.join(FONT_DIR, 'arial.ttf')
F_CN = os.path.join(FONT_DIR, 'msyhbd.ttc')
F_CN_REG = os.path.join(FONT_DIR, 'msyh.ttc')


def font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def fit_font(draw, text, path, max_w, max_h, start=120):
    size = start
    while size > 8:
        f = font(path, size)
        bb = draw.textbbox((0, 0), text, font=f)
        if bb[2] - bb[0] <= max_w and bb[3] - bb[1] <= max_h:
            return f
        size -= 2
    return font(path, 8)


def text_center(draw, box, text, path, fill, max_h=None, start=120):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    f = fit_font(draw, text, path, w, max_h or h, start)
    bb = draw.textbbox((0, 0), text, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.text((x0 + (w - tw) / 2 - bb[0], y0 + (h - th) / 2 - bb[1]), text, font=f, fill=fill)


def rrect(draw, box, radius, fill=None, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def add_noise(img, sigma=6, seed=0):
    random.seed(seed)
    n = Image.effect_noise(img.size, sigma).convert('L')
    return Image.blend(img, Image.merge('RGB', (n, n, n)), 0.12)


def shade(c, k):
    return tuple(max(0, min(255, int(v * k))) for v in c)


# ---------------------------------------------------------------- surfaces
def gen_floor():
    S = 1024
    img = Image.new('RGB', (S, S), (229, 224, 214))
    d = ImageDraw.Draw(img)
    tile = S // 2
    for ty in range(2):
        for tx in range(2):
            base = (232, 227, 217) if (tx + ty) % 2 == 0 else (226, 221, 211)
            d.rectangle([tx * tile, ty * tile, (tx + 1) * tile, (ty + 1) * tile], fill=base)
    # grout
    grout = (196, 190, 180)
    for i in range(3):
        p = i * tile
        d.line([(p, 0), (p, S)], fill=grout, width=6)
        d.line([(0, p), (S, p)], fill=grout, width=6)
    img = add_noise(img, 4, 1)
    img.save(os.path.join(OUT, 'floor_tile.png'))


def gen_wall():
    img = Image.new('RGB', (512, 512), (243, 238, 228))
    img = add_noise(img, 3, 2)
    img.save(os.path.join(OUT, 'wall_cream.png'))


def gen_ceiling():
    img = Image.new('RGB', (256, 256), (248, 248, 246))
    img = add_noise(img, 2, 3)
    img.save(os.path.join(OUT, 'ceiling_white.png'))


def gen_shelf_surface():
    """Left half (u 0..0.5): white satin frame. Right half (u 0.5..1): light oak board."""
    S = 1024
    img = Image.new('RGB', (S, S), (240, 240, 238))
    d = ImageDraw.Draw(img)
    # left half: white satin with faint vertical streaks
    random.seed(11)
    for _ in range(90):
        x = random.randint(0, S // 2 - 2)
        c = random.randint(232, 246)
        d.line([(x, 0), (x, S)], fill=(c, c, c - 2), width=random.randint(1, 3))
    # right half: light oak
    d.rectangle([S // 2, 0, S, S], fill=(221, 195, 157))
    for _ in range(160):
        y = random.randint(0, S)
        x0 = random.randint(S // 2, S - 60)
        ln = random.randint(60, 420)
        c = random.choice([(205, 176, 136), (232, 209, 174), (212, 184, 144), (226, 201, 164)])
        d.line([(x0, y), (min(S, x0 + ln), y)], fill=c, width=random.randint(1, 3))
    img = add_noise(img, 3, 4)
    img.save(os.path.join(OUT, 'shelf_surface.png'))


def gen_counter_surface():
    """Bands by v (v=0 bottom of image): 0..1/3 mint, 1/3..2/3 wood, 2/3..1 dark."""
    S = 1024
    img = Image.new('RGB', (S, S), (168, 214, 196))
    d = ImageDraw.Draw(img)
    # image row = (1 - v) * S
    # v 1/3..2/3 (wood) -> rows S/3 .. 2S/3
    d.rectangle([0, S // 3, S, 2 * S // 3], fill=(211, 181, 141))
    random.seed(21)
    for _ in range(120):
        y = random.randint(S // 3, 2 * S // 3)
        x0 = random.randint(0, S - 80)
        ln = random.randint(80, 500)
        c = random.choice([(196, 165, 124), (226, 199, 162), (204, 174, 133)])
        d.line([(x0, y), (min(S, x0 + ln), y)], fill=c, width=random.randint(1, 3))
    # v 2/3..1 (dark) -> rows 0 .. S/3
    d.rectangle([0, 0, S, S // 3], fill=(62, 66, 74))
    # subtle panel lines on mint area
    for x in range(0, S, S // 4):
        d.line([(x, 2 * S // 3), (x, S)], fill=(152, 198, 180), width=3)
    img = add_noise(img, 3, 5)
    img.save(os.path.join(OUT, 'counter_surface.png'))


def gen_cabinet_surface():
    """Bands by v: 0..0.5 wood, 0.5..0.75 glass, 0.75..1 white."""
    S = 1024
    img = Image.new('RGB', (S, S), (205, 172, 128))
    d = ImageDraw.Draw(img)
    random.seed(31)
    for _ in range(140):
        y = random.randint(0, S // 2)
        x0 = random.randint(0, S - 60)
        ln = random.randint(60, 460)
        c = random.choice([(188, 154, 110), (222, 192, 150), (198, 164, 120)])
        d.line([(x0, y), (min(S, x0 + ln), y)], fill=c, width=random.randint(1, 3))
    # glass band v 0.5..0.75 -> rows S/4..S/2
    d.rectangle([0, S // 4, S, S // 2], fill=(206, 226, 236))
    for i in range(0, S, 64):
        d.line([(i, S // 4), (i + 140, S // 2)], fill=(224, 240, 248), width=3)
    # white band v 0.75..1 -> rows 0..S/4
    d.rectangle([0, 0, S, S // 4], fill=(240, 240, 238))
    img = add_noise(img, 3, 6)
    img.save(os.path.join(OUT, 'cabinet_surface.png'))


def gen_light_panel():
    S = 256
    img = Image.new('RGB', (S, S), (250, 250, 246))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, S - 1, S - 1], outline=(228, 230, 230), width=8)
    # soft glow
    for i in range(10):
        m = 14 + i * 6
        d.rectangle([m, m, S - m, S - m], outline=(255, 252, 240), width=3)
    img = img.filter(ImageFilter.GaussianBlur(1.2))
    img.save(os.path.join(OUT, 'light_panel.png'))


def gen_sign():
    W, H = 1024, 256
    img = Image.new('RGB', (W, H), (246, 252, 248))
    d = ImageDraw.Draw(img)
    rrect(d, [6, 6, W - 7, H - 7], 28, fill=(246, 252, 248), outline=(46, 150, 130), width=8)
    # green cross
    cx, cy, arm, th = 118, H // 2, 70, 24
    d.rounded_rectangle([cx - th, cy - arm, cx + th, cy + arm], 8, fill=(38, 150, 108))
    d.rounded_rectangle([cx - arm, cy - th, cx + arm, cy + th], 8, fill=(38, 150, 108))
    text_center(d, (220, 30, 990, 150), 'PHARMACY', F_BOLD, (30, 96, 84), max_h=110, start=150)
    text_center(d, (220, 150, 990, 228), '社区药房 · COMMUNITY PHARMACY', F_CN, (86, 140, 124), max_h=52, start=60)
    img.save(os.path.join(OUT, 'sign_pharmacy.png'))


# ---------------------------------------------------------------- medicine boxes
# Chinese packaging style: cn name, en name, spec, badge, paper bg, accent, accent2, maker idx
BOX_VARIANTS = [
    ('维生素C片', 'VITAMIN C TABLETS', '0.1g×12片', 'OTC乙', (236, 246, 242), (20, 128, 108), (244, 178, 56), 0),
    ('布洛芬缓释胶囊', 'IBUPROFEN CAPSULES', '0.3g×20粒', 'OTC甲', (253, 243, 234), (214, 88, 42), (250, 196, 84), 1),
    ('感冒灵颗粒', 'GANMAOLING GRANULES', '10g×9袋', 'OTC甲', (236, 244, 253), (38, 106, 190), (240, 170, 60), 2),
    ('氯雷他定片', 'LORATADINE TABLETS', '10mg×6片', 'OTC甲', (243, 240, 252), (104, 80, 180), (232, 160, 200), 3),
    ('蒙脱石散', 'MONTMORILLONITE POWDER', '3g×10袋', 'OTC甲', (252, 246, 230), (168, 118, 42), (230, 150, 60), 4),
    ('阿莫西林胶囊', 'AMOXICILLIN CAPSULES', '0.25g×24粒', '处方药', (252, 240, 238), (178, 40, 46), (240, 190, 80), 5),
    ('健胃消食片', 'JIANWEI XIAOSHI TABLETS', '0.8g×32片', 'OTC乙', (252, 246, 232), (196, 130, 36), (240, 190, 80), 0),
    ('六味地黄丸', 'LIUWEI DIHUANG PILLS', '360丸', 'OTC乙', (250, 242, 230), (120, 78, 40), (206, 160, 70), 1),
    ('连花清瘟胶囊', 'LIANHUA QINGWEN CAPSULES', '0.35g×24粒', '处方药', (238, 248, 240), (30, 122, 76), (150, 190, 90), 2),
    ('板蓝根颗粒', 'BANLANGEN GRANULES', '10g×20袋', 'OTC乙', (238, 246, 252), (32, 100, 168), (220, 180, 90), 3),
    ('藿香正气水', 'HUOXIANG ZHENGQI LIQUID', '10mL×10支', 'OTC乙', (236, 248, 246), (24, 120, 124), (240, 190, 80), 4),
    ('复方甘草片', 'COMPOUND LICORICE TABLETS', '100片', '处方药', (248, 242, 232), (110, 74, 44), (210, 160, 80), 5),
    ('碳酸钙D3片', 'CALCIUM CARBONATE & D3', '600mg×60片', 'OTC乙', (236, 246, 254), (30, 110, 190), (250, 200, 90), 0),
    ('叶黄素软胶囊', 'LUTEIN SOFT CAPSULES', '0.5g×30粒', '保健食品', (246, 240, 252), (96, 62, 170), (230, 180, 70), 1),
    ('双歧杆菌三联活菌胶囊', 'BIFIDOBACTERIUM CAPSULES', '0.21g×30粒', '处方药', (254, 242, 244), (190, 62, 92), (250, 190, 120), 2),
    ('奥美拉唑肠溶胶囊', 'OMEPRAZOLE CAPSULES', '20mg×14粒', '处方药', (250, 240, 248), (150, 50, 140), (240, 180, 90), 3),
    ('对乙酰氨基酚片', 'PARACETAMOL TABLETS', '0.5g×12片', 'OTC乙', (240, 250, 240), (44, 136, 76), (240, 190, 80), 4),
    ('牛黄解毒片', 'NIUHUANG JIEDU TABLETS', '0.27g×24片', 'OTC甲', (240, 248, 240), (34, 110, 60), (214, 170, 70), 5),
]
MAKERS = ['康宁制药有限公司', '华康药业股份有限公司', '仁和堂制药有限公司',
          '百草堂药业有限公司', '济世康药业有限公司', '安泰制药有限公司']


def badge_color(badge):
    return {'OTC甲': (196, 40, 40), 'OTC乙': (24, 128, 88),
            '处方药': (40, 80, 160)}.get(badge, (60, 120, 150))


def draw_pill(d, cx, cy, w, h, c1, c2, angle=0.0):
    """Simple capsule icon drawn on a temp layer and rotated."""
    layer = Image.new('RGBA', (w * 2, h * 2), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    r = h // 2
    ld.rounded_rectangle([w // 2, h // 2, w // 2 + w, h // 2 + h], r, fill=c1 + (255,))
    ld.rounded_rectangle([w // 2 + w // 2, h // 2, w // 2 + w, h // 2 + h], r, fill=c2 + (255,))
    layer = layer.rotate(angle, expand=False, resample=Image.BICUBIC)
    return layer, (cx - w // 2, cy - h // 2)


def panel(img, box, radius, fill, outline=None, width=1, shadow=8, s_alpha=70):
    """Rounded panel with a soft drop shadow (fakes label print / relief)."""
    if shadow:
        sh = Image.new('RGBA', img.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle(
            [box[0] + 2, box[1] + shadow, box[2] + 2, box[3] + shadow], radius, fill=(0, 0, 0, s_alpha))
        sh = sh.filter(ImageFilter.GaussianBlur(shadow * 0.7))
        img.paste(Image.new('RGB', img.size, (0, 0, 0)), (0, 0), sh.split()[3])
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(box, radius, fill=fill, outline=outline, width=width)
    return d


def vgrad(size, c_top, c_bot):
    W, H = size
    mask = Image.linear_gradient('L').resize((W, H))
    return Image.composite(Image.new('RGB', (W, H), c_bot), Image.new('RGB', (W, H), c_top), mask)


def draw_barcode(d, box, seed, digits='6 9' + '0' * 11):
    x0, y0, x1, y1 = box
    random.seed(seed)
    bx = x0
    while bx < x1:
        wbar = random.choice([2, 3, 4, 6])
        d.rectangle([bx, y0, min(bx + wbar, x1), y1], fill=(26, 26, 30))
        bx += wbar + random.choice([2, 3, 4, 5])
    text_center(d, (x0, y1 + 2, x1, y1 + 26), digits, F_REG, (40, 42, 46), max_h=22, start=24)


def gen_medicine_boxes():
    CW, CH = 512, 512
    W, H = CW * 3, CH * 2
    for vi, (cn, en, spec, badge, bg, accent, accent2, mi) in enumerate(BOX_VARIANTS, 1):
        maker = MAKERS[mi]
        appr = '国药准字H%08d' % (10000000 + vi * 7919 + 132)
        img = vgrad((W, H), shade(bg, 1.02), shade(bg, 0.93))
        d = ImageDraw.Draw(img)
        bcol = badge_color(badge)

        def cell(c, r):
            return (c * CW, r * CH, (c + 1) * CW, (r + 1) * CH)

        # common decorative print on all cells: bottom band + soft diagonal ribbon
        for r in range(2):
            for c in range(3):
                x0, y0, x1, y1 = cell(c, r)
                d.rectangle([x0, y0 + int(CH * 0.86), x1, y1], fill=accent)
                d.rectangle([x0, y0 + int(CH * 0.86), x1, y0 + int(CH * 0.875)], fill=accent2)
                d.ellipse([x1 - 150, y0 - 80, x1 + 80, y0 + 150], fill=shade(bg, 0.94))
                d.ellipse([x0 - 90, y1 - 130, x0 + 110, y1 + 70], fill=shade(bg, 0.95))

        # --- front (0,0)
        x0, y0, x1, y1 = cell(0, 0)
        d = panel(img, [x0 + 22, y0 + 30, x1 - 22, y1 - 52], 22, (253, 253, 251), outline=shade(accent, 0.85), width=4)
        d.rounded_rectangle([x0 + 38, y0 + 46, x1 - 38, y0 + 150], 14, fill=accent)
        text_center(d, (x0 + 46, y0 + 52, x1 - 46, y0 + 144), cn, F_CN, (255, 255, 255), max_h=72, start=86)
        # small en name + spec
        text_center(d, (x0 + 46, y0 + 158, x1 - 46, y0 + 196), en, F_BOLD, accent, max_h=30, start=34)
        text_center(d, (x0 + 46, y0 + 200, x1 - 46, y0 + 244), '规格：' + spec, F_CN_REG, (52, 56, 64), max_h=38, start=44)
        pill, ppos = draw_pill(d, (x0 + x1) // 2, y0 + 292, 140, 54, accent, (250, 250, 248), angle=-28)
        img.paste(pill, ppos, pill)
        text_center(d, (x0 + 46, y0 + 346, x1 - 46, y0 + 392), maker, F_CN_REG, (96, 100, 108), max_h=34, start=38)
        text_center(d, (x0 + 46, y0 + 396, x1 - 46, y0 + 432), appr, F_CN_REG, (140, 144, 150), max_h=24, start=26)
        # badge (OTC / 处方药)
        d.rounded_rectangle([x1 - 118, y0 + 12, x1 - 26, y0 + 62], 10, fill=(255, 255, 255), outline=bcol, width=4)
        text_center(d, (x1 - 114, y0 + 16, x1 - 30, y0 + 58), badge, F_CN, bcol, max_h=34, start=38)

        # --- back (1,0): 说明书摘要 + barcode
        x0, y0, x1, y1 = cell(1, 0)
        d = panel(img, [x0 + 22, y0 + 28, x1 - 22, y1 - 34], 20, (253, 253, 251))
        text_center(d, (x0 + 40, y0 + 44, x1 - 40, y0 + 92), '【说明书摘要】', F_CN, accent, max_h=38, start=44)
        lines = ['【成份】本品主要成分为' + cn[:4] + '。',
                 '【性状】本品为薄膜衣片/胶囊剂。',
                 '【适应症】详见说明书。',
                 '【用法用量】口服，一次1-2片，',
                 '一日3次，或遵医嘱。',
                 '【贮藏】密封，置阴凉干燥处。']
        yy = y0 + 106
        for ln in lines:
            d.text((x0 + 42, yy), ln, font=font(F_CN_REG, 24), fill=(70, 74, 82))
            yy += 34
        draw_barcode(d, (x0 + 56, y1 - 152, x1 - 56, y1 - 86), 100 + vi,
                     '6 9%05d %05d' % (10000 + vi * 377, 20000 + vi * 911))

        # --- left (2,0) / right (0,1): sides
        for (c, r) in [(2, 0), (0, 1)]:
            x0, y0, x1, y1 = cell(c, r)
            d = panel(img, [x0 + 56, y0 + 130, x1 - 56, y0 + 380], 18, (253, 253, 251))
            text_center(d, (x0 + 66, y0 + 144, x1 - 66, y0 + 210), cn, F_CN, accent, max_h=56, start=62)
            text_center(d, (x0 + 66, y0 + 218, x1 - 66, y0 + 258), en, F_BOLD, (70, 74, 82), max_h=28, start=30)
            text_center(d, (x0 + 66, y0 + 266, x1 - 66, y0 + 308), '规格：' + spec, F_CN_REG, (52, 56, 64), max_h=34, start=38)
            text_center(d, (x0 + 66, y0 + 318, x1 - 66, y0 + 362), maker, F_CN_REG, (120, 124, 130), max_h=26, start=30)

        # --- top (1,1): logo circle + name
        x0, y0, x1, y1 = cell(1, 1)
        d.ellipse([x0 + 186, y0 + 96, x0 + 326, y0 + 236], fill=(253, 253, 251), outline=accent, width=8)
        cx, cy = x0 + 256, y0 + 166
        d.rectangle([cx - 11, cy - 38, cx + 11, cy + 38], fill=accent)
        d.rectangle([cx - 38, cy - 11, cx + 38, cy + 11], fill=accent)
        text_center(d, (x0 + 50, y0 + 252, x1 - 50, y0 + 326), cn, F_CN, (255, 255, 255), max_h=58, start=64)
        text_center(d, (x0 + 50, y0 + 336, x1 - 50, y0 + 386), spec, F_CN_REG, (255, 255, 255), max_h=34, start=38)

        # --- bottom (2,1): band + en name
        x0, y0, x1, y1 = cell(2, 1)
        text_center(d, (x0 + 40, y0 + 140, x1 - 40, y0 + 230), cn, F_CN, (255, 255, 255), max_h=64, start=70)
        text_center(d, (x0 + 40, y0 + 240, x1 - 40, y0 + 296), en, F_BOLD, shade(bg, 1.05), max_h=34, start=38)
        text_center(d, (x0 + 40, y0 + 306, x1 - 40, y0 + 356), '生产批号：2026-12 · 有效期至 2029-11', F_CN_REG, shade(bg, 1.02), max_h=28, start=30)

        img = add_noise(img, 2, 40 + vi)
        img.save(os.path.join(OUT, 'medicine_box_%02d.png' % vi))


# ---------------------------------------------------------------- medicine bottles
BOTTLE_VARIANTS = [
    # (cn name, en name, spec, badge, plastic, accent, maker idx)
    ('止咳糖浆', 'COUGH SYRUP', '150mL', 'OTC甲', (250, 246, 236), (206, 92, 50), 0),
    ('维生素D滴剂', 'VITAMIN D DROPS', '1000IU×60粒', 'OTC乙', (240, 248, 252), (36, 110, 190), 1),
    ('布洛芬混悬液', 'IBUPROFEN SUSPENSION', '100mL', 'OTC甲', (252, 244, 238), (214, 88, 42), 2),
    ('益生菌口服液', 'PROBIOTIC ORAL LIQUID', '10mL×10支', 'OTC乙', (246, 242, 250), (104, 80, 180), 3),
    ('碘伏消毒液', 'POVIDONE IODINE', '100mL', '外用', (248, 240, 234), (120, 60, 36), 4),
    ('生理性海水鼻腔喷雾', 'SEAWATER NASAL SPRAY', '60mL', '医疗器械', (236, 246, 250), (30, 110, 150), 5),
    ('炉甘石洗剂', 'CALAMINE LOTION', '100mL', 'OTC甲', (250, 240, 236), (190, 96, 120), 0),
    ('复方甘草口服溶液', 'LICORICE ORAL SOLUTION', '100mL', '处方药', (250, 244, 234), (110, 74, 44), 1),
    ('葡萄糖酸锌口服液', 'ZINC GLUCONATE LIQUID', '10mL×12支', 'OTC乙', (238, 248, 246), (24, 128, 108), 2),
    ('开塞露', 'GLYCEROL ENEMA', '20mL', '外用', (250, 248, 240), (170, 130, 40), 3),
]


def gen_medicine_bottles():
    W, H = 1024, 512
    for vi, (cn, en, spec, badge, plastic, accent, mi) in enumerate(BOTTLE_VARIANTS, 1):
        maker = MAKERS[mi]
        bcol = badge_color(badge)
        appr = '国药准字H%08d' % (20000000 + vi * 6151 + 87)
        img = vgrad((W, H), shade(plastic, 1.02), shade(plastic, 0.95))
        d = ImageDraw.Draw(img)
        # two label panels around the bottle
        for px in (36, 536):
            d = panel(img, [px, 84, px + 452, 436], 18, (253, 253, 251), outline=shade(accent, 0.85), width=5)
            d.rounded_rectangle([px + 14, 98, px + 438, 186], 12, fill=accent)
            text_center(d, (px + 24, 102, px + 428, 182), cn, F_CN, (255, 255, 255), max_h=58, start=66)
            text_center(d, (px + 24, 194, px + 428, 232), en, F_BOLD, accent, max_h=28, start=32)
            pill, ppos = draw_pill(d, px + 226, 272, 118, 44, accent, (248, 248, 246), angle=-25)
            img.paste(pill, ppos, pill)
            text_center(d, (px + 24, 304, px + 428, 350), '规格：' + spec, F_CN_REG, (52, 56, 64), max_h=36, start=40)
            text_center(d, (px + 24, 356, px + 428, 398), maker, F_CN_REG, (110, 114, 120), max_h=28, start=32)
            text_center(d, (px + 24, 400, px + 428, 430), appr, F_CN_REG, (140, 144, 150), max_h=22, start=24)
            # badge
            d.rounded_rectangle([px + 348, 90, px + 440, 134], 8, fill=(255, 255, 255), outline=bcol, width=3)
            text_center(d, (px + 352, 94, px + 436, 130), badge, F_CN, bcol, max_h=28, start=32)
        # cap color patch: u 0.93..0.99, v 0.02..0.10  -> rows (1-0.10)*H .. (1-0.02)*H
        d.rectangle([int(0.925 * W), int(0.895 * H), int(0.995 * W), int(0.985 * H)], fill=accent)
        for x in range(int(0.925 * W) + 4, int(0.995 * W), 10):
            d.line([(x, int(0.895 * H) + 4), (x, int(0.985 * H) - 4)], fill=shade(accent, 1.18), width=2)
        # fake cylinder lighting: darker towards left/right edges
        shade_mask = Image.new('L', (W, 1))
        for x in range(W):
            v = int(255 * (0.80 + 0.20 * math.sin(x / W * math.pi)))
            shade_mask.putpixel((x, 0), v)
        shade_mask = shade_mask.resize((W, H))
        img = Image.composite(img, Image.new('RGB', (W, H), (30, 30, 30)), shade_mask)
        img = add_noise(img, 2, 60 + vi)
        img.save(os.path.join(OUT, 'medicine_bottle_%02d.png' % vi))


def main():
    gen_floor()
    gen_wall()
    gen_ceiling()
    gen_shelf_surface()
    gen_counter_surface()
    gen_cabinet_surface()
    gen_light_panel()
    gen_sign()
    gen_medicine_boxes()
    gen_medicine_bottles()
    files = sorted(os.listdir(OUT))
    print('TEXTURES_OK', len(files))
    for f in files:
        p = os.path.join(OUT, f)
        im = Image.open(p)
        print('  %-28s %dx%d %6.1f KB' % (f, im.size[0], im.size[1], os.path.getsize(p) / 1024))


if __name__ == '__main__':
    main()
