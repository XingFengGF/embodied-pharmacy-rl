# -*- coding: utf-8 -*-
"""Single source of truth for the pharmacy scene layout.

Conventions (also documented in README.md):
  - Units: meters. Z axis up. Right-handed.
  - Origin: center of the store floor at z=0.
  - Store interior: X in [-4.5, 4.5], Y in [-3.0, 3.0], height 2.8 m.
  - Robot / customer side is -Y (front of the shelves faces -Y).
  - 4 interactive shelves stand along the back wall (+Y), each with 3 layers.
  - Slot anchors are named shelf_<shelf:02d>_layer_<layer:02d> at the center of the
    layer top surface (world coords).
"""
import math

STORE = {
    'size_x': 9.0, 'size_y': 6.0, 'height': 2.8,
    'wall_t': 0.1, 'floor_t': 0.05, 'ceiling_t': 0.05,
    'door_x': (-1.0, 1.0), 'door_h': 2.2,
}

SHELF = {
    'width': 1.60, 'depth': 0.50, 'height': 2.00,
    'side_t': 0.04, 'back_t': 0.02, 'board_t': 0.03,
    'board_depth': 0.46, 'board_width': 1.56, 'board_y_offset': -0.01,
    'kick_h': 0.12, 'kick_t': 0.02,
    'layers': [0.75, 1.15, 1.55],          # top surface z of each shelf board
    'centers': [(-2.70, 2.70, 0.0), (-0.90, 2.70, 0.0), (0.90, 2.70, 0.0), (2.70, 2.70, 0.0)],
    'names': ['shelf_group_01', 'shelf_group_02', 'shelf_group_03', 'shelf_group_04'],
}

SLOT = {'dx': [-0.62, -0.31, 0.0, 0.31, 0.62], 'dy': -0.06}

BOX = {'w': 0.10, 't': 0.025, 'h': 0.05, 'mass': 0.04}
BOTTLE = {'r': 0.02, 'body_h': 0.075, 'cap_r': 0.012, 'cap_h': 0.025, 'mass': 0.06}

# per layer (1..3), per slot (1..5): 'box' or 'bottle'
PATTERNS = [
    ['box', 'box', 'bottle', 'box', 'box'],      # 4 box, 1 bottle
    ['box', 'bottle', 'box', 'bottle', 'box'],   # 3 box, 2 bottle
    ['bottle', 'box', 'box', 'bottle', 'box'],   # 3 box, 2 bottle
]

N_BOX_VARIANTS = 18
N_BOTTLE_VARIANTS = 10

COUNTER = {
    'name': 'counter',
    'center': (-2.60, -1.70),
    'w': 1.80, 'd': 0.60, 'h': 0.90,
    'top_t': 0.05, 'overhang': 0.03,
    'register': {'size': (0.30, 0.22, 0.16), 'offset': (0.50, 0.05)},
}

CABINET = {
    'name': 'cabinet',
    'center': (4.28, -2.35),
    'yaw_deg': -90.0,
    'w': 0.90, 'd': 0.38, 'h': 1.80,
    't': 0.03,
    'shelf_tops': [0.55, 1.00, 1.45],
    'door_z': (0.15, 1.75),
}

DECOR_SHELF = {
    'name': 'decor_shelf',
    'size': (1.512, 0.458, 2.27),
    'instances': [
        {'name': 'decor_shelf_left',  'pos': (-4.26, -0.80, 0.0), 'yaw_deg': 90.0},
        {'name': 'decor_shelf_right', 'pos': (4.26, -0.80, 0.0),  'yaw_deg': -90.0},
    ],
}

LIGHT_PANEL = {'size': (1.2, 0.3, 0.04),
               'centers': [(-2.6, 0.4, 2.74), (0.0, 0.4, 2.74), (2.6, 0.4, 2.74)]}

SIGN = {'name': 'sign_pharmacy', 'center': (0.0, 2.985, 2.40), 'size': (2.4, 0.03, 0.40)}


def yaw_quat(yaw_deg):
    """Quaternion (w, x, y, z) for rotation about +Z by yaw_deg."""
    h = math.radians(yaw_deg) * 0.5
    return (math.cos(h), 0.0, 0.0, math.sin(h))


def room_parts():
    """All static architectural boxes. mat: 'floor' | 'ceiling' | 'wall' | 'sign' | 'light'."""
    sx, sy, h = STORE['size_x'], STORE['size_y'], STORE['height']
    wt, ft, ct = STORE['wall_t'], STORE['floor_t'], STORE['ceiling_t']
    parts = [
        {'name': 'floor',   'center': (0.0, 0.0, -ft / 2),          'size': (sx, sy, ft), 'mat': 'floor',   'collision': True},
        {'name': 'ceiling', 'center': (0.0, 0.0, h + ct / 2),       'size': (sx, sy, ct), 'mat': 'ceiling', 'collision': False},
        {'name': 'wall_back',  'center': (0.0, sy / 2 + wt / 2, h / 2),  'size': (sx, wt, h), 'mat': 'wall', 'collision': True},
        {'name': 'wall_left',  'center': (-sx / 2 - wt / 2, 0.0, h / 2), 'size': (wt, sy, h), 'mat': 'wall', 'collision': True},
        {'name': 'wall_right', 'center': (sx / 2 + wt / 2, 0.0, h / 2),  'size': (wt, sy, h), 'mat': 'wall', 'collision': True},
    ]
    # front wall with a 2 m wide doorway in the middle
    door_l, door_r = STORE['door_x']
    dh = STORE['door_h']
    y_f = -sy / 2 - wt / 2
    left_w = (door_l) - (-sx / 2)
    right_w = (sx / 2) - door_r
    parts += [
        {'name': 'wall_front_left',  'center': ((-sx / 2 + door_l) / 2, y_f, h / 2), 'size': (left_w, wt, h),  'mat': 'wall', 'collision': True},
        {'name': 'wall_front_right', 'center': ((sx / 2 + door_r) / 2, y_f, h / 2),  'size': (right_w, wt, h), 'mat': 'wall', 'collision': True},
        {'name': 'wall_front_lintel', 'center': ((door_l + door_r) / 2, y_f, (h + dh) / 2), 'size': (door_r - door_l, wt, h - dh), 'mat': 'wall', 'collision': True},
    ]
    parts.append({'name': SIGN['name'], 'center': SIGN['center'], 'size': SIGN['size'], 'mat': 'sign', 'collision': False})
    for i, c in enumerate(LIGHT_PANEL['centers'], 1):
        parts.append({'name': 'light_%02d' % i, 'center': c, 'size': LIGHT_PANEL['size'], 'mat': 'light', 'collision': False})
    return parts


def shelf_parts(index):
    """Boxes of interactive shelf `index` (1..4), world coords. mat: 'white' | 'wood'."""
    cx, cy, cz = SHELF['centers'][index - 1]
    s = SHELF
    hw = s['width'] / 2  # 0.80
    parts = [
        {'name': 'side_left',  'center': (cx - (hw - s['side_t'] / 2), cy, s['height'] / 2), 'size': (s['side_t'], s['depth'], s['height']), 'mat': 'white', 'collision': True},
        {'name': 'side_right', 'center': (cx + (hw - s['side_t'] / 2), cy, s['height'] / 2), 'size': (s['side_t'], s['depth'], s['height']), 'mat': 'white', 'collision': True},
        {'name': 'back',       'center': (cx, cy + s['depth'] / 2 - s['back_t'] / 2, s['height'] / 2), 'size': (s['board_width'], s['back_t'], s['height']), 'mat': 'white', 'collision': True},
        {'name': 'top',        'center': (cx, cy + s['board_y_offset'], s['height'] - s['board_t'] / 2), 'size': (s['board_width'], s['board_depth'], s['board_t']), 'mat': 'white', 'collision': True},
        {'name': 'kick',       'center': (cx, cy - s['depth'] / 2 + s['kick_t'] / 2 + 0.005, s['kick_h'] / 2), 'size': (s['board_width'], s['kick_t'], s['kick_h']), 'mat': 'white', 'collision': True},
    ]
    for li, top_z in enumerate(s['layers'], 1):
        parts.append({
            'name': 'board_layer_%02d' % li,
            'center': (cx, cy + s['board_y_offset'], top_z - s['board_t'] / 2),
            'size': (s['board_width'], s['board_depth'], s['board_t']),
            'mat': 'wood', 'collision': True,
        })
    return parts


def counter_parts():
    c = COUNTER
    cx, cy = c['center']
    reg = c['register']
    parts = [
        {'name': 'counter_body', 'center': (cx, cy, c['h'] / 2), 'size': (c['w'], c['d'], c['h']), 'mat': 'mint', 'collision': True},
        {'name': 'counter_top', 'center': (cx, cy, c['h'] + c['top_t'] / 2), 'size': (c['w'] + 2 * c['overhang'], c['d'] + 2 * c['overhang'], c['top_t']), 'mat': 'wood', 'collision': True},
        {'name': 'register', 'center': (cx + reg['offset'][0], cy + reg['offset'][1], c['h'] + c['top_t'] + reg['size'][2] / 2),
         'size': reg['size'], 'mat': 'dark', 'collision': True},
    ]
    return parts


def cabinet_parts():
    """Standing medicine cabinet, rotated by yaw_deg (about Z) around its floor center."""
    c = CABINET
    cx, cy = c['center']
    w, d, h, t = c['w'], c['d'], c['h'], c['t']
    yaw = c['yaw_deg']
    rad = math.radians(yaw)
    ca, sa = math.cos(rad), math.sin(rad)

    def tf(lx, ly, lz, sx, sy, sz):
        wx = cx + lx * ca - ly * sa
        wy = cy + lx * sa + ly * ca
        # 90-degree multiples only: swap sizes when rotated by +-90
        if abs(abs(yaw) - 90.0) < 1e-6:
            sx, sy = sy, sx
        return (wx, wy, lz), (sx, sy, sz)

    local = [
        ('cab_back',   0.0, d / 2 - t / 2, h / 2, w, t, h, 'wood', True),
        ('cab_left',   -w / 2 + t / 2, 0.0, h / 2, t, d, h, 'wood', True),
        ('cab_right',  w / 2 - t / 2, 0.0, h / 2, t, d, h, 'wood', True),
        ('cab_top',    0.0, 0.0, h - t / 2, w, d, t, 'wood', True),
        ('cab_bottom', 0.0, 0.0, 0.04, w, d, 0.08, 'wood', True),
    ]
    for i, top_z in enumerate(c['shelf_tops'], 1):
        local.append(('cab_shelf_%02d' % i, 0.0, 0.0, top_z - 0.01, w - 2 * t, d - 0.06, 0.02, 'white', False))
    z0, z1 = c['door_z']
    door_h = z1 - z0
    door_cz = (z0 + z1) / 2
    local += [
        ('cab_door_left',  -w / 4, -d / 2 + 0.01, door_cz, w / 2 - 0.03, 0.02, door_h, 'glass', True),
        ('cab_door_right',  w / 4, -d / 2 + 0.01, door_cz, w / 2 - 0.03, 0.02, door_h, 'glass', True),
    ]
    out = []
    for name, lx, ly, lz, sx, sy, sz, mat, col in local:
        cen, size = tf(lx, ly, lz, sx, sy, sz)
        out.append({'name': name, 'center': cen, 'size': size, 'mat': mat, 'collision': col})
    return out


def slot_anchors():
    """12 slot anchors: center of each shelf layer top surface."""
    s = SHELF
    layers = s['layers']
    clearances = [layers[1] - s['board_t'] - layers[0],
                  layers[2] - s['board_t'] - layers[1],
                  s['height'] - s['board_t'] - layers[2]]
    out = []
    for si, (cx, cy, cz) in enumerate(s['centers'], 1):
        for li, top_z in enumerate(layers, 1):
            out.append({
                'name': 'shelf_%02d_layer_%02d' % (si, li),
                'shelf': si, 'layer': li,
                'pos': (round(cx, 4), round(cy, 4), round(top_z, 4)),
                'size': [s['board_width'], s['board_depth'], round(clearances[li - 1], 4)],
            })
    return out


def medicine_layout():
    """48+ items: 40 medicine_box + 20 medicine_bottle placed on the 12 slot anchors."""
    anchors = {(a['shelf'], a['layer']): a for a in slot_anchors()}
    items = []
    nb = 0
    nt = 0
    for si in range(1, 5):
        for li in range(1, 4):
            a = anchors[(si, li)]
            pat = PATTERNS[(li - 1 + si - 1) % 3]
            for slot_i, dx in enumerate(SLOT['dx'], 1):
                kind = pat[slot_i - 1]
                x = round(a['pos'][0] + dx, 4)
                y = round(a['pos'][1] + SLOT['dy'], 4)
                top_z = a['pos'][2]
                if kind == 'box':
                    nb += 1
                    variant = ((nb - 1) % N_BOX_VARIANTS) + 1
                    items.append({
                        'name': 'medicine_box_%03d' % nb,
                        'cls': 'medicine_box', 'variant': variant,
                        'mesh': 'medicine_box_%02d' % variant,
                        'shelf': si, 'layer': li, 'slot': slot_i,
                        'anchor': a['name'],
                        'pos': (x, y, round(top_z + BOX['h'] / 2, 4)),
                        'size': [BOX['w'], BOX['t'], BOX['h']],
                        'mass': BOX['mass'],
                    })
                else:
                    nt += 1
                    variant = ((nt - 1) % N_BOTTLE_VARIANTS) + 1
                    h_total = BOTTLE['body_h'] + BOTTLE['cap_h']
                    items.append({
                        'name': 'medicine_bottle_%03d' % nt,
                        'cls': 'medicine_bottle', 'variant': variant,
                        'mesh': 'medicine_bottle_%02d' % variant,
                        'shelf': si, 'layer': li, 'slot': slot_i,
                        'anchor': a['name'],
                        'pos': (x, y, round(top_z + h_total / 2, 4)),
                        'size': [round(BOTTLE['r'] * 2, 4), round(BOTTLE['r'] * 2, 4), round(h_total, 4)],
                        'mass': BOTTLE['mass'],
                    })
    return items


if __name__ == '__main__':
    items = medicine_layout()
    print('slots:', len(slot_anchors()), 'items:', len(items),
          'box:', sum(1 for i in items if i['cls'] == 'medicine_box'),
          'bottle:', sum(1 for i in items if i['cls'] == 'medicine_bottle'))
    for a in slot_anchors()[:3]:
        print(a)
    print(items[0])
    print(items[2])
