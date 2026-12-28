# -*- coding: utf-8 -*-
"""Generate MJCF (mjcf/pharmacy_scene.xml + mjcf/minimal_sample.xml) and scene_meta.json.

Run with system Python (no external deps):
    python scripts/build_mjcf.py
"""
import os, sys, json, math

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)
import layout as L

MJCF_DIR = os.path.join(PROJ, 'mjcf')
os.makedirs(MJCF_DIR, exist_ok=True)
VIS_REL = '../assets/visual'
TEX_REL = '../assets/visual/textures'

PHYSICS = {
    'timestep': 0.002,
    'gravity': [0.0, 0.0, -9.81],
    'iterations': 100,
    'static_friction': '0.9 0.005 0.0001',
    'medicine_friction': '0.8 0.005 0.0001',
    'solref': '0.004 1',
    'solimp': '0.95 0.99 0.001',
    'medicine_condim': 4,
    'medicine_joint_damping': 0.001,
    'medicine_joint_frictionloss': 0.0005,
}

# material table: name -> (texture file stem, roughness, metallic)
MATERIALS = {
    'mat_floor': ('floor_tile', 0.80, 0.0),
    'mat_ceiling': ('ceiling_white', 0.90, 0.0),
    'mat_wall': ('wall_cream', 0.90, 0.0),
    'mat_shelf': ('shelf_surface', 0.55, 0.0),
    'mat_counter': ('counter_surface', 0.50, 0.0),
    'mat_cabinet': ('cabinet_surface', 0.45, 0.0),
    'mat_light': ('light_panel', 0.30, 0.0),
    'mat_sign': ('sign_pharmacy', 0.50, 0.0),
    'mat_decor_shelf': ('decor_shelf_basecolor', 0.50, 0.0),
}
for _v in range(1, L.N_BOX_VARIANTS + 1):
    MATERIALS['mat_medicine_box_%02d' % _v] = ('medicine_box_%02d' % _v, 0.50, 0.0)
for _v in range(1, L.N_BOTTLE_VARIANTS + 1):
    MATERIALS['mat_medicine_bottle_%02d' % _v] = ('medicine_bottle_%02d' % _v, 0.35, 0.0)

# mesh name -> obj file stem
MESHES = [
    'floor', 'ceiling', 'wall_back', 'wall_left', 'wall_right',
    'wall_front_left', 'wall_front_right', 'wall_front_lintel',
    'sign_pharmacy', 'light_fixture',
    'shelf_group_01', 'shelf_group_02', 'shelf_group_03', 'shelf_group_04',
    'counter', 'cabinet', 'decor_shelf_left', 'decor_shelf_right',
]
MESHES += ['medicine_box_%02d' % v for v in range(1, L.N_BOX_VARIANTS + 1)]
MESHES += ['medicine_bottle_%02d' % v for v in range(1, L.N_BOTTLE_VARIANTS + 1)]

# static visual geoms: (geom name, mesh, material)
STATIC_VISUAL = [
    ('floor_vis', 'floor', 'mat_floor'),
    ('ceiling_vis', 'ceiling', 'mat_ceiling'),
    ('wall_back_vis', 'wall_back', 'mat_wall'),
    ('wall_left_vis', 'wall_left', 'mat_wall'),
    ('wall_right_vis', 'wall_right', 'mat_wall'),
    ('wall_front_left_vis', 'wall_front_left', 'mat_wall'),
    ('wall_front_right_vis', 'wall_front_right', 'mat_wall'),
    ('wall_front_lintel_vis', 'wall_front_lintel', 'mat_wall'),
    ('sign_pharmacy_vis', 'sign_pharmacy', 'mat_sign'),
    ('light_fixture_vis', 'light_fixture', 'mat_light'),
    ('shelf_group_01_vis', 'shelf_group_01', 'mat_shelf'),
    ('shelf_group_02_vis', 'shelf_group_02', 'mat_shelf'),
    ('shelf_group_03_vis', 'shelf_group_03', 'mat_shelf'),
    ('shelf_group_04_vis', 'shelf_group_04', 'mat_shelf'),
    ('counter_vis', 'counter', 'mat_counter'),
    ('cabinet_vis', 'cabinet', 'mat_cabinet'),
    ('decor_shelf_left_vis', 'decor_shelf_left', 'mat_decor_shelf'),
    ('decor_shelf_right_vis', 'decor_shelf_right', 'mat_decor_shelf'),
]


def f3(v):
    return '%.4f %.4f %.4f' % (v[0], v[1], v[2])


def h3(v):
    return '%.4f %.4f %.4f' % (v[0] / 2.0, v[1] / 2.0, v[2] / 2.0)


def inertia_box(m, sx, sy, sz):
    ixx = m / 12.0 * (sy * sy + sz * sz)
    iyy = m / 12.0 * (sx * sx + sz * sz)
    izz = m / 12.0 * (sx * sx + sy * sy)
    return ixx, iyy, izz


def inertia_cyl(m, r, h):
    ixx = m / 12.0 * (3.0 * r * r + h * h)
    izz = 0.5 * m * r * r
    return ixx, ixx, izz


def build_asset_block():
    lines = ['  <asset>',
             '    <texture type="skybox" builtin="gradient" rgb1="0.55 0.68 0.82" rgb2="0.08 0.10 0.12" width="512" height="3072"/>']
    for mat_name, (tex, _, _) in MATERIALS.items():
        lines.append('    <texture type="2d" name="%s" file="%s/%s.png"/>' % (tex, TEX_REL, tex))
    lines.append('')
    for mat_name, (tex, rough, metal) in MATERIALS.items():
        lines.append('    <material name="%s" texture="%s" roughness="%.2f" metallic="%.2f" reflectance="0.05"/>'
                     % (mat_name, tex, rough, metal))
    lines.append('')
    for mesh in MESHES:
        lines.append('    <mesh name="%s" file="%s/%s.obj"/>' % (mesh, VIS_REL, mesh))
    lines.append('  </asset>')
    return lines


def build_default_block():
    p = PHYSICS
    return [
        '  <default>',
        '    <default class="visual">',
        '      <geom type="mesh" contype="0" conaffinity="0" group="2" density="0"/>',
        '    </default>',
        '    <default class="collision">',
        '      <geom group="3" contype="1" conaffinity="1" rgba="0.75 0.35 0.35 0.25" friction="%s" solref="%s" solimp="%s"/>'
        % (p['static_friction'], p['solref'], p['solimp']),
        '    </default>',
        '    <default class="med_visual">',
        '      <geom type="mesh" contype="0" conaffinity="0" group="2" density="0"/>',
        '    </default>',
        '    <default class="med_collision">',
        '      <geom group="3" contype="1" conaffinity="1" friction="%s" solref="%s" solimp="%s" condim="%d"/>'
        % (p['medicine_friction'], p['solref'], p['solimp'], p['medicine_condim']),
        '    </default>',
        '  </default>',
    ]


def static_collision_geoms():
    """List of (name, pos, half_size) world-aligned boxes for all static pieces."""
    out = []
    for part in L.room_parts():
        if part['collision']:
            out.append((part['name'] + '_col', part['center'], tuple(s / 2.0 for s in part['size'])))
    for si in range(1, 5):
        for part in L.shelf_parts(si):
            if part['collision']:
                out.append(('%s_%s_col' % (L.SHELF['names'][si - 1], part['name']), part['center'],
                            tuple(s / 2.0 for s in part['size'])))
    for part in L.counter_parts():
        if part['collision']:
            out.append((part['name'] + '_col', part['center'], tuple(s / 2.0 for s in part['size'])))
    c = L.CABINET
    out.append(('cabinet_col', (c['center'][0], c['center'][1], c['h'] / 2.0), (c['d'] / 2.0, c['w'] / 2.0, c['h'] / 2.0)))
    sx, sy, sz = L.DECOR_SHELF['size']
    for inst in L.DECOR_SHELF['instances']:
        yaw = abs(inst['yaw_deg'])
        hx, hy = (sy / 2.0, sx / 2.0) if abs(yaw - 90.0) < 1e-6 else (sx / 2.0, sy / 2.0)
        out.append((inst['name'] + '_col', (inst['pos'][0], inst['pos'][1], sz / 2.0), (hx, hy, sz / 2.0)))
    return out


def build_worldbody(full=True):
    lines = ['  <worldbody>']
    # lights
    for i, pos in enumerate(L.LIGHT_PANEL['centers'], 1):
        lines.append('    <light name="ceiling_light_%02d" pos="%.2f %.2f %.2f" dir="0 0 -1" diffuse="0.75 0.75 0.75" '
                     'specular="0.25 0.25 0.25" cutoff="85" castshadow="true"/>'
                     % (i, pos[0], pos[1], pos[2] - 0.02))
    lines.append('')
    # visual static geoms
    for gname, mesh, mat in STATIC_VISUAL:
        if not full and mesh not in ('floor', 'shelf_group_01'):
            continue
        lines.append('    <geom name="%s" class="visual" mesh="%s" material="%s" pos="0 0 0"/>' % (gname, mesh, mat))
    lines.append('')
    # collision geoms
    cols = static_collision_geoms()
    for cname, pos, half in cols:
        if not full and not cname.startswith(('floor', 'shelf_group_01')):
            continue
        lines.append('    <geom name="%s" class="collision" type="box" pos="%s" size="%s"/>' % (cname, f3(pos), f3(half)))
    lines.append('')

    if full:
        # slot anchor sites
        for a in L.slot_anchors():
            lines.append('    <site name="%s" pos="%s" size="0.02" rgba="0.10 0.85 0.30 0.6" group="4"/>' % (a['name'], f3(a['pos'])))
        lines.append('')
        # medicines
        items = L.medicine_layout()
        for it in items:
            lines.append('    <body name="%s" pos="%s" quat="1 0 0 0">' % (it['name'], f3(it['pos'])))
            lines.append('      <joint type="free" damping="%s" frictionloss="%s"/>'
                         % (PHYSICS['medicine_joint_damping'], PHYSICS['medicine_joint_frictionloss']))
            if it['cls'] == 'medicine_box':
                ixx, iyy, izz = inertia_box(it['mass'], L.BOX['w'], L.BOX['t'], L.BOX['h'])
                col = '      <geom name="%s_col" class="med_collision" type="box" size="%.4f %.4f %.4f"/>' % (
                    it['name'], L.BOX['w'] / 2.0, L.BOX['t'] / 2.0, L.BOX['h'] / 2.0)
            else:
                total_h = L.BOTTLE['body_h'] + L.BOTTLE['cap_h']
                ixx, iyy, izz = inertia_cyl(it['mass'], L.BOTTLE['r'], total_h)
                col = '      <geom name="%s_col" class="med_collision" type="cylinder" size="%.4f %.4f"/>' % (
                    it['name'], L.BOTTLE['r'], total_h / 2.0)
            lines.append('      <inertial pos="0 0 0" mass="%.4f" diaginertia="%.8f %.8f %.8f"/>' % (it['mass'], ixx, iyy, izz))
            lines.append('      <geom name="%s_vis" class="med_visual" mesh="%s" material="mat_%s"/>' % (it['name'], it['mesh'], it['mesh']))
            lines.append(col)
            lines.append('    </body>')
    else:
        # minimal sample: 3 boxes on shelf_01_layer_01
        a = L.slot_anchors()[0]
        top_z = a['pos'][2]
        for k, dx in enumerate([-0.62, -0.31, 0.0], 1):
            name = 'medicine_box_%03d' % k
            pos = (a['pos'][0] + dx, a['pos'][1] + L.SLOT['dy'], top_z + L.BOX['h'] / 2.0)
            ixx, iyy, izz = inertia_box(L.BOX['mass'], L.BOX['w'], L.BOX['t'], L.BOX['h'])
            lines.append('    <body name="%s" pos="%s" quat="1 0 0 0">' % (name, f3(pos)))
            lines.append('      <joint type="free" damping="%s" frictionloss="%s"/>'
                         % (PHYSICS['medicine_joint_damping'], PHYSICS['medicine_joint_frictionloss']))
            lines.append('      <inertial pos="0 0 0" mass="%.4f" diaginertia="%.8f %.8f %.8f"/>' % (L.BOX['mass'], ixx, iyy, izz))
            lines.append('      <geom name="%s_vis" class="med_visual" mesh="medicine_box_01" material="mat_medicine_box_01"/>' % name)
            lines.append('      <geom name="%s_col" class="med_collision" type="box" size="%.4f %.4f %.4f"/>'
                         % (name, L.BOX['w'] / 2.0, L.BOX['t'] / 2.0, L.BOX['h'] / 2.0))
            lines.append('    </body>')
    lines.append('  </worldbody>')
    return lines


def header(model_name, statistic_extent):
    p = PHYSICS
    return [
        '<mujoco model="%s">' % model_name,
        '  <!-- Generated by scripts/build_mjcf.py - do not edit by hand. -->',
        '  <!-- Units: meter, Z up, origin = store floor center. Robot side = -Y. -->',
        '  <compiler angle="radian" autolimits="true"/>',
        '  <option timestep="%s" gravity="%s" iterations="%d"/>' % (p['timestep'], f3(p['gravity']), p['iterations']),
        '  <statistic center="0 0 1.0" extent="%.1f"/>' % statistic_extent,
        '  <visual>',
        '    <headlight diffuse="0.5 0.5 0.5" ambient="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>',
        '    <rgba haze="0.15 0.25 0.35 1"/>',
        '    <global azimuth="180" elevation="-18"/>',
        '  </visual>',
    ]


def write_full():
    lines = header('matrix_pharmacy', 5.2)
    lines += build_asset_block()
    lines += build_default_block()
    lines += build_worldbody(full=True)
    lines.append('</mujoco>')
    path = os.path.join(MJCF_DIR, 'pharmacy_scene.xml')
    open(path, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    return path


def write_minimal():
    lines = header('matrix_pharmacy_minimal', 3.0)
    lines += build_asset_block()
    lines += build_default_block()
    lines += build_worldbody(full=False)
    lines.append('</mujoco>')
    path = os.path.join(MJCF_DIR, 'minimal_sample.xml')
    open(path, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    return path


def build_meta():
    slots = L.slot_anchors()
    items = L.medicine_layout()
    slot_items = {a['name']: [] for a in slots}
    for it in items:
        slot_items[it['anchor']].append(it)

    def item_meta(it):
        d = {
            'name': it['name'], 'class': it['cls'], 'variant': it['variant'], 'mesh': it['mesh'],
            'anchor': it['anchor'], 'shelf': it['shelf'], 'layer': it['layer'], 'slot': it['slot'],
            'pos': list(it['pos']), 'size': list(it['size']), 'mass': it['mass'],
            'quat': [1.0, 0.0, 0.0, 0.0], 'graspable': True,
        }
        if it['cls'] == 'medicine_box':
            # generic barcode strip drawn on the back (+Y) face of each box texture
            d['barcode_local'] = {'face': '+Y', 'center': [0.0, L.BOX['t'] / 2.0, -0.008],
                                  'size': [0.07, 0.0, 0.022]}
        return d

    slots_meta = []
    for a in slots:
        its = slot_items[a['name']]
        cls_count = {}
        for it in its:
            cls_count[it['cls']] = cls_count.get(it['cls'], 0) + 1
        slots_meta.append({
            'name': a['name'], 'shelf': a['shelf'], 'layer': a['layer'],
            'pos': list(a['pos']), 'size': list(a['size']),
            'top_z': a['pos'][2], 'front_dir': [0.0, -1.0, 0.0],
            'items': [it['name'] for it in its],
            'item_classes': cls_count,
            'item_details': [item_meta(it) for it in its],
        })

    meta = {
        'scene': 'matrix_pharmacy',
        'version': '1.0',
        'mjcf': 'mjcf/pharmacy_scene.xml',
        'minimal_mjcf': 'mjcf/minimal_sample.xml',
        'units': 'meter',
        'up_axis': 'Z',
        'origin': 'center of the store floor at z=0',
        'axes': {
            'X': 'store width, left(-4.5) to right(+4.5)',
            'Y': 'store depth, entrance/front(-3.0) to back wall(+3.0); shelves face -Y',
            'Z': 'up, floor z=0, ceiling z=2.8',
        },
        'robot_side': '-Y',
        'store': {
            'interior_x': [-L.STORE['size_x'] / 2, L.STORE['size_x'] / 2],
            'interior_y': [-L.STORE['size_y'] / 2, L.STORE['size_y'] / 2],
            'height': L.STORE['height'],
            'door': {'x': list(L.STORE['door_x']), 'height': L.STORE['door_h']},
        },
        'shelf': {
            'count': 4, 'width': L.SHELF['width'], 'depth': L.SHELF['depth'], 'height': L.SHELF['height'],
            'layer_top_z': list(L.SHELF['layers']), 'centers': [list(c) for c in L.SHELF['centers']],
            'names': list(L.SHELF['names']),
        },
        'slot_convention': {
            'name': 'shelf_<shelf:02d>_layer_<layer:02d>',
            'pos': 'center of the layer top surface (world coords)',
            'size': '[usable width X, usable depth Y, clearance height Z]',
            'front_dir': [0.0, -1.0, 0.0],
        },
        'physics': PHYSICS,
        'counts': {
            'slots': len(slots), 'medicines': len(items),
            'medicine_box': sum(1 for i in items if i['cls'] == 'medicine_box'),
            'medicine_bottle': sum(1 for i in items if i['cls'] == 'medicine_bottle'),
        },
        'yolo_classes': ['medicine_box', 'medicine_bottle', 'barcode_region', 'storage_slot'],
        'slots': slots_meta,
        'medicines': [item_meta(it) for it in items],
    }
    path = os.path.join(PROJ, 'scene_meta.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return path


def main():
    p1 = write_full()
    p2 = write_minimal()
    p3 = build_meta()
    meta = json.load(open(p3, encoding='utf-8'))
    print('MJCF_OK', p1, os.path.getsize(p1) // 1024, 'KB')
    print('MJCF_OK', p2, os.path.getsize(p2) // 1024, 'KB')
    print('META_OK', p3, 'counts=', meta['counts'])


if __name__ == '__main__':
    main()
