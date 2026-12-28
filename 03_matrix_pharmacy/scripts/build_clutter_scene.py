# -*- coding: utf-8 -*-
"""Build mjcf/pharmacy_clutter.xml + mjcf/pharmacy_clutter.json for the clutter pick-orient-place task.

What it does (all discovery is by XML naming / geometry, no hard-coded item names):
  1. Clears the source shelf layer (default shelf_03_layer_01): removes every free-joint item that
     rests on that board (found from the board collider geom).
  2. Adds the source bin (floor + 4 walls, low front wall) and the visual target pad on the board.
  3. Clones paper-box and bottle templates from the source scene as clutter_box_XX / clutter_bottle_XX,
     gives paper boxes a green FRONT marker (local -Y) + dark BACK marker (local +Y).
  4. Clamps the gripper actuator torque range to +/-0.7 N*m (start value, must be calibrated).
  5. Writes the manifest (roles, bin/target geometry, force thresholds, base pose, counts).

Run:
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts\\build_clutter_scene.py
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)

SRC = os.path.join(PROJ, 'mjcf', 'pharmacy_rl_grasp.xml')
DST = os.path.join(PROJ, 'mjcf', 'pharmacy_clutter.xml')
MANIFEST = os.path.join(PROJ, 'mjcf', 'pharmacy_clutter.json')

BOARD_NAME = 'shelf_group_03_board_layer_01_col'
CONTAINER = {
    'center': (1.25, 2.60), 'outer': (0.34, 0.20), 'wall_t': 0.008, 'floor_t': 0.006,
    # front lip must stay below the finger bottom when grasping at shelf level -> 4 mm
    'wall_h': {'front': 0.004, 'back': 0.050, 'left': 0.050, 'right': 0.050},
    'floor_gap': 0.004,          # floor top above the shelf board top
}
TARGET = {'radius': 0.045, 'thickness': 0.0015}
# one distinct target pad per arm zone: left arm places on the left of the bin (orange pads),
# right arm on the right of the bin (blue pads); every object gets its own slot.
# Pads are ordered deepest -> front (index 0 = deep). The horizontal gripper (base 0.14 m behind
# the TCP) cannot place deeper than ~2.62 m on this shelf, and a box already on a nearer pad
# blocks the gripper body, so the layout is a shallow 5 cm y-column and the env maps the bin's
# front row (picked first) to the deepest pad -> placement order is always deep -> front.
# Verified collision-free for all IK branches (hold closed + release open) by
# intermediate/_probe_pad_layout.py.
TARGET_SLOTS = (
    ('left', [(0.950, 2.61), (0.950, 2.56), (0.950, 2.51)]),
    ('right', [(1.540, 2.61), (1.540, 2.56), (1.540, 2.51)]),
)
N_BOX, N_BOTTLE = 6, 2
GRIP_FORCE_RANGE = 0.70          # N*m per gripper joint (calibrated: pinch force ~10 N box / ~8 N bottle)
GRIP_JOINT_DAMPING = 0.40        # calibrated (3.15 -> 0.40): closing time box ~1.7 s, bottle ~3.9 s at 50 Hz
GRIP_JOINT_FRICTIONLOSS = 0.02
BASE_POSE = (1.21, 1.78, math.pi / 2.0)
FORCE = {
    'F_target': [5.0, 8.0],
    'box': {'F_safe': 10.0, 'F_crush': 18.0},
    'bottle': {'F_safe': 15.0, 'F_crush': 30.0},
}
# per-arm workspace box (world frame) that the env clips TCP targets to
WORKSPACE = {
    'right': {'lo': [1.04, 2.16, 0.745], 'hi': [1.66, 2.82, 1.16]},
    'left': {'lo': [0.84, 2.16, 0.745], 'hi': [1.38, 2.82, 1.16]},
}
# where objects that are not in the bin this episode are parked: origin + index * spacing in x
PARKING = {'origin': [-2.0, -1.0, 0.12], 'spacing': 0.20}


def _f3(s, default=(0.0, 0.0, 0.0)):
    if s is None:
        return np.array(default, dtype=float)
    return np.array([float(v) for v in str(s).split()], dtype=float)


def yaw_quat(yaw):
    return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


def quat_from_euler(roll, pitch, yaw):
    """wxyz quaternion from Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy)


def sub(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})


def collect_templates(root):
    """Unique box / bottle template bodies (first occurrence of each visual mesh)."""
    wb = root.find('worldbody')
    boxes, bottles = [], []
    seen = set()
    for body in wb.findall('body'):
        if body.find("joint[@type='free']") is None:
            continue
        name = body.get('name', '')
        geoms = body.findall('geom')
        mesh = None
        col_types = []
        for g in geoms:
            if g.get('class') == 'med_visual':
                mesh = g.get('mesh')
            if g.get('class') == 'med_collision':
                col_types.append(g.get('type'))
        if mesh is None or mesh in seen:
            continue
        if mesh.startswith('medicine_box') and 'box' in col_types:
            seen.add(mesh)
            boxes.append((mesh, copy.deepcopy(body)))
        elif mesh.startswith('medicine_bottle') and 'cylinder' in col_types:
            seen.add(mesh)
            bottles.append((mesh, copy.deepcopy(body)))
    return boxes, bottles


def clone_object(template, old_name, new_name, pos, quat, box_dims=None, mass=None):
    b = copy.deepcopy(template)
    b.set('name', new_name)
    b.set('pos', '%.4f %.4f %.4f' % tuple(pos))
    b.set('quat', '%.6f %.6f %.6f %.6f' % tuple(quat))
    for g in b.findall('geom'):
        gn = g.get('name', '')
        if gn.startswith(old_name):
            g.set('name', new_name + gn[len(old_name):])
    if mass is not None:
        # each medicine has its own weight: rescale mass and inertia together
        inr = b.find('inertial')
        if inr is not None and inr.get('mass'):
            old_m = float(inr.get('mass'))
            inr.set('mass', '%.4f' % mass)
            if inr.get('diaginertia'):
                sc = mass / old_m
                inr.set('diaginertia', ' '.join('%.8f' % (float(v) * sc)
                                                for v in inr.get('diaginertia').split()))
    if box_dims is not None:
        # green FRONT marker on the local -Y broad face + dark BACK marker on +Y
        half_t = box_dims[1] / 2.0
        sub(b, 'geom', name=new_name + '_front_marker', type='box',
            pos='0 %.4f 0' % (-half_t - 0.0008), size='0.028 0.0010 0.014',
            rgba='0.05 0.90 0.35 1', contype='0', conaffinity='0', group='2')
        sub(b, 'geom', name=new_name + '_back_marker', type='box',
            pos='0 %.4f 0' % (half_t + 0.0008), size='0.028 0.0010 0.014',
            rgba='0.10 0.11 0.14 1', contype='0', conaffinity='0', group='2')
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=SRC)
    ap.add_argument('--dst', default=DST)
    ap.add_argument('--manifest', default=MANIFEST)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--n-box', type=int, default=N_BOX)
    ap.add_argument('--n-bottle', type=int, default=N_BOTTLE)
    ap.add_argument('--force-range', type=float, default=GRIP_FORCE_RANGE)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    tree = ET.parse(args.src)
    root = tree.getroot()
    wb = root.find('worldbody')
    default = root.find('default')

    # ---- 1) source shelf layer board (auto-discovered by name)
    board = None
    for g in wb.findall('geom'):
        if g.get('name') == BOARD_NAME:
            board = g
            break
    if board is None:
        raise RuntimeError('board geom %s not found' % BOARD_NAME)
    bpos = _f3(board.get('pos'))
    bhalf = _f3(board.get('size'))
    top_z = float(bpos[2] + bhalf[2])
    bx0, bx1 = float(bpos[0] - bhalf[0]), float(bpos[0] + bhalf[0])
    by0, by1 = float(bpos[1] - bhalf[1]), float(bpos[1] + bhalf[1])

    # templates first (some templates live on the cleared layer)
    box_tpls, bottle_tpls = collect_templates(root)
    if not box_tpls or not bottle_tpls:
        raise RuntimeError('no box/bottle templates found in source scene')

    # remove free-joint items resting on that board
    removed = []
    for body in list(wb.findall('body')):
        if body.find("joint[@type='free']") is None:
            continue
        if body.get('name', '') == 'base_link':
            continue
        p = _f3(body.get('pos'))
        if bx0 <= p[0] <= bx1 and by0 <= p[1] <= by1 and top_z - 0.02 <= p[2] <= top_z + 0.30:
            wb.remove(body)
            removed.append(body.get('name'))

    # ---- 2) source bin (static geoms) + target pad
    cx, cy = CONTAINER['center']
    ox, oy = CONTAINER['outer']
    wt, ft = CONTAINER['wall_t'], CONTAINER['floor_t']
    floor_top = top_z + CONTAINER['floor_gap']
    floor_cz = floor_top - ft / 2.0
    rgba_bin = '0.32 0.38 0.48 1'
    bin_specs = [
        ('floor', cx, cy, floor_cz, ox / 2, oy / 2, ft / 2),
        ('wall_front', cx, cy - oy / 2 + wt / 2, floor_top + CONTAINER['wall_h']['front'] / 2,
         ox / 2, wt / 2, CONTAINER['wall_h']['front'] / 2),
        ('wall_back', cx, cy + oy / 2 - wt / 2, floor_top + CONTAINER['wall_h']['back'] / 2,
         ox / 2, wt / 2, CONTAINER['wall_h']['back'] / 2),
        ('wall_left', cx - ox / 2 + wt / 2, cy, floor_top + CONTAINER['wall_h']['left'] / 2,
         wt / 2, oy / 2, CONTAINER['wall_h']['left'] / 2),
        ('wall_right', cx + ox / 2 - wt / 2, cy, floor_top + CONTAINER['wall_h']['right'] / 2,
         wt / 2, oy / 2, CONTAINER['wall_h']['right'] / 2),
    ]
    for role, x, y, z, hx, hy, hz in bin_specs:
        sub(wb, 'geom', name='clutter_bin_' + role, type='box',
            pos='%.4f %.4f %.4f' % (x, y, z), size='%.4f %.4f %.4f' % (hx, hy, hz),
            rgba=rgba_bin, friction='0.70 0.01 0.0001', solref='0.004 1', solimp='0.95 0.99 0.001',
            contype='1', conaffinity='1', group='3')

    tr, tt = TARGET['radius'], TARGET['thickness']
    colors = {'left': '1.0 0.55 0.05 0.85', 'right': '0.10 0.50 1.0 0.85'}
    ccolors = {'left': '1.0 0.35 0.05 0.95', 'right': '0.05 0.30 0.90 0.95'}
    targets_manifest = []
    for arm, pts in TARGET_SLOTS:
        for i, (tx, ty) in enumerate(pts):
            nm = 'place_target_pad_%s_%d' % (arm, i)
            sub(wb, 'geom', name=nm, type='box',
                pos='%.4f %.4f %.4f' % (tx, ty, top_z + tt / 2 + 0.0002),
                size='%.4f %.4f %.4f' % (tr, tr, tt / 2), rgba=colors[arm],
                contype='0', conaffinity='0', group='2')
            for dx, dy in ((-tr, -tr), (-tr, tr), (tr, -tr), (tr, tr)):
                sub(wb, 'geom', name='%s_corner_%s_%s' % (nm, 'm' if dx < 0 else 'p', 'm' if dy < 0 else 'p'),
                    type='box', pos='%.4f %.4f %.4f' % (tx + dx, ty + dy, top_z + tt + 0.0004),
                    size='0.011 0.011 0.0018', rgba=ccolors[arm],
                    contype='0', conaffinity='0', group='2')
            targets_manifest.append({'name': nm, 'center': [tx, ty, round(top_z + tt, 4)],
                                     'radius': tr, 'surface_z': round(top_z, 4), 'arm': arm})

    # ---- 3) clutter objects inside the bin (default poses; env.reset re-randomises every episode)
    ix0, ix1 = cx - ox / 2 + wt, cx + ox / 2 - wt
    iy0, iy1 = cy - oy / 2 + wt, cy + oy / 2 - wt
    objs_manifest = []
    # default layout: 2 box columns x 3 rows (long axis X) + 2 bottles in the centre column,
    # non-overlapping so the raw XML settles cleanly; env.reset() re-randomises every episode
    cols_x = [ix0 + 0.080, ix1 - 0.080]
    rows_y = [iy0 + 0.030, cy, iy1 - 0.030]
    for i in range(args.n_box):
        mesh, tpl = box_tpls[i % len(box_tpls)]
        old_name = tpl.get('name')
        col = next(g for g in tpl.findall('geom') if g.get('class') == 'med_collision')
        dims = 2.0 * _f3(col.get('size'))
        new_name = 'clutter_box_%02d' % (i + 1)
        px = float(cols_x[i % 2] + rng.uniform(-0.003, 0.003))
        py = float(rows_y[(i // 2) % 3] + rng.uniform(-0.002, 0.002))
        pz = floor_top + dims[2] / 2.0 + 0.002
        quat = quat_from_euler(float(rng.uniform(-0.06, 0.06)), float(rng.uniform(-0.06, 0.06)),
                               float(rng.uniform(-0.12, 0.12)))
        mass = float(rng.uniform(0.05, 0.22))
        wb.append(clone_object(tpl, old_name, new_name, (px, py, pz), quat, box_dims=dims, mass=mass))
        objs_manifest.append({'name': new_name, 'kind': 'box', 'variant': mesh,
                              'size': dims.tolist(), 'mass': round(mass, 4)})
    for i in range(args.n_bottle):
        mesh, tpl = bottle_tpls[i % len(bottle_tpls)]
        old_name = tpl.get('name')
        new_name = 'clutter_bottle_%02d' % (i + 1)
        px = float(cx + rng.uniform(-0.003, 0.003))
        py = float(rows_y[(i * 2) % 3])
        pz = floor_top + 0.05 + 0.002
        quat = quat_from_euler(float(rng.uniform(-0.05, 0.05)), float(rng.uniform(-0.05, 0.05)),
                               float(rng.uniform(-0.25, 0.25)))
        mass = float(rng.uniform(0.10, 0.40))
        wb.append(clone_object(tpl, old_name, new_name, (px, py, pz), quat, mass=mass))
        objs_manifest.append({'name': new_name, 'kind': 'bottle', 'variant': mesh,
                              'size': [0.04, 0.04, 0.10], 'mass': round(mass, 4)})

    # ---- 4) gripper torque clamp + joint damping (calibrated: damping 3.15 -> 0.4 so that a
    #         +/-0.7 N*m limit still closes in <1 s and caps the pinch force at ~10 N)
    for act in root.find('actuator'):
        if act.get('name') in ('left_gripper_joint', 'right_gripper_joint'):
            act.set('forcerange', '%.3f %.3f' % (-args.force_range, args.force_range))
    for body in root.iter('body'):
        for j in body.findall('joint'):
            if j.get('name') in ('left_gripper_joint', 'right_gripper_joint'):
                j.set('damping', '%.3f' % GRIP_JOINT_DAMPING)
                j.set('frictionloss', '%.3f' % GRIP_JOINT_FRICTIONLOSS)

    # robot collision geoms live in their own geom group (5) and the depth raycast cameras
    # whitelist only the scene (groups 0-4), so the wrist depth never sees the robot itself
    for g in root.iter('geom'):
        if g.get('contype') == '0' and g.get('conaffinity') == '1' and g.get('group') == '3':
            g.set('group', '5')
    for rc in root.iter('raycastcamera'):
        if rc.get('name', '').endswith('_camera_depth'):
            rc.set('groups', '0 1 2 3 4')
    root.set('model', 'matrix_pharmacy_clutter')
    ET.indent(root, space='  ')
    text = '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding='unicode') + '\n'
    with open(args.dst, 'w', encoding='utf-8') as f:
        f.write(text)

    # ---- 5) manifest
    manifest = {
        'scene': 'matrix_pharmacy_clutter',
        'xml': os.path.relpath(args.dst, PROJ).replace('\\', '/'),
        'source_xml': os.path.relpath(args.src, PROJ).replace('\\', '/'),
        'base_pose': list(BASE_POSE),
        'shelf_layer': {'shelf': 3, 'layer': 1, 'top_z': round(top_z, 4)},
        'container': {
            'name': 'clutter_bin', 'prefix': 'clutter_bin_',
            'center': [cx, cy], 'outer': [ox, oy], 'inner_x': [ix0, ix1], 'inner_y': [iy0, iy1],
            'floor_top_z': round(floor_top, 4), 'wall_t': wt, 'floor_t': ft,
            'wall_h': CONTAINER['wall_h'],
        },
        'targets': targets_manifest,
        'objects': {'prefix': 'clutter_', 'counts': {'box': [4, args.n_box], 'bottle': [1, args.n_bottle]},
                    'all': objs_manifest},
        'gripper': {
            'forcerange': args.force_range, 'joint_damping': GRIP_JOINT_DAMPING,
            # calibrated on the clutter scene: TCP = object centre - pinch_ahead * approach_dir
            # (the 2F-85 pads sit ~2 cm ahead of the 0.14 m TCP and swing forward while closing)
            'pinch_ahead': 0.020,
            'grasp_z_offset': {'box': 0.005, 'bottle': 0.0},
            'measured': {
                'hold_force_N': {'box': [10.4, 10.3], 'bottle': [8.2, 8.0]},
                'close_steps_to_contact': {'box': 83, 'bottle': 193},
                'lift_dz_m': 0.102,
            },
        },
        'force': FORCE,
        'workspace': WORKSPACE,
        'parking': PARKING,
        'robot': {
            'base_body': 'base_link',
            'arm_joints': {s: ['%s_arm_joint%d' % (s, i) for i in range(1, 8)] for s in ('left', 'right')},
            'gripper_joints': {'left': 'left_gripper_joint', 'right': 'right_gripper_joint'},
            'gripper_actuators': {'left': 'left_gripper_joint', 'right': 'right_gripper_joint'},
            'finger_links': {'left': ['left_gripper_r_finger_link', 'left_gripper_l_finger_link'],
                             'right': ['right_gripper_r_finger_link', 'right_gripper_l_finger_link']},
        },
        'perception': {
            'wrist_cameras': {'right': 'right_wrist_camera', 'left': 'left_wrist_camera'},
            'depth_suffix': '_depth', 'rgb_resolution': [640, 480], 'fovy_deg': 45.0,
            'det_onnx': 'models/yolo/med4_det.onnx', 'pose_onnx': 'models/yolo/gripper_pose.onnx',
        },
    }
    with open(args.manifest, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print('WROTE', args.dst)
    print('WROTE', args.manifest)
    print('removed shelf items:', removed)
    print('clutter objects: %d box + %d bottle' % (args.n_box, args.n_bottle))
    print('bin inner x [%.4f, %.4f] y [%.4f, %.4f] floor_top_z=%.4f' % (ix0, ix1, iy0, iy1, floor_top))
    print('target pads: %d (radius %.3f)' % (len(targets_manifest), tr))
    for tg in targets_manifest:
        print('  %-26s arm=%-5s center=(%.3f, %.3f)' % (tg['name'], tg['arm'], tg['center'][0], tg['center'][1]))
    print('gripper forcerange +/-%.2f' % args.force_range)


if __name__ == '__main__':
    main()
