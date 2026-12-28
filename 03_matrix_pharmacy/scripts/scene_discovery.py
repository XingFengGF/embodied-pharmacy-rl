# -*- coding: utf-8 -*-
"""Scene auto-discovery from MJCF (+ optional manifest): no hard-coded object names / coordinates.

Returns a plain-dict scene description used by clutter_env / expert / eval:
  objects[]  : every free-joint non-robot body matching the object prefix
               (kind box|bottle, size, mass, front_local, up_local, grasp_local, geom names)
  container  : source bin (floor top z, inner x/y range, outer size) from clutter_bin_* geoms
  target     : placement pad centre / radius from the target geom
  robot      : base body, arm joints, gripper joints/actuators, finger links, base pose
  force      : grip force thresholds (F_target, per-kind F_safe / F_crush)

Run standalone:
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts/scene_discovery.py
"""
from __future__ import annotations

import json
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)

DEFAULT_FORCE = {
    'F_target': [5.0, 8.0],
    'box': {'F_safe': 10.0, 'F_crush': 18.0},
    'bottle': {'F_safe': 15.0, 'F_crush': 30.0},
}
DEFAULT_ARM_JOINTS = {s: ['%s_arm_joint%d' % (s, i) for i in range(1, 8)] for s in ('left', 'right')}
DEFAULT_FINGER_LINKS = {
    'left': ['left_gripper_r_finger_link', 'left_gripper_l_finger_link'],
    'right': ['right_gripper_r_finger_link', 'right_gripper_l_finger_link'],
}


def _f3(s, default=(0.0, 0.0, 0.0)):
    if s is None:
        return np.array(default, dtype=float)
    return np.array([float(x) for x in str(s).split()], dtype=float)


def quat_wxyz_to_mat(q):
    w, x, y, z = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]],
        dtype=float)


def _is_collision(g):
    if g.get('contype') == '0':
        return False
    cls = g.get('class', '')
    return cls in ('collision', 'med_collision') or g.get('type') in ('box', 'cylinder', 'sphere', 'capsule')


def discover_objects(root, prefix='clutter_', robot_bodies=('base_link',)):
    """Free-joint non-robot bodies whose name starts with `prefix`."""
    wb = root.find('worldbody')
    out = []
    for body in wb.findall('body'):
        name = body.get('name', '')
        if not name.startswith(prefix):
            continue
        if any(name.startswith(rb) for rb in robot_bodies):
            continue
        if body.find("joint[@type='free']") is None:
            continue
        pos = _f3(body.get('pos'))
        quat = _f3(body.get('quat'), (1.0, 0.0, 0.0, 0.0))
        geoms = body.findall('geom')
        col = [g for g in geoms if _is_collision(g)]
        cyl = [g for g in col if g.get('type') == 'cylinder']
        box = [g for g in col if g.get('type') == 'box']
        if cyl:
            kind = 'bottle'
            r = max(float(_f3(g.get('size'))[0]) for g in cyl)
            z_lo = min(float(_f3(g.get('pos'))[2]) - float(_f3(g.get('size'))[1]) for g in cyl)
            z_hi = max(float(_f3(g.get('pos'))[2]) + float(_f3(g.get('size'))[1]) for g in cyl)
            size = np.array([2 * r, 2 * r, z_hi - z_lo], dtype=float)
            grasp_local = np.array([0.0, 0.0, 0.0])  # TCP height = bottle centre (calibrated)
        elif box:
            kind = 'box'
            s = _f3(box[0].get('size'))
            size = 2.0 * s
            grasp_local = np.array([0.0, 0.0, 0.0])
        else:
            continue
        front = np.array([0.0, -1.0, 0.0])
        for g in geoms:
            if g.get('name') == name + '_front_marker':
                p = _f3(g.get('pos'))
                v = np.array([p[0], p[1], 0.0])
                n = float(np.linalg.norm(v))
                if n > 1e-6:
                    front = v / n
        inertial = body.find('inertial')
        mass = float(inertial.get('mass')) if inertial is not None and inertial.get('mass') else 0.0
        out.append({
            'name': name, 'kind': kind,
            'pos': pos.tolist(), 'quat': quat.tolist(),
            'size': size.tolist(), 'mass': mass,
            'front_local': front.tolist(), 'up_local': [0.0, 0.0, 1.0],
            'grasp_local': grasp_local.tolist(),
            'geoms': [g.get('name') for g in geoms if g.get('name')],
            'col_geoms': [g.get('name') for g in col if g.get('name')],
        })
    return out


def discover_container(root, prefix='clutter_bin_'):
    wb = root.find('worldbody')
    parts = {}
    for g in wb.findall('geom'):
        nm = g.get('name') or ''
        if nm.startswith(prefix):
            parts[nm[len(prefix):]] = g
    if not parts:
        return None
    info = {'name': prefix.rstrip('_'), 'parts': {}}
    for role, g in parts.items():
        pos = _f3(g.get('pos'))
        half = _f3(g.get('size'))
        info['parts'][role] = {'pos': pos.tolist(), 'half': half.tolist()}
    fl = info['parts'].get('floor')
    if fl is not None:
        info['floor_top_z'] = float(fl['pos'][2] + fl['half'][2])
    lw, rw = info['parts'].get('wall_left'), info['parts'].get('wall_right')
    if lw and rw:
        info['inner_x'] = [float(lw['pos'][0] + lw['half'][0]), float(rw['pos'][0] - rw['half'][0])]
        info['outer_x'] = [float(lw['pos'][0] - lw['half'][0]), float(rw['pos'][0] + rw['half'][0])]
    fw, bw = info['parts'].get('wall_front'), info['parts'].get('wall_back')
    if fw and bw:
        info['inner_y'] = [float(fw['pos'][1] + fw['half'][1]), float(bw['pos'][1] - bw['half'][1])]
        info['outer_y'] = [float(fw['pos'][1] - fw['half'][1]), float(bw['pos'][1] + bw['half'][1])]
    if 'inner_x' in info and 'inner_y' in info:
        info['center'] = [0.5 * (info['inner_x'][0] + info['inner_x'][1]),
                          0.5 * (info['inner_y'][0] + info['inner_y'][1])]
    info['wall_height'] = {k: float(2 * v['half'][2]) for k, v in info['parts'].items() if k.startswith('wall')}
    return info


def discover_target(root, name='place_target_pad'):
    wb = root.find('worldbody')
    for g in wb.findall('geom'):
        if g.get('name') == name:
            pos = _f3(g.get('pos'))
            half = _f3(g.get('size'))
            return {'name': name, 'center': pos.tolist(), 'half': half.tolist(),
                    'radius': float(min(half[0], half[1]))}
    return None


def discover_targets(root, manifest):
    """All target pads (manifest 'targets' list, or the single legacy 'target')."""
    specs = manifest.get('targets') or []
    if not specs and manifest.get('target'):
        specs = [dict(manifest['target'], arm='right')]
    wb = root.find('worldbody')
    geoms = {g.get('name'): g for g in wb.findall('geom')}
    out = []
    for sp in specs:
        g = geoms.get(sp.get('name'))
        if g is None:
            continue
        pos = _f3(g.get('pos'))
        half = _f3(g.get('size'))
        out.append({'name': sp['name'], 'center': pos.tolist(), 'half': half.tolist(),
                    'radius': float(sp.get('radius', min(half[0], half[1]))),
                    'arm': sp.get('arm', 'right')})
    return out


def discover_robot(root, manifest=None):
    m = (manifest or {}).get('robot', {})
    act_names = [a.get('name') for a in root.find('actuator')]
    return {
        'base_body': m.get('base_body', 'base_link'),
        'arm_joints': m.get('arm_joints', DEFAULT_ARM_JOINTS),
        'gripper_joints': m.get('gripper_joints', {'left': 'left_gripper_joint', 'right': 'right_gripper_joint'}),
        'gripper_actuators': m.get('gripper_actuators', {'left': 'left_gripper_joint', 'right': 'right_gripper_joint'}),
        'finger_links': m.get('finger_links', DEFAULT_FINGER_LINKS),
        'actuators': act_names,
    }


def discover(xml_path, manifest_path=None, prefix='clutter_', bin_prefix='clutter_bin_'):
    """Discover everything needed by the environment from XML + manifest."""
    manifest = {}
    if manifest_path and os.path.isfile(manifest_path):
        with open(manifest_path, encoding='utf-8') as f:
            manifest = json.load(f)
    root = ET.parse(xml_path).getroot()
    scene = {
        'xml': xml_path,
        'manifest': manifest,
        'objects': discover_objects(root, prefix=prefix),
        'container': discover_container(root, prefix=bin_prefix),
        'target': discover_target(root, manifest.get('target', {}).get('name', 'place_target_pad')),
        'targets': discover_targets(root, manifest),
        'robot': discover_robot(root, manifest),
        'force': manifest.get('force', DEFAULT_FORCE),
        'base_pose': manifest.get('base_pose', [1.21, 1.78, math.pi / 2.0]),
        'shelf_layer': manifest.get('shelf_layer'),
    }
    if scene['target'] is not None and manifest.get('target', {}).get('radius'):
        scene['target']['radius'] = float(manifest['target']['radius'])
    return scene


if __name__ == '__main__':
    default_xml = os.path.join(PROJ, 'mjcf', 'pharmacy_clutter.xml')
    default_manifest = os.path.join(PROJ, 'mjcf', 'pharmacy_clutter.json')
    sc = discover(default_xml, default_manifest)
    print('xml:', default_xml)
    print('objects:', len(sc['objects']))
    for o in sc['objects']:
        print('  %-16s %-6s size=%s mass=%.3f front=%s grasp=%s' % (
            o['name'], o['kind'], np.round(o['size'], 3), o['mass'],
            np.round(o['front_local'], 2), np.round(o['grasp_local'], 3)))
    print('container:', json.dumps(sc['container'], ensure_ascii=False))
    print('target:', sc['target'])
    print('force:', sc['force'])
    print('base_pose:', sc['base_pose'])
