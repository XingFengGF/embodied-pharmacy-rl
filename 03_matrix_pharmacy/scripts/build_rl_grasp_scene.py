# -*- coding: utf-8 -*-
"""Build mjcf/pharmacy_rl_grasp.xml for dual-arm RL bottle grasping.

Material / texture handling added on top of pharmacy_with_g1.xml:
  1. Bottle visual material -> rl_bottle_XX.png (unique FRONT label at local -Y,
     distinct BACK instructions panel at local +Y; see gen_bottle_rl_textures.py).
  2. A bright green FRONT marker strip (+ dark BACK strip) visual geom on every bottle
     so the front direction is obvious in the live viewer window.
  3. Bottle collision split into body cylinder (r=0.02, h=0.075) + cap cylinder
     (r=0.012, h=0.025) instead of one r=0.02 cylinder, matching the visual mesh.
  4. Contact material: bottle friction 0.9, gripper pads friction 1.0 (condim 4 kept).

Run: & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts/build_rl_grasp_scene.py
"""
from __future__ import annotations

import copy
import os
import sys
import xml.etree.ElementTree as ET

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)
import layout as L

SRC = os.path.join(PROJ, 'mjcf', 'pharmacy_with_g1.xml')
DST = os.path.join(PROJ, 'mjcf', 'pharmacy_rl_grasp.xml')

BOTTLE_BODY_H = L.BOTTLE['body_h']        # 0.075
BOTTLE_CAP_H = L.BOTTLE['cap_h']          # 0.025
BOTTLE_R = L.BOTTLE['r']                  # 0.020
CAP_R = L.BOTTLE['cap_r']                  # 0.012


def sub(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})


def main():
    tree = ET.parse(SRC)
    root = tree.getroot()
    asset = root.find('asset')

    # ---- 1) RL bottle textures + materials
    for vi in range(1, L.N_BOTTLE_VARIANTS + 1):
        sub(asset, 'texture', type='2d', name='rl_bottle_%02d' % vi,
            file='../assets/visual/textures/rl_bottle_%02d.png' % vi)
        sub(asset, 'material', name='mat_rl_bottle_%02d' % vi, texture='rl_bottle_%02d' % vi,
            roughness='0.35', metallic='0.00', reflectance='0.05')

    # ---- 2) contact materials
    default = root.find('default')
    for cls, friction, condim in (('med_collision', '0.90 0.01 0.0001', '4'),
                                  ('g1_collision', '1.00 0.02 0.0001', None)):
        for d in default.iter('default'):
            if d.get('class') == cls:
                g = d.find('geom')
                if g is not None:
                    g.set('friction', friction)
                    if condim is not None:
                        g.set('condim', condim)

    # ---- 3) per-bottle material swap + front/back markers + two-part collision
    variant_of = {it['name']: it['variant'] for it in L.medicine_layout() if it['cls'] == 'medicine_bottle'}
    total_h = BOTTLE_BODY_H + BOTTLE_CAP_H
    body_cz = -total_h / 2.0 + BOTTLE_BODY_H / 2.0
    cap_cz = -total_h / 2.0 + BOTTLE_BODY_H + BOTTLE_CAP_H / 2.0
    n_bottles = 0
    for body in root.find('worldbody').findall('body'):
        name = body.get('name', '')
        if name not in variant_of:
            continue
        n_bottles += 1
        vi = variant_of[name]
        geoms = body.findall('geom')
        for g in geoms:
            if g.get('name') == name + '_vis':
                g.set('material', 'mat_rl_bottle_%02d' % vi)
            if g.get('name') == name + '_col':
                body.remove(g)
        # body + cap collision cylinders in the body local frame (origin = bottle centre)
        sub(body, 'geom', name=name + '_col_body', **{'class': 'med_collision'}, type='cylinder',
            pos='0 0 %.4f' % body_cz, size='%.4f %.4f' % (BOTTLE_R, BOTTLE_BODY_H / 2.0))
        sub(body, 'geom', name=name + '_col_cap', **{'class': 'med_collision'}, type='cylinder',
            pos='0 0 %.4f' % cap_cz, size='%.4f %.4f' % (CAP_R, BOTTLE_CAP_H / 2.0))
        # visual front marker (local -Y) and back marker (local +Y)
        sub(body, 'geom', name=name + '_front_marker', type='box', pos='0 %.4f 0.0' % (-BOTTLE_R - 0.0008),
            size='0.0075 0.0012 0.019', rgba='0.05 0.90 0.35 1', contype='0', conaffinity='0', group='2')
        sub(body, 'geom', name=name + '_back_marker', type='box', pos='0 %.4f 0.0' % (BOTTLE_R + 0.0008),
            size='0.0045 0.0012 0.019', rgba='0.10 0.11 0.14 1', contype='0', conaffinity='0', group='2')

    # ---- 4) torso column station-keeping: stiffen leg_joint4/5 so the column does not sag
    #         under dual-arm reaction torque (the sim equivalent of the real torso controller)
    for act in root.find('actuator'):
        if act.get('name') in ('leg_joint4', 'leg_joint5'):
            act.set('kp', '8000.0')
            act.set('kv', '800.0')
            act.set('forcerange', '-200.0 200.0')

    # ---- 5) faster control loop: 0.004 s physics step x 10 substeps = 0.04 s control period
    #         (keeps 25 Hz control, halves the number of physics steps per episode)
    opt = root.find('option')
    if opt is not None:
        opt.set('timestep', '0.004')

    root.set('model', 'matrix_pharmacy_g1_rl')
    ET.indent(root, space='  ')
    xml_text = '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding='unicode') + '\n'
    with open(DST, 'w', encoding='utf-8') as f:
        f.write(xml_text)
    print('WROTE', DST, '| bottles updated:', n_bottles)


if __name__ == '__main__':
    main()
