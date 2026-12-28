# -*- coding: utf-8 -*-
"""Build mjcf/pharmacy_rl_carry.xml from pharmacy_rl_grasp.xml for the pick-carry-place task.

Changes:
  1. Remove medicine_box_032 at (2.39, 2.64) on shelf_04_layer_01 to free the target slot
     on the neighboring medicine cabinet (shelf_group_04). (Slot 2.08 is too close to the
     cabinet's left side panel: the robot's shoulder would hit the divider while reaching in.)
  2. Add a flat orange visual-only target pad at (2.39, 2.64, 0.7515) marking the placement spot.

Run: & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts/build_rl_carry_scene.py
"""
from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
SRC = os.path.join(PROJ, 'mjcf', 'pharmacy_rl_grasp.xml')
DST = os.path.join(PROJ, 'mjcf', 'pharmacy_rl_carry.xml')

REMOVE_BOX = 'medicine_box_032'
PLACE_POS = (2.39, 2.64)


def main():
    tree = ET.parse(SRC)
    root = tree.getroot()
    wb = root.find('worldbody')
    removed = False
    for body in list(wb.findall('body')):
        if body.get('name') == REMOVE_BOX:
            wb.remove(body)
            removed = True
    # visual-only target pad on the freed slot
    ET.SubElement(wb, 'geom', {
        'name': 'place_target_pad', 'type': 'box',
        'pos': '%.4f %.4f 0.7515' % (PLACE_POS[0], PLACE_POS[1]),
        'size': '0.055 0.055 0.0015', 'rgba': '1.0 0.55 0.05 0.85',
        'contype': '0', 'conaffinity': '0', 'group': '2'})
    # visual ring-style corner marks so the pad reads as a target
    for dx, dy in ((-0.055, -0.055), (-0.055, 0.055), (0.055, -0.055), (0.055, 0.055)):
        ET.SubElement(wb, 'geom', {
            'name': 'place_target_corner_%s_%s' % ('m' if dx < 0 else 'p', 'm' if dy < 0 else 'p'),
            'type': 'box', 'pos': '%.4f %.4f 0.7525' % (PLACE_POS[0] + dx, PLACE_POS[1] + dy),
            'size': '0.012 0.012 0.002', 'rgba': '1.0 0.35 0.05 0.95',
            'contype': '0', 'conaffinity': '0', 'group': '2'})
    root.set('model', 'matrix_pharmacy_g1_rl_carry')
    ET.indent(root, space='  ')
    text = '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding='unicode') + '\n'
    with open(DST, 'w', encoding='utf-8') as f:
        f.write(text)
    print('WROTE', DST, '| removed box:', removed)


if __name__ == '__main__':
    main()
