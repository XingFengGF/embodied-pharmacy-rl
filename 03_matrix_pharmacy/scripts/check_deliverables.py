# -*- coding: utf-8 -*-
"""Consistency check of generated deliverables (paths, MTL references, meta vs MJCF)."""
import os, re, json, sys, xml.etree.ElementTree as ET

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
errs = []

for xml_name in ('pharmacy_scene.xml', 'minimal_sample.xml'):
    xml_path = os.path.join(PROJ, 'mjcf', xml_name)
    tree = ET.parse(xml_path)
    root = tree.getroot()
    base = os.path.dirname(xml_path)
    refs = []
    for tag, attr in (('texture', 'file'), ('mesh', 'file')):
        for e in root.iter(tag):
            f = e.get(attr)
            if f:
                refs.append(os.path.normpath(os.path.join(base, f)))
    missing = [r for r in refs if not os.path.exists(r)]
    print('%s: asset refs=%d missing=%d' % (xml_name, len(refs), len(missing)))
    if missing:
        errs.append((xml_name, missing[:5]))

# MTL texture refs
vis = os.path.join(PROJ, 'assets', 'visual')
mtl_missing = []
for f in sorted(os.listdir(vis)):
    if f.endswith('.mtl'):
        for line in open(os.path.join(vis, f), encoding='utf-8'):
            if line.strip().startswith('map_Kd'):
                p = os.path.normpath(os.path.join(vis, line.strip().split(None, 1)[1]))
                if not os.path.exists(p):
                    mtl_missing.append((f, line.strip()))
print('mtl files=%d missing_texture_refs=%d' % (len([f for f in os.listdir(vis) if f.endswith('.mtl')]), len(mtl_missing)))
if mtl_missing:
    errs.append(mtl_missing[:5])

# OBJ <-> MTL
obj_missing_mtl = []
for f in sorted(os.listdir(vis)):
    if f.endswith('.obj'):
        txt = open(os.path.join(vis, f), encoding='utf-8', errors='ignore').read(4000)
        m = re.search(r'^mtllib\s+(.+)$', txt, re.M)
        if not m or not os.path.exists(os.path.join(vis, m.group(1).strip())):
            obj_missing_mtl.append(f)
print('visual obj=%d missing_mtllib=%d' % (len([f for f in os.listdir(vis) if f.endswith('.obj')]), len(obj_missing_mtl)))
if obj_missing_mtl:
    errs.append(obj_missing_mtl[:5])

# collision objs
col = os.path.join(PROJ, 'assets', 'collision')
col_objs = [f for f in os.listdir(col) if f.endswith('.obj')]
print('collision obj=%d' % len(col_objs))

# textures
tex = os.path.join(vis, 'textures')
big = []
for f in sorted(os.listdir(tex)):
    if f.endswith('.png'):
        with open(os.path.join(tex, f), 'rb') as fh:
            head = fh.read(24)
        w = int.from_bytes(head[16:20], 'big'); h = int.from_bytes(head[20:24], 'big')
        if max(w, h) > 2048:
            big.append((f, w, h))
print('textures=%d over_2k=%s' % (len([f for f in os.listdir(tex) if f.endswith('.png')]), big))

# meta consistency
meta = json.load(open(os.path.join(PROJ, 'scene_meta.json'), encoding='utf-8'))
slots = {s['name']: s for s in meta['slots']}
items = meta['medicines']
bad_anchor = [i['name'] for i in items if i['anchor'] not in slots]
bad_pos = []
for i in items:
    a = slots[i['anchor']]['pos']
    dx = i['pos'][0] - a[0]; dy = i['pos'][1] - a[1]; dz = i['pos'][2] - a[2]
    if abs(dx) > 0.79 or abs(dy) > 0.24 or not (0.02 <= dz <= 0.06):
        bad_pos.append((i['name'], round(dx, 3), round(dy, 3), round(dz, 3)))
slot_items = sum(len(s['items']) for s in meta['slots'])
print('meta: slots=%d items=%d slot_items=%d box=%d bottle=%d bad_anchor=%d bad_pos=%d' % (
    len(slots), len(items), slot_items, sum(1 for i in items if i['class'] == 'medicine_box'),
    sum(1 for i in items if i['class'] == 'medicine_bottle'), len(bad_anchor), len(bad_pos)))
if bad_anchor or bad_pos:
    errs.append((bad_anchor[:3], bad_pos[:3]))

# MJCF body/site counts
root = ET.parse(os.path.join(PROJ, 'mjcf', 'pharmacy_scene.xml')).getroot()
bodies = [b.get('name') for b in root.iter('body')]
sites = [s.get('name') for s in root.iter('site')]
print('mjcf full: bodies=%d sites=%d all_meta_items_in_mjcf=%s all_slots_in_mjcf=%s' % (
    len(bodies), len(sites), all(i['name'] in bodies for i in items), all(s in sites for s in slots)))

print('CONSISTENCY_OK' if not errs else 'CONSISTENCY_FAIL %s' % errs[:3])
sys.exit(0 if not errs else 1)
