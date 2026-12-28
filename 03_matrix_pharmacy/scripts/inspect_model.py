# -*- coding: utf-8 -*-
"""Inspect a GLB/BLEND model in Blender headless: objects, bounds, materials, textures, tri counts."""
import bpy, sys, os
from mathutils import Vector

path = sys.argv[sys.argv.index('--') + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
if path.lower().endswith('.blend'):
    bpy.ops.wm.open_mainfile(filepath=path)
else:
    bpy.ops.import_scene.gltf(filepath=path)

print('=== FILE', path)
print('objects:', len(bpy.data.objects))
for o in bpy.data.objects:
    if o.type == 'MESH':
        me = o.data
        me.calc_loop_triangles()
        bb = [o.matrix_world @ Vector(c) for c in o.bound_box]
        mn = Vector((min(v.x for v in bb), min(v.y for v in bb), min(v.z for v in bb)))
        mx = Vector((max(v.x for v in bb), max(v.y for v in bb), max(v.z for v in bb)))
        print('MESH %-40s tris=%6d verts=%6d min=(%.3f,%.3f,%.3f) max=(%.3f,%.3f,%.3f) mats=%s' % (
            o.name, len(me.loop_triangles), len(me.vertices), mn.x, mn.y, mn.z, mx.x, mx.y, mx.z,
            [m.name if m else None for m in me.materials]))
    else:
        print('OBJ  %-40s type=%s' % (o.name, o.type))
print('materials:', [(m.name, m.use_nodes) for m in bpy.data.materials])
print('images:', [(i.name, i.size[0], i.size[1], i.file_format, i.packed_file is not None) for i in bpy.data.images])
for m in bpy.data.materials:
    if m.use_nodes:
        for n in m.node_tree.nodes:
            if n.type == 'TEX_IMAGE' and n.image:
                print('  MAT', m.name, 'tex', n.image.name, n.image.size[0], n.image.size[1])
