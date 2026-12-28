# -*- coding: utf-8 -*-
"""Quick preview render of a model file (GLB/BLEND/OBJ) with auto camera framing."""
import bpy, sys, math, os
from mathutils import Vector

args = sys.argv[sys.argv.index('--') + 1:]
src, out_png = args[0], args[1]
az = float(args[2]) if len(args) > 2 else 25.0   # degrees
el = float(args[3]) if len(args) > 3 else 12.0
res = int(args[4]) if len(args) > 4 else 800

bpy.ops.wm.read_factory_settings(use_empty=True)
if src.lower().endswith('.blend'):
    bpy.ops.wm.open_mainfile(filepath=src)
elif src.lower().endswith(('.glb', '.gltf')):
    bpy.ops.import_scene.gltf(filepath=src)
elif src.lower().endswith('.obj'):
    bpy.ops.wm.obj_import(filepath=src)
elif src.lower().endswith('.stl'):
    bpy.ops.wm.stl_import(filepath=src)
elif src.lower().endswith(('.xml', '.mjcf')):
    # fallback: not supported here
    raise SystemExit('use mxview for mjcf')

# compute world bbox of all meshes
mn = Vector((1e9, 1e9, 1e9)); mx = Vector((-1e9, -1e9, -1e9))
for o in bpy.data.objects:
    if o.type == 'MESH':
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            mn = Vector((min(mn.x, w.x), min(mn.y, w.y), min(mn.z, w.z)))
            mx = Vector((max(mx.x, w.x), max(mx.y, w.y), max(mx.z, w.z)))
center = (mn + mx) * 0.5
size = (mx - mn)
radius = max(size.x, size.y, size.z) * 0.5

# ground plane
bpy.ops.mesh.primitive_plane_add(size=max(6.0, radius * 12), location=(center.x, center.y, mn.z - 0.001))
floor = bpy.context.active_object
fm = bpy.data.materials.new('floor'); fm.use_nodes = True
fm.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.55, 0.55, 0.55, 1)
floor.data.materials.append(fm)

# lights
def add_light(name, loc, energy, size_=2.0):
    ld = bpy.data.lights.new(name, 'AREA'); ld.energy = energy; ld.size = size_
    lo = bpy.data.objects.new(name, ld); lo.location = loc
    d = center - Vector(loc); lo.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    bpy.context.collection.objects.link(lo)
add_light('key', center + Vector((radius * 2.5, -radius * 3.0, radius * 3.0)), 400 * radius * radius + 200, radius * 2)
add_light('fill', center + Vector((-radius * 3.0, -radius * 2.0, radius * 2.0)), 200 * radius * radius + 100, radius * 2)

# camera
cam_d = bpy.data.cameras.new('cam'); cam = bpy.data.objects.new('cam', cam_d)
bpy.context.collection.objects.link(cam); bpy.context.scene.camera = cam
a = math.radians(az); e = math.radians(el)
dist = radius * 3.6 / max(0.35, math.cos(math.radians(35)))
dirv = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
cam.location = center + dirv * dist
cam.rotation_euler = (center - cam.location).to_track_quat('-Z', 'Y').to_euler()
cam_d.lens = 50
cam_d.clip_end = 1000

sc = bpy.context.scene
sc.render.engine = 'CYCLES'
sc.cycles.device = 'CPU'
sc.cycles.samples = 24
sc.render.resolution_x = res; sc.render.resolution_y = res
sc.render.film_transparent = False
sc.world = bpy.data.worlds.new('w'); sc.world.use_nodes = True
sc.world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.75, 0.78, 0.82, 1)
sc.world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.6
sc.render.filepath = out_png
sc.render.image_settings.file_format = 'PNG'
bpy.ops.render.render(write_still=True)
print('PREVIEW_OK', out_png)
