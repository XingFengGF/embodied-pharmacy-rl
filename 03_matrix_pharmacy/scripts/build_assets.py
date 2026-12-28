# -*- coding: utf-8 -*-
"""Blender headless build script for the pharmacy scene assets.

Run:
    blender --background --python scripts/build_assets.py

Steps:
  1. Import Grab3D pharmacy shelf, join, bake all materials to one 2K baseColor PNG,
     export decor_shelf_left.obj / decor_shelf_right.obj (world coords).
  2. Build room / 4 interactive shelves / counter / cabinet / sign / light fixtures,
     export OBJ + MTL (textures <=2K PNG in assets/visual/textures/).
  3. Build medicine box (6 variants) + bottle (4 variants) visual meshes (local coords).
  4. Build simplified collision meshes (boxes / cylinder) into assets/collision/.
  5. Render preview PNGs (renders/) and save a .blend preview + logs/assets_report.json.
"""
import bpy, bmesh, sys, os, json, math, re, time
from mathutils import Vector

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)
import layout as L

VIS = os.path.join(PROJ, 'assets', 'visual')
TEX = os.path.join(VIS, 'textures')
COL = os.path.join(PROJ, 'assets', 'collision')
RENDERS = os.path.join(PROJ, 'renders')
LOGS = os.path.join(PROJ, 'logs')
INTER = os.path.join(PROJ, 'intermediate')
for d in (VIS, TEX, COL, RENDERS, LOGS, INTER):
    os.makedirs(d, exist_ok=True)
RAW_GRAB = os.path.join(PROJ, 'raw', 'grab3d_pharmacy_shelf_boxes', 'pharmacy-shelf-boxes.glb')

REPORT = {}


def log(*a):
    print('[build]', *a)


# ------------------------------------------------------------------ helpers
def tris_of(obj):
    me = obj.data
    me.calc_loop_triangles()
    return len(me.loop_triangles)


def select_only(obj):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def make_material(name, tex_file, roughness=0.6, metallic=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    bsdf.inputs['Roughness'].default_value = roughness
    bsdf.inputs['Metallic'].default_value = metallic
    if tex_file:
        img = bpy.data.images.load(os.path.join(TEX, tex_file), check_existing=True)
        node = mat.node_tree.nodes.new('ShaderNodeTexImage')
        node.image = img
        mat.node_tree.links.new(node.outputs['Color'], bsdf.inputs['Base Color'])
    return mat


def make_object(name, verts, faces, uvs, mat):
    me = bpy.data.meshes.new(name + '_mesh')
    me.from_pydata(verts, [], faces)
    me.update()
    uvl = me.uv_layers.new(name='UVMap')
    li = 0
    for fi, f in enumerate(faces):
        fuv = uvs[fi]
        for k in range(len(f)):
            uvl.data[li].uv = fuv[k]
            li += 1
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    if mat is not None:
        me.materials.append(mat)
    return obj


def export_obj(obj, filename, with_material=True, out_dir=None):
    out_dir = out_dir or VIS
    path = os.path.join(out_dir, filename)
    select_only(obj)
    bpy.ops.wm.obj_export(filepath=path, export_selected_objects=True, export_materials=with_material,
                          export_uv=True, export_normals=True, apply_modifiers=True,
                          forward_axis='Y', up_axis='Z', path_mode='RELATIVE')
    if with_material:
        mtl = path[:-4] + '.mtl'
        if os.path.exists(mtl):
            s = open(mtl, encoding='utf-8').read()
            def repl(m):
                base = os.path.basename(m.group(1).replace('\\', '/').strip())
                return 'map_Kd textures/' + base
            s2 = re.sub(r'map_Kd\s+(.+)', repl, s)
            if s2 != s:
                open(mtl, 'w', encoding='utf-8').write(s2)
    me = obj.data
    me.calc_loop_triangles()
    REPORT[filename] = {'tris': len(me.loop_triangles), 'verts': len(me.vertices),
                        'bytes': os.path.getsize(path),
                        'dir': 'collision' if out_dir == COL else 'visual'}
    log('exported %-32s tris=%6d verts=%6d' % (filename, len(me.loop_triangles), len(me.vertices)))
    return path


def box_uv(spec, face_key):
    """spec: ('rect', u0,v0,u1,v1) | ('repeat', su, sv) | dict {face_key or '*': spec}."""
    if isinstance(spec, dict):
        spec = spec.get(face_key, spec.get('*', ('rect', 0, 0, 1, 1)))
    if spec[0] == 'rect':
        _, u0, v0, u1, v1 = spec
        return [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    _, su, sv = spec
    return [(0, 0), (su, 0), (su, sv), (0, sv)]


FACE_IDX = {
    '+X': (1, 2, 6, 5),
    '-X': (0, 4, 7, 3),
    '+Y': (2, 3, 7, 6),
    '-Y': (0, 1, 5, 4),
    '+Z': (4, 5, 6, 7),
    '-Z': (0, 3, 2, 1),
}


def append_box(verts, faces, uvs, center, size, uvspec):
    cx, cy, cz = center
    hx, hy, hz = size[0] / 2.0, size[1] / 2.0, size[2] / 2.0
    base = len(verts)
    P = [
        (cx - hx, cy - hy, cz - hz), (cx + hx, cy - hy, cz - hz),
        (cx + hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz - hz),
        (cx - hx, cy - hy, cz + hz), (cx + hx, cy - hy, cz + hz),
        (cx + hx, cy + hy, cz + hz), (cx - hx, cy + hy, cz + hz),
    ]
    verts.extend(P)
    for key, idxs in FACE_IDX.items():
        faces.append(tuple(base + i for i in idxs))
        uvs.append(box_uv(uvspec, key))


def append_cylinder(verts, faces, uvs, center, r, h, segs, side_uv, cap_uv):
    cx, cy, cz = center
    z0, z1 = cz - h / 2.0, cz + h / 2.0
    _, su0, sv0, su1, sv1 = side_uv
    _, cu0, cv0, cu1, cv1 = cap_uv
    ring_b, ring_t = [], []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        ring_b.append((x, y, z0))
        ring_t.append((x, y, z1))
    # side
    for i in range(segs):
        j = (i + 1) % segs
        base = len(verts)
        verts.extend([ring_b[i], ring_b[j], ring_t[j], ring_t[i]])
        faces.append((base, base + 1, base + 2, base + 3))
        u0 = su0 + (su1 - su0) * i / segs
        u1 = su0 + (su1 - su0) * (i + 1) / segs
        uvs.append([(u0, sv0), (u1, sv0), (u1, sv1), (u0, sv1)])

    def cap_uv_pt(a):
        return (cu0 + (cu1 - cu0) * (0.5 + 0.5 * math.cos(a)),
                cv0 + (cv1 - cv0) * (0.5 + 0.5 * math.sin(a)))

    # top cap (+Z)
    cidx = len(verts)
    verts.append((cx, cy, z1))
    base_t = len(verts)
    verts.extend(ring_t)
    for i in range(segs):
        j = (i + 1) % segs
        faces.append((cidx, base_t + i, base_t + j))
        a0, a1 = 2.0 * math.pi * i / segs, 2.0 * math.pi * j / segs
        uvs.append([((cu0 + cu1) / 2, (cv0 + cv1) / 2), cap_uv_pt(a0), cap_uv_pt(a1)])
    # bottom cap (-Z)
    cidx = len(verts)
    verts.append((cx, cy, z0))
    base_b = len(verts)
    verts.extend(ring_b)
    for i in range(segs):
        j = (i + 1) % segs
        faces.append((cidx, base_b + j, base_b + i))
        a0, a1 = 2.0 * math.pi * i / segs, 2.0 * math.pi * j / segs
        uvs.append([((cu0 + cu1) / 2, (cv0 + cv1) / 2), cap_uv_pt(a1), cap_uv_pt(a0)])


def limit_tris(obj, max_tris=50000):
    n = tris_of(obj)
    if n > max_tris:
        select_only(obj)
        mod = obj.modifiers.new('decimate', 'DECIMATE')
        mod.ratio = max_tris / float(n)
        bpy.ops.object.modifier_apply(modifier=mod.name)
        log('decimated %s: %d -> %d tris' % (obj.name, n, tris_of(obj)))


# ------------------------------------------------------------------ Grab3D decor shelf (bake)
def build_decor_shelf():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=RAW_GRAB)
    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.join()
    obj = bpy.context.active_object
    obj.name = 'decor_shelf'
    obj.data.name = 'decor_shelf_mesh'
    for o in list(bpy.data.objects):
        if o is not obj and o.type == 'EMPTY':
            bpy.data.objects.remove(o, do_unlink=True)
    log('grab3d shelf joined: tris=%d verts=%d mats=%d' % (tris_of(obj), len(obj.data.vertices), len(obj.data.materials)))
    limit_tris(obj, 50000)

    # bake all materials -> one 2048 baseColor PNG
    me = obj.data
    uv = me.uv_layers.new(name='bake_uv')
    me.uv_layers.active = uv
    uv.active_render = True
    select_only(obj)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.004, area_weight=0.0,
                             correct_aspect=True, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode='OBJECT')

    img = bpy.data.images.new('decor_shelf_basecolor', 2048, 2048, alpha=False)
    for mat in me.materials:
        if mat is None:
            continue
        mat.use_nodes = True
        nt = mat.node_tree
        node = nt.nodes.new('ShaderNodeTexImage')
        node.image = img
        node.select = True
        nt.nodes.active = node

    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 1
    sc.render.bake.margin = 8
    sc.render.bake.use_clear = True
    select_only(obj)
    bpy.ops.object.bake(type='DIFFUSE', pass_filter={'COLOR'}, margin=8, use_clear=True)
    baked_path = os.path.join(TEX, 'decor_shelf_basecolor.png')
    img.filepath_raw = baked_path
    img.file_format = 'PNG'
    img.save()
    log('baked basecolor ->', baked_path, os.path.getsize(baked_path) // 1024, 'KB')

    baked = bpy.data.images.load(baked_path, check_existing=False)
    mat = bpy.data.materials.new('decor_shelf_mat')
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    bsdf.inputs['Roughness'].default_value = 0.5
    bsdf.inputs['Metallic'].default_value = 0.0
    tex = mat.node_tree.nodes.new('ShaderNodeTexImage')
    tex.image = baked
    mat.node_tree.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
    me.materials.clear()
    me.materials.append(mat)
    for p in me.polygons:
        p.material_index = 0

    # export one OBJ per decor instance in world coordinates
    for inst in L.DECOR_SHELF['instances']:
        dup = obj.copy()
        dup.data = obj.data.copy()
        dup.name = inst['name']
        bpy.context.collection.objects.link(dup)
        dup.location = inst['pos']
        dup.rotation_mode = 'XYZ'
        dup.rotation_euler = (0.0, 0.0, math.radians(inst['yaw_deg']))
        bpy.context.view_layer.update()
        select_only(dup)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        export_obj(dup, inst['name'] + '.obj', with_material=True)
        bpy.data.objects.remove(dup, do_unlink=True)
    bpy.data.objects.remove(obj, do_unlink=True)


# ------------------------------------------------------------------ static architecture
def build_static():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    parts = L.room_parts()
    by_name = {p['name']: p for p in parts}

    # --- floor / ceiling / walls / sign / light fixture
    mat_floor = make_material('mat_floor', 'floor_tile.png', roughness=0.8)
    mat_ceil = make_material('mat_ceiling', 'ceiling_white.png', roughness=0.9)
    mat_wall = make_material('mat_wall', 'wall_cream.png', roughness=0.9)
    mat_sign = make_material('mat_sign', 'sign_pharmacy.png', roughness=0.5)
    mat_light = make_material('mat_light', 'light_panel.png', roughness=0.3)

    def single_box_file(piece_name, obj_name, mat, uvspec):
        p = by_name[piece_name]
        v, f, u = [], [], []
        append_box(v, f, u, p['center'], p['size'], uvspec)
        o = make_object(obj_name, v, f, u, mat)
        export_obj(o, obj_name + '.obj')
        return o

    single_box_file('floor', 'floor', mat_floor, ('repeat', 4.5, 3.0))
    single_box_file('ceiling', 'ceiling', mat_ceil, ('repeat', 3.0, 2.0))
    for wn in ['wall_back', 'wall_left', 'wall_right', 'wall_front_left', 'wall_front_right', 'wall_front_lintel']:
        p = by_name[wn]
        su = max(p['size'][0], p['size'][1]) / 2.0
        sv = p['size'][2] / 2.0
        single_box_file(wn, wn, mat_wall, ('repeat', su, sv))

    # sign: front (-Y) shows the full texture, other faces a thin border strip
    p = by_name['sign_pharmacy']
    v, f, u = [], [], []
    append_box(v, f, u, p['center'], p['size'],
               {'-Y': ('rect', 0.0, 0.0, 1.0, 1.0), '+Y': ('rect', 0.0, 0.0, 1.0, 1.0), '*': ('rect', 0.0, 0.0, 1.0, 0.02)})
    o = make_object('sign_pharmacy', v, f, u, mat_sign)
    export_obj(o, 'sign_pharmacy.obj')

    # light fixtures (3 panels in one mesh)
    v, f, u = [], [], []
    for i in range(1, 4):
        p = by_name['light_%02d' % i]
        append_box(v, f, u, p['center'], p['size'], ('rect', 0.0, 0.0, 1.0, 1.0))
    o = make_object('light_fixture', v, f, u, mat_light)
    export_obj(o, 'light_fixture.obj')

    # --- interactive shelves
    mat_shelf = make_material('mat_shelf', 'shelf_surface.png', roughness=0.55)
    uv_white = ('rect', 0.01, 0.01, 0.49, 0.99)
    uv_wood = ('rect', 0.51, 0.01, 0.99, 0.99)
    for si in range(1, 5):
        v, f, u = [], [], []
        for part in L.shelf_parts(si):
            append_box(v, f, u, part['center'], part['size'], uv_white if part['mat'] == 'white' else uv_wood)
        o = make_object(L.SHELF['names'][si - 1], v, f, u, mat_shelf)
        export_obj(o, L.SHELF['names'][si - 1] + '.obj')

    # --- counter
    mat_counter = make_material('mat_counter', 'counter_surface.png', roughness=0.5)
    cuv = {'mint': ('rect', 0.01, 0.01, 0.99, 0.32),
           'wood': ('rect', 0.01, 0.34, 0.99, 0.65),
           'dark': ('rect', 0.01, 0.67, 0.99, 0.99)}
    v, f, u = [], [], []
    for part in L.counter_parts():
        append_box(v, f, u, part['center'], part['size'], cuv[part['mat']])
    o = make_object('counter', v, f, u, mat_counter)
    export_obj(o, 'counter.obj')

    # --- cabinet
    mat_cab = make_material('mat_cabinet', 'cabinet_surface.png', roughness=0.5)
    kuv = {'wood': ('rect', 0.01, 0.01, 0.99, 0.49),
           'glass': ('rect', 0.01, 0.51, 0.99, 0.74),
           'white': ('rect', 0.01, 0.76, 0.99, 0.99)}
    v, f, u = [], [], []
    for part in L.cabinet_parts():
        append_box(v, f, u, part['center'], part['size'], kuv[part['mat']])
    o = make_object('cabinet', v, f, u, mat_cab)
    export_obj(o, 'cabinet.obj')

    # --- decor shelves (re-import the already exported world-space OBJs so previews include them)
    for inst in L.DECOR_SHELF['instances']:
        bpy.ops.wm.obj_import(filepath=os.path.join(VIS, inst['name'] + '.obj'),
                              forward_axis='Y', up_axis='Z')


# ------------------------------------------------------------------ medicines (local coords)
def build_medicines():
    bw, bt, bh = L.BOX['w'], L.BOX['t'], L.BOX['h']
    pad = 0.002
    cell_uv = {
        '-Y': ('rect', 0.0 + pad, 0.5 + pad, 1 / 3.0 - pad, 1.0 - pad),
        '+Y': ('rect', 1 / 3.0 + pad, 0.5 + pad, 2 / 3.0 - pad, 1.0 - pad),
        '-X': ('rect', 2 / 3.0 + pad, 0.5 + pad, 1.0 - pad, 1.0 - pad),
        '+X': ('rect', 0.0 + pad, 0.0 + pad, 1 / 3.0 - pad, 0.5 - pad),
        '+Z': ('rect', 1 / 3.0 + pad, 0.0 + pad, 2 / 3.0 - pad, 0.5 - pad),
        '-Z': ('rect', 2 / 3.0 + pad, 0.0 + pad, 1.0 - pad, 0.5 - pad),
    }
    for vi in range(1, L.N_BOX_VARIANTS + 1):
        name = 'medicine_box_%02d' % vi
        mat = make_material('mat_' + name, name + '.png', roughness=0.5)
        v, f, u = [], [], []
        append_box(v, f, u, (0, 0, 0), (bw, bt, bh), cell_uv)
        o = make_object(name, v, f, u, mat)
        export_obj(o, name + '.obj')

    cap_uv = ('rect', 0.935, 0.03, 0.985, 0.09)
    for vi in range(1, L.N_BOTTLE_VARIANTS + 1):
        name = 'medicine_bottle_%02d' % vi
        mat = make_material('mat_' + name, name + '.png', roughness=0.35)
        v, f, u = [], [], []
        total_h = L.BOTTLE['body_h'] + L.BOTTLE['cap_h']
        body_cz = -total_h / 2.0 + L.BOTTLE['body_h'] / 2.0
        cap_cz = -total_h / 2.0 + L.BOTTLE['body_h'] + L.BOTTLE['cap_h'] / 2.0
        append_cylinder(v, f, u, (0, 0, body_cz), L.BOTTLE['r'], L.BOTTLE['body_h'], 24,
                        ('rect', 0.0, 0.0, 1.0, 1.0), cap_uv)
        append_cylinder(v, f, u, (0, 0, cap_cz), L.BOTTLE['cap_r'], L.BOTTLE['cap_h'], 20,
                        cap_uv, cap_uv)
        o = make_object(name, v, f, u, mat)
        export_obj(o, name + '.obj')


# ------------------------------------------------------------------ collision meshes
def build_collision():
    mat_none = None
    # room collision boxes
    for p in L.room_parts():
        if not p['collision']:
            continue
        v, f, u = [], [], []
        append_box(v, f, u, p['center'], p['size'], ('rect', 0, 0, 1, 1))
        o = make_object(p['name'] + '_col', v, f, u, mat_none)
        export_obj(o, p['name'] + '_collision.obj', with_material=False, out_dir=COL)
        bpy.data.objects.remove(o, do_unlink=True)

    # shelves: side panels + back + top + kick + one thin box per layer board
    for si in range(1, 5):
        v, f, u = [], [], []
        for part in L.shelf_parts(si):
            append_box(v, f, u, part['center'], part['size'], ('rect', 0, 0, 1, 1))
        name = L.SHELF['names'][si - 1] + '_collision'
        o = make_object(name, v, f, u, mat_none)
        export_obj(o, name + '.obj', with_material=False, out_dir=COL)
        bpy.data.objects.remove(o, do_unlink=True)

    # counter
    v, f, u = [], [], []
    for part in L.counter_parts():
        append_box(v, f, u, part['center'], part['size'], ('rect', 0, 0, 1, 1))
    o = make_object('counter_collision', v, f, u, mat_none)
    export_obj(o, 'counter_collision.obj', with_material=False, out_dir=COL)
    bpy.data.objects.remove(o, do_unlink=True)

    # cabinet: one box (world-aligned, rotated 90 deg)
    c = L.CABINET
    v, f, u = [], [], []
    append_box(v, f, u, (c['center'][0], c['center'][1], c['h'] / 2.0), (c['d'], c['w'], c['h']), ('rect', 0, 0, 1, 1))
    o = make_object('cabinet_collision', v, f, u, mat_none)
    export_obj(o, 'cabinet_collision.obj', with_material=False, out_dir=COL)
    bpy.data.objects.remove(o, do_unlink=True)

    # decor shelves: one box each, rotated
    sx, sy, sz = L.DECOR_SHELF['size']
    for inst in L.DECOR_SHELF['instances']:
        yaw = abs(inst['yaw_deg'])
        size = (sy, sx, sz) if abs(yaw - 90.0) < 1e-6 else (sx, sy, sz)
        cx, cy, cz = inst['pos']
        v, f, u = [], [], []
        append_box(v, f, u, (cx, cy, cz + sz / 2.0), size, ('rect', 0, 0, 1, 1))
        name = inst['name'] + '_collision'
        o = make_object(name, v, f, u, mat_none)
        export_obj(o, name + '.obj', with_material=False, out_dir=COL)
        bpy.data.objects.remove(o, do_unlink=True)

    # medicine box collision (local coords, centered)
    v, f, u = [], [], []
    append_box(v, f, u, (0, 0, 0), (L.BOX['w'], L.BOX['t'], L.BOX['h']), ('rect', 0, 0, 1, 1))
    o = make_object('medicine_box_collision', v, f, u, mat_none)
    export_obj(o, 'medicine_box_collision.obj', with_material=False, out_dir=COL)
    bpy.data.objects.remove(o, do_unlink=True)

    # medicine bottle collision: cylinder r=0.02 h=0.10 (local coords, centered)
    total_h = L.BOTTLE['body_h'] + L.BOTTLE['cap_h']
    v, f, u = [], [], []
    append_cylinder(v, f, u, (0, 0, 0), L.BOTTLE['r'], total_h, 20, ('rect', 0, 0, 1, 1), ('rect', 0, 0, 1, 1))
    o = make_object('medicine_bottle_collision', v, f, u, mat_none)
    export_obj(o, 'medicine_bottle_collision.obj', with_material=False, out_dir=COL)
    bpy.data.objects.remove(o, do_unlink=True)


# ------------------------------------------------------------------ preview render
def render_previews():
    sc = bpy.context.scene
    # place medicine instances (sharing mesh data with the variant objects)
    variant_objs = {o.name: o for o in bpy.data.objects if o.name.startswith('medicine_')}
    items = L.medicine_layout()
    for it in items:
        src = variant_objs[it['mesh']]
        dup = bpy.data.objects.new(it['name'], src.data)
        bpy.context.collection.objects.link(dup)
        dup.location = it['pos']
    # hide the template objects at origin
    for o in variant_objs.values():
        o.hide_render = True

    # world + lights
    sc.world = bpy.data.worlds.new('world')
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = (0.85, 0.88, 0.92, 1.0)
    bg.inputs['Strength'].default_value = 0.8
    for i, pos in enumerate(L.LIGHT_PANEL['centers'], 1):
        ld = bpy.data.lights.new('panel_%02d' % i, 'AREA')
        ld.energy = 180
        ld.size = 1.4
        lo = bpy.data.objects.new('panel_%02d' % i, ld)
        lo.location = (pos[0], pos[1], pos[2] - 0.03)
        lo.rotation_euler = (0.0, 0.0, 0.0)  # area light points -Z by default
        bpy.context.collection.objects.link(lo)
    # camera
    cam_d = bpy.data.cameras.new('preview_cam')
    cam = bpy.data.objects.new('preview_cam', cam_d)
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    cam_d.lens = 16
    cam_d.clip_end = 100

    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 32
    sc.render.resolution_x = 1200
    sc.render.resolution_y = 800
    sc.render.image_settings.file_format = 'PNG'

    def shoot(name, loc, target, ortho=None, lens=16):
        cam.location = loc
        d = Vector(target) - Vector(loc)
        cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
        if ortho:
            cam_d.type = 'ORTHO'
            cam_d.ortho_scale = ortho
        else:
            cam_d.type = 'PERSP'
            cam_d.lens = lens
        sc.render.filepath = os.path.join(RENDERS, name)
        bpy.ops.render.render(write_still=True)
        log('rendered', sc.render.filepath)

    # perspective from inside the store (near the entrance, looking at the back-wall shelves)
    shoot('scene_preview_persp.png', (-0.9, -2.65, 1.70), (0.3, 2.4, 1.05))
    # top-down: hide ceiling and light panels so the interior is visible
    for o in bpy.data.objects:
        if o.name in ('ceiling', 'light_fixture'):
            o.hide_render = True
    shoot('scene_preview_top.png', (0.0, 0.0, 12.0), (0.0, 0.0, 0.0), ortho=11.5)
    for o in bpy.data.objects:
        if o.name in ('ceiling', 'light_fixture'):
            o.hide_render = False
    shoot('scene_preview_shelf_closeup.png', (0.9, 0.35, 1.40), (0.9, 2.7, 1.25), lens=28)
    shoot('scene_preview_decor_shelf.png', (-2.4, -2.4, 1.55), (-4.35, -0.8, 1.20), lens=20)

    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(INTER, 'pharmacy_preview.blend'))
    log('saved preview blend')


def main():
    t0 = time.time()
    log('=== 1/5 decor shelf (Grab3D bake) ===')
    build_decor_shelf()
    log('=== 2/5 static architecture ===')
    build_static()
    log('=== 3/5 medicines ===')
    build_medicines()
    log('=== 4/5 collision meshes ===')
    build_collision()
    log('=== 5/5 preview render ===')
    render_previews()
    total_tris = sum(v['tris'] for k, v in REPORT.items() if not k.endswith('_collision.obj'))
    REPORT['_summary'] = {'visual_files': len([k for k in REPORT if not k.endswith('_collision.obj')]),
                          'collision_files': len([k for k in REPORT if k.endswith('_collision.obj')]),
                          'visual_tris_sum_of_unique_files': total_tris,
                          'build_seconds': round(time.time() - t0, 1)}
    with open(os.path.join(LOGS, 'assets_report.json'), 'w', encoding='utf-8') as f:
        json.dump(REPORT, f, ensure_ascii=False, indent=2)
    log('ALL_ASSETS_OK', json.dumps(REPORT['_summary']))


if __name__ == '__main__':
    main()
