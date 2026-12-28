# -*- coding: utf-8 -*-
"""Vision Dataset Factory — 4-class detection annotation helpers.

Fixed class IDs (do not reorder):
  0 = medicine_bottle   药瓶 (all bottles, instance-separated bboxes)
  1 = medicine_box      药盒 (all boxes, instance-separated bboxes)
  2 = medicine_cabinet  药柜 (cabinet_vis + shelf_group_01..04_vis)
  3 = robot_gripper     机械手 (left/right gripper merged into one class)

Medicines / cabinet are taken from the MotrixSim R8 segmentation-id image
(render_id = geom_id + 1, 0 = background).  Gripper bboxes are computed from
3D visual-mesh vertices projected with the calibrated camera pose/intrinsics
(clipped to the image), because robot gripper geom ids >=255 are clamped to
255 in the 8-bit id image.
"""
import math
import os
import re
import struct
import xml.etree.ElementTree as ET

import numpy as np

CLASS_NAMES = ["medicine_bottle", "medicine_box", "medicine_cabinet", "robot_gripper"]
CLASS_ID = {n: i for i, n in enumerate(CLASS_NAMES)}
CABINET_GEOMS = {"cabinet_vis"} | {"shelf_group_%02d_vis" % i for i in range(1, 5)}
GRIPPER_GEOM_RE = re.compile(r"^(left|right)_gripper_(?!flange_link).*(_visual(?:_\d+)?)$")
OVERLAY_COLORS = {
    0: (0, 200, 90),    # bottle  green
    1: (255, 60, 60),   # box     red
    2: (40, 140, 255),  # cabinet blue
    3: (255, 165, 0),   # gripper orange
}


def qmat_xyzw(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def load_gripper_mesh_library(xml_path):
    """Return {mesh_name: local vertices (N,3)} for visual meshes used by gripper geoms."""
    root = ET.parse(xml_path).getroot()
    meshes = {}
    for m in root.iter("mesh"):
        meshes[m.get("name")] = m.attrib
    geoms = []
    for g in root.iter("geom"):
        nm = g.get("name") or ""
        if g.get("class") == "g1_visual" and GRIPPER_GEOM_RE.match(nm):
            side = nm.split("_gripper_")[0]
            geoms.append((nm, side, g.get("mesh")))
    lib = {}
    base = os.path.dirname(os.path.abspath(xml_path))
    for _, _, mesh_name in geoms:
        if mesh_name in lib:
            continue
        md = meshes.get(mesh_name)
        if md is None:
            continue
        fp = os.path.normpath(os.path.join(base, md["file"]))
        scale = np.ones(3)
        if "scale" in md:
            scale = np.array([float(x) for x in md["scale"].split()], dtype=float)
        verts = []
        if fp.lower().endswith(".obj"):
            with open(fp, "r", errors="ignore") as f:
                for line in f:
                    if line.startswith("v "):
                        p = line.split()
                        if len(p) >= 4:
                            verts.append((float(p[1]), float(p[2]), float(p[3])))
        elif fp.lower().endswith(".stl"):
            with open(fp, "rb") as f:
                head = f.read(5)
            if head.startswith(b"solid"):
                txt = open(fp, "r", errors="ignore").read()
                vs = re.findall(r"vertex\s+([\-0-9.eE+]+)\s+([\-0-9.eE+]+)\s+([\-0-9.eE+]+)", txt)
                verts = [tuple(map(float, v)) for v in vs]
            else:
                with open(fp, "rb") as f:
                    f.read(80)
                    n = struct.unpack("<I", f.read(4))[0]
                    data = np.frombuffer(f.read(n * 50), dtype=np.uint8).reshape(n, 50)
                    tri = data[:, 12:48].copy().view("<f4").reshape(n * 3, 3)
                    verts = tri.tolist()
        lib[mesh_name] = np.asarray(verts, dtype=float) * scale
    return geoms, lib


def gripper_bboxes(model, data, camera_name, W, H, geom_meshes, mesh_lib, min_inside_vertices=5):
    """Project left/right gripper visual meshes into the given camera; return per-side boxes."""
    cam_names = [c.name for c in model.cameras]
    ci = cam_names.index(camera_name)
    pose = np.asarray(model.get_camera_poses(data), dtype=float)[ci]
    pos = pose[:3]
    R = qmat_xyzw(pose[3:7])
    fovy = float(model.cameras[ci].fovy)
    f = (H / 2.0) / math.tan(math.radians(fovy) / 2.0)
    geom_names = list(model.geom_names)
    out = []
    for side in ("left", "right"):
        us, vs = [], []
        inside_vertices = 0
        total_front_vertices = 0
        for gname, gside, mesh_name in geom_meshes:
            if gside != side or mesh_name not in mesh_lib:
                continue
            V = mesh_lib[mesh_name]
            if V.size == 0:
                continue
            gi = geom_names.index(gname)
            geom = model.geoms[gi]
            gp = np.asarray(geom.get_pose(data), dtype=float)
            gR = qmat_xyzw(gp[3:7])
            gp3 = gp[:3]
            pw = V @ gR.T + gp3
            pc = (pw - pos) @ R  # world -> mujoco camera (x right, y up, z backward)
            z = -pc[:, 2]
            ok = z > 0.02
            if not ok.any():
                continue
            total_front_vertices += int(ok.sum())
            u = W / 2.0 + f * pc[ok, 0] / z[ok]
            v = H / 2.0 - f * pc[ok, 1] / z[ok]
            inside_vertices += int(((u >= 0) & (u < W) & (v >= 0) & (v < H)).sum())
            us.append(u)
            vs.append(v)
        if not us:
            continue
        u_all = np.concatenate(us)
        v_all = np.concatenate(vs)
        x1 = max(0, int(math.floor(float(u_all.min()))))
        y1 = max(0, int(math.floor(float(v_all.min()))))
        x2 = min(W, int(math.ceil(float(u_all.max()))))
        y2 = min(H, int(math.ceil(float(v_all.max()))))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        if inside_vertices < min_inside_vertices:
            continue
        out.append({
            "instance_id": "%s_gripper" % side,
            "class_id": CLASS_ID["robot_gripper"],
            "class_name": "robot_gripper",
            "bbox_xyxy": [x1, y1, x2, y2],
            "bbox_format": "pixel_xyxy_half_open",
            "bbox_source": "3d_mesh_vertex_projection_clipped",
            "pixel_count": None,
            "truncated_at_border": bool(x1 <= 0 or y1 <= 0 or x2 >= W or y2 >= H),
            "projected_front_vertices": int(total_front_vertices),
            "projected_inside_vertices": int(inside_vertices),
            "occlusion_trimmed": False,
        })
    return out


def _gripper_skeleton_spec(side):
    p = "%s_gripper_" % side
    nodes = [
        ("base", "link", p + "base_link"),
        ("r_knuckle", "link", p + "r_knuckle_link"),
        ("r_inner_knuckle", "link", p + "r_inner_knuckle_link"),
        ("r_finger", "link", p + "r_finger_link"),
        ("r_tip", "site", p + "r_touch_site"),
        ("l_knuckle", "link", p + "l_knuckle_link"),
        ("l_inner_knuckle", "link", p + "l_inner_knuckle_link"),
        ("l_finger", "link", p + "l_finger_link"),
        ("l_tip", "site", p + "l_touch_site"),
        ("tcp", "link", p + "tcp_link"),
    ]
    # Edges follow the actual kinematic tree: each knuckle and each
    # inner_knuckle are children of the gripper base; the finger hangs off the
    # inner_knuckle and the touch site sits at the fingertip. TCP is a point.
    edges = [
        ("base", "r_knuckle"), ("base", "r_inner_knuckle"), ("r_inner_knuckle", "r_finger"), ("r_finger", "r_tip"),
        ("base", "l_knuckle"), ("base", "l_inner_knuckle"), ("l_inner_knuckle", "l_finger"), ("l_finger", "l_tip"),
    ]
    return nodes, edges


def gripper_keypoints(model, data, camera_name, W, H):
    """Project gripper joint/tip points and skeleton edges into the camera."""
    cam_names = [c.name for c in model.cameras]
    ci = cam_names.index(camera_name)
    pose = np.asarray(model.get_camera_poses(data), dtype=float)[ci]
    pos = pose[:3]
    R = qmat_xyzw(pose[3:7])
    fovy = float(model.cameras[ci].fovy)
    f = (H / 2.0) / math.tan(math.radians(fovy) / 2.0)
    out = {}
    for side in ("left", "right"):
        spec, edges = _gripper_skeleton_spec(side)
        nodes = []
        for name, kind, obj_name in spec:
            try:
                if kind == "link":
                    pw = np.asarray(model.get_link(obj_name).get_position(data), dtype=float)
                else:
                    pw = np.asarray(model.get_site(obj_name).get_pose(data), dtype=float)[:3]
            except Exception:
                continue
            pc = R.T @ (pw - pos)
            z = -pc[2]
            if z <= 0.02:
                nodes.append({"name": name, "kind": kind, "object": obj_name, "world": pw.round(5).tolist(),
                              "uv": None, "depth_m": None, "visible": False, "in_frame": False})
                continue
            u = W / 2.0 + f * pc[0] / z
            v = H / 2.0 - f * pc[1] / z
            in_frame = bool(0 <= u < W and 0 <= v < H)
            nodes.append({"name": name, "kind": kind, "object": obj_name, "world": pw.round(5).tolist(),
                          "uv": [round(float(u), 2), round(float(v), 2)], "depth_m": round(float(z), 4),
                          "visible": True, "in_frame": in_frame})
        out[side] = {"nodes": nodes, "edges": edges,
                     "visible_nodes": sum(1 for n in nodes if n["in_frame"])}
    return out


def annotate_frame(model, data, seg, camera_name, W, H, med_sizes, geom_meshes, mesh_lib, parse_medicine_fn):
    """Return (instances, aliased_pixels) for the 4 detection classes."""
    if seg.ndim == 3:
        seg = seg[..., 0]
    geom_names = list(model.geom_names)
    instances, aliased_px = parse_medicine_fn(seg, geom_names, model, data, med_sizes)

    # --- class 2: medicine cabinet (cabinet_vis + shelf_group_01..04_vis) ---
    for v in np.unique(seg):
        v = int(v)
        if v <= 0 or v == 255:
            continue
        gname = geom_names[v - 1]
        if gname not in CABINET_GEOMS:
            continue
        ys, xs = np.where(seg == v)
        if xs.size < 32:
            continue
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        if x2 - x1 < 3 or y2 - y1 < 3:
            continue
        instances.append({
            "instance_id": gname[:-4] if gname.endswith("_vis") else gname,
            "class_id": CLASS_ID["medicine_cabinet"],
            "class_name": "medicine_cabinet",
            "geom_id": v - 1,
            "geom_name": gname,
            "bbox_xyxy": [x1, y1, x2, y2],
            "bbox_format": "pixel_xyxy_half_open",
            "bbox_source": "segmentation_id_gt",
            "pixel_count": int(xs.size),
            "truncated_at_border": bool(x1 <= 0 or y1 <= 0 or x2 >= W or y2 >= H),
        })

    # --- class 3: robot gripper (left/right merged into one class) ---
    # bboxes stay in raw annotations for YOLO detection compatibility, while the
    # preview draws the joint-point / link-line skeleton instead of a rectangle.
    skel = gripper_keypoints(model, data, camera_name, W, H)
    gboxes = gripper_bboxes(model, data, camera_name, W, H, geom_meshes, mesh_lib)
    for gb in gboxes:
        side = gb["instance_id"].split("_")[0]
        if side in skel:
            gb["keypoints"] = skel[side]["nodes"]
            gb["skeleton_edges"] = skel[side]["edges"]
            gb["skeleton_type"] = "joint_points_and_link_lines"
        instances.append(gb)
    instances.sort(key=lambda r: (r["class_id"], r["instance_id"]))
    return instances, aliased_px


def _draw_skeleton(dr, it):
    nodes = {n["name"]: n for n in it.get("keypoints", [])}
    for a, b in it.get("skeleton_edges", []):
        na, nb = nodes.get(a), nodes.get(b)
        if not na or not nb or not na.get("visible") or not nb.get("visible"):
            continue
        p1 = tuple(int(round(x)) for x in na["uv"])
        p2 = tuple(int(round(x)) for x in nb["uv"])
        dr.line([p1, p2], fill=(255, 255, 255), width=5)
        dr.line([p1, p2], fill=(255, 140, 0), width=3)
    first_uv = None
    for n in it.get("keypoints", []):
        if not n.get("visible") or not n.get("in_frame"):
            continue
        u, v = [int(round(x)) for x in n["uv"]]
        if first_uv is None:
            first_uv = (u, v)
        if n["kind"] == "site":
            r, col = 5, (255, 70, 70)
        elif n["name"] == "tcp":
            r, col = 5, (255, 255, 255)
        elif n["name"].endswith("inner_knuckle"):
            r, col = 3, (0, 220, 255)
        else:
            r, col = 4, (255, 190, 0)
        dr.ellipse([u - r - 2, v - r - 2, u + r + 2, v + r + 2], fill=(20, 20, 20))
        dr.ellipse([u - r, v - r, u + r, v + r], fill=col)
    if first_uv is not None:
        txt = "%s cid=%d" % (it["instance_id"], it["class_id"])
        tx = max(0, min(512, first_uv[0] + 8))
        ty = max(0, min(469, first_uv[1] - 4))
        dr.rectangle([tx, ty, tx + 6 * len(txt) + 4, ty + 11], fill=(255, 140, 0))
        dr.text((tx + 2, ty), txt, fill=(255, 255, 255))


def draw_overlay(rgb, instances, seg=None):
    """Preview overlay.

    - medication bottles/boxes: pixel-accurate contour (from the GT id mask) when seg is given
    - cabinet: bbox rectangle
    - robot gripper: joint points + skeleton lines (no rectangle)
    """
    from PIL import Image, ImageDraw
    out = np.ascontiguousarray(rgb).copy()
    seg2d = None
    if seg is not None:
        seg2d = seg[..., 0] if seg.ndim == 3 else seg
        from scipy import ndimage
    pil = Image.fromarray(out)
    dr = ImageDraw.Draw(pil)
    for it in instances:
        if it["class_id"] == CLASS_ID["robot_gripper"] and it.get("keypoints"):
            _draw_skeleton(dr, it)
            continue
        col = OVERLAY_COLORS[it["class_id"]]
        x1, y1, x2, y2 = [int(round(v)) for v in it["bbox_xyxy"]]
        if it["class_id"] in (CLASS_ID["medicine_bottle"], CLASS_ID["medicine_box"]) and seg2d is not None and "geom_id" in it:
            # draw mask contour (2px inward) instead of a rectangle
            m = (seg2d == (it["geom_id"] + 1))
            if m.any():
                boundary = m & ~ndimage.binary_erosion(m, structure=np.ones((3, 3), dtype=bool), iterations=1)
                thick = boundary | (ndimage.binary_dilation(boundary, structure=np.ones((3, 3), dtype=bool), iterations=1) & m)
                arr = np.asarray(pil).copy()
                arr[thick] = col
                pil = Image.fromarray(arr)
                dr = ImageDraw.Draw(pil)
            txt = "%s cid=%d" % (it["instance_id"], it["class_id"])
            ty = y1 - 11 if y1 >= 11 else min(pil.height - 11, y2)
            ty = max(0, ty)
            dr.rectangle([x1, ty, x1 + 6 * len(txt) + 4, ty + 11], fill=col)
            dr.text((x1 + 2, ty), txt, fill=(255, 255, 255))
            continue
        dr.rectangle([x1, y1, max(x1, x2 - 1), max(y1, y2 - 1)], outline=col, width=2)
        txt = "%s cid=%d" % (it["instance_id"], it["class_id"])
        ty = y1 - 11 if y1 >= 11 else y2
        ty = max(0, min(pil.height - 11, ty))
        dr.rectangle([x1, ty, x1 + 6 * len(txt) + 4, ty + 11], fill=col)
        dr.text((x1 + 2, ty), txt, fill=(255, 255, 255))
    return pil


def write_yolo_label(instances, W, H, path):
    lines = []
    for it in instances:
        x1, y1, x2, y2 = [float(v) for v in it["bbox_xyxy"]]
        x1, x2 = max(0.0, min(W, x1)), max(0.0, min(W, x2))
        y1, y2 = max(0.0, min(H, y1)), max(0.0, min(H, y2))
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            continue
        cx = (x1 + x2) / 2.0 / W
        cy = (y1 + y2) / 2.0 / H
        w = (x2 - x1) / W
        h = (y2 - y1) / H
        lines.append("%d %.6f %.6f %.6f %.6f" % (it["class_id"], cx, cy, w, h))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)
