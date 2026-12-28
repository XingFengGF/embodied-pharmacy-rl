# -*- coding: utf-8 -*-
"""Batch synthetic training-set generator for the pharmacy robot scene.

Produces a YOLO-ready 4-class dataset with variation in:
  - lighting presets (XML visual/headlight/ceiling lights/skybox)
  - camera angles (robot base pose, head pan/tilt, left/right arm pre-grasp poses)
  - clutter level (tidy / medium / cluttered medicine placement per shelf)

Classes: 0 medicine_bottle, 1 medicine_box, 2 medicine_cabinet, 3 robot_gripper

Outputs (per --out-dir):
  images/{train,val,test}/*.png
  labels/{train,val,test}/*.txt          YOLO detection labels
  annotations/*.json                     full raw annotations (bboxes, 3D pose, keypoints, ...)
  gt_seg/*_ids.png                       GT segmentation id images
  masks/<sample>/*.png                   per-instance medicine masks (bottle/box)
  previews/*_side_by_side.jpg            RGB | annotated preview
  manifest.csv, dataset_summary.json, data.yaml

Run (MotrixSim venv):
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts\\generate_batch_dataset.py
Draft smoke test:
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts\\generate_batch_dataset.py --draft
"""
import argparse
import copy
import csv
import json
import math
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

import motrixsim as mx
from motrixsim import msd, SceneData, step
from motrixsim.render import RenderApp

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(PROJ, "scripts")
sys.path.insert(0, SCRIPTS)
import test_robot_grasp as tg  # noqa: E402
import verify_phase0_minimal_capture as mc  # noqa: E402
import vdf_annotation as vdf  # noqa: E402

XML = os.path.join(PROJ, "mjcf", "pharmacy_with_g1.xml")
META = os.path.join(PROJ, "scene_meta.json")
DEFAULT_OUT = os.path.join(PROJ, "datasets", "yolo_4class_batch_v1")
DEFAULT_DRAFT_OUT = os.path.join(PROJ, "datasets", "_batch_draft")
POSE_CACHE = os.path.join(PROJ, "logs", "batch_arm_poses.json")
VARIANT_XML_DIR = os.path.join(PROJ, "mjcf")

W, H = mc.W, mc.H
DT = 0.002
ARM_JOINTS = {"left": ["left_arm_joint%d" % i for i in range(1,8)],
              "right": ["right_arm_joint%d" % i for i in range(1,8)]}
CLUTTER_LEVELS = ["tidy", "medium", "cluttered"]
VIEWS = ["head", "wrist_left", "wrist_right"]

# Lighting presets: values directly patch XML <visual>/<headlight>/<rgba>/skybox/<light>.
LIGHT_PRESETS = {
    "neutral_bright": {
        "headlight": {"diffuse": "0.55 0.55 0.55", "ambient": "0.38 0.38 0.38", "specular": "0.10 0.10 0.10"},
        "haze": "0.15 0.25 0.35 1",
        "sky": ("0.58 0.70 0.84", "0.08 0.10 0.12"),
        "lights": [
            {"diffuse": "0.80 0.80 0.80", "specular": "0.25 0.25 0.25", "dir": "0 0 -1"},
            {"diffuse": "0.80 0.80 0.80", "specular": "0.25 0.25 0.25", "dir": "0 0 -1"},
            {"diffuse": "0.80 0.80 0.80", "specular": "0.25 0.25 0.25", "dir": "0 0 -1"},
        ],
    },
    "warm_tungsten": {
        "headlight": {"diffuse": "0.50 0.40 0.28", "ambient": "0.30 0.23 0.16", "specular": "0.08 0.06 0.04"},
        "haze": "0.26 0.20 0.14 1",
        "sky": ("0.62 0.50 0.36", "0.10 0.07 0.04"),
        "lights": [
            {"diffuse": "0.86 0.64 0.40", "specular": "0.22 0.16 0.09", "dir": "0 0 -1"},
            {"diffuse": "0.82 0.61 0.38", "specular": "0.20 0.15 0.08", "dir": "0 0 -1"},
            {"diffuse": "0.88 0.66 0.42", "specular": "0.22 0.16 0.09", "dir": "0 0 -1"},
        ],
    },
    "cool_led": {
        "headlight": {"diffuse": "0.38 0.44 0.52", "ambient": "0.26 0.30 0.35", "specular": "0.10 0.12 0.14"},
        "haze": "0.12 0.18 0.26 1",
        "sky": ("0.44 0.56 0.74", "0.05 0.07 0.11"),
        "lights": [
            {"diffuse": "0.55 0.68 0.86", "specular": "0.18 0.22 0.28", "dir": "0 0 -1"},
            {"diffuse": "0.52 0.65 0.84", "specular": "0.17 0.21 0.27", "dir": "0 0 -1"},
            {"diffuse": "0.57 0.70 0.88", "specular": "0.18 0.22 0.28", "dir": "0 0 -1"},
        ],
    },
    "dim_lowlight": {
        "headlight": {"diffuse": "0.14 0.13 0.12", "ambient": "0.055 0.055 0.06", "specular": "0.03 0.03 0.03"},
        "haze": "0.04 0.05 0.07 1",
        "sky": ("0.18 0.20 0.24", "0.015 0.02 0.03"),
        "lights": [
            {"diffuse": "0.21 0.20 0.18", "specular": "0.05 0.05 0.04", "dir": "0 0 -1"},
            {"diffuse": "0.18 0.17 0.16", "specular": "0.04 0.04 0.04", "dir": "0 0 -1"},
            {"diffuse": "0.20 0.18 0.16", "specular": "0.05 0.04 0.04", "dir": "0 0 -1"},
        ],
    },
    "side_sun": {
        "headlight": {"diffuse": "0.20 0.19 0.17", "ambient": "0.10 0.10 0.11", "specular": "0.05 0.05 0.04"},
        "haze": "0.18 0.17 0.15 1",
        "sky": ("0.66 0.62 0.54", "0.10 0.09 0.08"),
        "lights": [
            {"diffuse": "1.15 0.98 0.75", "specular": "0.32 0.26 0.18", "dir": "-0.55 -0.45 -0.70", "pos": "-3.40 0.10 2.50"},
            {"diffuse": "0.30 0.36 0.44", "specular": "0.12 0.14 0.18", "dir": "0.50 -0.35 -0.79", "pos": "3.40 0.10 2.50"},
            {"diffuse": "0.10 0.10 0.10", "specular": "0.03 0.03 0.04", "dir": "0 0 -1"},
        ],
    },
}


# ---------------------------------------------------------------------------
# XML lighting / GT camera variants
# ---------------------------------------------------------------------------
def build_variant_xml(src, dst, preset, robot_cams):
    tree = ET.parse(src)
    root = tree.getroot()
    cfg = LIGHT_PRESETS[preset]

    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    hl = vis.find("headlight")
    if hl is None:
        hl = ET.SubElement(vis, "headlight")
    for k, v in cfg["headlight"].items():
        hl.set(k, v)
    rgba = vis.find("rgba")
    if rgba is None:
        rgba = ET.SubElement(vis, "rgba")
    rgba.set("haze", cfg["haze"])

    asset = root.find("asset")
    for tex in asset.findall("texture"):
        if tex.get("type") == "skybox":
            tex.set("rgb1", cfg["sky"][0])
            tex.set("rgb2", cfg["sky"][1])

    lights = root.findall(".//light")
    for i, l in enumerate(lights):
        lc = cfg["lights"][i % len(cfg["lights"])]
        for k in ("diffuse", "specular", "dir", "pos", "castshadow"):
            if k in lc:
                l.set(k, lc[k])

    # clone robot cameras as *_gt_seg siblings
    added = []
    for c in list(root.iter("camera")):
        nm = c.get("name")
        if nm not in robot_cams:
            continue
        g = copy.deepcopy(c)
        g.set("name", nm + "_gt_seg")
        parent = None
        for p in root.iter():
            if c in list(p):
                parent = p
                break
        if parent is None:
            continue
        idx = list(parent).index(c)
        parent.insert(idx + 1, g)
        added.append(g.get("name"))

    tree.write(dst, encoding="utf-8", xml_declaration=True)
    return added


def open_world(variant_xml, gt_cams):
    world = msd.from_file(variant_xml)
    wanted = list(mc.ROBOT_CAMS) + list(gt_cams)
    found = {}
    for b in world.hierarchy.bodies:
        for nm in wanted:
            if nm in found:
                continue
            c = b.find_camera(nm)
            if c is not None:
                c.render_target = msd.RenderTarget.Image
                c.resolution = [W, H]
                c.segmentation = msd.Segmentation.Id if nm.endswith("_gt_seg") else msd.Segmentation.Disable
                found[nm] = c
    assert all(n in found for n in wanted), "missing cameras: %s" % sorted(set(wanted) - set(found))
    model = world.build()
    data = SceneData(model)
    cam_index = {c.name: c.index for c in model.cameras}
    cam_obj = {c.name: c for c in model.cameras}
    return model, data, cam_index, cam_obj


# ---------------------------------------------------------------------------
# Arm observation pose library (MuJoCo IK, reused for wrist cameras)
# ---------------------------------------------------------------------------
ARM_POSE_SPECS = [
    {"side": "right", "layer": 1, "dx": 0.0, "z": 0.795},
    {"side": "right", "layer": 2, "dx": 0.0, "z": 1.195},
    {"side": "right", "layer": 2, "dx": 0.30, "z": 1.195},
    {"side": "left", "layer": 1, "dx": 0.0, "z": 0.795},
    {"side": "left", "layer": 2, "dx": 0.0, "z": 1.195},
    {"side": "left", "layer": 2, "dx": -0.30, "z": 1.195},
]


def compute_arm_pose_library(xml_path):
    if os.path.isfile(POSE_CACHE):
        try:
            cached = json.load(open(POSE_CACHE, encoding="utf-8"))
            if all(s in cached for s in ("right", "left")) and cached["right"] and cached["left"]:
                return cached
        except Exception:
            pass

    import mujoco
    mm = tg.load_mujoco_compat(xml_path)
    dd = mujoco.MjData(mm)

    def rest_reset():
        dd.qpos[:] = mm.qpos0
        mujoco.mj_forward(mm, dd)

    def make_solver(side):
        arm = ARM_JOINTS[side]
        tcp_bid = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, "%s_gripper_tcp_link" % side)
        jids = [mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_JOINT, n) for n in arm]
        qadr = [mm.jnt_qposadr[j] for j in jids]
        dadr = [mm.jnt_dofadr[j] for j in jids]
        ranges = [mm.jnt_range[j] for j in jids]

        def fk(q):
            for i, a in enumerate(qadr):
                dd.qpos[a] = q[i]
            mujoco.mj_forward(mm, dd)
            return dd.xpos[tcp_bid].copy(), dd.xmat[tcp_bid].reshape(3, 3).copy()

        def solve(target_pos, target_R, q0, iters=220, lam=0.04, w_rot=0.6):
            q = np.array(q0, dtype=float)
            for _ in range(iters):
                p, R = fk(q)
                er = tg.rot_err(target_R, R)
                e = np.concatenate([target_pos - p, w_rot * er])
                if np.linalg.norm(e[:3]) < 0.002 and float(np.linalg.norm(er)) < 0.03:
                    break
                jacp = np.zeros((3, mm.nv)); jacr = np.zeros((3, mm.nv))
                mujoco.mj_jacBody(mm, dd, jacp, jacr, tcp_bid)
                J = np.vstack([jacp[:, dadr], jacr[:, dadr]])
                dq = J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(6), e)
                dq = np.clip(dq, -0.3, 0.3)
                q = q + dq
                for i in range(7):
                    lo, hi = ranges[i]
                    q[i] = min(max(q[i], lo), hi)
            p, R = fk(q)
            return q, float(np.linalg.norm(target_pos - p)), float(np.linalg.norm(tg.rot_err(target_R, R)))
        return fk, solve

    def desired_R(side):
        rest_reset()
        b = lambda n: mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, "%s_gripper_%s" % (side, n))
        tcp, bas, rf, lf = b("tcp_link"), b("base_link"), b("r_finger_link"), b("l_finger_link")
        R_b = dd.xmat[bas].reshape(3, 3)
        R_t = dd.xmat[tcp].reshape(3, 3)
        appr_l = R_b.T @ (dd.xpos[tcp] - dd.xpos[bas]); appr_l /= np.linalg.norm(appr_l)
        close_l = R_b.T @ (dd.xpos[rf] - dd.xpos[lf]); close_l /= np.linalg.norm(close_l)
        B_l = np.column_stack([appr_l, close_l, np.cross(appr_l, close_l)])
        B_w = np.column_stack([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        return (B_w @ B_l.T) @ (R_b.T @ R_t)

    out = {"right": [], "left": []}
    for spec in ARM_POSE_SPECS:
        side = spec["side"]
        fk, solve = make_solver(side)
        R_des = desired_R(side)
        target = np.array([0.90 + spec["dx"], 2.30, spec["z"]], dtype=float)
        best = None
        rng = np.random.default_rng(77 + len(out[side]))
        cands = [solve(target, R_des, np.zeros(7))]
        for _ in range(48):
            cands.append(solve(target, R_des, rng.uniform(-1.2, 1.2, 7)))
        for q, pe, ae in cands:
            if pe > 0.004 or ae > 0.035:
                continue
            score = float(np.sum(np.abs(q))) + 20.0 * pe + 5.0 * ae
            if best is None or score < best[3]:
                best = (q, pe, ae, score)
        if best is None:
            print("[arm-pose] WARN no pose for %s" % spec)
            continue
        out[side].append({"side": side, "layer": spec["layer"], "dx": spec["dx"], "z": spec["z"],
                          "target_tcp": target.round(4).tolist(),
                          "q": [round(float(v), 4) for v in best[0]],
                          "pos_err": round(best[1], 5), "rot_err": round(best[2], 5)})
    os.makedirs(os.path.dirname(POSE_CACHE), exist_ok=True)
    json.dump(out, open(POSE_CACHE, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return out


# ---------------------------------------------------------------------------
# Clutter layout / robot state helpers
# ---------------------------------------------------------------------------
def build_layout_structure(meta):
    shelves = meta["shelf"]["centers"]
    layer_tops = meta["shelf"]["layer_top_z"]
    x_offsets = [-0.62, -0.31, 0.0, 0.31, 0.62]
    groups = {s: [] for s in range(1, len(shelves) + 1)}
    for m in meta["medicines"]:
        groups[int(m["shelf"])].append(m)
    for s in groups:
        groups[s].sort(key=lambda m: (int(m["layer"]), int(m["slot"])))
    return shelves, layer_tops, x_offsets, groups


def build_clutter_layout(meta, layout_struct, clutter, rng):
    shelves, layer_tops, x_offsets, groups = layout_struct
    poses = {}
    for shelf in sorted(groups):
        shelf_x = shelves[shelf - 1][0]
        shelf_y = shelves[shelf - 1][1]
        items = list(groups[shelf])
        one_row_slots = [(layer, xoff, -0.06) for layer in range(1, len(layer_tops) + 1) for xoff in x_offsets]

        if clutter == "tidy":
            assigns = [(m, int(m["layer"]), x_offsets[int(m["slot"]) - 1], -0.06) for m in items]
            jx, jy, jyaw, extra_z = 0.012, 0.008, math.radians(4.0), 0.002
        elif clutter == "medium":
            perm = rng.permutation(len(one_row_slots))
            assigns = [(m, one_row_slots[perm[i]][0], one_row_slots[perm[i]][1], one_row_slots[perm[i]][2])
                       for i, m in enumerate(items)]
            jx, jy, jyaw, extra_z = 0.050, 0.035, math.radians(22.0), 0.006
        else:
            # two depth rows (front/back) and variable per-layer occupancy -> denser / messier shelves
            two_row_slots = [(layer, xoff, yoff)
                             for layer in range(1, len(layer_tops) + 1)
                             for yoff in (-0.065, 0.065) for xoff in x_offsets]
            perm = rng.permutation(len(two_row_slots))
            assigns = [(m, two_row_slots[perm[i]][0], two_row_slots[perm[i]][1], two_row_slots[perm[i]][2])
                       for i, m in enumerate(items)]
            jx, jy, jyaw, extra_z = 0.090, 0.015, math.radians(55.0), 0.014

        for m, layer, xoff, yoff in assigns:
            half_h = float(m["size"][2]) / 2.0
            x = shelf_x + xoff + rng.uniform(-jx, jx)
            y = shelf_y + yoff + rng.uniform(-jy, jy)
            z = layer_tops[layer - 1] + half_h + extra_z + rng.uniform(0.0, 0.006 if clutter == "cluttered" else 0.0)
            yaw = rng.uniform(-jyaw, jyaw)
            poses[m["name"]] = {
                "pos": [float(x), float(y), float(z)],
                "quat": [0.0, 0.0, float(math.sin(yaw / 2.0)), float(math.cos(yaw / 2.0))],
                "shelf": shelf, "layer": layer,
            }
    return poses


def choose_sample_state(view, rng, pose_lib, layouts_struct, base_z):
    shelves = layouts_struct[0]
    shelf_idx = int(rng.integers(0, len(shelves)))
    shelf_x, shelf_y = shelves[shelf_idx][0], shelves[shelf_idx][1]
    if view == "head":
        base_x = shelf_x + rng.uniform(-0.42, 0.42)
        base_y = rng.uniform(1.68, 1.90)
        aim_yaw = math.atan2(shelf_y - base_y, shelf_x - base_x)
        base_yaw = aim_yaw + rng.uniform(-0.17, 0.17)
        head_q = [float(rng.uniform(-0.28, 0.28)), float(rng.uniform(-0.10, 0.30))]
        arm_q = {"left": [0.0] * 7, "right": [0.0] * 7}
        grip = {"left": float(rng.uniform(0.0, 0.9)), "right": float(rng.uniform(0.0, 0.9))}
        cam = "head_camera"
        pose_info = {"arm": None}
    else:
        side = "left" if view == "wrist_left" else "right"
        plist = pose_lib[side]
        p = plist[int(rng.integers(0, len(plist)))]
        base_x = shelf_x - float(p["dx"]) + rng.uniform(-0.08, 0.08)
        base_y = rng.uniform(1.56, 1.74)
        base_yaw = math.pi / 2.0 + rng.uniform(-0.17, 0.17)
        head_q = [float(rng.uniform(-0.20, 0.20)), float(rng.uniform(-0.05, 0.20))]
        arm_q = {"left": [0.0] * 7, "right": [0.0] * 7}
        arm_q[side] = [float(v) for v in p["q"]]
        grip = {side: float(rng.choice([0.05, 0.25, 0.5, 0.75, 1.0, 1.2])),
                ("right" if side == "left" else "left"): float(rng.uniform(0.0, 0.5))}
        cam = "%s_wrist_camera" % side
        pose_info = {"arm": side, "layer": p["layer"], "dx": p["dx"], "pose_q": p["q"]}
    return {"base": [float(base_x), float(base_y), float(base_z), float(base_yaw)],
            "head_q": head_q, "arm_q": arm_q, "grip": grip, "camera": cam,
            "shelf_idx": shelf_idx + 1, "pose_info": pose_info}


class SceneState:
    def __init__(self, model, data, layouts_struct):
        self.model = model
        self.layers, self.layer_tops, self.x_offsets, self.groups = layouts_struct
        self.init_dof = np.array(data.dof_pos, dtype=float).copy()
        self.base_idx = np.asarray(model.get_body("base_link").get_dof_pos_indices()[:7], dtype=int)
        self.body_idx = {m["name"]: np.asarray(model.get_body(m["name"]).get_dof_pos_indices(), dtype=int)
                         for m in self._all_items()}
        self.jidx = {}
        for j in model.joints:
            self.jidx[j.name] = int(j.dof_pos_index)
        # sanity: robot base initial state should be at its configured position
        b0 = self.init_dof[self.base_idx]
        assert abs(b0[1] - 1.78) < 0.05, "unexpected base dof indices: %s -> %s" % (self.base_idx, b0[:3])

    def _all_items(self):
        for s in sorted(self.groups):
            for m in self.groups[s]:
                yield m

    def set_gripper_dof(self, dof, side, g):
        g = float(np.clip(g, 0.0, 1.703))
        vals = {
            "%s_gripper_joint" % side: g,
            "%s_gripper_r_inner_knuckle_joint" % side: -g,
            "%s_gripper_r_finger_joint" % side: g,
            "%s_gripper_l_knuckle_joint" % side: g,
            "%s_gripper_l_inner_knuckle_joint" % side: g,
            "%s_gripper_l_finger_joint" % side: -g,
        }
        for n, v in vals.items():
            if n in self.jidx:
                dof[self.jidx[n]] = v

    def reset(self, clutter_poses, robot_state, settle_steps=140):
        model, data = self.model, self.data if hasattr(self, "data") else None
        dof = self.init_dof.copy()
        for name, ps in clutter_poses.items():
            idx = self.body_idx[name]
            dof[idx] = np.array(ps["pos"] + ps["quat"], dtype=float)
        bx, by, bz, byaw = robot_state["base"]
        dof[self.base_idx] = np.array([bx, by, bz, 0.0, 0.0, math.sin(byaw / 2.0), math.cos(byaw / 2.0)])
        for side in ("left", "right"):
            for n, v in zip(ARM_JOINTS[side], robot_state["arm_q"][side]):
                dof[self.jidx[n]] = float(v)
        for n, v in zip(("head_joint1", "head_joint2"), robot_state["head_q"]):
            dof[self.jidx[n]] = float(v)
        for side in ("left", "right"):
            self.set_gripper_dof(dof, side, robot_state["grip"][side])
        data.reset(model, dof_pos=dof, dof_vel=np.zeros(model.num_dof_vel, dtype=float), forward_kinematic=True)
        # controls after reset
        for side in ("left", "right"):
            for n, v in zip(ARM_JOINTS[side], robot_state["arm_q"][side]):
                model.get_actuator(n).set_ctrl(data, float(v))
            model.get_actuator("%s_gripper_joint" % side).set_ctrl(
                data, float(np.clip(robot_state["grip"][side], 0.0, 1.703)))
        for n, v in zip(("head_joint1", "head_joint2"), robot_state["head_q"]):
            model.get_actuator(n).set_ctrl(data, float(v))
        for i in range(1, 6):
            model.get_actuator("leg_joint%d" % i).set_ctrl(data, float(self.init_dof[self.jidx["leg_joint%d" % i]]))
        for i in range(1, 5):
            model.get_actuator("wheel%d_joint" % i).set_ctrl(data, 0.0)
        for _ in range(settle_steps):
            step(model, data)


# Bind data attribute for SceneState.reset via helper subclass-free attribute patch
def attach_scene_state(model, data, layouts_struct):
    st = SceneState(model, data, layouts_struct)
    st.data = data
    return st


# ---------------------------------------------------------------------------
# Dataset specs / splits
# ---------------------------------------------------------------------------
def allocate_counts(total, weights):
    """Largest-remainder integer allocation of `total` over weights (ordered dict)."""
    keys = list(weights.keys())
    w_sum = sum(float(weights[k]) for k in keys)
    raw = {k: total * float(weights[k]) / w_sum for k in keys}
    out = {k: int(math.floor(raw[k])) for k in keys}
    rem = total - sum(out.values())
    order = sorted(keys, key=lambda k: (raw[k] - math.floor(raw[k])), reverse=True)
    for k in order[:rem]:
        out[k] += 1
    return out


def split_counts(n, ratios=(0.70, 0.20, 0.10)):
    keys = ("train", "val", "test")
    raw = [n * r for r in ratios]
    out = [int(math.floor(v)) for v in raw]
    rem = n - sum(out)
    order = sorted(range(3), key=lambda i: raw[i] - math.floor(raw[i]), reverse=True)
    for i in order[:rem]:
        out[i] += 1
    return dict(zip(keys, out))


def build_specs(seed=42, draft=False, total=300):
    rng = np.random.default_rng(seed)
    specs = []
    if draft:
        for preset in LIGHT_PRESETS:
            for view, clutter in (("head", "tidy"), ("wrist_left", "medium"), ("wrist_right", "cluttered")):
                specs.append({"id": len(specs) + 1, "split": "train", "preset": preset,
                              "view": view, "clutter": clutter, "seed": int(rng.integers(1 << 30))})
        return specs
    presets = list(LIGHT_PRESETS.keys())
    per_preset = allocate_counts(total, {p: 1.0 for p in presets})
    for preset in presets:
        n_p = per_preset[preset]
        view_n = allocate_counts(n_p, {"head": 0.50, "wrist_left": 0.25, "wrist_right": 0.25})
        for view in VIEWS:
            clutter_n = allocate_counts(view_n[view], {c: 1.0 for c in CLUTTER_LEVELS})
            for clutter in CLUTTER_LEVELS:
                n = clutter_n[clutter]
                sc = split_counts(n)
                labels = (["train"] * sc["train"] + ["val"] * sc["val"] + ["test"] * sc["test"])
                rng.shuffle(labels)
                for lab in labels:
                    specs.append({"id": 0, "split": lab, "preset": preset,
                                  "view": view, "clutter": clutter, "seed": int(rng.integers(1 << 30))})
    rng.shuffle(specs)
    for i, s in enumerate(specs, 1):
        s["id"] = i
    assert len(specs) == total, (len(specs), total)
    return specs


def sample_name(spec):
    return "%04d_%s_%s_%s" % (spec["id"], spec["view"], spec["preset"], spec["clutter"])


# ---------------------------------------------------------------------------
# Manifest / summary helpers
# ---------------------------------------------------------------------------
MANIFEST_FIELDS = ["sample_id", "split", "view", "camera", "lighting", "clutter",
                   "medicine_bottle", "medicine_box", "medicine_cabinet", "robot_gripper",
                   "label_lines", "rgb_mean", "rgb_std", "attempt", "image", "label", "annotated"]


def load_manifest_rows(path):
    if not os.path.isfile(path):
        return []
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        for k in ("medicine_bottle", "medicine_box", "medicine_cabinet", "robot_gripper", "label_lines", "attempt"):
            r[k] = int(float(r.get(k, 0)))
        for k in ("rgb_mean", "rgb_std"):
            r[k] = float(r.get(k, 0.0))
        rows.append({k: r.get(k, "") for k in MANIFEST_FIELDS})
    return rows


def write_summary(out_dir, rows, args, pose_lib, t_start, total_target):
    rows = sorted(rows, key=lambda r: r["sample_id"])
    n = len(rows)
    def agg(key_fn):
        d = {}
        for s in rows:
            k = key_fn(s)
            d[k] = d.get(k, 0) + 1
        return d
    summary = {
        "ok": False, "seed": args.seed, "draft": bool(args.draft),
        "class_names": list(vdf.CLASS_NAMES),
        "class_map": {str(i): n for i, n in enumerate(vdf.CLASS_NAMES)},
        "lighting_presets": list(LIGHT_PRESETS.keys()),
        "clutter_levels": CLUTTER_LEVELS, "views": VIEWS,
        "arm_pose_library": pose_lib, "total_requested": total_target,
        "total_generated": n, "samples": rows,
        "by_split": agg(lambda s: s["split"]),
        "by_view": agg(lambda s: s["view"]),
        "by_lighting": agg(lambda s: s["lighting"]),
        "by_clutter": agg(lambda s: s["clutter"]),
        "by_lit_view_clutter": agg(lambda s: "%s|%s|%s" % (s["lighting"], s["view"], s["clutter"])),
    }
    summary["class_totals"] = {vdf.CLASS_NAMES[i]: sum(int(s[vdf.CLASS_NAMES[i]]) for s in rows) for i in range(4)}
    summary["class_totals_by_split"] = {
        sp: {vdf.CLASS_NAMES[i]: sum(int(s[vdf.CLASS_NAMES[i]]) for s in rows if s["split"] == sp) for i in range(4)}
        for sp in ("train", "val", "test")
    }
    lit_stats = {}
    for preset in LIGHT_PRESETS:
        vals = [float(s["rgb_mean"]) for s in rows if s["lighting"] == preset]
        if vals:
            lit_stats[preset] = {"count": len(vals), "mean_brightness": round(float(np.mean(vals)), 2),
                                 "min_brightness": round(float(np.min(vals)), 2),
                                 "max_brightness": round(float(np.max(vals)), 2)}
    summary["lighting_brightness"] = lit_stats
    att = [int(s["attempt"]) for s in rows if str(s.get("attempt", "")).strip() != ""]
    summary["attempts"] = {"mean": round(float(np.mean(att)), 2) if att else None,
                           "max": int(max(att)) if att else None}
    checks = {
        "requested_count_generated": n == total_target,
        "all_classes_present": all(summary["class_totals"][c] > 0 for c in vdf.CLASS_NAMES),
        "all_views_present": all(summary["by_view"].get(v, 0) > 0 for v in VIEWS),
        "all_clutter_levels_present": all(summary["by_clutter"].get(c, 0) > 0 for c in CLUTTER_LEVELS),
        "all_lightings_present": all(summary["by_lighting"].get(p, 0) > 0 for p in LIGHT_PRESETS),
        "every_sample_has_label": all(int(s["label_lines"]) > 0 for s in rows),
        "every_split_has_all_classes": all(all(summary["class_totals_by_split"][sp][c] > 0 for c in vdf.CLASS_NAMES)
                                          for sp in ("train", "val", "test")),
        "multi_medicine_samples_ratio": round(sum(1 for s in rows if (int(s["medicine_bottle"]) + int(s["medicine_box"])) >= 2) / max(1, n), 4),
    }
    summary["checks"] = checks
    summary["ok"] = bool(all([
        checks["requested_count_generated"], checks["all_classes_present"], checks["all_views_present"],
        checks["all_clutter_levels_present"], checks["all_lightings_present"], checks["every_sample_has_label"],
        checks["every_split_has_all_classes"],
    ]))
    summary["elapsed_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(out_dir, "manifest.csv"), "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    json.dump(summary, open(os.path.join(out_dir, "dataset_summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    data_yaml = """# Synthetic 4-class pharmacy robot detection dataset
path: {path}
train: images/train
val: images/val
test: images/test

nc: 4
names:
  0: medicine_bottle
  1: medicine_box
  2: medicine_cabinet
  3: robot_gripper
""".format(path=out_dir.replace("\\", "/"))
    open(os.path.join(out_dir, "data.yaml"), "w", encoding="utf-8").write(data_yaml)
    return summary


# ---------------------------------------------------------------------------
# Main generation
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--total", type=int, default=300, help="number of images across all lighting presets")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--only-preset", default=None, help="comma separated subset of lighting presets")
    ap.add_argument("--append", action="store_true", help="append to an existing out-dir (chunked generation)")
    ap.add_argument("--image-format", choices=("jpg", "png"), default="jpg")
    ap.add_argument("--save-masks", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir or (DEFAULT_DRAFT_OUT if args.draft else DEFAULT_OUT)
    t_start = time.time()
    meta = json.load(open(META, encoding="utf-8"))
    med_sizes = {m["name"]: m["size"] for m in meta["medicines"]}
    layouts_struct = build_layout_structure(meta)
    geom_meshes, mesh_lib = vdf.load_gripper_mesh_library(XML)
    pose_lib = compute_arm_pose_library(XML)

    specs_all = build_specs(seed=args.seed, draft=args.draft, total=args.total)
    only = None
    if args.only_preset:
        only = [p.strip() for p in args.only_preset.split(",") if p.strip()]
        unknown = [p for p in only if p not in LIGHT_PRESETS]
        assert not unknown, "unknown presets: %s" % unknown
    specs = [s for s in specs_all if (only is None or s["preset"] in only)]

    if args.append:
        assert os.path.isdir(out_dir), "--append requires an existing --out-dir"
        for sub in ("images", "labels", "annotations", "gt_seg", "annotated"):
            os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
        manifest_rows = load_manifest_rows(os.path.join(out_dir, "manifest.csv"))
    else:
        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)
        for sub in ("images", "labels", "annotations", "gt_seg", "annotated"):
            os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
        if args.save_masks:
            os.makedirs(os.path.join(out_dir, "masks"), exist_ok=True)
        manifest_rows = []
    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(out_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", split), exist_ok=True)

    existing_ids = {r["sample_id"] for r in manifest_rows}
    by_preset = {}
    for s in specs:
        if sample_name(s) in existing_ids:
            continue
        by_preset.setdefault(s["preset"], []).append(s)

    print("[plan] total=%d selected=%d already=%d to_generate=%d presets=%s" % (
        args.total, len(specs), len(manifest_rows), sum(len(v) for v in by_preset.values()),
        list(by_preset.keys())), flush=True)

    for preset in [p for p in LIGHT_PRESETS if p in by_preset]:
        variant_xml = os.path.join(VARIANT_XML_DIR, "_batch_variant_%s.xml" % preset)
        gt_cams = build_variant_xml(XML, variant_xml, preset, mc.ROBOT_CAMS)
        model, data, cam_index, cam_obj = open_world(variant_xml, gt_cams)
        st = attach_scene_state(model, data, layouts_struct)
        cam_intr = {}
        for cname in mc.ROBOT_CAMS:
            fovy = float(cam_obj[cname].fovy)
            f = (H / 2.0) / math.tan(math.radians(fovy) / 2.0)
            cam_intr[cname] = {"fx": f, "fy": f, "cx": W / 2.0, "cy": H / 2.0,
                               "fovy_deg": fovy, "width": W, "height": H}
        print("[preset] %s (%d samples)" % (preset, len(by_preset[preset])), flush=True)

        with RenderApp(headless=True) as render:
            render.launch(model)
            for k_i, spec in enumerate(by_preset[preset], 1):
                sid = sample_name(spec)
                cam_name = "head_camera" if spec["view"] == "head" else ("%s_wrist_camera" % spec["view"].split("_")[1])
                best_candidate = None

                for attempt in range(12):
                    rng = np.random.default_rng(spec["seed"] + attempt * 100003)
                    robot_state = choose_sample_state(spec["view"], rng, pose_lib, layouts_struct, float(st.init_dof[st.base_idx[2]]))
                    layout = build_clutter_layout(meta, layouts_struct, spec["clutter"], rng)
                    try:
                        st.reset(layout, robot_state, settle_steps=120)
                        render.sync(data, wait=True)

                        rgb_raw = mc.capture(render, data, cam_index[cam_name])
                        rgb = np.ascontiguousarray(rgb_raw[..., :3]).copy()
                        if float(rgb.std()) < 5.0:
                            for _ in range(3):
                                render.sync(data, wait=True)
                            rgb_raw = mc.capture(render, data, cam_index[cam_name])
                            rgb = np.ascontiguousarray(rgb_raw[..., :3]).copy()
                        seg_raw = mc.capture(render, data, cam_index[cam_name + "_gt_seg"])
                        seg = seg_raw[..., 0] if seg_raw.ndim == 3 else seg_raw
                        instances, aliased_px = vdf.annotate_frame(
                            model, data, seg, cam_name, W, H, med_sizes, geom_meshes, mesh_lib, mc.parse_instances)
                    except Exception as exc:
                        print("  [warn] %s attempt %d failed: %s" % (sid, attempt + 1, str(exc).splitlines()[0]), flush=True)
                        data = SceneData(model)
                        st.data = data
                        continue

                    meds = sum(1 for it in instances if it["class_id"] in (0, 1))
                    class_set = {it["class_id"] for it in instances}
                    if spec["view"] == "head":
                        accept = meds >= 2 and len(class_set) >= 2
                    else:
                        accept = meds >= 2 and 3 in class_set
                    cand = (accept, meds, rgb, seg, instances, aliased_px, robot_state, layout, attempt,
                            (float(rgb.mean()), float(rgb.std())))
                    if best_candidate is None or (accept and not best_candidate[0]) or (
                            not best_candidate[0] and meds > best_candidate[1]):
                        best_candidate = cand
                    if accept:
                        break

                if best_candidate is None:
                    print("  [warn] %s skipped: no valid attempt" % sid, flush=True)
                    continue
                accept, meds, rgb, seg, instances, aliased_px, robot_state, layout, attempt_used, (rgb_mean, rgb_std) = best_candidate
                if not accept:
                    print("  [warn] %s accepted below target (meds=%d, classes=%s)" % (
                        sid, meds, sorted({it["class_id"] for it in instances})), flush=True)

                split = spec["split"]
                ext = args.image_format
                img_rel = "images/%s/%s.%s" % (split, sid, ext)
                lab_rel = "labels/%s/%s.txt" % (split, sid)
                ann_rel = "annotated/%s.jpg" % sid
                img_path = os.path.join(out_dir, img_rel)
                lab_path = os.path.join(out_dir, lab_rel)
                if ext == "jpg":
                    Image.fromarray(rgb).save(img_path, quality=93, subsampling=0)
                else:
                    Image.fromarray(rgb).save(img_path, compress_level=3)
                Image.fromarray(seg.astype(np.uint8)).save(os.path.join(out_dir, "gt_seg", sid + "_ids.png"))
                nlab = vdf.write_yolo_label(instances, W, H, lab_path)

                if args.save_masks:
                    mdir = os.path.join(out_dir, "masks", sid)
                    os.makedirs(mdir, exist_ok=True)
                    for it in instances:
                        if it["class_id"] not in (0, 1) or "geom_id" not in it:
                            continue
                        m = (seg == (it["geom_id"] + 1))
                        if m.any():
                            Image.fromarray((m.astype(np.uint8) * 255)).save(os.path.join(mdir, it["instance_id"] + ".png"))

                overlay = vdf.draw_overlay(rgb, instances, seg=seg)
                overlay.save(os.path.join(out_dir, ann_rel), quality=88)

                cam_pose = np.asarray(model.get_camera_poses(data), dtype=float)[cam_index[cam_name]]
                ann = {
                    "sample_id": sid, "split": split, "image": img_rel, "label": lab_rel, "annotated": ann_rel,
                    "lighting_preset": preset, "clutter": spec["clutter"], "view": spec["view"],
                    "camera": cam_name, "attempt": attempt_used + 1,
                    "robot_state": {"base_pose_xy_yaw_z": robot_state["base"], "head_q": robot_state["head_q"],
                                    "arm_q": robot_state["arm_q"], "gripper_ctrl": robot_state["grip"],
                                    "pose_info": robot_state["pose_info"]},
                    "clutter_layout": {k: {"pos": [round(x, 4) for x in v["pos"]],
                                            "quat_xyzw": [round(x, 6) for x in v["quat"]],
                                            "shelf": v["shelf"], "layer": v["layer"]} for k, v in layout.items()},
                    "camera_pose_world": {"position": cam_pose[:3].round(6).tolist(),
                                          "quaternion_xyzw": cam_pose[3:7].round(6).tolist(),
                                          "frame": "mujoco_camera_x_right_y_up_z_backward"},
                    "camera_intrinsics": cam_intr[cam_name],
                    "class_map": {str(i): n for i, n in enumerate(vdf.CLASS_NAMES)},
                    "aliased_px_255": int(aliased_px),
                    "rgb_mean": round(rgb_mean, 2), "rgb_std": round(rgb_std, 2),
                    "instances": instances,
                }
                json.dump(ann, open(os.path.join(out_dir, "annotations", sid + ".json"), "w", encoding="utf-8"),
                          ensure_ascii=False, separators=(",", ":"))

                counts = {vdf.CLASS_NAMES[i]: sum(1 for it in instances if it["class_id"] == i) for i in range(4)}
                row = {"sample_id": sid, "split": split, "view": spec["view"], "camera": cam_name,
                       "lighting": preset, "clutter": spec["clutter"],
                       "medicine_bottle": counts["medicine_bottle"], "medicine_box": counts["medicine_box"],
                       "medicine_cabinet": counts["medicine_cabinet"], "robot_gripper": counts["robot_gripper"],
                       "label_lines": nlab, "rgb_mean": round(rgb_mean, 2), "rgb_std": round(rgb_std, 2),
                       "attempt": attempt_used + 1, "image": img_rel, "label": lab_rel, "annotated": ann_rel}
                manifest_rows.append(row)

                if args.draft or (k_i % 25 == 0) or (k_i == len(by_preset[preset])):
                    print("  [%s %d/%d] %s meds=%d mean=%.1f std=%.1f attempt=%d" % (
                        preset, k_i, len(by_preset[preset]), sid, meds, rgb_mean, rgb_std, attempt_used + 1), flush=True)

        try:
            os.remove(variant_xml)
        except OSError:
            pass

    summary = write_summary(out_dir, manifest_rows, args, pose_lib, t_start, args.total)
    print("[done] ok=%s n=%d elapsed=%.1fs -> %s" % (summary["ok"], summary["total_generated"], summary["elapsed_s"], out_dir), flush=True)
    print("[stats] split=%s view=%s clutter=%s" % (summary["by_split"], summary["by_view"], summary["by_clutter"]), flush=True)
    print("[stats] class_totals=%s" % (summary["class_totals"],), flush=True)
    print("[stats] lighting_brightness=%s" % (summary["lighting_brightness"],), flush=True)


if __name__ == "__main__":
    main()
