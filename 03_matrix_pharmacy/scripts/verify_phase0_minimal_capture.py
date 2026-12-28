# -*- coding: utf-8 -*-
"""Phase 0 minimal runnable chain (Vision Dataset Factory):

robot-attached head RGB camera -> simulation segmentation GT -> bbox ->
overlay preview; plus robot sensor/state capture and a real robot motion
action (base rotation via wheel velocity actuators) that changes the camera view.

The GT segmentation camera is a simulation-side annotation helper (cloned at
the same link/pose as the robot camera in a temporary XML copy); it is never
listed in metadata.sensors[] as a robot sensor.

Run (MotrixSim venv):
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts\\verify_phase0_minimal_capture.py
Outputs:
  datasets/phase0_smoke/sample_000001 .. sample_000002
  logs/phase0_minimal_verify.json
"""
import copy
import json
import math
import os
import re
import shutil
import time
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
import motrixsim as mx
from motrixsim import msd, SceneData, step
from motrixsim.render import RenderApp

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML = os.path.join(PROJ, "mjcf", "pharmacy_with_g1.xml")
TMP_XML = os.path.join(PROJ, "mjcf", "_phase0_gt_tmp.xml")
OUT_DIR = os.path.join(PROJ, "datasets", "phase0_smoke")
SUMMARY = os.path.join(PROJ, "logs", "phase0_minimal_verify.json")
W, H = 640, 480
ROBOT_CAMS = ("head_camera", "left_wrist_camera", "right_wrist_camera")
TOP_KEYS = ("leg_joint1", "leg_joint2", "leg_joint3", "leg_joint4", "leg_joint5",
            "head_joint1", "head_joint2",
            "left_arm_joint1", "left_arm_joint2", "left_arm_joint3", "left_arm_joint4",
            "left_arm_joint5", "left_arm_joint6", "left_arm_joint7", "left_gripper_joint",
            "right_arm_joint1", "right_arm_joint2", "right_arm_joint3", "right_arm_joint4",
            "right_arm_joint5", "right_arm_joint6", "right_arm_joint7", "right_gripper_joint",
            "wheel1_joint", "wheel2_joint", "wheel3_joint", "wheel4_joint")
CLASS_ID = {"medicine_bottle": 0, "medicine_box": 1}  # fixed by spec, do not reorder


def qmat_xyzw(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def yaw_of_quat(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def inject_gt_cameras(src, dst):
    """Clone robot cameras as *_gt_seg siblings (same link/pos/quat) in a temp XML copy."""
    tree = ET.parse(src)
    root = tree.getroot()
    added = []
    for c in list(root.iter("camera")):
        nm = c.get("name")
        if nm in ROBOT_CAMS:
            g = copy.deepcopy(c)
            g.set("name", nm + "_gt_seg")
            parent = None
            for p in root.iter():
                if c in list(p):
                    parent = p
                    break
            idx = list(parent).index(c)
            parent.insert(idx + 1, g)
            added.append(g.get("name"))
    tree.write(dst, encoding="utf-8", xml_declaration=True)
    return added


def capture(render, data, idx):
    task = render.get_camera(idx).capture()
    render.sync(data, wait=True)
    img = task.take_image()
    if img is None:
        raise RuntimeError("capture returned None for camera %d" % idx)
    px = np.asarray(img.pixels)
    return px


def warmup_sync(render, data, n=4):
    for _ in range(n):
        render.sync(data, wait=True)


def parse_instances(seg, geom_names, model, data, med_sizes):
    """Instance-level annotations from the GT seg image. bbox = [xmin,ymin,xmax,ymax) pixel, half-open."""
    out = []
    aliased_pixels = 0
    if seg.ndim == 3:
        seg = seg[..., 0]
    for v in np.unique(seg):
        v = int(v)
        if v == 0:
            continue
        gidx = v - 1
        if v == 255 and gidx >= len(geom_names):
            continue
        if v == 255:
            # id 255 can be geom index 254 OR any clamped geom index >= 255
            aliased_pixels += int((seg == 255).sum())
            # only trust it if no geom beyond 254 exists; here 450 geoms -> ambiguous, skip mapping
            continue
        gname = geom_names[gidx]
        m = re.match(r"^(medicine_(?:box|bottle))_(\d+)_vis$", gname)
        if not m:
            continue
        ys, xs = np.where(seg == v)
        if xs.size < 16:
            continue
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        if (x2 - x1) < 3 or (y2 - y1) < 3:
            continue
        cls_name = m.group(1)
        inst = "%s_%s" % (cls_name, m.group(2))
        body = model.get_body(inst)
        pos3 = np.asarray(body.get_position(data), dtype=float)
        quat = np.asarray(body.get_rotation(data), dtype=float)
        out.append({
            "instance_id": inst,
            "class_id": CLASS_ID[cls_name],
            "class_name": cls_name,
            "geom_id": gidx,
            "geom_name": gname,
            "bbox_xyxy": [x1, y1, x2, y2],
            "bbox_format": "pixel_xyxy_half_open",
            "pixel_count": int(xs.size),
            "truncated_at_border": bool(x1 <= 0 or y1 <= 0 or x2 >= W or y2 >= H),
            "size_3d_m": med_sizes.get(inst),
            "position_3d": pos3.round(5).tolist(),
            "orientation_3d_xyzw": quat.round(6).tolist(),
        })
    out.sort(key=lambda r: r["instance_id"])
    return out, aliased_pixels


def draw_overlay(rgb, instances):
    pil = Image.fromarray(rgb)
    dr = ImageDraw.Draw(pil)
    colors = {"medicine_bottle": (0, 200, 90), "medicine_box": (255, 60, 60)}
    for it in instances:
        x1, y1, x2, y2 = it["bbox_xyxy"]
        col = colors[it["class_name"]]
        dr.rectangle([x1, y1, x2 - 1, y2 - 1], outline=col, width=2)
        txt = "%s cid=%d" % (it["instance_id"], it["class_id"])
        ty = max(0, y1 - 11)
        dr.rectangle([x1, ty, x1 + 6 * len(txt) + 4, ty + 11], fill=col)
        dr.text((x1 + 2, ty), txt, fill=(255, 255, 255))
    return pil


def project_center_check(instances, pose, fx, fy, cx, cy):
    """Project each object's 3D center + oriented bbox corners into the calibrated RGB camera.

    Only instances whose projected 8 corners are fully inside the image AND whose seg bbox
    area matches the projected bbox area (0.55..1.5) are treated as unoccluded/fully visible
    and used for the center-error check; occluded/truncated objects are reported as skipped.
    """
    pos = pose[:3]
    R = qmat_xyzw(pose[3:7])
    out = []
    for it in instances:
        if not it.get("size_3d_m"):
            continue
        sx, sy, sz = it["size_3d_m"]
        Rb = qmat_xyzw(it["orientation_3d_xyzw"])
        p3 = np.asarray(it["position_3d"], dtype=float)
        us, vs = [], []
        inside = True
        for dx in (-sx / 2, sx / 2):
            for dy in (-sy / 2, sy / 2):
                for dz in (-sz / 2, sz / 2):
                    pw = p3 + Rb @ np.array([dx, dy, dz])
                    pc = R.T @ (pw - pos)
                    z = -pc[2]
                    if z <= 0.02:
                        inside = False
                        continue
                    u = cx + fx * pc[0] / z
                    v = cy - fy * pc[1] / z
                    us.append(u)
                    vs.append(v)
                    if not (0 <= u < W and 0 <= v < H):
                        inside = False
        if not us:
            continue
        pu1, pu2, pv1, pv2 = min(us), max(us), min(vs), max(vs)
        x1, y1, x2, y2 = it["bbox_xyxy"]
        seg_area = max(1, (x2 - x1) * (y2 - y1))
        proj_area = max(1.0, (pu2 - pu1) * (pv2 - pv1))
        area_ratio = seg_area / proj_area
        ix1, iy1, ix2, iy2 = max(x1, pu1), max(y1, pv1), min(x2, pu2), min(y2, pv2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        iou = inter / max(1.0, seg_area + proj_area - inter)
        # center of body projected
        pc = R.T @ (p3 - pos)
        u = cx + fx * pc[0] / -pc[2]
        v = cy - fy * pc[1] / -pc[2]
        bu, bv = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        included = bool(inside and not it["truncated_at_border"] and 0.55 <= area_ratio <= 1.5 and it["pixel_count"] >= 50)
        out.append({
            "instance_id": it["instance_id"], "included": included,
            "proj_center_uv": [round(float(u), 2), round(float(v), 2)],
            "seg_bbox_center_uv": [bu, bv],
            "center_err_px": round(math.hypot(u - bu, v - bv), 2),
            "proj_bbox_uv": [round(float(pu1), 1), round(float(pv1), 1), round(float(pu2), 1), round(float(pv2), 1)],
            "area_ratio_seg_over_proj": round(float(area_ratio), 3),
            "bbox_iou_seg_vs_proj": round(float(iou), 3),
            "skip_reason": None if included else ("truncated/out_of_frame" if not inside or it["truncated_at_border"] else "occluded_or_area_mismatch"),
        })
    return out


def main():
    t0 = time.time()
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    os.makedirs(OUT_DIR, exist_ok=True)
    summary = {"ok": False, "out_dir": OUT_DIR, "warnings": [], "samples": []}

    gt_cams = inject_gt_cameras(XML, TMP_XML)
    try:
        world = msd.from_file(TMP_XML)
        found = {}
        for b in world.hierarchy.bodies:
            for nm in list(ROBOT_CAMS) + gt_cams:
                if nm in found:
                    continue
                c = b.find_camera(nm)
                if c is not None:
                    c.render_target = msd.RenderTarget.Image
                    c.resolution = [W, H]
                    c.segmentation = msd.Segmentation.Id if nm.endswith("_gt_seg") else msd.Segmentation.Disable
                    found[nm] = c
        assert all(n in found for n in list(ROBOT_CAMS) + gt_cams), sorted(found)
        model = world.build()
        data = SceneData(model)
        geom_names = list(model.geom_names)
        with open(os.path.join(PROJ, "scene_meta.json"), encoding="utf-8") as f:
            med_sizes = {m["name"]: m["size"] for m in json.load(f)["medicines"]}
        cam_index = {c.name: c.index for c in model.cameras}
        cam_obj = {c.name: c for c in model.cameras}
        dt = float(model.options.timestep)
        step_count = [0]

        def advance(n):
            for _ in range(n):
                step(model, data)
            step_count[0] += n

        def sim_time():
            return step_count[0] * dt

        def reset_batch():
            data.reset(model)
            step_count[0] = 0

        def robot_state():
            fb = model.get_body("base_link").floatingbase
            base_pos = np.asarray(fb.get_translation(data), dtype=float)
            base_quat = np.asarray(fb.get_rotation(data), dtype=float)
            joints = {}
            for jn in TOP_KEYS:
                j = model.get_joint(jn)
                joints[jn] = {"pos": round(float(j.get_dof_pos(data)[0]), 5),
                              "vel": round(float(j.get_dof_vel(data)[0]), 5)}
            return {
                "timestamp": sim_time(),
                "step_count": int(step_count[0]),
                "base_pose": {"position": base_pos.round(5).tolist(), "quaternion_xyzw": base_quat.round(6).tolist()},
                "joints": joints,
                "sensors": {
                    "imu_accel": np.asarray(model.get_sensor_value("imu_accel", data), dtype=float).round(4).tolist(),
                    "imu_gyro": np.asarray(model.get_sensor_value("imu_gyro", data), dtype=float).round(4).tolist(),
                    "touch": {n: round(float(np.asarray(model.get_sensor_value(n, data)).reshape(-1)[0]), 5)
                              for n in ("left_gripper_r_touch", "left_gripper_l_touch", "right_gripper_r_touch", "right_gripper_l_touch")},
                },
            }

        def camera_meta(cam_name):
            idx = cam_index[cam_name]
            pose = np.asarray(model.get_camera_poses(data), dtype=float)[idx]
            c = cam_obj[cam_name]
            fovy = float(c.fovy)
            fy = (H / 2.0) / math.tan(math.radians(fovy) / 2.0)
            return pose, {"fx": round(fy, 4), "fy": round(fy, 4), "cx": W / 2.0, "cy": H / 2.0,
                          "fovy_deg": fovy, "width": W, "height": H}

        def save_sample(sample_id, action):
            sdir = os.path.join(OUT_DIR, sample_id)
            for sub in ("rgb", "depth", "segmentation", "annotations", "robot_state", "calibration", "preview"):
                os.makedirs(os.path.join(sdir, sub), exist_ok=True)
            ts = sim_time()
            # --- robot sensor capture: head RGB camera (robot hardware sensor) ---
            idx_rgb = cam_index["head_camera"]
            rgb_raw = capture(render, data, idx_rgb)
            rgb = np.ascontiguousarray(rgb_raw[..., :3])
            if float(rgb.std()) < 5.0:
                warmup_sync(render, data, 3)
                rgb_raw = capture(render, data, idx_rgb)
                rgb = np.ascontiguousarray(rgb_raw[..., :3])
            assert float(rgb.std()) > 5.0, "RGB frame looks blank/dark (warm-up failed)"
            Image.fromarray(rgb).save(os.path.join(sdir, "rgb", "head.png"))

            # --- GT segmentation camera (annotation helper, not a robot sensor) ---
            seg_raw = capture(render, data, cam_index["head_camera_gt_seg"])
            seg = seg_raw[..., 0] if seg_raw.ndim == 3 else seg_raw
            Image.fromarray(seg.astype(np.uint8)).save(os.path.join(sdir, "segmentation", "head_gt_seg_ids.png"))
            instances, aliased_px = parse_instances(seg, geom_names, model, data, med_sizes)
            if aliased_px:
                summary["warnings"].append("%s: %d pixels hit clamped seg id 255" % (sample_id, aliased_px))

            # --- robot raycast depth sensor ---
            raw_depth = np.asarray(model.get_sensor_value("head_camera_depth", data), dtype=np.float32).reshape(48, 64, 4)
            depth = raw_depth[..., 0].copy()
            np.save(os.path.join(sdir, "depth", "head.npy"), depth)
            valid = depth >= 0

            # --- calibration ---
            pose, intr = camera_meta("head_camera")
            w_pose = np.asarray(model.get_camera_poses(data), dtype=float)[cam_index["left_wrist_camera"]]
            r_pose = np.asarray(model.get_camera_poses(data), dtype=float)[cam_index["right_wrist_camera"]]
            calib = {
                "head_camera": {
                    "parent_link": "head_link2", "pose_world_pos": pose[:3].round(6).tolist(),
                    "pose_world_quat_xyzw": pose[3:7].round(6).tolist(),
                    "mujoco_camera_frame": "x_right_y_up_z_backward",
                    "intrinsics": intr,
                },
                "head_camera_depth": {
                    "sensor_type": "raycastcamera", "parent_site": "head_camera_site",
                    "intrinsics": {"fx": 50, "fy": 50, "cx": 32, "cy": 24, "width": 64, "height": 48},
                    "near_m": 0.05, "far_m": 6.0, "update_period_s": 0.0333333,
                    "layout": "[depth_m, point_world_xyz] row-major v*width+u",
                },
                "left_wrist_camera_pose_world": {"pos": w_pose[:3].round(6).tolist(), "quat_xyzw": w_pose[3:7].round(6).tolist()},
                "right_wrist_camera_pose_world": {"pos": r_pose[:3].round(6).tolist(), "quat_xyzw": r_pose[3:7].round(6).tolist()},
            }
            with open(os.path.join(sdir, "calibration", "camera_calibration.json"), "w", encoding="utf-8") as f:
                json.dump(calib, f, ensure_ascii=False, indent=2)

            # --- annotations ---
            proj = project_center_check(instances, pose, intr["fx"], intr["fy"], intr["cx"], intr["cy"])
            ann = {
                "sample_id": sample_id,
                "annotation_source": "simulation_ground_truth",
                "gt_segmentation_camera": "head_camera_gt_seg (cloned at head_camera link/pose; annotation helper)",
                "coordinate_convention": {
                    "camera_optical_frame": "x_right_y_down_z_forward (site/raycast convention; converted from MotrixSim camera pose x_right_y_up_z_backward)",
                    "world_frame": "right_handed_z_up_store_frame (native: +X along shelf row, +Y toward back wall, +Z up)",
                    "robot_base_frame": "right_handed_x_forward_y_left_z_up (base_link local; rest world_from_base = yaw +90 deg about Z)",
                    "quaternion_order": "xyzw (MotrixSim API); MJCF XML quats use wxyz",
                    "bbox_format": "pixel_xyxy_half_open",
                },
                "instances": instances,
                "projection_check": {"note": "3D body center projected with calibrated camera pose/intrinsics vs seg bbox center; fully visible instances only",
                                     "results": proj},
            }
            with open(os.path.join(sdir, "annotations", "instances.json"), "w", encoding="utf-8") as f:
                json.dump(ann, f, ensure_ascii=False, indent=2)

            # --- preview overlay (never overwrites rgb/head.png) ---
            overlay = draw_overlay(rgb, instances)
            overlay.save(os.path.join(sdir, "preview", "head_overlay.jpg"), quality=92)
            side = Image.new("RGB", (W * 2, H))
            side.paste(Image.fromarray(rgb), (0, 0))
            side.paste(overlay, (W, 0))
            side.save(os.path.join(sdir, "preview", "head_side_by_side.jpg"), quality=90)

            # --- robot state ---
            rstate = robot_state()
            rstate["step_count"] = int(step_count[0])
            with open(os.path.join(sdir, "robot_state", "robot_state.json"), "w", encoding="utf-8") as f:
                json.dump(rstate, f, ensure_ascii=False, indent=2)

            # --- metadata ---
            meta = {
                "sample_id": sample_id,
                "batch_id": "phase0_smoke",
                "timestamp": round(ts, 4),
                "scene_id": "pharmacy_with_g1",
                "robot_id": "galbot_g1",
                "robot_pose": rstate["base_pose"],
                "joint_states": {"count": len(rstate["joints"]), "file": "robot_state/robot_state.json"},
                "capture_action": action,
                "randomization_seed": None,
                "randomization_config": {},
                "annotation_source": "simulation_ground_truth",
                "simulation_version": "motrixsim 1.0.0",
                "coordinate_convention": {
                    "camera_optical_frame": "x_right_y_down_z_forward (site/raycast convention; converted from MotrixSim camera pose x_right_y_up_z_backward)",
                    "world_frame": "right_handed_z_up_store_frame (native: +X along shelf row, +Y toward back wall, +Z up)",
                    "robot_base_frame": "right_handed_x_forward_y_left_z_up (base_link local; rest world_from_base = yaw +90 deg about Z)",
                    "quaternion_order": "xyzw (MotrixSim API); MJCF XML quats use wxyz",
                    "bbox_format": "pixel_xyxy_half_open",
                },
                "sensors": [
                    {
                        "sensor_id": "head_rgb", "sensor_type": "camera_rgb", "timestamp": round(ts, 4),
                        "image_path": "rgb/head.png", "image_width": W, "image_height": H,
                        "camera_intrinsics": intr,
                        "camera_pose": {"position": pose[:3].round(6).tolist(), "quaternion_xyzw": pose[3:7].round(6).tolist(),
                                        "frame": "mujoco_camera_x_right_y_up_z_backward"},
                        "camera_extrinsics": {"parent_link": "head_link2", "note": "world pose listed above; wrist extrinsics vary with arm joints"},
                    },
                    {
                        "sensor_id": "head_depth", "sensor_type": "camera_depth_raycast", "timestamp": round(ts, 4),
                        "depth_path": "depth/head.npy", "depth_unit": "m", "depth_scale": 1.0,
                        "image_width": 64, "image_height": 48,
                        "camera_intrinsics": {"fx": 50, "fy": 50, "cx": 32, "cy": 24},
                        "depth_valid_pixels": int(valid.sum()),
                        "depth_min_m": round(float(depth[valid].min()), 4) if valid.any() else None,
                        "depth_max_m": round(float(depth[valid].max()), 4) if valid.any() else None,
                    },
                ],
                "target_instance_ids": [it["instance_id"] for it in instances],
                "target_classes": sorted({it["class_name"] for it in instances}),
                "ground_truth": {"annotations_path": "annotations/instances.json", "segmentation_path": "segmentation/head_gt_seg_ids.png",
                                 "note": "GT seg camera is not a robot sensor"},
            }
            with open(os.path.join(sdir, "metadata.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

            rec = {
                "sample_id": sample_id, "timestamp": round(ts, 4), "capture_action": action,
                "instances": [{k: it[k] for k in ("instance_id", "class_id", "class_name", "bbox_xyxy", "pixel_count", "truncated_at_border")} for it in instances],
                "class_counts": {c: sum(1 for it in instances if it["class_name"] == c) for c in ("medicine_bottle", "medicine_box")},
                "depth_valid_pixels": int(valid.sum()), "depth_min_m": meta["sensors"][1]["depth_min_m"], "depth_max_m": meta["sensors"][1]["depth_max_m"],
                "projection_check": proj,
                "head_camera_pose_pos": pose[:3].round(5).tolist(), "head_camera_quat_xyzw": pose[3:7].round(5).tolist(),
                "base_pose": rstate["base_pose"],
            }
            summary["samples"].append(rec)
            return rgb, rec

        reset_batch()
        with RenderApp(headless=True) as render:
            render.launch(model)
            advance(300)  # settle 0.6 s after launch
            # warm-up: the first sync after launch is an incomplete dark frame (audit finding)
            for k in range(4):
                render.sync(data, wait=True)

            rgb1, rec1 = save_sample("sample_000001", "observe_rest")

            # ---- real robot observation action: rotate_base via wheel velocity actuators ----
            base0 = np.asarray(model.get_body("base_link").floatingbase.get_translation(data), dtype=float)
            quat0 = np.asarray(model.get_body("base_link").floatingbase.get_rotation(data), dtype=float)
            cam_pose0 = np.asarray(model.get_camera_poses(data), dtype=float)[0]
            for i in range(1, 5):
                model.get_actuator("wheel%d_joint" % i).set_ctrl(data, 4.0)
            advance(250)  # 0.5 s rotate_base
            for i in range(1, 5):
                model.get_actuator("wheel%d_joint" % i).set_ctrl(data, 0.0)
            advance(150)  # brake/settle 0.3 s
            warmup_sync(render, data, 2)
            base1 = np.asarray(model.get_body("base_link").floatingbase.get_translation(data), dtype=float)
            quat1 = np.asarray(model.get_body("base_link").floatingbase.get_rotation(data), dtype=float)
            cam_pose1 = np.asarray(model.get_camera_poses(data), dtype=float)[0]
            dyaw = math.degrees((yaw_of_quat(quat1) - yaw_of_quat(quat0) + math.pi) % (2 * math.pi) - math.pi)
            fwd0 = qmat_xyzw(cam_pose0[3:7]) @ np.array([0.0, 0.0, -1.0])
            fwd1 = qmat_xyzw(cam_pose1[3:7]) @ np.array([0.0, 0.0, -1.0])
            view_angle = math.degrees(math.acos(float(np.clip(fwd0 @ fwd1, -1.0, 1.0))))

            rgb2, rec2 = save_sample("sample_000002", "rotate_base")
            img_diff = float(np.abs(rgb2.astype(np.int16) - rgb1.astype(np.int16)).mean())

        # ---- consistency assertions / evidence ----
        full_errs = [r["center_err_px"] for s in summary["samples"] for r in s["projection_check"] if r.get("included")]
        ious = [r["bbox_iou_seg_vs_proj"] for s in summary["samples"] for r in s["projection_check"] if r.get("included")]
        summary["robot_motion"] = {
            "action": "rotate_base: wheel1..4 velocity ctrl=+4.0 for 0.5 s, then 0 for 0.3 s",
            "base_yaw_delta_deg": round(dyaw, 2),
            "base_pos_delta_m": [round(float(x), 4) for x in (base1 - base0)],
            "head_camera_view_angle_change_deg": round(view_angle, 2),
            "head_camera_pos_delta_m": [round(float(x), 4) for x in (cam_pose1[:3] - cam_pose0[:3])],
            "head_rgb_mean_abs_diff": round(img_diff, 2),
        }
        summary["checks"] = {
            "two_samples_saved": len(summary["samples"]) == 2,
            "robot_motion_changes_camera_view": bool(view_angle > 10.0 and img_diff > 5.0),
            "annotation_has_instances": all(len(s["instances"]) > 0 for s in summary["samples"]),
            "projection_checked_instances": len(full_errs),
            "projection_center_err_max_px": round(max(full_errs), 2) if full_errs else None,
            "projection_center_err_mean_px": round(float(np.mean(full_errs)), 2) if full_errs else None,
            "projection_bbox_iou_min": round(min(ious), 3) if ious else None,
            "projection_ok": bool(full_errs) and max(full_errs) < 5.0 and min(ious) >= 0.6,
        }
        summary["ok"] = bool(all(v for k, v in summary["checks"].items() if isinstance(v, bool)))
    finally:
        try:
            os.remove(TMP_XML)
        except OSError:
            pass

    batch_meta = {
        "batch_id": "phase0_smoke", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scene": "pharmacy_with_g1", "samples": ["sample_000001", "sample_000002"],
        "class_id_map": {"0": "medicine_bottle", "1": "medicine_box"},
        "note": "Phase 0 minimal verification batch; environment classes and gripper annotations are not exported here.",
    }
    with open(os.path.join(OUT_DIR, "batch_meta.json"), "w", encoding="utf-8") as f:
        json.dump(batch_meta, f, ensure_ascii=False, indent=2)
    summary["elapsed_s"] = round(time.time() - t0, 2)
    os.makedirs(os.path.dirname(SUMMARY), exist_ok=True)
    with open(SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({"ok": summary["ok"], "checks": summary["checks"], "robot_motion": summary["robot_motion"],
                      "warnings": summary["warnings"], "elapsed_s": summary["elapsed_s"]}, ensure_ascii=False, indent=2))
    print("->", SUMMARY)


if __name__ == "__main__":
    main()
