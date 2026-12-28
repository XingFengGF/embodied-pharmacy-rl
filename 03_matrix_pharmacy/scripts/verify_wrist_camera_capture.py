# -*- coding: utf-8 -*-
"""Wrist-camera capture check: raise the right arm to a pre-grasp observation pose
in front of shelf_03, then capture the robot's right wrist RGB + raycast depth +
GT segmentation and build medicine bboxes / preview.

Run (MotrixSim venv):
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts\\verify_wrist_camera_capture.py
Outputs: datasets/phase0_wrist_smoke/  logs/phase0_wrist_verify.json
"""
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

XML = os.path.join(PROJ, "mjcf", "pharmacy_with_g1.xml")
TMP_XML = os.path.join(PROJ, "mjcf", "_phase1_wrist_gt.xml")
OUT_DIR = os.path.join(PROJ, "datasets", "phase0_wrist_smoke")
SUMMARY = os.path.join(PROJ, "logs", "phase0_wrist_verify.json")
TARGET = "medicine_box_022"
ARM_JOINTS = ["right_arm_joint%d" % i for i in range(1, 8)]


def smooth(a):
    a = min(1.0, max(0.0, a))
    return a * a * (3.0 - 2.0 * a)


def main():
    t0 = time.time()
    summary = {"ok": False, "target": TARGET}
    meta = json.load(open(os.path.join(PROJ, "scene_meta.json"), encoding="utf-8"))
    med_sizes = {m["name"]: m["size"] for m in meta["medicines"]}
    target_med = next(m for m in meta["medicines"] if m["name"] == TARGET)
    box_pos = np.asarray(target_med["pos"], dtype=float)

    # ---- plan right-arm IK (mujoco reference) to a pre-grasp observation pose ----
    import mujoco
    mm = tg.load_mujoco_compat(XML)
    dd = mujoco.MjData(mm)
    dd.qpos[:] = mm.qpos0
    mujoco.mj_forward(mm, dd)
    bid_tcp = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, "right_gripper_tcp_link")
    bid_base = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, "right_gripper_base_link")
    bid_rf = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, "right_gripper_r_finger_link")
    bid_lf = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, "right_gripper_l_finger_link")
    R_base0 = dd.xmat[bid_base].reshape(3, 3)
    R_tcp0 = dd.xmat[bid_tcp].reshape(3, 3)
    appr_l = R_base0.T @ (dd.xpos[bid_tcp] - dd.xpos[bid_base])
    appr_l /= np.linalg.norm(appr_l)
    close_l = R_base0.T @ (dd.xpos[bid_rf] - dd.xpos[bid_lf])
    close_l /= np.linalg.norm(close_l)
    B_l = np.column_stack([appr_l, close_l, np.cross(appr_l, close_l)])
    a_w = np.array([0.0, 1.0, 0.0])
    c_w = np.array([1.0, 0.0, 0.0])
    B_w = np.column_stack([a_w, c_w, np.cross(a_w, c_w)])
    R_des_tcp = (B_w @ B_l.T) @ (R_base0.T @ R_tcp0)
    fk, solve = tg.make_ik((mm, dd))
    # Stop in front of the shelf face (15 cm clearance): wrist camera looks towards shelf.
    shelf_info = meta["shelf"]
    shelf_c = min(shelf_info["centers"], key=lambda c: abs(c[0] - box_pos[0]))
    front_y = shelf_c[1] - shelf_info["depth"] / 2.0
    target_tcp = np.array([box_pos[0], front_y - 0.15, box_pos[2] + 0.02])
    q_pre, perr, rerr = tg.plan_reach(fk, solve, target_tcp, R_des_tcp, np.zeros(7), restarts=80)
    summary["ik"] = {"target_tcp": target_tcp.tolist(), "pos_err_m": round(float(perr), 4),
                     "rot_err_rad": round(float(rerr), 4), "q": [round(float(x), 3) for x in q_pre]}

    # ---- build scene with GT seg cameras + robot cameras ----
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    os.makedirs(OUT_DIR, exist_ok=True)
    gt_cams = mc.inject_gt_cameras(XML, TMP_XML)
    try:
        world = msd.from_file(TMP_XML)
        found = {}
        for b in world.hierarchy.bodies:
            for nm in list(mc.ROBOT_CAMS) + gt_cams:
                if nm in found:
                    continue
                c = b.find_camera(nm)
                if c is not None:
                    c.render_target = msd.RenderTarget.Image
                    c.resolution = [mc.W, mc.H]
                    c.segmentation = msd.Segmentation.Id if nm.endswith("_gt_seg") else msd.Segmentation.Disable
                    found[nm] = c
        assert all(n in found for n in list(mc.ROBOT_CAMS) + gt_cams), sorted(found)
        model = world.build()
        data = SceneData(model)
        geom_names = list(model.geom_names)
        cam_index = {c.name: c.index for c in model.cameras}
        cam_obj = {c.name: c for c in model.cameras}

        def set_arm(q):
            for n, v in zip(ARM_JOINTS, q):
                model.get_actuator(n).set_ctrl(data, float(v))

        def cur_q():
            return np.array([float(model.get_joint(n).get_dof_pos(data)[0]) for n in ARM_JOINTS])

        with RenderApp(headless=True) as render:
            render.launch(model)
            for _ in range(200):
                step(model, data)
            for _ in range(2):
                render.sync(data, wait=True)
            q_from = cur_q()
            for i in range(1000):  # 2 s smooth joint-space ramp
                a = smooth((i + 1) / 600.0)
                set_arm(q_from + (q_pre - q_from) * a)
                step(model, data)
            set_arm(q_pre)
            for _ in range(300):  # settle after arrival
                step(model, data)
            for _ in range(4):
                render.sync(data, wait=True)

            # --- capture robot right wrist camera + GT seg + depth ---
            rgb_raw = mc.capture(render, data, cam_index["right_wrist_camera"])
            rgb = np.ascontiguousarray(rgb_raw[..., :3])
            if float(rgb.std()) < 5.0:
                for _ in range(3):
                    render.sync(data, wait=True)
                rgb_raw = mc.capture(render, data, cam_index["right_wrist_camera"])
                rgb = np.ascontiguousarray(rgb_raw[..., :3])
            seg_raw = mc.capture(render, data, cam_index["right_wrist_camera_gt_seg"])
            seg = seg_raw[..., 0] if seg_raw.ndim == 3 else seg_raw
            depth_raw = np.asarray(model.get_sensor_value("right_wrist_camera_depth", data), dtype=np.float32).reshape(48, 64, 4)
            depth = depth_raw[..., 0].copy()
            valid = depth >= 0

            instances, aliased_px = mc.parse_instances(seg, geom_names, model, data, med_sizes)
            if aliased_px:
                summary.setdefault("warnings", []).append("clamped seg id 255 pixels: %d (expected: robot geoms are clamped)" % aliased_px)
            # also list non-medicine visible geom names for diagnostics (skip id 255)
            vis = []
            for v in np.unique(seg):
                v = int(v)
                if v <= 0 or v == 255:
                    continue
                gn = geom_names[v - 1]
                if not gn.startswith("medicine_"):
                    vis.append({"geom_id": v - 1, "geom_name": gn, "pixels": int((seg == v).sum())})
            summary["non_medicine_visible"] = vis[:20]

            pose = np.asarray(model.get_camera_poses(data), dtype=float)[cam_index["right_wrist_camera"]]
            c = cam_obj["right_wrist_camera"]
            fy = (mc.H / 2.0) / math.tan(math.radians(float(c.fovy)) / 2.0)
            intr = {"fx": round(fy, 4), "fy": round(fy, 4), "cx": mc.W / 2.0, "cy": mc.H / 2.0,
                    "fovy_deg": float(c.fovy), "width": mc.W, "height": mc.H}
            proj = mc.project_center_check(instances, pose, intr["fx"], intr["fy"], intr["cx"], intr["cy"])

            sdir = os.path.join(OUT_DIR, "sample_000001")
            for sub in ("rgb", "depth", "segmentation", "annotations", "calibration", "robot_state", "preview"):
                os.makedirs(os.path.join(sdir, sub), exist_ok=True)
            Image.fromarray(rgb).save(os.path.join(sdir, "rgb", "wrist_right.png"))
            np.save(os.path.join(sdir, "depth", "wrist_right.npy"), depth)
            Image.fromarray(seg.astype(np.uint8)).save(os.path.join(sdir, "segmentation", "wrist_right_gt_seg_ids.png"))
            overlay = mc.draw_overlay(rgb, instances)
            overlay.save(os.path.join(sdir, "preview", "wrist_right_overlay.jpg"), quality=92)
            side = Image.new("RGB", (mc.W * 2, mc.H))
            side.paste(Image.fromarray(rgb), (0, 0))
            side.paste(overlay, (mc.W, 0))
            side.save(os.path.join(sdir, "preview", "wrist_right_side_by_side.jpg"), quality=90)

            arm_q = cur_q()
            ann = {
                "sample_id": "sample_000001", "annotation_source": "simulation_ground_truth",
                "gt_segmentation_camera": "right_wrist_camera_gt_seg",
                "instances": instances, "projection_check": proj,
            }
            json.dump(ann, open(os.path.join(sdir, "annotations", "instances.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            rstate = {
                "base_pose": {
                    "position": np.asarray(model.get_body("base_link").floatingbase.get_translation(data), dtype=float).round(5).tolist(),
                    "quaternion_xyzw": np.asarray(model.get_body("base_link").floatingbase.get_rotation(data), dtype=float).round(6).tolist(),
                },
                "right_arm_joints": {n: round(float(q), 5) for n, q in zip(ARM_JOINTS, arm_q)},
                "right_tcp_world": np.asarray(model.get_link("right_gripper_tcp_link").get_position(data), dtype=float).round(5).tolist(),
                "right_wrist_camera_pose": {"pos": pose[:3].round(5).tolist(), "quat_xyzw": pose[3:7].round(6).tolist()},
            }
            json.dump(rstate, open(os.path.join(sdir, "robot_state", "robot_state.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            json.dump({"right_wrist_camera": {"parent_link": "right_wrist_camera_link", "intrinsics": intr,
                                               "pose_world_pos": pose[:3].round(6).tolist(),
                                               "pose_world_quat_xyzw": pose[3:7].round(6).tolist()},
                       "right_wrist_camera_depth": {"intrinsics": {"fx": 50, "fy": 50, "cx": 32, "cy": 24, "width": 64, "height": 48},
                                                      "depth_unit": "m", "near_m": 0.05, "far_m": 6.0, "update_period_s": 0.0333333}},
                      open(os.path.join(sdir, "calibration", "camera_calibration.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            meta_out = {
                "sample_id": "sample_000001", "batch_id": "phase0_wrist_smoke", "scene_id": "pharmacy_with_g1", "robot_id": "galbot_g1",
                "capture_action": "right_arm_wrist_observe (pre-grasp pose in front of shelf_03)",
                "annotation_source": "simulation_ground_truth", "simulation_version": "motrixsim 1.0.0",
                "sensors": [
                    {"sensor_id": "right_wrist_rgb", "sensor_type": "camera_rgb", "image_path": "rgb/wrist_right.png",
                     "image_width": mc.W, "image_height": mc.H, "camera_intrinsics": intr,
                     "camera_pose": {"position": pose[:3].round(6).tolist(), "quaternion_xyzw": pose[3:7].round(6).tolist(),
                                     "frame": "mujoco_camera_x_right_y_up_z_backward"}},
                    {"sensor_id": "right_wrist_depth", "sensor_type": "camera_depth_raycast", "depth_path": "depth/wrist_right.npy",
                     "depth_unit": "m", "depth_scale": 1.0, "image_width": 64, "image_height": 48,
                     "camera_intrinsics": {"fx": 50, "fy": 50, "cx": 32, "cy": 24},
                     "depth_valid_pixels": int(valid.sum()),
                     "depth_min_m": round(float(depth[valid].min()), 4) if valid.any() else None,
                     "depth_max_m": round(float(depth[valid].max()), 4) if valid.any() else None},
                ],
                "target_instance_ids": [it["instance_id"] for it in instances],
                "target_classes": sorted({it["class_name"] for it in instances}),
                "ground_truth": {"annotations_path": "annotations/instances.json", "segmentation_path": "segmentation/wrist_right_gt_seg_ids.png"},
            }
            json.dump(meta_out, open(os.path.join(sdir, "metadata.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

            full = [r for r in proj if r.get("included")]
            summary.update({
                "ok": bool(len(instances) > 0 and float(rgb.std()) > 5.0),
                "rgb_mean": round(float(rgb.mean()), 2), "rgb_std": round(float(rgb.std()), 2),
                "instances": [{k: it[k] for k in ("instance_id", "class_id", "class_name", "bbox_xyxy", "pixel_count", "truncated_at_border")} for it in instances],
                "depth_valid_pixels": int(valid.sum()),
                "depth_range_m": [round(float(depth[valid].min()), 3), round(float(depth[valid].max()), 3)] if valid.any() else None,
                "projection_check": proj,
                "projection_checked": len(full),
                "right_arm_q": [round(float(x), 3) for x in arm_q],
                "tcp_world": rstate["right_tcp_world"],
                "wrist_camera_pose_pos": pose[:3].round(4).tolist(),
                "wrist_camera_forward": (mc.qmat_xyzw(pose[3:7]) @ np.array([0.0, 0.0, -1.0])).round(3).tolist(),
                "elapsed_s": round(time.time() - t0, 2),
            })
    finally:
        try:
            os.remove(TMP_XML)
        except OSError:
            pass

    json.dump(summary, open(SUMMARY, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
