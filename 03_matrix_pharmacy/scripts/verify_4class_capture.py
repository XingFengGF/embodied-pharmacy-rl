# -*- coding: utf-8 -*-
"""Generate a 4-class multi-object YOLO detection demo from robot cameras.

Classes (fixed):
  0 medicine_bottle / 1 medicine_box / 2 medicine_cabinet / 3 robot_gripper
Left/right gripper are merged into class 3; raw annotations keep left_gripper /
right_gripper as instance ids for traceability.

Samples:
  0001_head_rest            head camera, robot at rest
  0002_head_arm_raised      head camera, right arm raised to shelf (real arm action)
  0003_wrist_right_arm_raised right wrist camera at the same raised-arm pose

Run (MotrixSim venv):
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts\\verify_4class_capture.py
Outputs: datasets/yolo_demo_4class/  logs/verify_4class_capture.json
"""
import json
import math
import os
import shutil
import sys
import time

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
TMP_XML = os.path.join(PROJ, "mjcf", "_phase4class_gt.xml")
OUT_DIR = os.path.join(PROJ, "datasets", "yolo_demo_4class")
SUMMARY = os.path.join(PROJ, "logs", "verify_4class_capture.json")
TARGET = "medicine_box_022"
ARM_JOINTS = ["right_arm_joint%d" % i for i in range(1, 8)]
DT = 0.002


def smooth(a):
    a = min(1.0, max(0.0, a))
    return a * a * (3.0 - 2.0 * a)


def plan_pregrasp_pose(meta):
    """Use the MuJoCo reference model for IK only; execute it in MotrixSim."""
    import mujoco
    box_pos = np.asarray(next(m for m in meta["medicines"] if m["name"] == TARGET)["pos"], dtype=float)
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
    # Stop the tool centre point in front of the shelf face (not inside it):
    # shelf fronts are at center_y - depth/2, keep a 15 cm clearance.
    shelf = meta["shelf"]
    shelf_c = min(shelf["centers"], key=lambda c: abs(c[0] - box_pos[0]))
    front_y = shelf_c[1] - shelf["depth"] / 2.0
    target_tcp = np.array([box_pos[0], front_y - 0.15, box_pos[2] + 0.02])
    q_pre, perr, rerr = tg.plan_reach(fk, solve, target_tcp, R_des_tcp, np.zeros(7), restarts=80)
    return q_pre, float(perr), float(rerr)


def main():
    t0 = time.time()
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    for sub in ("images", "labels", "previews", "annotations", "gt_seg", "depth", "masks"):
        os.makedirs(os.path.join(OUT_DIR, sub), exist_ok=True)
    meta = json.load(open(os.path.join(PROJ, "scene_meta.json"), encoding="utf-8"))
    med_sizes = {m["name"]: m["size"] for m in meta["medicines"]}
    geom_meshes, mesh_lib = vdf.load_gripper_mesh_library(XML)
    q_pre, ik_perr, ik_rerr = plan_pregrasp_pose(meta)

    summary = {"ok": False, "class_names": vdf.CLASS_NAMES, "ik": {"pos_err_m": round(ik_perr, 4), "rot_err_rad": round(ik_rerr, 4),
                                                                   "q": [round(float(x), 3) for x in q_pre]}, "samples": []}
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
        cam_index = {c.name: c.index for c in model.cameras}
        cam_obj = {c.name: c for c in model.cameras}
        step_count = [0]

        def advance(n):
            for _ in range(n):
                step(model, data)
            step_count[0] += n

        def set_arm(q):
            for n, v in zip(ARM_JOINTS, q):
                model.get_actuator(n).set_ctrl(data, float(v))

        def cur_q():
            return np.array([float(model.get_joint(n).get_dof_pos(data)[0]) for n in ARM_JOINTS])

        def save_sample(tag, cam_name, action, with_depth=False):
            ts = step_count[0] * DT
            rgb_raw = mc.capture(render, data, cam_index[cam_name])
            rgb = np.ascontiguousarray(rgb_raw[..., :3])
            if float(rgb.std()) < 5.0:
                for _ in range(3):
                    render.sync(data, wait=True)
                rgb_raw = mc.capture(render, data, cam_index[cam_name])
                rgb = np.ascontiguousarray(rgb_raw[..., :3])
            seg_raw = mc.capture(render, data, cam_index[cam_name + "_gt_seg"])
            seg = seg_raw[..., 0] if seg_raw.ndim == 3 else seg_raw
            instances, aliased_px = vdf.annotate_frame(model, data, seg, cam_name, mc.W, mc.H, med_sizes,
                                                       geom_meshes, mesh_lib, mc.parse_instances)
            pose = np.asarray(model.get_camera_poses(data), dtype=float)[cam_index[cam_name]]
            intr = {"fx": round((mc.H / 2.0) / math.tan(math.radians(float(cam_obj[cam_name].fovy)) / 2.0), 4),
                    "fy": round((mc.H / 2.0) / math.tan(math.radians(float(cam_obj[cam_name].fovy)) / 2.0), 4),
                    "cx": mc.W / 2.0, "cy": mc.H / 2.0, "fovy_deg": float(cam_obj[cam_name].fovy),
                    "width": mc.W, "height": mc.H}
            Image.fromarray(rgb).save(os.path.join(OUT_DIR, "images", tag + ".png"))
            Image.fromarray(seg.astype(np.uint8)).save(os.path.join(OUT_DIR, "gt_seg", tag + "_ids.png"))
            nlab = vdf.write_yolo_label(instances, mc.W, mc.H, os.path.join(OUT_DIR, "labels", tag + ".txt"))
            # precise per-instance masks for medicine bottle/box/cabinet (from GT id mask)
            mdir = os.path.join(OUT_DIR, "masks", tag)
            os.makedirs(mdir, exist_ok=True)
            mask_count = 0
            for it in instances:
                if "geom_id" not in it:
                    continue
                mask = (seg == (it["geom_id"] + 1))
                if mask.any():
                    Image.fromarray((mask.astype(np.uint8) * 255)).save(os.path.join(mdir, it["instance_id"] + ".png"))
                    mask_count += 1
            overlay = vdf.draw_overlay(rgb, instances, seg=seg)
            overlay.save(os.path.join(OUT_DIR, "previews", tag + "_overlay.jpg"), quality=92)
            side = Image.new("RGB", (mc.W * 2, mc.H))
            side.paste(Image.fromarray(rgb), (0, 0))
            side.paste(overlay, (mc.W, 0))
            side.save(os.path.join(OUT_DIR, "previews", tag + "_side_by_side.jpg"), quality=90)
            depth_info = None
            if with_depth:
                sens = cam_name + "_depth"
                raw = np.asarray(model.get_sensor_value(sens, data), dtype=np.float32).reshape(48, 64, 4)
                depth = raw[..., 0].copy()
                np.save(os.path.join(OUT_DIR, "depth", tag + ".npy"), depth)
                v = depth >= 0
                depth_info = {"sensor": sens, "path": "depth/%s.npy" % tag, "valid_pixels": int(v.sum()),
                              "min_m": round(float(depth[v].min()), 4) if v.any() else None,
                              "max_m": round(float(depth[v].max()), 4) if v.any() else None}
            ann = {
                "sample": tag, "image": "images/%s.png" % tag, "label": "labels/%s.txt" % tag,
                "timestamp_s": round(ts, 4), "step_count": int(step_count[0]),
                "capture_action": action, "camera": cam_name, "annotation_source": "simulation_ground_truth",
                "camera_pose_world": {"position": pose[:3].round(6).tolist(), "quaternion_xyzw": pose[3:7].round(6).tolist(),
                                      "frame": "mujoco_camera_x_right_y_up_z_backward"},
                "camera_intrinsics": intr,
                "class_map": {str(i): n for i, n in enumerate(vdf.CLASS_NAMES)},
                "instances": instances,
            }
            json.dump(ann, open(os.path.join(OUT_DIR, "annotations", tag + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            counts = {vdf.CLASS_NAMES[i]: sum(1 for it in instances if it["class_id"] == i) for i in range(4)}
            rec = {"sample": tag, "camera": cam_name, "action": action, "label_lines": nlab, "mask_files": mask_count, "class_counts": counts,
                   "masks_dir": "masks/%s" % tag,
                   "instances": [{"instance_id": it["instance_id"], "class_id": it["class_id"], "bbox_xyxy": it["bbox_xyxy"],
                                  "bbox_source": it.get("bbox_source", "segmentation_id_gt")} for it in instances],
                   "aliased_px_255": int(aliased_px), "rgb_mean": round(float(rgb.mean()), 2), "rgb_std": round(float(rgb.std()), 2),
                   "depth": depth_info}
            summary["samples"].append(rec)
            return rec

        with RenderApp(headless=True) as render:
            render.launch(model)
            advance(300)
            for _ in range(4):
                render.sync(data, wait=True)
            # 1) head camera at rest
            save_sample("0001_head_rest", "head_camera", "observe_rest")

            # 2) real right-arm action to pre-grasp observation pose
            q_from = cur_q()
            for i in range(1000):
                set_arm(q_from + (q_pre - q_from) * smooth((i + 1) / 600.0))
                advance(1)
            set_arm(q_pre)
            advance(300)
            for _ in range(4):
                render.sync(data, wait=True)
            # 2a) head camera sees multi-object scene with arm raised
            save_sample("0002_head_arm_raised", "head_camera", "right_arm_extend_to_shelf_observe")
            # 2b) right wrist camera close-up at the same state
            save_sample("0003_wrist_right_arm_raised", "right_wrist_camera", "right_arm_extend_to_shelf_observe", with_depth=True)

        # ---- validation ----
        total = {i: sum(s["class_counts"][vdf.CLASS_NAMES[i]] for s in summary["samples"]) for i in range(4)}
        summary["total_class_counts"] = {vdf.CLASS_NAMES[i]: total[i] for i in range(4)}
        summary["checks"] = {
            "all_four_classes_present": all(total[i] > 0 for i in range(4)),
            "every_sample_has_objects": all(s["label_lines"] > 0 for s in summary["samples"]),
            "multi_object_same_frame": any(s["label_lines"] >= 2 for s in summary["samples"]),
            "multi_class_same_frame": any(sum(1 for c in s["class_counts"].values() if c > 0) >= 2 for s in summary["samples"]),
            "gripper_merged_single_class": all(it["class_id"] == 3 for s in summary["samples"] for it in s["instances"] if "gripper" in it["instance_id"]),
        }
        summary["ok"] = bool(all(summary["checks"].values()))
    finally:
        try:
            os.remove(TMP_XML)
        except OSError:
            pass

    with open(os.path.join(OUT_DIR, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(vdf.CLASS_NAMES) + "\n")
    with open(os.path.join(OUT_DIR, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("path: .\ntrain: images\nval: images\nnames:\n")
        for i, n in enumerate(vdf.CLASS_NAMES):
            f.write("  %d: %s\n" % (i, n))
    summary["elapsed_s"] = round(time.time() - t0, 2)
    json.dump(summary, open(SUMMARY, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"ok": summary["ok"], "checks": summary["checks"], "total_class_counts": summary["total_class_counts"],
                      "samples": [{k: s[k] for k in ("sample", "label_lines", "class_counts", "instances")} for s in summary["samples"]],
                      "elapsed_s": summary["elapsed_s"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
