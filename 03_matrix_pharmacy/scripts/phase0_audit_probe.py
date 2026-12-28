# -*- coding: utf-8 -*-
"""Phase 0 technical audit probe for the Vision Dataset Factory platform.

Only reads/controls the existing pharmacy_with_g1.xml scene through the real
MotrixSim 1.0.0 Python API.  Writes logs/phase0_audit.json.

Run (MotrixSim venv):
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts\\phase0_audit_probe.py
"""
import importlib.metadata
import json
import math
import os
import time

import numpy as np
import motrixsim as mx

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML = os.path.join(PROJ, "mjcf", "pharmacy_with_g1.xml")
OUT = os.path.join(PROJ, "logs", "phase0_audit.json")
DT = 0.002


def qmat_xyzw(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def yaw_of(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def ang_diff(a, b):
    return (a - b + math.pi) % (2 * math.pi) - math.pi


def run(model, data, n):
    for _ in range(n):
        mx.step(model, data)


def base_pose(model, data):
    fb = model.get_body("base_link").floatingbase
    return np.asarray(fb.get_translation(data), dtype=float), np.asarray(fb.get_rotation(data), dtype=float)


def set_wheels(model, data, vals):
    for i, v in enumerate(vals, start=1):
        model.get_actuator("wheel%d_joint" % i).set_ctrl(data, float(v))


def main():
    t0 = time.time()
    rep = {"audit_time": time.strftime("%Y-%m-%d %H:%M:%S"), "xml": XML}
    try:
        rep["motrixsim_version"] = importlib.metadata.version("motrixsim")
    except Exception:
        rep["motrixsim_version"] = "unknown"
    rep["python"] = os.sys.version.split()[0]

    model = mx.load_model(XML)
    names_geom = list(model.geom_names)
    rep["model"] = {
        "num_bodies": int(model.num_bodies),
        "num_links": int(model.num_links),
        "num_joints": int(model.num_joints),
        "num_actuators": int(model.num_actuators),
        "num_sensors": int(model.num_sensors),
        "num_geoms": int(model.num_geoms),
        "timestep_s": float(model.options.timestep),
        "cameras": [c.name for c in model.cameras],
        "sensors": [s.name for s in model.sensors],
        "actuators": list(model.actuator_names),
    }

    # ---- geom index / segmentation-id budget -------------------------------------------
    med_idx = [i for i, n in enumerate(names_geom) if n.startswith("medicine_")]
    env_idx = [i for i, n in enumerate(names_geom) if i < 63]
    rep["segmentation_id_budget"] = {
        "geom_count": len(names_geom),
        "render_id_range_medicine_geoms": [min(med_idx) + 1, max(med_idx) + 1],
        "render_id_range_env_geoms": [0, max(env_idx) + 1],
        "geoms_with_id_overflow_clamped_to_255": int(sum(1 for i in range(len(names_geom)) if i >= 254)),
        "note": "R8Unorm id image: render_id = geom_id + 1, 0 = background, ids >= 255 clamp to 255 (verified synthetically)",
    }

    # ---- camera intrinsics / extrinsics ----------------------------------------------
    data = mx.SceneData(model)
    run(model, data, 100)
    mx.forward_kinematic(model, data)
    poses = np.asarray(model.get_camera_poses(data), dtype=float)
    cam_cfg = {}
    W, H = 640, 480
    for i, c in enumerate(model.cameras):
        fovy = float(c.fovy)
        fy = (H / 2.0) / math.tan(math.radians(fovy) / 2.0)
        R = qmat_xyzw(poses[i][3:7])
        fwd = R @ np.array([0.0, 0.0, -1.0])
        right = R @ np.array([1.0, 0.0, 0.0])
        up = R @ np.array([0.0, 1.0, 0.0])
        cam_cfg[c.name] = {
            "index": int(c.index),
            "parent_link": getattr(c.link, "name", None),
            "fovy_deg": fovy,
            "intrinsics_640x480": {"fx": fy, "fy": fy, "cx": W / 2.0, "cy": H / 2.0},
            "pose_pos": poses[i][:3].tolist(),
            "pose_quat_xyzw": poses[i][3:7].tolist(),
            "mujoco_cam_forward": fwd.tolist(),
            "mujoco_cam_right": right.tolist(),
            "mujoco_cam_up": up.tolist(),
        }
    # wrist cameras vs TCP
    for side, nm in (("left", "left_wrist_camera"), ("right", "right_wrist_camera")):
        i = [c.name for c in model.cameras].index(nm)
        R = qmat_xyzw(poses[i][3:7])
        fwd = R @ np.array([0.0, 0.0, -1.0])
        tcp = np.asarray(model.get_link("%s_gripper_tcp_link" % side).get_position(data), dtype=float)
        v = tcp - poses[i][:3]
        v /= np.linalg.norm(v)
        cam_cfg[nm]["angle_to_tcp_deg"] = math.degrees(math.acos(float(np.clip(fwd @ v, -1.0, 1.0))))
        cam_cfg[nm]["dist_to_tcp_m"] = float(np.linalg.norm(tcp - poses[i][:3]))
    rep["cameras"] = cam_cfg

    # ---- raycast depth sensors: shape + alignment with RGB cameras -------------------
    depth_specs = [
        ("head_camera", "head_camera_depth", 0),
        ("left_wrist_camera", "left_wrist_camera_depth", 1),
        ("right_wrist_camera", "right_wrist_camera_depth", 2),
    ]
    depth_rep = {}
    for cam_name, sens_name, ci in depth_specs:
        raw = np.asarray(model.get_sensor_value(sens_name, data), dtype=float).reshape(48, 64, 4)
        dep, pts = raw[..., 0], raw[..., 1:4]
        valid = dep >= 0
        item = {
            "raw_shape": [48, 64, 4],
            "layout": "[depth_m, point_world_x, point_world_y, point_world_z] row-major v*width+u",
            "valid_pixels": int(valid.sum()),
            "depth_min_m": float(dep[valid].min()) if valid.any() else None,
            "depth_max_m": float(dep[valid].max()) if valid.any() else None,
            "sensor_intrinsics": {"fx": 50, "fy": 50, "cx": 32, "cy": 24, "width": 64, "height": 48},
        }
        if valid.any():
            R = qmat_xyzw(poses[ci][3:7])
            pos = poses[ci][:3]
            fovy = float(model.cameras[ci].fovy)
            fx_rgb = (H / 2.0) / math.tan(math.radians(fovy) / 2.0)
            vv, uu = np.where(valid)
            pc = (pts[valid] - pos) @ R
            z = -pc[:, 2]
            ok = z > 0.02
            u_pred = W / 2.0 + fx_rgb * pc[ok, 0] / z[ok]
            v_pred = H / 2.0 - fx_rgb * pc[ok, 1] / z[ok]
            u_form = W / 2.0 + fx_rgb * ((uu[ok] + 0.5 - 32.0) / 50.0)
            v_form = H / 2.0 + fx_rgb * ((vv[ok] + 0.5 - 24.0) / 50.0)
            err = np.hypot(u_pred - u_form, v_pred - v_form)
            item["alignment_vs_rgb_mean_err_px"] = round(float(err.mean()), 4)
            item["alignment_vs_rgb_p95_err_px"] = round(float(np.percentile(err, 95)), 4)
        depth_rep[sens_name] = item
    rep["depth_sensors"] = depth_rep

    # ---- other sensors at rest -------------------------------------------------------
    rep["sensors_at_rest"] = {
        "imu_accel": np.round(np.asarray(model.get_sensor_value("imu_accel", data), dtype=float), 3).tolist(),
        "imu_gyro": np.round(np.asarray(model.get_sensor_value("imu_gyro", data), dtype=float), 3).tolist(),
        "mid360_lidar_hits": int((np.asarray(model.get_sensor_value("mid360_lidar", data), dtype=float).reshape(360, 32, 4)[..., 0] >= 0).sum()),
        "jointvel_max_abs": round(float(max(abs(float(np.asarray(model.get_sensor_value(s.name, data)).reshape(-1)[0])) for s in model.sensors if s.name.startswith("vel_"))), 5),
    }

    # ---- robot control APIs -----------------------------------------------------------
    ctrl_rep = {"actuators": {}}
    for an in ("head_joint1", "right_arm_joint1", "left_arm_joint1", "right_gripper_joint", "left_gripper_joint", "wheel1_joint"):
        a = model.get_actuator(an)
        ctrl_rep["actuators"][an] = {
            "type": str(a.typ), "ctrl_range": [float(x) for x in a.ctrl_range],
            "force_range": [float(x) for x in a.force_range],
        }

    # chassis kinematics trials (fresh data per trial)
    trials = [
        ("forward_left-5_right+5", [-5, -5, 5, 5], 500),
        ("backward_left+5_right-5", [5, 5, -5, -5], 500),
        ("rotate_all+5", [5, 5, 5, 5], 250),
        ("rotate_all-5", [-5, -5, -5, -5], 250),
        ("lateral_try_5,-5,5,-5", [5, -5, 5, -5], 250),
    ]
    ch = []
    for tag, vals, steps in trials:
        d = mx.SceneData(model)
        run(model, d, 150)
        p0, q0 = base_pose(model, d)
        set_wheels(model, d, vals)
        run(model, d, steps)
        p1, q1 = base_pose(model, d)
        dp = p1[:2] - p0[:2]
        y0 = yaw_of(q0)
        c, s = math.cos(-y0), math.sin(-y0)
        local = [c * dp[0] - s * dp[1], s * dp[0] + c * dp[1]]
        ch.append({
            "trial": tag, "ctrl": vals, "duration_s": steps * DT,
            "local_disp_xy_m": [round(float(local[0]), 3), round(float(local[1]), 3)],
            "speed_mps": round(float(np.linalg.norm(dp) / (steps * DT)), 3),
            "dyaw_deg": round(math.degrees(ang_diff(yaw_of(q1), y0)), 1),
            "base_z_m": round(float(p1[2]), 4),
        })
    ctrl_rep["chassis_trials_robot_facing_world_+y"] = ch
    rep["control"] = ctrl_rep

    # arm + head + gripper response
    d = mx.SceneData(model)
    run(model, d, 150)
    arm = "right_arm_joint1"
    model.get_actuator(arm).set_ctrl(d, 0.4)
    run(model, d, 500)
    arm_q = float(model.get_joint(arm).get_dof_pos(d)[0])
    h0 = np.asarray(model.get_camera_poses(d)[0], dtype=float)
    model.get_actuator("head_joint1").set_ctrl(d, 0.4)
    run(model, d, 500)
    h1 = np.asarray(model.get_camera_poses(d)[0], dtype=float)
    grip_rep = {}
    for side in ("left", "right"):
        dd = mx.SceneData(model)
        run(model, dd, 150)
        g = "%s_gripper_joint" % side
        a = model.get_actuator(g)
        seq = []
        for val in (0.0, 0.85, 1.703):
            a.set_ctrl(dd, val)
            run(model, dd, 500)
            p1 = np.asarray(model.get_link("%s_gripper_r_finger_link" % side).get_position(dd), dtype=float)
            p2 = np.asarray(model.get_link("%s_gripper_l_finger_link" % side).get_position(dd), dtype=float)
            t1 = np.asarray(model.get_site("%s_gripper_r_touch_site" % side).get_position(dd), dtype=float)
            t2 = np.asarray(model.get_site("%s_gripper_l_touch_site" % side).get_position(dd), dtype=float)
            seq.append({"ctrl": val, "joint_pos": round(float(model.get_joint(g).get_dof_pos(dd)[0]), 4),
                        "finger_link_gap_m": round(float(np.linalg.norm(p1 - p2)), 4),
                        "fingertip_site_gap_m": round(float(np.linalg.norm(t1 - t2)), 4)})
        grip_rep[side] = seq
    rep["control"]["arm_tracking"] = {"joint": arm, "ctrl": 0.4, "actual_pos_1s": round(arm_q, 4)}
    rep["control"]["head_camera_after_head_joint1_0.4"] = {
        "cam_pos_before": h0[:3].round(4).tolist(), "cam_pos_after": h1[:3].round(4).tolist(),
        "cam_quat_after_xyzw": h1[3:7].round(4).tolist(),
    }
    rep["control"]["gripper_sweep"] = grip_rep

    # reset semantics
    dd = mx.SceneData(model)
    run(model, dd, 100)
    model.get_actuator("right_arm_joint1").set_ctrl(dd, 0.5)
    run(model, dd, 200)
    before = {"ctrl": float(model.get_actuator("right_arm_joint1").get_ctrl(dd)), "q": float(model.get_joint("right_arm_joint1").get_dof_pos(dd)[0])}
    dd.reset(model)
    after = {"ctrl": float(model.get_actuator("right_arm_joint1").get_ctrl(dd)), "q": float(model.get_joint("right_arm_joint1").get_dof_pos(dd)[0])}
    rep["control"]["reset_semantics"] = {"before": before, "after": after}

    # 8-bit segmentation id clamping is verified separately by scripts/phase0_seg_id_check.py
    # (logs/phase0_seg_id_check.json): ids >= 255 clamp to 255.

    rep["elapsed_s"] = round(time.time() - t0, 2)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print("phase0 audit done in %.1fs -> %s" % (rep["elapsed_s"], OUT))
    print(json.dumps({
        "motrixsim": rep["motrixsim_version"],
        "cameras": list(cam_cfg),
        "depth_alignment": {k: (v.get("alignment_vs_rgb_mean_err_px"), v.get("alignment_vs_rgb_p95_err_px")) for k, v in depth_rep.items()},
        "chassis": ch,
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
