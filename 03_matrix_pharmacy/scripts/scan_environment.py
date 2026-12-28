# -*- coding: utf-8 -*-
"""Drive Galbot G1 around the pharmacy and build a 2D occupancy map from the Mid-360 lidar.

Run with the MotrixSim venv:
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts\\scan_environment.py
Outputs: logs/scan_map/{occupancy.png,map_preview.png,map.npz,summary.json,semantic_map.json}
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robot_env import PharmacyRobotSim, wrap_angle, quat_xyzw_to_mat

PROJ = Path(__file__).resolve().parents[1]
OUT_DIR = PROJ / "logs" / "scan_map"

MAP_X_MIN, MAP_X_MAX = -4.6, 4.6
MAP_Y_MIN, MAP_Y_MAX = -3.1, 3.1
RES = 0.05
W = int(round((MAP_X_MAX - MAP_X_MIN) / RES))
H = int(round((MAP_Y_MAX - MAP_Y_MIN) / RES))

WAYPOINTS = [
    (0.90, 0.80),
    (-1.50, 0.80),
    (-2.10, 0.00),
    (0.00, -0.20),
    (0.00, -1.80),
    (2.80, -1.80),
    (3.50, -0.60),
    (3.50, 0.80),
    (1.90, 0.80),
    (0.90, 1.78),
]


def world_to_cell(x, y):
    c = np.floor((np.asarray(x) - MAP_X_MIN) / RES).astype(int)
    r = np.floor((np.asarray(y) - MAP_Y_MIN) / RES).astype(int)
    return r, c


def update_map(sim: PharmacyRobotSim, occ_hit: np.ndarray, free_cnt: np.ndarray, origin: np.ndarray, step_idx: int):
    raw = sim.lidar_raw()
    dist = raw[..., 0]
    pts = raw[..., 1:4]
    valid = (dist > 0) & (pts[..., 2] > 0.12) & (pts[..., 2] < 2.2)
    valid &= (pts[..., 0] > MAP_X_MIN) & (pts[..., 0] < MAP_X_MAX)
    valid &= (pts[..., 1] > MAP_Y_MIN) & (pts[..., 1] < MAP_Y_MAX)
    hit_pts = pts[valid]
    if len(hit_pts) == 0:
        return 0
    # mark occupied cells (cap contribution per cell per scan to avoid over-weighting)
    r, c = world_to_cell(hit_pts[:, 0], hit_pts[:, 1])
    mask = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    cell_ids = np.unique(r[mask] * W + c[mask])
    rr, cc = cell_ids // W, cell_ids % W
    np.add.at(occ_hit, (rr, cc), 1)

    # free-space rays: pick one representative hit per 2nd azimuth near mid height
    n_rays = 0
    for az in range(0, 360, 2):
        m = valid[az]
        if not m.any():
            continue
        cand = np.where(m)[0]
        p = pts[az][cand]
        best = cand[np.argmin(np.abs(p[:, 2] - 0.6))]
        ex, ey = float(pts[az][best][0]), float(pts[az][best][1])
        dx, dy = ex - origin[0], ey - origin[1]
        L = math.hypot(dx, dy)
        if L < RES:
            continue
        n_step = max(1, int((L - RES) / 0.06))
        ts = np.linspace(0.03, max(0.031, L - 0.04), n_step)
        xs = origin[0] + (ts / L) * dx
        ys = origin[1] + (ts / L) * dy
        cr, cc = world_to_cell(xs, ys)
        ok = (cr >= 0) & (cr < H) & (cc >= 0) & (cc < W)
        if ok.any():
            np.add.at(free_cnt, (cr[ok], cc[ok]), 1)
            n_rays += 1
    return n_rays


def drive_to(sim: PharmacyRobotSim, target, yaw_hold: float, timeout: float = 14.0,
             speed: float = 0.45, ctrl_steps: int = 20):
    sim_time = 0.0
    min_ultra = 9.0
    while sim_time < timeout:
        x, y, yaw = sim.base_xy_yaw()
        dx, dy = target[0] - x, target[1] - y
        dist = math.hypot(dx, dy)
        if dist < 0.16:
            break
        vmag = min(speed, max(0.10, 1.1 * dist))
        wx, wy = dx / dist * vmag, dy / dist * vmag
        c, s = math.cos(yaw), math.sin(yaw)
        vx_b = c * wx + s * wy
        vy_b = -s * wx + c * wy
        wz = float(np.clip(1.5 * wrap_angle(yaw_hold - yaw), -0.5, 0.5))
        cur = sim.base_twist_body()
        err = np.array([vx_b, vy_b, wz]) - cur
        cmd = np.array([vx_b, vy_b, wz]) + 0.5 * err
        sim.set_base_twist(float(cmd[0]), float(cmd[1]), float(cmd[2]))
        for _ in range(ctrl_steps):
            sim.step(1)
        sim_time += ctrl_steps * 0.002
        u = sim.ultrasonic_array()
        min_ultra = min(min_ultra, float(u.min()))
    sim.stop_base()
    x, y, yaw = sim.base_xy_yaw()
    return math.hypot(target[0] - x, target[1] - y), sim_time, min_ultra


def save_outputs(occ_hit, free_cnt, trajectory, waypoints, meta, out_dir: Path | None = None):
    out_dir = Path(out_dir) if out_dir is not None else OUT_DIR
    logodds = occ_hit * 0.8 - free_cnt * 0.35
    occupied = (occ_hit >= 2) & (logodds > 0.25)
    free_cells = (~occupied) & (free_cnt >= 1) & (logodds < -0.25)
    unknown = ~(occupied | free_cells)

    # --- save numeric map ---
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "map.npz",
        occ_hit=occ_hit.astype(np.int16), free_cnt=free_cnt.astype(np.int16),
        occupied=occupied, free_cells=free_cells, unknown=unknown,
        trajectory=np.asarray(trajectory, dtype=np.float32),
        resolution=RES, origin_xy=np.array([MAP_X_MIN, MAP_Y_MIN], dtype=np.float32),
    )

    # --- grayscale occupancy image ---
    img_arr = np.full((H, W), 128, dtype=np.uint8)
    img_arr[free_cells] = 245
    img_arr[occupied] = 25
    img_arr_flip = np.flipud(img_arr)
    Image.fromarray(img_arr_flip).resize((W * 4, H * 4), Image.NEAREST).save(out_dir / "occupancy.png")

    # --- color preview with trajectory and shelves ---
    scale = 4
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[unknown] = (115, 115, 120)
    rgb[free_cells] = (245, 245, 245)
    rgb[occupied] = (30, 30, 35)
    rgb = np.flipud(rgb)
    im = Image.fromarray(rgb).resize((W * scale, H * scale), Image.NEAREST)
    dr = ImageDraw.Draw(im)

    def to_px(x, y):
        return ((x - MAP_X_MIN) / RES * scale, (MAP_Y_MAX - y) / RES * scale)

    # shelves from scene_meta
    scene_meta_path = PROJ / "scene_meta.json"
    shelves = []
    if scene_meta_path.is_file():
        sm = json.loads(scene_meta_path.read_text(encoding="utf-8"))
        sh = sm.get("shelf", {})
        centers = sh.get("centers", [])
        names = sh.get("names", [])
        wd, dp = float(sh.get("width", 1.6)), float(sh.get("depth", 0.5))
        for i, cxy in enumerate(centers):
            cx, cy = float(cxy[0]), float(cxy[1])
            x1, y1 = to_px(cx - wd / 2, cy + dp / 2)
            x2, y2 = to_px(cx + wd / 2, cy - dp / 2)
            dr.rectangle([x1, y1, x2, y2], outline=(230, 120, 20), width=3)
            label = names[i] if i < len(names) else f"shelf_{i+1}"
            dr.text((x1 + 4, y1 + 4), label, fill=(230, 120, 20))
            shelves.append({
                "name": label, "center_xy": [cx, cy], "size_xy": [wd, dp],
                "approach_pose": {"x": cx, "y": round(cy - dp / 2 - 0.45, 3), "yaw": round(math.pi / 2, 4)},
            })

    # trajectory
    if len(trajectory) > 1:
        pts = [to_px(p[0], p[1]) for p in trajectory]
        dr.line(pts, fill=(30, 110, 220), width=3)
    for i, (wx, wy) in enumerate(waypoints):
        px, py = to_px(wx, wy)
        dr.ellipse([px - 5, py - 5, px + 5, py + 5], outline=(0, 160, 80), width=2)
        dr.text((px + 7, py - 7), f"W{i+1}", fill=(0, 130, 65))
    if trajectory:
        sx, sy = to_px(trajectory[0][0], trajectory[0][1])
        dr.ellipse([sx - 7, sy - 7, sx + 7, sy + 7], fill=(0, 190, 90))
    # scale bar 1 m
    bx, by = to_px(MAP_X_MIN + 0.2, MAP_Y_MIN + 0.2)
    bx2, _ = to_px(MAP_X_MIN + 1.2, MAP_Y_MIN + 0.2)
    dr.line([bx, by, bx2, by], fill=(20, 20, 20), width=2)
    dr.text((bx, by - 16), "1 m", fill=(20, 20, 20))
    im.save(out_dir / "map_preview.png")

    summary = {
        **meta,
        "grid": {"width": W, "height": H, "resolution_m": RES, "origin_xy": [MAP_X_MIN, MAP_Y_MIN]},
        "cells": {
            "total": int(W * H), "free": int(free_cells.sum()),
            "occupied": int(occupied.sum()), "unknown": int(unknown.sum()),
            "known_pct": round(float((~unknown).mean() * 100), 2),
        },
        "trajectory_xy": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in trajectory[:: max(1, len(trajectory) // 80)]],
        "outputs": ["occupancy.png", "map_preview.png", "map.npz", "semantic_map.json"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    semantic = {
        "note": "Geometry map is built from lidar + robot pose; shelf layout is from scene_meta. Medicine/SKU labels are added later by perception.",
        "shelves": shelves,
        "approach_radius_m": 0.45,
    }
    (out_dir / "semantic_map.json").write_text(json.dumps(semantic, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    t0 = time.time()
    sim = PharmacyRobotSim()
    occ_hit = np.zeros((H, W), dtype=np.int32)
    free_cnt = np.zeros((H, W), dtype=np.int32)
    trajectory = []
    start_x, start_y, start_yaw = sim.base_xy_yaw()
    waypoints = [(start_x, start_y)] + WAYPOINTS
    yaw_hold = start_yaw
    scans = 0
    rays = 0
    sim_time = 0.0
    ctrl_idx = 0
    min_ultra_all = 9.0

    def record_scan():
        nonlocal scans, rays
        origin = sim.lidar_origin_world()
        rays += update_map(sim, occ_hit, free_cnt, origin, ctrl_idx)
        scans += 1

    trajectory.append((start_x, start_y, start_yaw))
    record_scan()
    for i, wp in enumerate(WAYPOINTS):
        # drive with periodic map update
        local_t = 0.0
        min_u = 9.0
        stuck_t = 0.0
        last_dist = math.hypot(wp[0] - start_x, wp[1] - start_y)
        bailed = False
        while True:
            x, y, yaw = sim.base_xy_yaw()
            dx, dy = wp[0] - x, wp[1] - y
            dist = math.hypot(dx, dy)
            if dist < 0.16 or local_t > 14.0:
                break
            if last_dist - dist < 0.01:
                stuck_t += 0.04
            else:
                stuck_t = 0.0
            last_dist = dist
            if stuck_t > 2.0:
                bailed = True
                break
            vmag = min(0.45, max(0.10, 1.1 * dist))
            wx_, wy_ = dx / dist * vmag, dy / dist * vmag
            c, s = math.cos(yaw), math.sin(yaw)
            vx_b = c * wx_ + s * wy_
            vy_b = -s * wx_ + c * wy_
            wz = float(np.clip(1.5 * wrap_angle(yaw_hold - yaw), -0.5, 0.5))
            cur = sim.base_twist_body()
            err = np.array([vx_b, vy_b, wz]) - cur
            cmd = np.array([vx_b, vy_b, wz]) + 0.5 * err
            sim.set_base_twist(float(cmd[0]), float(cmd[1]), float(cmd[2]))
            for _ in range(20):
                sim.step(1)
            sim_time += 0.04
            local_t += 0.04
            ctrl_idx += 1
            u = sim.ultrasonic_array()
            min_u = min(min_u, float(u.min()))
            min_ultra_all = min(min_ultra_all, float(u.min()))
            if ctrl_idx % 3 == 0:
                x2, y2, yaw2 = sim.base_xy_yaw()
                trajectory.append((x2, y2, yaw2))
                record_scan()
            if float(u.min()) < 0.12:
                bailed = True
                break
        if bailed:
            # brief reverse away from obstacle, then skip to next waypoint
            sim.set_base_twist(-0.16, 0.0, 0.0)
            for _ in range(20):
                sim.step(1)
            sim_time += 0.04
            ctrl_idx += 1
        # restore heading if disturbed
        for _ in range(80):
            x, y, yaw = sim.base_xy_yaw()
            de = wrap_angle(yaw_hold - yaw)
            if abs(de) < 0.12:
                break
            sim.set_base_twist(0.0, 0.0, float(np.clip(1.8 * de, -0.6, 0.6)))
            for _ in range(20):
                sim.step(1)
            sim_time += 0.04
            ctrl_idx += 1
        sim.stop_base()
        x, y, yaw = sim.base_xy_yaw()
        trajectory.append((x, y, yaw))
        record_scan()
        print(f"[scan] WP{i+1} ({wp[0]:.2f},{wp[1]:.2f}) -> pose=({x:.2f},{y:.2f}) yaw={math.degrees(yaw):.0f} dist_left={math.hypot(wp[0]-x, wp[1]-y):.2f}m t={local_t:.1f}s min_ultra={min_u:.2f}m bailed={bailed}", flush=True)

    meta = {
        "waypoints": waypoints,
        "scans": scans,
        "free_rays": rays,
        "sim_time_s": round(sim_time, 2),
        "elapsed_s": round(time.time() - t0, 2),
        "min_ultrasonic_m": round(min_ultra_all, 3),
        "final_pose": [round(float(v), 3) for v in sim.base_xy_yaw()],
    }
    summary = save_outputs(occ_hit, free_cnt, trajectory, waypoints, meta)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
