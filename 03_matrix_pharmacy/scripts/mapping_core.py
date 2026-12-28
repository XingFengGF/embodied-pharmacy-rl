# -*- coding: utf-8 -*-
"""建图与定位核心：点云切片 -> 2D 扫描 -> 扫描匹配定位 -> 占用栅格地图。

纯 NumPy / SciPy 实现，不依赖 ROS；仿真与真机共用同一套代码。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

PROJ = Path(__file__).resolve().parents[1]

MAP_X_MIN, MAP_X_MAX = -4.6, 4.6
MAP_Y_MIN, MAP_Y_MAX = -3.1, 3.1
RES = 0.05
W = int(round((MAP_X_MAX - MAP_X_MIN) / RES))
H = int(round((MAP_Y_MAX - MAP_Y_MIN) / RES))

SCAN_BINS = 360
SCAN_MAX_RANGE = 7.5
SCAN_Z_MIN = 0.15      # 离地高度切片范围（米）
SCAN_Z_MAX = 1.8
SCAN_MIN_RANGE = 0.15
LIDAR_OFFSET_BODY = np.array([0.235, 0.0])   # 雷达在本体系下的 xy 偏移（与 MJCF lidar site 一致）


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def cloud_to_scan(cloud: np.ndarray, z_min: float = SCAN_Z_MIN, z_max: float = SCAN_Z_MAX,
                  n_bins: int = SCAN_BINS, max_range: float = SCAN_MAX_RANGE):
    """本体系点云 -> 360 束 2D 扫描（每方位取最小水平距离）。

    返回 (ranges, angles, valid_pts)：
    - ranges: (n_bins,) 各方位距离，无命中为 max_range；
    - angles: (n_bins,) 各方位角（本体系，-pi..pi）；
    - valid_pts: (M, 2) 有效扫描点的本体系 xy 坐标（位于方位格中心）。
    """
    angles = -math.pi + (np.arange(n_bins) + 0.5) * (2.0 * math.pi / n_bins)
    ranges = np.full(n_bins, float(max_range), dtype=float)
    if cloud.size == 0:
        return ranges, angles, np.zeros((0, 2), dtype=float)
    z = cloud[:, 2]
    r = np.hypot(cloud[:, 0], cloud[:, 1])
    m = (z >= z_min) & (z <= z_max) & (r > SCAN_MIN_RANGE) & (r <= max_range)
    if not m.any():
        return ranges, angles, np.zeros((0, 2), dtype=float)
    xy = cloud[m, :2]
    rr = r[m]
    az = np.arctan2(xy[:, 1], xy[:, 0])
    bins = np.floor((az + math.pi) / (2.0 * math.pi) * n_bins).astype(int) % n_bins
    np.minimum.at(ranges, bins, rr)
    valid = ranges < max_range - 1e-6
    pts = np.stack([ranges[valid] * np.cos(angles[valid]),
                    ranges[valid] * np.sin(angles[valid])], axis=1)
    return ranges, angles, pts


class OccupancyGrid:
    """2D 对数几率占用栅格（命中/穿过计数），三态：occupied / free / unknown。"""

    def __init__(self, x_min: float = MAP_X_MIN, y_min: float = MAP_Y_MIN,
                 res: float = RES, w: int = W, h: int = H):
        self.x_min = float(x_min)
        self.y_min = float(y_min)
        self.res = float(res)
        self.w = int(w)
        self.h = int(h)
        self.occ_hit = np.zeros((self.h, self.w), dtype=np.int32)
        self.free_cnt = np.zeros((self.h, self.w), dtype=np.int32)
        self._occupied = np.zeros((self.h, self.w), dtype=bool)
        self._free = np.zeros((self.h, self.w), dtype=bool)

    def world_to_cell(self, x, y):
        c = np.floor((np.asarray(x) - self.x_min) / self.res).astype(int)
        r = np.floor((np.asarray(y) - self.y_min) / self.res).astype(int)
        return r, c

    def cell_to_world(self, r, c):
        return (self.x_min + (np.asarray(c) + 0.5) * self.res,
                self.y_min + (np.asarray(r) + 0.5) * self.res)

    def update(self, scan_pts_body: np.ndarray, pose) -> int:
        """用本体系扫描点 + 估计位姿更新栅格；返回本帧投射的自由射线数。"""
        if len(scan_pts_body) == 0:
            return 0
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -s], [s, c]])
        hits = scan_pts_body @ rot.T + np.array([x, y])
        r, col = self.world_to_cell(hits[:, 0], hits[:, 1])
        ok = (r >= 0) & (r < self.h) & (col >= 0) & (col < self.w)
        if not ok.any():
            return 0
        ids = np.unique(r[ok] * self.w + col[ok])
        rr, cc = ids // self.w, ids % self.w
        np.add.at(self.occ_hit, (rr, cc), 1)

        origin = np.array([x, y]) + rot @ LIDAR_OFFSET_BODY
        n_rays = 0
        for i in range(0, len(hits), 2):
            ex, ey = hits[i]
            dx, dy = ex - origin[0], ey - origin[1]
            L = math.hypot(dx, dy)
            if L < self.res:
                continue
            n_step = max(1, int((L - self.res) / 0.06))
            ts = np.linspace(0.03, max(0.031, L - 0.04), n_step)
            xs = origin[0] + (ts / L) * dx
            ys = origin[1] + (ts / L) * dy
            cr, cc = self.world_to_cell(xs, ys)
            good = (cr >= 0) & (cr < self.h) & (cc >= 0) & (cc < self.w)
            if good.any():
                np.add.at(self.free_cnt, (cr[good], cc[good]), 1)
                n_rays += 1
        self._refresh()
        return n_rays

    def _refresh(self):
        logodds = self.occ_hit * 0.8 - self.free_cnt * 0.35
        self._occupied = (self.occ_hit >= 2) & (logodds > 0.25)
        self._free = (~self._occupied) & (self.free_cnt >= 1) & (logodds < -0.25)

    def state(self):
        occupied = self._occupied.copy()
        free = self._free.copy()
        unknown = ~(occupied | free)
        return occupied, free, unknown

    @property
    def occupied_count(self) -> int:
        return int(self._occupied.sum())

    @property
    def known_pct(self) -> float:
        occupied, free, _ = self.state()
        return float((occupied | free).mean() * 100.0)


class LikelihoodField:
    """由当前占用栅格生成的似然场：每格到最近障碍的距离 -> 高斯似然。"""

    def __init__(self, grid: OccupancyGrid, sigma_m: float = 0.18, max_dist_m: float = 0.6):
        occupied = grid._occupied
        if occupied.any():
            dist_m = distance_transform_edt(~occupied) * grid.res
            like = np.exp(-0.5 * (dist_m / sigma_m) ** 2)
            like[dist_m > max_dist_m] = 0.0
            self.like = like
        else:
            self.like = np.zeros_like(occupied, dtype=float)
        self.grid = grid


class ScanMatcher:
    """基于似然场的相关性扫描匹配：在预测位姿附近做局部网格搜索。"""

    def __init__(self, search_xy: float = 0.12, step_xy: float = 0.03,
                 search_yaw: float = 0.06, step_yaw: float = 0.02,
                 min_points: int = 25, min_score: float = 0.30, max_points: int = 160):
        self._dx = np.arange(-search_xy, search_xy + 1e-9, step_xy)
        self._dy = np.arange(-search_xy, search_xy + 1e-9, step_xy)
        self._dyaw = np.arange(-search_yaw, search_yaw + 1e-9, step_yaw)
        dx, dy = np.meshgrid(self._dx, self._dy, indexing="ij")
        self._shifts = np.stack([dx.ravel(), dy.ravel()], axis=1)
        self.min_points = int(min_points)
        self.min_score = float(min_score)
        self.max_points = int(max_points)

    def match(self, pts_body: np.ndarray, pred_pose, like_field: LikelihoodField):
        """返回 (best_pose, score, accepted)。score 为平均似然（0..1）。"""
        if len(pts_body) < self.min_points:
            return tuple(pred_pose), 0.0, False
        pts = pts_body
        if len(pts) > self.max_points:
            idx = np.linspace(0, len(pts) - 1, self.max_points).astype(int)
            pts = pts[idx]
        x0, y0, yaw0 = float(pred_pose[0]), float(pred_pose[1]), float(pred_pose[2])
        g = like_field.grid
        like = like_field.like
        shifts = self._shifts
        best_score, best_pose = -1.0, (x0, y0, yaw0)
        for dyaw in self._dyaw:
            yaw = yaw0 + float(dyaw)
            c, s = math.cos(yaw), math.sin(yaw)
            wx = c * pts[:, 0] - s * pts[:, 1] + x0
            wy = s * pts[:, 0] + c * pts[:, 1] + y0
            xs = wx[None, :] + shifts[:, 0:1]
            ys = wy[None, :] + shifts[:, 1:2]
            cc = np.floor((xs - g.x_min) / g.res).astype(int)
            rr = np.floor((ys - g.y_min) / g.res).astype(int)
            inside = (rr >= 0) & (rr < g.h) & (cc >= 0) & (cc < g.w)
            rr_c = np.clip(rr, 0, g.h - 1)
            cc_c = np.clip(cc, 0, g.w - 1)
            scores = (like[rr_c, cc_c] * inside).mean(axis=1)
            k = int(np.argmax(scores))
            if float(scores[k]) > best_score:
                best_score = float(scores[k])
                best_pose = (x0 + float(shifts[k, 0]), y0 + float(shifts[k, 1]), yaw)
        return best_pose, best_score, bool(best_score >= self.min_score)


class PoseEstimator:
    """2D 位姿估计：里程计预测 + 扫描匹配校正；同时保留纯里程计轨迹用于对比。"""

    def __init__(self, x: float = 0.0, y: float = 0.0, yaw: float = 0.0):
        self.pose = np.array([x, y, yaw], dtype=float)
        self.odom_only = np.array([x, y, yaw], dtype=float)
        self.corrections = 0
        self.rejected = 0
        self.last_score = 0.0

    def predict(self, twist, dt: float) -> None:
        vx, vy, wz = float(twist[0]), float(twist[1]), float(twist[2])
        for p in (self.pose, self.odom_only):
            c, s = math.cos(p[2]), math.sin(p[2])
            p[0] += (c * vx - s * vy) * dt
            p[1] += (s * vx + c * vy) * dt
            p[2] = wrap_angle(p[2] + wz * dt)

    def correct(self, scan_pts: np.ndarray, matcher: ScanMatcher, like_field: LikelihoodField):
        pose, score, ok = matcher.match(scan_pts, self.pose, like_field)
        self.last_score = float(score)
        if ok:
            self.pose[:] = pose
            self.corrections += 1
        else:
            self.rejected += 1
        return score, ok


class SlamSession:
    """一步传感器更新：里程计预测 -> 扫描匹配校正 -> 占用栅格更新。

    仿真与真机共用：只依赖 RobotAPI（点云/里程计/超声/时间）。
    """

    def __init__(self, grid: OccupancyGrid | None = None, matcher: ScanMatcher | None = None,
                 min_match_cells: int = 40):
        self.grid = grid or OccupancyGrid()
        self.matcher = matcher or ScanMatcher()
        self.min_match_cells = int(min_match_cells)
        self.slam: PoseEstimator | None = None
        self.like: LikelihoodField | None = None
        self.scans = 0
        self.free_rays = 0

    def start(self, x: float, y: float, yaw: float) -> None:
        self.slam = PoseEstimator(x, y, yaw)

    def step(self, api, dt: float, do_map: bool = True):
        """返回 (scan_pts, matched)。"""
        twist = api.get_odom_twist()
        self.slam.predict(twist, dt)
        cloud = api.get_cloud()
        _, _, scan_pts = cloud_to_scan(cloud)
        matched = False
        if self.like is not None and len(scan_pts) >= self.matcher.min_points:
            _, matched = self.slam.correct(scan_pts, self.matcher, self.like)
        if do_map:
            self.free_rays += self.grid.update(scan_pts, self.slam.pose)
            self.scans += 1
            if self.grid.occupied_count >= self.min_match_cells:
                self.like = LikelihoodField(self.grid)
            else:
                self.like = None
        return scan_pts, matched


def save_map_outputs(grid: OccupancyGrid, trajectory, waypoints, meta: dict, out_dir: Path):
    """保存占用栅格地图、预览图、语义货架信息与 summary.json（格式与原 scan 输出兼容）。"""
    out_dir = Path(out_dir)
    occupied, free_cells, unknown = grid.state()
    res, w, h = grid.res, grid.w, grid.h
    x_min, y_min = grid.x_min, grid.y_min

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "map.npz",
        occ_hit=grid.occ_hit.astype(np.int16), free_cnt=grid.free_cnt.astype(np.int16),
        occupied=occupied, free_cells=free_cells, unknown=unknown,
        trajectory=np.asarray(trajectory, dtype=np.float32),
        resolution=res, origin_xy=np.array([x_min, y_min], dtype=np.float32),
    )

    img_arr = np.full((h, w), 128, dtype=np.uint8)
    img_arr[free_cells] = 245
    img_arr[occupied] = 25
    Image.fromarray(np.flipud(img_arr)).resize((w * 4, h * 4), Image.NEAREST).save(out_dir / "occupancy.png")

    scale = 4
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[unknown] = (115, 115, 120)
    rgb[free_cells] = (245, 245, 245)
    rgb[occupied] = (30, 30, 35)
    rgb = np.flipud(rgb)
    im = Image.fromarray(rgb).resize((w * scale, h * scale), Image.NEAREST)
    dr = ImageDraw.Draw(im)

    def to_px(x, y):
        return ((x - x_min) / res * scale, (grid.y_min + h * res - y) / res * scale)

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
    bx, by = to_px(x_min + 0.2, y_min + 0.2)
    bx2, _ = to_px(x_min + 1.2, y_min + 0.2)
    dr.line([bx, by, bx2, by], fill=(20, 20, 20), width=2)
    dr.text((bx, by - 16), "1 m", fill=(20, 20, 20))
    im.save(out_dir / "map_preview.png")

    summary = {
        **meta,
        "grid": {"width": w, "height": h, "resolution_m": res, "origin_xy": [x_min, y_min]},
        "cells": {
            "total": int(w * h), "free": int(free_cells.sum()),
            "occupied": int(occupied.sum()), "unknown": int(unknown.sum()),
            "known_pct": round(float((~unknown).mean() * 100), 2),
        },
        "trajectory_xy": [[round(float(p[0]), 3), round(float(p[1]), 3)]
                          for p in trajectory[:: max(1, len(trajectory) // 80)]],
        "outputs": ["occupancy.png", "map_preview.png", "map.npz", "semantic_map.json"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    semantic = {
        "note": "Geometry map is built from lidar + robot pose; shelf layout is from scene_meta. "
                "Medicine/SKU labels are added later by perception.",
        "shelves": shelves,
        "approach_radius_m": 0.45,
    }
    (out_dir / "semantic_map.json").write_text(json.dumps(semantic, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
