# -*- coding: utf-8 -*-
"""自主探索核心：前沿检测、聚类、Dijkstra 路径规划与目标选择。

只依赖 OccupancyGrid（mapping_core），与仿真/真机无关。
"""
from __future__ import annotations

import heapq
from collections import deque

import numpy as np

from mapping_core import OccupancyGrid

CLEAR_CELLS = 11          # ~0.55 m 障碍膨胀半径（底盘 + 手臂占位）
MIN_FRONTIER_CELLS = 12


def dilate(mask: np.ndarray, rad: int) -> np.ndarray:
    out = mask.copy()
    h, w = mask.shape
    for dr in range(-rad, rad + 1):
        for dc in range(-rad, rad + 1):
            if dr * dr + dc * dc > rad * rad:
                continue
            r0a, r0b = max(0, dr), min(h, h + dr)
            c0a, c0b = max(0, dc), min(w, w + dc)
            r1a, r1b = max(0, -dr), min(h, h - dr)
            c1a, c1b = max(0, -dc), min(w, w - dc)
            out[r1a:r1b, c1a:c1b] |= mask[r0a:r0b, c0a:c0b]
    return out


def find_frontier_clusters(free: np.ndarray, unknown: np.ndarray, min_size: int = MIN_FRONTIER_CELLS):
    """空闲格邻接未知格 = 前沿；把 8 邻域连通的前沿格聚成簇。"""
    h, w = free.shape
    pad = np.pad(unknown, 1, constant_values=False)
    near_unknown = np.zeros_like(unknown)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            near_unknown |= pad[1 + dr:1 + dr + h, 1 + dc:1 + dc + w]
    frontier = free & near_unknown
    visited = np.zeros_like(frontier)
    clusters = []
    rows, cols = np.where(frontier)
    for r0, c0 in zip(rows.tolist(), cols.tolist()):
        if visited[r0, c0]:
            continue
        dq = deque([(r0, c0)])
        visited[r0, c0] = True
        cells = []
        while dq:
            r, c = dq.popleft()
            cells.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and frontier[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        dq.append((nr, nc))
        if len(cells) >= min_size:
            clusters.append(cells)
    return clusters, int(frontier.sum())


def plan_grid(traversable: np.ndarray, start_rc):
    """Dijkstra 最短路（8 邻域）；返回 dist_map 与 parent 指针。"""
    h, w = traversable.shape
    dist = np.full((h, w), np.inf, dtype=float)
    parent = np.full((h, w), -1, dtype=np.int32)
    sr, sc = int(start_rc[0]), int(start_rc[1])
    dist[sr, sc] = 0.0
    heap = [(0.0, sr, sc)]
    dirs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]
    while heap:
        d, r, c = heapq.heappop(heap)
        if d > dist[r, c] + 1e-9:
            continue
        for dr, dc, cost in dirs:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w) or not traversable[nr, nc]:
                continue
            nd = d + cost
            if nd < dist[nr, nc]:
                dist[nr, nc] = nd
                parent[nr, nc] = r * w + c
                heapq.heappush(heap, (nd, nr, nc))
    return dist, parent


def reconstruct_path(parent: np.ndarray, start_rc, target_rc):
    h, w = parent.shape
    sr, sc = int(start_rc[0]), int(start_rc[1])
    r, c = int(target_rc[0]), int(target_rc[1])
    path = []
    guard = 0
    while guard < h * w:
        guard += 1
        path.append((r, c))
        if r == sr and c == sc:
            break
        p = int(parent[r, c])
        if p < 0:
            return []
        r, c = p // w, p % w
    path.reverse()
    return path


def line_clear(trav: np.ndarray, p0, p1) -> bool:
    r0, c0 = p0
    r1, c1 = p1
    n = max(abs(r1 - r0), abs(c1 - c0)) * 2 + 1
    rs = np.rint(np.linspace(r0, r1, n)).astype(int)
    cs = np.rint(np.linspace(c0, c1, n)).astype(int)
    return bool(trav[rs, cs].all())


def simplify_path(path, trav):
    if len(path) <= 2:
        return path
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not line_clear(trav, path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return out


def nearest_traversable(trav: np.ndarray, rc, max_rad: int = 12):
    h, w = trav.shape
    r0, c0 = int(rc[0]), int(rc[1])
    if 0 <= r0 < h and 0 <= c0 < w and trav[r0, c0]:
        return r0, c0
    best, best_d = None, 1e9
    for r in range(max(0, r0 - max_rad), min(h, r0 + max_rad + 1)):
        for c in range(max(0, c0 - max_rad), min(w, c0 + max_rad + 1)):
            if trav[r, c]:
                d = (r - r0) ** 2 + (c - c0) ** 2
                if d < best_d:
                    best_d, best = d, (r, c)
    return best


def choose_frontier(grid: OccupancyGrid, robot_xy, recent_targets, failed_targets,
                    clear_cells: int = CLEAR_CELLS, min_frontier_cells: int = MIN_FRONTIER_CELLS):
    """从当前栅格地图选一个可达前沿目标，返回 (plan, occupied, free, unknown, trav)。"""
    occupied, free, unknown = grid.state()
    trav = free & ~dilate(occupied, clear_cells)
    trav[:2, :] = False
    trav[-2:, :] = False
    trav[:, :2] = False
    trav[:, -2:] = False
    rc = grid.world_to_cell(robot_xy[0], robot_xy[1])
    start_rc = nearest_traversable(trav, (int(rc[0]), int(rc[1])))
    if start_rc is None:
        return None
    dist_map, parent = plan_grid(trav, start_rc)
    clusters, frontier_total = find_frontier_clusters(free, unknown, min_frontier_cells)
    h, w, res = grid.h, grid.w, grid.res
    best = None
    for cells in clusters:
        arr = np.asarray(cells, dtype=float)
        cr, cc = arr[:, 0].mean(), arr[:, 1].mean()
        rad = 14
        rmin, rmax = max(0, int(cr) - rad), min(h, int(cr) + rad + 1)
        cmin, cmax = max(0, int(cc) - rad), min(w, int(cc) + rad + 1)
        sub = trav[rmin:rmax, cmin:cmax]
        sub_dist = dist_map[rmin:rmax, cmin:cmax]
        rr, cc2 = np.where(sub & np.isfinite(sub_dist))
        if len(rr) == 0:
            continue
        rr = rr + rmin
        cc2 = cc2 + cmin
        d_cent = (rr - cr) ** 2 + (cc2 - cc) ** 2
        k = int(np.argmin(d_cent))
        tr, tc = int(rr[k]), int(cc2[k])
        tx, ty = grid.cell_to_world(tr, tc)
        target_xy = np.array([float(tx), float(ty)])
        if any(np.linalg.norm(target_xy - rt) < 0.35 for rt in recent_targets[-2:]):
            continue
        if any(np.linalg.norm(target_xy - ft) < 0.65 for ft in failed_targets):
            continue
        path_cost = float(dist_map[tr, tc])
        if path_cost < 1.0:
            continue
        # 偏好近处前沿，稍微偏向更大的前沿簇
        score = path_cost * res - 0.15 * len(cells) * res
        if best is None or score < best["score"]:
            path_cells = reconstruct_path(parent, start_rc, (tr, tc))
            if not path_cells:
                continue
            simple = simplify_path(path_cells, trav)
            wps = []
            for rc_ in simple[1:]:
                wx, wy = grid.cell_to_world(rc_[0], rc_[1])
                wps.append((float(wx), float(wy)))
            best = {
                "score": float(score), "target_rc": (tr, tc), "target_xy": target_xy,
                "path_cmds": wps, "path_len_m": round(path_cost * res, 2),
                "cluster_size": len(cells), "frontier_total": frontier_total,
            }
    return best, occupied, free, unknown, trav
