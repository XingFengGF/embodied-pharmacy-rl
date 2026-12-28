# -*- coding: utf-8 -*-
"""自主探索回归测试：随机安全起点 + 复用同一台机器人重置，断言覆盖率/位姿误差/卡困次数。

Run with the MotrixSim venv:
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts\\test_exploration_regression.py
Outputs: logs/explore_map/regression.json（每个 run 的地图输出在 logs/explore_map/regression/run_XX/）
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from explore_environment import run
from robot_api import SimAdapter
from robot_env import PharmacyRobotSim

PROJ = Path(__file__).resolve().parents[1]
OUT_DIR = PROJ / "logs" / "explore_map" / "regression"
MAP_PATH = PROJ / "logs" / "scan_map" / "map.npz"

THRESHOLDS = {
    "min_known_pct": 80.0,
    "max_bails": 3,
    "max_est_rmse_xy_m": 0.15,
    "max_est_rmse_yaw_deg": 3.0,
}
MAX_SIM_TIME = 75.0
SEEDS = [11, 22]


def load_safe_cells():
    """从已建好的扫描地图中取安全空闲格（离障碍/未知 >= 0.75 m）。"""
    m = np.load(str(MAP_PATH))
    free = np.asarray(m["free_cells"], dtype=bool)
    occupied = np.asarray(m["occupied"], dtype=bool)
    unknown = np.asarray(m["unknown"], dtype=bool)
    res = float(m["resolution"])
    ox, oy = [float(v) for v in m["origin_xy"]]
    blocked = occupied | unknown
    rad = max(1, int(round(0.75 / res)))
    h, w = blocked.shape
    dil = blocked.copy()
    for dr in range(-rad, rad + 1):
        for dc in range(-rad, rad + 1):
            if dr * dr + dc * dc > rad * rad:
                continue
            r0a, r0b = max(0, dr), min(h, h + dr)
            c0a, c0b = max(0, dc), min(w, w + dc)
            r1a, r1b = max(0, -dr), min(h, h - dr)
            c1a, c1b = max(0, -dc), min(w, w - dc)
            dil[r1a:r1b, c1a:c1b] |= blocked[r0a:r0b, c0a:c0b]
    safe = free & ~dil
    rows, cols = np.where(safe)
    xs = ox + (cols + 0.5) * res
    ys = oy + (rows + 0.5) * res
    keep = (xs > -3.6) & (xs < 3.9) & (ys > -2.3) & (ys < 1.55)
    return np.stack([xs[keep], ys[keep]], axis=1)


def pick_start(rng, safe_xy):
    p = safe_xy[int(rng.integers(0, len(safe_xy)))]
    yaw = float(rng.uniform(-math.pi, math.pi))
    return float(p[0]), float(p[1]), yaw


def check(summary):
    pe = summary["pose_estimation"]
    checks = {
        "known_pct": summary["known_pct"] >= THRESHOLDS["min_known_pct"],
        "bails": summary["bails"] <= THRESHOLDS["max_bails"],
        "est_rmse_xy": pe["est_rmse_xy_m"] <= THRESHOLDS["max_est_rmse_xy_m"],
        "est_rmse_yaw": pe["est_rmse_yaw_deg"] <= THRESHOLDS["max_est_rmse_yaw_deg"],
    }
    return checks


def main():
    t0 = time.time()
    safe_xy = load_safe_cells()
    rng = np.random.default_rng(20261225)
    sim = PharmacyRobotSim()          # 同一台机器人，多次 reset 复用
    api = SimAdapter(sim, seed=7)
    runs = []
    all_ok = True
    for i, seed in enumerate(SEEDS):
        start = pick_start(rng, safe_xy)
        print(f"[regression] run {i + 1}/{len(SEEDS)} seed={seed} start=({start[0]:.2f},{start[1]:.2f},"
              f"{math.degrees(start[2]):.0f}deg)", flush=True)
        out_dir = OUT_DIR / f"run_{i + 1:02d}"
        summary = run(api, max_sim_time=MAX_SIM_TIME, out_dir=out_dir, start_pose=start, verbose=True)
        checks = check(summary)
        ok = all(checks.values())
        all_ok = all_ok and ok
        runs.append({
            "run": i + 1, "seed": seed, "start_pose": [round(v, 3) for v in start],
            "known_pct": summary["known_pct"], "plans": summary["plans"], "bails": summary["bails"],
            "sim_time_s": summary["sim_time_s"], "elapsed_s": summary["elapsed_s"],
            "pose_estimation": summary["pose_estimation"],
            "final_pose_est": summary["final_pose_est"], "final_pose_truth": summary["final_pose_truth"],
            "checks": checks, "pass": ok,
        })
        print(f"[regression] run {i + 1}: known={summary['known_pct']}% bails={summary['bails']} "
              f"rmse_xy={summary['pose_estimation']['est_rmse_xy_m']}m "
              f"rmse_yaw={summary['pose_estimation']['est_rmse_yaw_deg']}deg pass={ok}", flush=True)

    result = {
        "test": "exploration_regression",
        "thresholds": THRESHOLDS,
        "starts_sampled_from": str(MAP_PATH),
        "runs": runs,
        "pass": all_ok,
        "elapsed_s": round(time.time() - t0, 2),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR.parent / "regression.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[regression] ALL PASS={all_ok} elapsed={result['elapsed_s']}s", flush=True)
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
