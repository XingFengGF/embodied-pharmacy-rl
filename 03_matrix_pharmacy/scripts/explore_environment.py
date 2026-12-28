# -*- coding: utf-8 -*-
"""自主探索建图（统一栈：RobotAPI + 2D SLAM + 前沿探索）。

- 位姿来源：含噪里程计预测 + 似然场扫描匹配校正（不再使用仿真真值）；
- 仿真真值只用于评估位姿误差；
- 算法核心只依赖 RobotAPI，真机侧换 RealAdapter 即可复用同一套探索/建图代码。

Run with the MotrixSim venv:
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts\\explore_environment.py
Outputs: logs/explore_map/{occupancy.png,map_preview.png,map.npz,summary.json,semantic_map.json}
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from exploration_core import choose_frontier
from mapping_core import SlamSession, save_map_outputs, wrap_angle
from robot_api import DT, SUBSTEPS, RobotAPI, SimAdapter
from robot_env import PharmacyRobotSim

PROJ = Path(__file__).resolve().parents[1]
OUT_DIR = PROJ / "logs" / "explore_map"

MAX_SIM_TIME = 90.0
MAX_PLANS = 25
MAP_EVERY = 2
TRAJ_EVERY = 3


def run(api: RobotAPI, max_sim_time: float = MAX_SIM_TIME, max_plans: int = MAX_PLANS,
        out_dir: Path | None = OUT_DIR, start_pose=None, verbose: bool = True):
    """在 api 上执行一次自主探索建图，返回 summary 字典。"""
    t0 = time.time()
    if start_pose is not None and hasattr(api, "reset_pose"):
        api.reset_pose(*start_pose)

    hint = api.get_pose_hint()
    truth0 = api.truth_pose()
    init = hint if hint is not None else (truth0 if truth0 is not None else start_pose)
    if init is None:
        init = (0.0, 0.0, 0.0)
    init = tuple(float(v) for v in init)

    session = SlamSession()
    session.start(*init)
    yaw_hold = float(init[2])

    trajectory = []
    truth_traj = []
    target_history = []
    recent_targets = []
    failed_targets = []
    est_xy, est_yaw, odom_xy = [], [], []
    plans = 0
    bails = 0
    step_idx = 0

    def eval_pose():
        truth = api.truth_pose()
        if truth is None:
            return
        est_xy.append(math.hypot(session.slam.pose[0] - truth[0], session.slam.pose[1] - truth[1]))
        est_yaw.append(abs(wrap_angle(session.slam.pose[2] - truth[2])))
        odom_xy.append(math.hypot(session.slam.odom_only[0] - truth[0],
                                  session.slam.odom_only[1] - truth[1]))

    def sensor_step(do_map: bool):
        nonlocal step_idx
        session.step(api, DT, do_map=do_map)
        eval_pose()
        step_idx += 1

    def snap():
        trajectory.append(tuple(float(v) for v in session.slam.pose))
        t = api.truth_pose()
        if t is not None:
            truth_traj.append(tuple(float(v) for v in t))

    sensor_step(do_map=True)
    snap()
    if verbose:
        print(f"[explore] start pose=({init[0]:.2f},{init[1]:.2f}) yaw={math.degrees(init[2]):.0f}", flush=True)

    while api.time < max_sim_time and plans < max_plans and bails < 5:
        x, y, yaw = session.slam.pose
        res = choose_frontier(session.grid, (x, y), recent_targets, failed_targets)
        if res is None or res[0] is None:
            if verbose:
                print("[explore] no reachable frontier left -> done", flush=True)
            break
        plan = res[0]
        plans += 1
        target_xy = plan["target_xy"]
        recent_targets.append(target_xy.copy())
        target_history.append([round(float(target_xy[0]), 3), round(float(target_xy[1]), 3)])
        if verbose:
            print(f"[explore] plan#{plans}: target=({target_xy[0]:.2f},{target_xy[1]:.2f}) "
                  f"path={plan['path_len_m']}m cluster={plan['cluster_size']} "
                  f"known={session.grid.known_pct:.1f}% sim_t={api.time:.1f}s", flush=True)
        bailed_plan = False
        for wp in plan["path_cmds"]:
            local_t = 0.0
            stuck_t = 0.0
            x, y, _ = session.slam.pose
            last_d = math.hypot(wp[0] - x, wp[1] - y)
            while local_t < 20.0 and api.time < max_sim_time:
                x, y, yaw = session.slam.pose
                dx, dy = wp[0] - x, wp[1] - y
                dist = math.hypot(dx, dy)
                if dist < 0.16:
                    break
                if last_d - dist < 0.01:
                    stuck_t += DT
                else:
                    stuck_t = 0.0
                last_d = dist
                if stuck_t > 2.2:
                    bailed_plan = True
                    bails += 1
                    break
                vmag = min(0.45, max(0.10, 1.1 * dist))
                wx_, wy_ = dx / dist * vmag, dy / dist * vmag
                c, s = math.cos(yaw), math.sin(yaw)
                vx_b = c * wx_ + s * wy_
                vy_b = -s * wx_ + c * wy_
                wz = float(np.clip(1.5 * wrap_angle(yaw_hold - yaw), -0.5, 0.5))
                cur = api.get_odom_twist()
                err = np.array([vx_b, vy_b, wz]) - cur
                cmd = np.array([vx_b, vy_b, wz]) + 0.5 * err
                api.set_twist(float(cmd[0]), float(cmd[1]), float(cmd[2]))
                api.step(SUBSTEPS)
                local_t += DT
                sensor_step(do_map=(step_idx % MAP_EVERY == 0))
                if step_idx % TRAJ_EVERY == 0:
                    snap()
                if float(api.get_ultrasonic().min()) < 0.12:
                    bailed_plan = True
                    bails += 1
                    break
            if bailed_plan:
                failed_targets.append(target_xy.copy())
                api.set_twist(-0.16, 0.0, 0.0)
                api.step(SUBSTEPS)
                sensor_step(do_map=True)
                break
            api.stop()
        for _ in range(60):
            x, y, yaw = session.slam.pose
            de = wrap_angle(yaw_hold - yaw)
            if abs(de) < 0.12:
                break
            api.set_twist(0.0, 0.0, float(np.clip(1.8 * de, -0.6, 0.6)))
            api.step(SUBSTEPS)
            sensor_step(do_map=True)
        api.stop()
        snap()
        if verbose:
            x, y, _ = session.slam.pose
            print(f"[explore]   reached/aborted at ({x:.2f},{y:.2f}) bailed={bailed_plan} "
                  f"sim_t={api.time:.1f}s", flush=True)

    occupied, free, unknown = session.grid.state()
    est_xy_arr = np.asarray(est_xy) if est_xy else np.zeros(1)
    est_yaw_arr = np.asarray(est_yaw) if est_yaw else np.zeros(1)
    odom_arr = np.asarray(odom_xy) if odom_xy else np.zeros(1)
    final_truth = api.truth_pose()
    pose_stats = {
        "samples": int(len(est_xy)),
        "scan_match_corrections": int(session.slam.corrections),
        "scan_match_rejected": int(session.slam.rejected),
        "est_rmse_xy_m": round(float(np.sqrt((est_xy_arr ** 2).mean())), 4),
        "est_max_xy_m": round(float(est_xy_arr.max()), 4),
        "est_rmse_yaw_deg": round(float(np.degrees(np.sqrt((est_yaw_arr ** 2).mean()))), 3),
        "est_max_yaw_deg": round(float(np.degrees(est_yaw_arr.max())), 3),
        "odom_only_rmse_xy_m": round(float(np.sqrt((odom_arr ** 2).mean())), 4),
        "odom_only_max_xy_m": round(float(odom_arr.max()), 4),
    }
    meta = {
        "mode": "autonomous_frontier_exploration_slam",
        "waypoints": target_history,
        "waypoint_kind": "chosen by the robot from live frontier cells (not preset)",
        "scans": session.scans,
        "free_rays": session.free_rays,
        "plans": plans,
        "bails": bails,
        "sim_time_s": round(api.time, 2),
        "elapsed_s": round(time.time() - t0, 2),
        "final_pose_est": [round(float(v), 3) for v in session.slam.pose],
        "final_pose_truth": [round(float(v), 3) for v in final_truth] if final_truth is not None else None,
        "pose_estimation": pose_stats,
        "known_pct": round(session.grid.known_pct, 2),
    }
    summary = meta
    if out_dir is not None:
        out_dir = Path(out_dir)
        summary = save_map_outputs(session.grid, trajectory, target_history, meta, out_dir=out_dir)
        summary.update({
            "mode": meta["mode"],
            "plans": plans,
            "bails": bails,
            "pose_estimation": pose_stats,
            "final_pose_est": meta["final_pose_est"],
            "final_pose_truth": meta["final_pose_truth"],
            "targets_chosen_by_robot": target_history,
        })
        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if verbose:
        print(json.dumps({k: v for k, v in summary.items()
                          if k not in ("trajectory_xy", "waypoints", "targets_chosen_by_robot")},
                         ensure_ascii=False, indent=2), flush=True)
    return summary


def main():
    api = SimAdapter(PharmacyRobotSim())
    run(api, out_dir=OUT_DIR)


if __name__ == "__main__":
    main()
