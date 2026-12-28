# -*- coding: utf-8 -*-
"""Smoke test: RL layer can operate the G1 robot through PharmacyNavEnv.

Run with the MotrixSim venv:
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts\\test_rl_env.py
Outputs: logs/rl_env_test.json
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from robot_env import PharmacyNavEnv, PharmacyRobotSim

PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "logs" / "rl_env_test.json"


def goal_policy(obs: np.ndarray) -> np.ndarray:
    """Simple proportional navigation policy using env observations."""
    gx, gy, dist = float(obs[3]), float(obs[4]), float(obs[5])
    if dist < 1e-3:
        return np.zeros(3, dtype=float)
    vx_n, vy_n = gx / dist, gy / dist
    speed = min(1.0, 1.1 * dist)
    # slow down / turn away if an obstacle sector is very close
    lidar = obs[8:44]
    ultra = obs[44:52]
    min_obs = min(float(lidar.min()) * 3.0, float(ultra.min()) * 3.0)
    if min_obs < 0.22:
        speed *= max(0.2, min_obs / 0.22)
    return np.array([vx_n * speed, vy_n * speed, 0.0], dtype=float)


def run_policy(env: PharmacyNavEnv, policy_fn, seed: int, max_steps: int = 500):
    obs, info = env.reset(seed=seed)
    total = 0.0
    steps = 0
    last_info = info
    for _ in range(max_steps):
        action = policy_fn(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        steps += 1
        last_info = info
        if terminated or truncated:
            break
    return {
        "seed": seed, "steps": steps, "return": round(total, 3),
        "success": bool(last_info.get("success", False)),
        "collision": bool(last_info.get("collision", False)),
        "final_dist": round(float(last_info.get("dist", -1)), 3),
        "goal": last_info.get("goal", np.zeros(2)).tolist(),
        "final_pose_xy_yaw": [round(float(v), 3) for v in env.sim.base_xy_yaw()],
    }


def main():
    t0 = time.time()
    sim = PharmacyRobotSim()
    env = PharmacyNavEnv(seed=7, sim=sim)
    report = {
        "env": {
            "action_dim": env.action_dim, "obs_dim": env.obs_dim,
            "action": "body-frame [vx, vy, wz] normalized to [-1, 1]",
            "obs_slices": {
                "base_twist_norm": [0, 3], "goal_body_xy_dist": [3, 6],
                "goal_dir_sin_cos": [6, 8], "lidar_36_sectors_norm": [8, 44],
                "ultrasonic_8_norm": [44, 52],
            },
        },
        "policy_episodes": [],
        "random_episode": None,
        "arm_api": {},
    }

    # 1) proportional navigation policy should reach goals
    for seed in (1, 2, 3):
        r = run_policy(env, goal_policy, seed=seed)
        report["policy_episodes"].append(r)
        print("[policy]", r, flush=True)

    # 2) random actions prove arbitrary RL actions drive the robot
    obs, _ = env.reset(seed=99)
    rng = np.random.default_rng(99)
    total, steps, start_xy = 0.0, 0, np.array(env.sim.base_xy_yaw()[:2])
    done = False
    for _ in range(40):
        a = rng.uniform(-0.6, 0.6, size=3)
        obs, reward, terminated, truncated, info = env.step(a)
        total += reward
        steps += 1
        if terminated or truncated:
            done = True
            break
    end_xy = np.array(env.sim.base_xy_yaw()[:2])
    report["random_episode"] = {
        "steps": steps, "return": round(total, 3),
        "displacement_m": round(float(np.linalg.norm(end_xy - start_xy)), 3),
        "final_pose_xy_yaw": [round(float(v), 3) for v in env.sim.base_xy_yaw()],
    }
    print("[random]", report["random_episode"], flush=True)

    # 3) arm / gripper control API + reset restores rest pose
    env.reset(seed=5)
    rest = env.sim.get_joint_pos("right_arm_joint2")
    env.sim.set_arm_targets({"right_arm_joint2": rest + 0.35, "right_gripper_joint": 0.8})
    env.sim.step(200)
    moved = env.sim.get_joint_pos("right_arm_joint2")
    grip = env.sim.get_joint_pos("right_gripper_joint")
    env.sim.reset_pose(0.9, 1.78, math.pi / 2, settle_steps=60)
    restored = env.sim.get_joint_pos("right_arm_joint2")
    report["arm_api"] = {
        "right_arm_joint2_rest": round(rest, 3), "after_cmd": round(moved, 3),
        "right_gripper_after_cmd": round(grip, 3), "after_reset": round(restored, 3),
        "ok": bool(abs(moved - rest) > 0.2 and abs(restored - rest) < 0.05),
    }
    print("[arm]", report["arm_api"], flush=True)

    report["elapsed_s"] = round(time.time() - t0, 2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
