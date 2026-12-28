# -*- coding: utf-8 -*-
"""Evaluate the behavior-cloned grasp policy in MotrixSim (pure NumPy inference).

Run with: & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts\\eval_grasp_bc.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from grasp_env import GraspTaskSim, TARGET_ITEMS

PROJ = Path(__file__).resolve().parents[1]
DEMO_DIR = PROJ / "logs" / "grasp_demos"


class NumpyPolicy:
    def __init__(self, path):
        w = np.load(path)
        self.W0, self.b0 = w["W0"], w["b0"]
        self.W1, self.b1 = w["W1"], w["b1"]
        self.W2, self.b2 = w["W2"], w["b2"]
        self.obs_mean, self.obs_std = w["obs_mean"], w["obs_std"]
        self.act_mean, self.act_std = w["act_mean"], w["act_std"]

    def __call__(self, obs):
        x = (np.asarray(obs, dtype=np.float32) - self.obs_mean) / self.obs_std
        h = np.maximum(x @ self.W0 + self.b0, 0.0)
        h = np.maximum(h @ self.W1 + self.b1, 0.0)
        out = h @ self.W2 + self.b2
        act = out * self.act_std + self.act_mean
        q = act[:7]
        g = float(np.clip(act[7], 0.0, 1.0))
        return q, g


def eval_episode(sim, policy, target, jitter, max_steps=210):
    sim.reset(target, jitter)
    t0 = sim.target_pos().copy()
    steps = 0
    q_hist = []
    for _ in range(max_steps):
        obs = sim.get_obs()
        q, g = policy(obs)
        sim.apply_command(q, g, 20)
        steps += 1
    dz = float(sim.target_pos()[2] - t0[2])
    # hold another 40 steps to check stability
    for _ in range(40):
        sim.step(20)
    dz_hold = float(sim.target_pos()[2] - t0[2])
    return {
        "target": target, "jitter": list(jitter), "steps": steps,
        "dz": round(dz, 4), "dz_hold": round(dz_hold, 4),
        "success": bool(dz_hold > 0.03),
        "final_target": [round(float(v), 4) for v in sim.target_pos()],
        "final_tcp": [round(float(v), 4) for v in sim.tcp_pos()],
        "gripper_q_norm": round(float(sim.gripper_open()), 3),
        "touch": [round(float(v), 3) for v in sim.touch()],
    }


def main():
    t0 = time.time()
    policy = NumpyPolicy(DEMO_DIR / "bc_policy.npz")
    sim = GraspTaskSim()
    cases = [
        ("medicine_bottle_012", (0.0, 0.0)),
        ("medicine_bottle_012", (0.03, -0.005)),
        ("medicine_bottle_012", (-0.035, 0.008)),
        ("medicine_box_022", (0.0, 0.0)),
        ("medicine_box_022", (0.02, -0.004)),
        ("medicine_box_022", (-0.025, 0.005)),
    ]
    results = []
    for target, jitter in cases:
        r = eval_episode(sim, policy, target, jitter)
        results.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    n_succ = sum(1 for r in results if r["success"])
    summary = {
        "episodes": len(results), "successes": n_succ,
        "success_rate": round(n_succ / len(results), 3),
        "results": results, "elapsed_s": round(time.time() - t0, 1),
    }
    (DEMO_DIR / "bc_eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUCCESS RATE", summary["success_rate"], f"({n_succ}/{len(results)})", "elapsed", summary["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
