# -*- coding: utf-8 -*-
"""Evaluate learned grasp-skill parameter network in MotrixSim."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from grasp_env import GraspTaskSim, ramp_actions

PROJ = Path(__file__).resolve().parents[1]
DEMO_DIR = PROJ / "logs" / "grasp_demos"


class SkillPolicy:
    def __init__(self, path):
        w = np.load(path)
        self.p = {k: w[k] for k in w.files}

    def __call__(self, x):
        p = self.p
        x = (np.asarray(x, dtype=np.float32) - p["x_mean"]) / p["x_std"]
        h = np.maximum(x @ p["W0"] + p["b0"], 0.0)
        h = np.maximum(h @ p["W1"] + p["b1"], 0.0)
        y = (h @ p["W2"] + p["b2"]) * p["y_std"] + p["y_mean"]
        return y[:7], y[7:14], y[14:21]


def run_grasp(sim, target, jitter, q_pre, q_grasp, q_lift, n_sub=20):
    sim.reset(target, jitter)
    t0 = sim.target_pos().copy()

    def seg(q_to, g_to, n_ctrl, hold):
        for q_cmd, g_cmd in ramp_actions(sim.arm_q(), q_to, sim.gripper_open(), g_to, n_ctrl):
            sim.apply_command(q_cmd, g_cmd, n_sub)
        sim.apply_command(q_to, g_to, n_sub)
        for _ in range(hold):
            sim.step(n_sub)

    seg(q_pre, 0.0, 50, 10)
    seg(q_grasp, 0.0, 30, 10)
    seg(q_grasp, 1.0, 25, 12)
    seg(q_lift, 1.0, 40, 20)
    for _ in range(30):
        sim.step(n_sub)
    dz = float(sim.target_pos()[2] - t0[2])
    return {"target": target, "jitter": list(jitter), "dz": round(dz, 4), "success": bool(dz > 0.03),
            "final_target": [round(float(v), 4) for v in sim.target_pos()],
            "tcp": [round(float(v), 4) for v in sim.tcp_pos()],
            "touch": [round(float(v), 3) for v in sim.touch()]}


def main():
    t0 = time.time()
    policy = SkillPolicy(DEMO_DIR / "grasp_skill_smooth.npz")
    sim = GraspTaskSim()
    cases = [
        ("medicine_box_022", (0.0, 0.0)),
        ("medicine_box_022", (0.03, -0.006)),
        ("medicine_box_022", (-0.03, 0.006)),
        ("medicine_bottle_012", (0.0, 0.0)),
        ("medicine_bottle_012", (0.035, -0.008)),
        ("medicine_bottle_012", (-0.035, 0.008)),
    ]
    results = []
    for target, jitter in cases:
        if "box" in target:
            tx0, ty0 = 0.9, 2.64
            size, is_box = [0.1, 0.025, 0.05], 1.0
        else:
            tx0, ty0 = 1.21, 2.64
            size, is_box = [0.04, 0.04, 0.1], 0.0
        x = [tx0 + jitter[0] - 0.9, ty0 + jitter[1] - 1.78, *size, is_box]
        q_pre, q_grasp, q_lift = policy(x)
        r = run_grasp(sim, target, jitter, q_pre, q_grasp, q_lift)
        results.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    n = sum(1 for r in results if r["success"])
    out = {"episodes": len(results), "successes": n, "success_rate": round(n / len(results), 3),
           "results": results, "elapsed_s": round(time.time() - t0, 1)}
    (DEMO_DIR / "grasp_skill_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUCCESS RATE", out["success_rate"], f"({n}/{len(results)})", "elapsed", out["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
