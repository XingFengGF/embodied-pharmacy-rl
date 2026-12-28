# -*- coding: utf-8 -*-
"""Generate smooth IK labels (target jitter -> q_pre/q_grasp/q_lift) for grasp-skill distillation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from grasp_env import GraspPlanner, TARGET_ITEMS
import layout as L

PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "logs" / "grasp_demos" / "skill_smooth_data.npz"


def main():
    planner = GraspPlanner()
    items = {it["name"]: it for it in L.medicine_layout()}
    xs, ys, meta = [], [], []
    for name in TARGET_ITEMS:
        it = items[name]
        base = np.array(it["pos"], dtype=float)
        size = list(it["size"])
        is_box = 1.0 if "box" in name else 0.0
        nom = planner.plan(base, size)
        q_pre0, q_grasp0, q_lift0 = nom["q_pre"], nom["q_grasp"], nom["q_lift"]
        n_ok = 0
        for jx in np.linspace(-0.05, 0.05, 9):
            for jy in np.linspace(-0.012, 0.012, 3):
                t = base + np.array([jx, jy, 0.0])
                pre = np.array([t[0], 2.40, t[2]])
                grasp = np.array([t[0], t[1] + 0.01, t[2]])
                lift = np.array([t[0], t[1] + 0.01, t[2] + 0.12])
                # warm-start from nominal smooth branch
                qp, ep, er = planner.solve(pre, planner.R_des_tcp, q_pre0, iters=160)
                qg, gp, gr = planner.solve(grasp, planner.R_des_tcp, qp, iters=160)
                ql, lp, lr = planner.solve(lift, planner.R_des_tcp, qg, iters=160)
                if ep > 0.004 or gp > 0.004 or lp > 0.004 or er > 0.06 or gr > 0.06 or lr > 0.06:
                    continue
                xs.append([t[0] - base[0] + (base[0] - 0.9), t[1] - 1.78, *size, is_box])
                ys.append(np.concatenate([qp, qg, ql]))
                meta.append({"target": name, "jitter": [round(float(jx), 4), round(float(jy), 4)]})
                n_ok += 1
        print(name, "valid", n_ok, "/ 27", flush=True)
    X = np.asarray(xs, dtype=np.float32)
    Y = np.asarray(ys, dtype=np.float32)
    np.savez(OUT, X=X, Y=Y)
    print("saved", OUT, X.shape, Y.shape, flush=True)


if __name__ == "__main__":
    main()
