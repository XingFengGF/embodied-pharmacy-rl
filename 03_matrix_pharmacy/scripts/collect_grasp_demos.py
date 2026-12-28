# -*- coding: utf-8 -*-
"""Collect scripted-IK grasp demonstrations for behavior cloning / RL initialization.

Run with: & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts\\collect_grasp_demos.py
Outputs: logs/grasp_demos/demos.npz + summary.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from grasp_env import GraspTaskSim, GraspPlanner, collect_demo

PROJ = Path(__file__).resolve().parents[1]
OUT_DIR = PROJ / "logs" / "grasp_demos"
TARGETS = ["medicine_box_022", "medicine_bottle_012"]


def main(n_per_target: int = 10, seed: int = 0):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    sim = GraspTaskSim()
    planner = GraspPlanner()
    all_obs, all_act = [], []
    ep_info = []
    ep_idx = 0
    for name in TARGETS:
        ok = 0
        attempts = 0
        while ok < n_per_target and attempts < n_per_target * 3:
            attempts += 1
            jx = float(rng.uniform(-0.055, 0.055))
            jy = float(rng.uniform(-0.012, 0.012))
            try:
                r = collect_demo(sim, planner, name, jitter_xy=(jx, jy), record=True)
            except Exception as e:
                print(f"[demo] {name} jitter=({jx:.3f},{jy:.3f}) plan/exec fail: {type(e).__name__}: {e}", flush=True)
                continue
            if not r["success"]:
                print(f"[demo] {name} jitter=({jx:.3f},{jy:.3f}) failed dz={r['dz']:.3f}", flush=True)
                continue
            obs = np.stack([s[0] for s in r["samples"]])
            act = np.stack([s[1] for s in r["samples"]])
            all_obs.append(obs)
            all_act.append(act)
            ep_info.append({
                "episode": ep_idx, "target": name, "jitter": [round(jx, 4), round(jy, 4)],
                "dz": round(float(r["dz"]), 4), "steps": int(len(obs)),
            })
            ep_idx += 1
            ok += 1
            print(f"[demo] #{ep_idx} {name} jitter=({jx:.3f},{jy:.3f}) dz={r['dz']:.3f} steps={len(obs)} total={ok}/{n_per_target} t={time.time()-t0:.1f}s", flush=True)
    obs = np.concatenate(all_obs, axis=0).astype(np.float32)
    act = np.concatenate(all_act, axis=0).astype(np.float32)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / "demos.npz", obs=obs, act=act, episode_lengths=np.array([e["steps"] for e in ep_info], dtype=np.int32))
    summary = {
        "episodes": len(ep_info), "samples": int(len(obs)),
        "obs_dim": int(obs.shape[1]), "act_dim": int(act.shape[1]),
        "targets": dict((t, sum(1 for e in ep_info if e["target"] == t)) for t in TARGETS),
        "episode_info": ep_info,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "episode_info"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
