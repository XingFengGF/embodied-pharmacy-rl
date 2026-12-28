# -*- coding: utf-8 -*-
"""Behavior-cloning trainer for the G1 grasp skill (PyTorch).

Run with the medicine venv (has torch):
  & 'D:\\具身智能项目、\\medicine_yolo\\.venv\\Scripts\\python.exe' scripts\\train_grasp_bc.py
Outputs: logs/grasp_demos/bc_policy.npz (NumPy weights for MotrixSim venv eval)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJ = Path(__file__).resolve().parents[1]
DEMO_DIR = PROJ / "logs" / "grasp_demos"


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    d = np.load(DEMO_DIR / "demos.npz")
    obs = d["obs"].astype(np.float32)
    act = d["act"].astype(np.float32)
    obs_mean, obs_std = obs.mean(0), obs.std(0) + 1e-6
    act_mean, act_std = act.mean(0), act.std(0) + 1e-6
    # keep gripper (last dim) unstandardized: it is a 0..1 command
    act_mean[-1], act_std[-1] = 0.0, 1.0
    x = torch.tensor((obs - obs_mean) / obs_std)
    y = torch.tensor((act - act_mean) / act_std)
    n = len(x)
    perm = torch.randperm(n)
    n_val = max(200, int(n * 0.1))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    model = MLP(obs.shape[1], act.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best_val, best_state = 1e9, None
    epochs = 350
    batch = 256
    for ep in range(epochs):
        model.train()
        order = train_idx[torch.randperm(len(train_idx))]
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            opt.zero_grad()
            pred = model(x[idx])
            loss = loss_fn(pred, y[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = float(loss_fn(model(x[val_idx]), y[val_idx]))
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep % 50 == 0 or ep == epochs - 1:
            with torch.no_grad():
                tr = float(loss_fn(model(x[train_idx]), y[train_idx]))
            print(f"epoch {ep:3d} train_mse={tr:.4f} val_mse={vloss:.4f}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(x).numpy()
    pred_act = pred * act_std + act_mean
    mae_q = np.abs(pred_act[:, :7] - act[:, :7]).mean(0)
    mae_g = np.abs(np.clip(pred_act[:, 7], 0, 1) - act[:, 7]).mean()

    # export NumPy weights (Linear weight is (out,in) -> transpose for x @ W + b)
    w = {}
    sd = model.state_dict()
    w["W0"] = sd["net.0.weight"].numpy().T
    w["b0"] = sd["net.0.bias"].numpy()
    w["W1"] = sd["net.2.weight"].numpy().T
    w["b1"] = sd["net.2.bias"].numpy()
    w["W2"] = sd["net.4.weight"].numpy().T
    w["b2"] = sd["net.4.bias"].numpy()
    w["obs_mean"], w["obs_std"] = obs_mean, obs_std
    w["act_mean"], w["act_std"] = act_mean, act_std
    np.savez(DEMO_DIR / "bc_policy.npz", **w)
    meta = {
        "samples": int(n), "val_samples": int(n_val), "epochs": epochs,
        "best_val_mse_norm": round(float(best_val), 5),
        "train_mae_joint_rad": round(float(mae_q.mean()), 4),
        "train_mae_gripper_norm": round(float(mae_g), 4),
        "mae_per_joint": [round(float(v), 4) for v in mae_q],
        "weights": str(DEMO_DIR / "bc_policy.npz"),
    }
    (DEMO_DIR / "bc_train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
