# -*- coding: utf-8 -*-
"""Train smooth grasp-skill distillation network (torch)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJ = Path(__file__).resolve().parents[1]
D = PROJ / "logs" / "grasp_demos"


class MLP(nn.Module):
    def __init__(self, i, o, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))

    def forward(self, x):
        return self.net(x)


def main():
    torch.manual_seed(0); np.random.seed(0)
    d = np.load(D / "skill_smooth_data.npz")
    X = d["X"].astype(np.float32); Y = d["Y"].astype(np.float32)
    xm, xs = X.mean(0), X.std(0) + 1e-6
    ym, ys = Y.mean(0), Y.std(0) + 1e-6
    xt = torch.tensor((X - xm) / xs); yt = torch.tensor((Y - ym) / ys)
    model = MLP(X.shape[1], Y.shape[1], h=128)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.MSELoss()
    for ep in range(1200):
        opt.zero_grad(); loss = loss_fn(model(xt), yt); loss.backward(); opt.step()
        if ep % 300 == 0 or ep == 1199:
            print(f"epoch {ep} mse={float(loss):.6f}", flush=True)
    model.eval()
    with torch.no_grad():
        pred = model(xt).numpy() * ys + ym
    mae = float(np.abs(pred - Y).mean())
    max_err = float(np.abs(pred - Y).max())
    sd = model.state_dict()
    w = {
        "W0": sd["net.0.weight"].numpy().T, "b0": sd["net.0.bias"].numpy(),
        "W1": sd["net.2.weight"].numpy().T, "b1": sd["net.2.bias"].numpy(),
        "W2": sd["net.4.weight"].numpy().T, "b2": sd["net.4.bias"].numpy(),
        "x_mean": xm, "x_std": xs, "y_mean": ym, "y_std": ys,
    }
    np.savez(D / "grasp_skill_smooth.npz", **w)
    meta = {"samples": int(len(X)), "train_mae_rad": round(mae, 6), "max_err_rad": round(max_err, 5),
            "weights": str(D / "grasp_skill_smooth.npz")}
    (D / "grasp_skill_smooth_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
