# -*- coding: utf-8 -*-
"""Train a grasp-skill parameter network from scripted IK demos (target -> q_pre, q_grasp, q_lift).

Run with medicine venv (torch):
  & 'D:\\具身智能项目、\\medicine_yolo\\.venv\\Scripts\\python.exe' scripts\\train_grasp_skill.py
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
    def __init__(self, i, o, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))

    def forward(self, x):
        return self.net(x)


def main():
    torch.manual_seed(0); np.random.seed(0)
    d = np.load(DEMO_DIR / "demos.npz")
    act = d["act"]
    lens = d["episode_lengths"]
    info = json.loads((DEMO_DIR / "summary.json").read_text(encoding="utf-8"))["episode_info"]
    xs, ys = [], []
    off = 0
    for ep, L in enumerate(lens):
        a = act[off:off + L]
        off += int(L)
        # stage layout: pre 50+10, grasp 30+10, close 25+12, lift 40+20
        q_pre = a[55, :7]
        q_grasp = a[95, :7]
        q_lift = a[190, :7]
        e = info[ep]
        tgt = e["target"]
        x0, y0 = (0.9, 2.64) if tgt == "medicine_box_022" else (1.21, 2.64)
        size = [0.1, 0.025, 0.05] if tgt == "medicine_box_022" else [0.04, 0.04, 0.1]
        is_box = 1.0 if "box" in tgt else 0.0
        tx = x0 + e["jitter"][0] - 0.9
        ty = y0 + e["jitter"][1] - 1.78
        xs.append([tx, ty, size[0], size[1], size[2], is_box])
        ys.append(np.concatenate([q_pre, q_grasp, q_lift]))
    X = np.asarray(xs, dtype=np.float32); Y = np.asarray(ys, dtype=np.float32)
    xm, xs_ = X.mean(0), X.std(0) + 1e-6
    ym, ys_ = Y.mean(0), Y.std(0) + 1e-6
    xt = torch.tensor((X - xm) / xs_); yt = torch.tensor((Y - ym) / ys_)
    model = MLP(X.shape[1], Y.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    for ep in range(400):
        opt.zero_grad(); loss = loss_fn(model(xt), yt); loss.backward(); opt.step()
        if ep % 100 == 0:
            print(f"epoch {ep} mse={float(loss):.5f}", flush=True)
    model.eval()
    with torch.no_grad():
        pred = model(xt).numpy() * ys_ + ym
    mae = float(np.abs(pred - Y).mean())
    sd = model.state_dict()
    w = {
        "W0": sd["net.0.weight"].numpy().T, "b0": sd["net.0.bias"].numpy(),
        "W1": sd["net.2.weight"].numpy().T, "b1": sd["net.2.bias"].numpy(),
        "W2": sd["net.4.weight"].numpy().T, "b2": sd["net.4.bias"].numpy(),
        "x_mean": xm, "x_std": xs_, "y_mean": ym, "y_std": ys_,
    }
    np.savez(DEMO_DIR / "grasp_skill.npz", **w)
    meta = {"episodes": int(len(X)), "input_dim": int(X.shape[1]), "output_dim": int(Y.shape[1]),
            "train_mae_rad": round(mae, 5), "weights": str(DEMO_DIR / "grasp_skill.npz")}
    (DEMO_DIR / "grasp_skill_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
