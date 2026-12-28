"""Repair models/checkpoints/last.pt after a safe pause.

Ultralytics' "final save" path gets triggered when training is stopped early
(pause), which writes last.pt with epoch=-1 and strips optimizer / EMA state.
The per-epoch snapshots (results/logs/<run>/weights/epochN.pt) keep the full
training state. This script swaps in the newest complete snapshot when
last.pt is broken, so resume continues the exact optimizer/LR schedule.

Run by 12_resume_merged_v2.bat before training. Safe to run repeatedly.
"""

from __future__ import annotations

import csv
import re
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "models" / "checkpoints"
CKPT = CKPT_DIR / "last.pt"
RUN_DIR = ROOT / "results" / "logs" / "merged_v2"
WEIGHTS_DIR = RUN_DIR / "weights"
DATA_YAML = ROOT / "medicine_merged_v2" / "data.yaml"


def newest_complete_snapshot() -> tuple[int, Path] | None:
    """Return (zero_based_epoch, path) of the newest epoch*.pt with optimizer."""
    best = None
    for p in WEIGHTS_DIR.glob("epoch*.pt"):
        m = re.match(r"epoch(\d+)\.pt$", p.name)
        if not m:
            continue
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
        except Exception:
            continue
        if not ck.get("optimizer") or ck.get("epoch", -1) < 0:
            continue
        ep = int(ck["epoch"])
        if best is None or ep > best[0]:
            best = (ep, p)
    return best


def completed_epochs_1based() -> int:
    csv_path = RUN_DIR / "results.csv"
    if not csv_path.exists():
        return 0
    last = 0
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                last = max(last, int(float(row["epoch"])))
            except (KeyError, ValueError):
                pass
    return last


def main() -> int:
    if not CKPT.exists():
        print("[repair] no last.pt -> fresh start, nothing to repair")
        return 0

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    epoch = ck.get("epoch", -1)
    has_opt = bool(ck.get("optimizer"))
    has_ema = bool(ck.get("ema"))
    print(f"[repair] current last.pt: epoch={epoch}, optimizer={has_opt}, ema={has_ema}")
    done = completed_epochs_1based()

    if epoch >= 0 and has_opt and has_ema:
        print(f"[repair] OK, completed {done} epochs; resume starts at epoch {epoch + 2} (1-based)")
    else:
        snap = newest_complete_snapshot()
        if snap is None:
            print("[repair] WARN: no complete epoch*.pt snapshot found; resume may restart an epoch")
        else:
            snap_ep, snap_path = snap
            backup = CKPT_DIR / "last_stripped_backup.pt"
            if not backup.exists():
                shutil.copy2(CKPT, backup)
            tmp = CKPT.with_suffix(".pt.tmp")
            shutil.copy2(snap_path, tmp)
            tmp.replace(CKPT)
            print(f"[repair] restored {snap_path.name} (epoch={snap_ep}, optimizer+ema) -> last.pt")
            print(f"[repair] resume starts at epoch {snap_ep + 2} (1-based)")

    # Keep checkpoint's stored data path on this machine.
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    args = ck.get("train_args")
    if isinstance(args, dict) and DATA_YAML.exists():
        args["data"] = str(DATA_YAML)
        ck["train_args"] = args
        torch.save(ck, CKPT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
