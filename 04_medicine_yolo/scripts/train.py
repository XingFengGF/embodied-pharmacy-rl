#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YOLO11 multi-class medicine detection training with safe pause / auto-resume.

Only object detection is trained here (4 classes). OCR, barcode decoding,
RGB-D and robot control are intentionally out of scope.

Pause / resume design:
  * Double-click "2_暂停训练.bat" (or create runtime/pause.flag) to request a pause.
  * The trainer detects the flag at a batch/epoch boundary, finishes the current
    epoch, saves best.pt + last.pt (with optimizer/EMA/epoch state) and exits cleanly.
  * Double-click "1_启动训练.bat" again to resume from last.pt automatically.
  * Ctrl+C is mapped to the same graceful pause (never kills mid-epoch).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime"
PAUSE_FLAG = RUNTIME / "pause.flag"
STATUS_FILE = RUNTIME / "status.json"
HISTORY_FILE = ROOT / "models" / "checkpoints" / "run_history.jsonl"
CKPT_DIR = ROOT / "models" / "checkpoints"
LOG_DIR = ROOT / "results" / "logs"
PRETRAINED_DIR = ROOT / "models" / "pretrained"


class Tee:
    """Mirror stdout/stderr to a UTF-8 log file while printing to console."""

    def __init__(self, path: Path):
        self.file = path.open("a", encoding="utf-8", buffering=1)

    def write(self, data: str) -> int:
        try:
            self.file.write(data)
        except Exception:
            pass
        return sys.__stdout__.write(data)

    def flush(self) -> None:
        self.file.flush()
        sys.__stdout__.flush()

    def isatty(self) -> bool:
        return False


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def write_status(reset: bool = False, **fields) -> None:
    RUNTIME.mkdir(parents=True, exist_ok=True)
    data = {}
    if not reset and STATUS_FILE.exists():
        try:
            data = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data.update(fields)
    data["updated_at"] = now_iso()
    tmp = STATUS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATUS_FILE)


def log_history(event: str, **fields) -> None:
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    rec = {"time": now_iso(), "event": event, **fields}
    with HISTORY_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def ensure_pretrained(weights: str) -> str:
    """Prefer a local copy of pretrained weights so a new PC works offline."""
    if not weights.endswith(".pt"):
        return weights
    local = PRETRAINED_DIR / Path(weights).name
    if local.is_file():
        return str(local)
    if Path(weights).is_file():
        return weights
    # Ultralytics can download automatically when online.
    return weights


def is_oom(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg or "oom" in msg


def sync_checkpoints(run_dir: Path, ckpt_dir: Path | None = None) -> None:
    """Copy latest weights from Ultralytics run dir to stable paths for bat scripts."""
    target_dir = ckpt_dir or CKPT_DIR
    wdir = run_dir / "weights"
    if not wdir.is_dir():
        return
    for name in ("best.pt", "last.pt"):
        src = wdir / name
        if src.is_file():
            dst = target_dir / name
            tmp = dst.with_suffix(".pt.tmp")
            shutil.copy2(src, tmp)
            tmp.replace(dst)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train 4-class YOLO11 medicine detector")
    parser.add_argument("--config", default=str(ROOT / "configs" / "train_config.yaml"))
    parser.add_argument("--data", default=str(ROOT / "configs" / "data.yaml"))
    parser.add_argument("--model", default=None, help="e.g. yolo11s.pt / yolo11n.pt / path to .pt")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None, help="0 = auto: 8 -> 4 -> 2 -> 1")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--fresh", action="store_true", help="ignore last.pt and start from pretrained weights")
    parser.add_argument("--name", default=None, help="run name under results/logs")
    parser.add_argument("--ckpt-dir", default=None, help="checkpoint directory (default: models/checkpoints)")
    args = parser.parse_args()
    ckpt_dir = Path(args.ckpt_dir).resolve() if args.ckpt_dir else CKPT_DIR

    cfg = {}
    if Path(args.config).is_file():
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}

    model_name = args.model or cfg.get("model", "yolo11s.pt")
    epochs = args.epochs or int(cfg.get("epochs", 100))
    imgsz = args.imgsz or int(cfg.get("imgsz", 640))
    batch = args.batch if args.batch is not None else int(cfg.get("batch", 8))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    device = args.device or str(cfg.get("device", 0))
    workers = args.workers if args.workers is not None else int(cfg.get("workers", 2))
    patience = int(cfg.get("patience", 0))
    optimizer = str(cfg.get("optimizer", "auto"))
    lr0 = float(cfg.get("lr0", 0.01))
    cos_lr = bool(cfg.get("cos_lr", True))
    close_mosaic = int(cfg.get("close_mosaic", 10))

    RUNTIME.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    PAUSE_FLAG.unlink(missing_ok=True)

    # Environment report (no blind reinstall).
    import torch
    import ultralytics

    env_info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_compiled": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "ultralytics": ultralytics.__version__,
    }
    print("=== Environment ===", flush=True)
    for k, v in env_info.items():
        print(f"  {k}: {v}", flush=True)

    last_ckpt = ckpt_dir / "last.pt"
    resume = (not args.fresh) and last_ckpt.is_file()
    weights = str(last_ckpt) if resume else ensure_pretrained(model_name)
    data_path = str(ROOT / args.data) if not Path(args.data).is_absolute() else args.data

    # On resume without an explicit --name, reuse the run name stored in the
    # checkpoint so logs / epoch snapshots land in the right folder on any PC.
    resume_name = None
    if resume and not args.name:
        try:
            ck_meta = torch.load(last_ckpt, map_location="cpu", weights_only=False)
            resume_name = (ck_meta.get("train_args") or {}).get("name")
            del ck_meta
        except Exception:
            resume_name = None

    run_name = args.name or resume_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = LOG_DIR / run_name
    log_file = LOG_DIR / f"{run_name}.log"
    tee = Tee(log_file)
    sys.stdout = tee
    sys.stderr = tee

    write_status(
        reset=True,
        state="running",
        pid=os.getpid(),
        run_name=run_name,
        run_dir=str(run_dir),
        log_file=str(log_file),
        weights=weights,
        ckpt_dir=str(ckpt_dir),
        data=data_path,
        resuming=resume,
        model=model_name,
        epochs=epochs,
        imgsz=imgsz,
        seed=seed,
        device=device,
        env=env_info,
        error=None,
        current_epoch=0,
        live_epoch=0,
        batch=0,
        nb=0,
        overall_pct=0.0,
        epoch_pct=0.0,
        stage="starting",
        best_fitness=0.0,
        metrics={},
        checkpoint=None,
        best=None,
        traceback=None,
    )
    log_history(
        "resume" if resume else "start",
        run_name=run_name,
        weights=weights,
        epochs=epochs,
        imgsz=imgsz,
        seed=seed,
        env=env_info,
    )
    print(f"[train] {'RESUME from' if resume else 'START with'} {weights}", flush=True)
    print(f"[train] log -> {log_file}", flush=True)
    print("[train] Double-click '2_暂停训练.bat' to pause safely at the next epoch boundary.", flush=True)

    # Graceful Ctrl+C: request pause instead of abrupt termination.
    def _sigint_handler(signum, frame):
        PAUSE_FLAG.touch(exist_ok=True)
        print("\n[train] Ctrl+C received -> graceful pause requested.", flush=True)

    signal.signal(signal.SIGINT, _sigint_handler)

    from ultralytics import YOLO

    pause_requested = {"value": False}
    run_started = time.time()
    progress = {"batch": 0, "nb": 0, "epoch_started": run_started}

    def check_pause(trainer, at_epoch: bool = False):
        if PAUSE_FLAG.is_file() and not pause_requested["value"]:
            pause_requested["value"] = True
            print("[train] PAUSE flag detected -> finishing current epoch and saving checkpoint...", flush=True)
            write_status(state="pausing")
        if pause_requested["value"]:
            # Ultralytics 8.3.x exposes trainer.stop: setting it at an epoch
            # boundary still runs validation + save_model() before breaking,
            # so optimizer / EMA / epoch state are preserved for exact resume.
            trainer.stop = True

    def on_epoch_start(trainer):
        ep = int(getattr(trainer, "epoch", 0)) + 1
        nb = int(getattr(trainer, "nb", 0) or len(getattr(trainer, "train_loader", []) or []))
        progress["batch"] = 0
        progress["nb"] = max(0, nb)
        progress["epoch_started"] = time.time()
        overall = 100.0 * max(0, ep - 1) / max(1, epochs)
        write_status(
            stage="train",
            live_epoch=ep,
            batch=0,
            nb=progress["nb"],
            current_epoch=ep - 1,
            overall_pct=round(overall, 2),
            epoch_pct=0.0,
            elapsed_sec=round(time.time() - run_started, 1),
        )

    def on_batch_end(trainer):
        check_pause(trainer, at_epoch=False)
        progress["batch"] += 1
        b = progress["batch"]
        nb = progress["nb"] or int(getattr(trainer, "nb", 0) or 0)
        progress["nb"] = nb
        if nb <= 0 or (b % 5 != 0 and b != nb):
            return
        ep = int(getattr(trainer, "epoch", 0)) + 1
        elapsed_epoch = max(0.001, time.time() - progress["epoch_started"])
        speed = b / elapsed_epoch
        eta_epoch = max(0.0, (nb - b) / speed) if speed > 0 else 0.0
        epoch_avg = elapsed_epoch / max(1, b)
        eta_total = eta_epoch + max(0, epochs - ep) * epoch_avg * nb
        overall = 100.0 * ((ep - 1) + b / nb) / max(1, epochs)
        write_status(
            stage="train",
            live_epoch=ep,
            batch=b,
            nb=nb,
            current_epoch=ep - 1,
            overall_pct=round(overall, 2),
            epoch_pct=round(100.0 * b / nb, 1),
            batch_speed=round(speed, 2),
            eta_epoch_sec=round(eta_epoch, 1),
            eta_total_sec=round(eta_total, 1),
            elapsed_sec=round(time.time() - run_started, 1),
        )

    def on_epoch_end(trainer):
        sync_checkpoints(run_dir, ckpt_dir)
        results = getattr(trainer, "metrics", {}) or {}
        ep_done = int(getattr(trainer, "epoch", 0)) + 1
        overall = 100.0 * ep_done / max(1, epochs)
        write_status(
            current_epoch=ep_done,
            live_epoch=ep_done,
            stage="epoch_end",
            batch=progress["nb"],
            nb=progress["nb"],
            overall_pct=round(overall, 2),
            epoch_pct=100.0,
            elapsed_sec=round(time.time() - run_started, 1),
            best_fitness=float(getattr(trainer, "best_fitness", 0.0) or 0.0),
            metrics=results if isinstance(results, dict) else {},
        )
        check_pause(trainer, at_epoch=True)

    batch_candidates = [batch] if batch > 0 else [8, 4, 2, 1]
    last_error = None

    for try_batch in batch_candidates:
        try:
            pause_requested["value"] = False
            model = YOLO(weights)
            model.add_callback("on_train_epoch_start", on_epoch_start)
            model.add_callback("on_train_batch_end", on_batch_end)
            model.add_callback("on_train_epoch_end", on_epoch_end)

            kwargs = dict(
                data=data_path,
                epochs=epochs,
                imgsz=imgsz,
                batch=try_batch,
                seed=seed,
                device=device,
                workers=workers,
                patience=patience,
                optimizer=optimizer,
                lr0=lr0,
                cos_lr=cos_lr,
                close_mosaic=close_mosaic,
                project=str(LOG_DIR),
                name=run_name,
                exist_ok=True,
                save=True,
                save_period=1,
                resume=resume,
                plots=True,
                verbose=True,
            )
            print(f"[train] batch={try_batch}, imgsz={imgsz}, epochs={epochs}", flush=True)
            model.train(**kwargs)
            sync_checkpoints(run_dir, ckpt_dir)
            PAUSE_FLAG.unlink(missing_ok=True)

            if pause_requested["value"]:
                write_status(state="paused", stage="paused", checkpoint=str(last_ckpt), best=str(ckpt_dir / "best.pt"))
                log_history("pause", run_name=run_name, epoch=int(getattr(model.trainer, "epoch", 0)) + 1)
                print("[train] PAUSED. Checkpoint saved. Run '1_启动训练.bat' to continue.", flush=True)
            else:
                write_status(
                    state="finished",
                    stage="finished",
                    current_epoch=epochs,
                    live_epoch=epochs,
                    overall_pct=100.0,
                    checkpoint=str(last_ckpt),
                    best=str(ckpt_dir / "best.pt"),
                    elapsed_sec=round(time.time() - run_started, 1),
                )
                log_history("finish", run_name=run_name, epochs=epochs, imgsz=imgsz, batch=try_batch)
                print("[train] FINISHED. best.pt / last.pt are in %s" % ckpt_dir, flush=True)
            return 0

        except Exception as exc:  # noqa: BLE001
            last_error = exc
            traceback.print_exc()
            # Keep models/checkpoints in sync even on a mid-run crash so the
            # next launch resumes from the newest epoch, not a stale copy.
            try:
                sync_checkpoints(run_dir, ckpt_dir)
            except Exception:
                pass
            if is_oom(exc) and try_batch > 1:
                print(f"[train] OOM at batch={try_batch}; falling back to smaller batch.", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            write_status(state="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
            log_history("error", run_name=run_name, error=str(exc))
            print(f"[train] FAILED: {exc}", flush=True)
            return 1

    write_status(state="error", error=f"OOM even at batch=1: {last_error}")
    print("[train] FAILED: out of memory even at batch=1.", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
