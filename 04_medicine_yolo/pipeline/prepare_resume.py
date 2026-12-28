"""Prepare the paused checkpoint + data.yaml for resume on THIS machine.

Run automatically by 09_resume_merged.bat before training. It makes the
project path-independent: after copying the whole medicine_yolo folder to
another PC (e.g. RTX 5060), the data.yaml `path` and the checkpoint's stored
data path are rewritten to the current absolute location.

It also repairs the known ultralytics pause bug where checkpoint['epoch'] is
saved as -1; the true completed-epoch count is read from results.csv.
"""
from pathlib import Path
import csv
import sys
import torch

ROOT = Path(__file__).resolve().parent.parent          # medicine_yolo/
DATA_YAML = ROOT / "medicine_merged" / "data.yaml"
CKPT = ROOT / "models" / "checkpoints" / "last.pt"
RUN_DIR = ROOT / "results" / "logs" / "merged_a_d"
CSV = RUN_DIR / "results.csv"


def true_last_epoch() -> int:
    """Return the highest completed 1-based epoch from results.csv."""
    if not CSV.exists():
        return 0
    last = 0
    with CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                last = max(last, int(float(row["epoch"])))
            except (ValueError, KeyError):
                pass
    return last


def fix_data_yaml() -> None:
    lines = DATA_YAML.read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines:
        if line.strip().startswith("path:"):
            out.append(f"path: {DATA_YAML.parent.as_posix()}")
        else:
            out.append(line)
    DATA_YAML.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"[prepare] data.yaml path -> {DATA_YAML.parent}")


def fix_checkpoint() -> None:
    if not CKPT.exists():
        print("[prepare] no last.pt, skip checkpoint fix (fresh start)")
        return
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    done = true_last_epoch()
    # ultralytics: start_epoch = ckpt['epoch'] + 1 ; csv epoch is 1-based
    ck["epoch"] = max(done - 1, 0)
    args = ck.get("train_args", {})
    if isinstance(args, dict):
        args["data"] = str(DATA_YAML)
        ck["train_args"] = args
    torch.save(ck, CKPT)
    print(f"[prepare] checkpoint epoch -> {ck['epoch']} (resume from {ck['epoch'] + 1})")
    print(f"[prepare] checkpoint data -> {DATA_YAML}")


def main() -> int:
    if not DATA_YAML.exists():
        print(f"[prepare] ERROR: {DATA_YAML} not found. Copy the whole medicine_yolo folder first.", flush=True)
        return 1
    fix_data_yaml()
    fix_checkpoint()
    # Also localize project/save_dir/model inside the checkpoint + venv cfg.
    import fix_paths
    fix_paths.main(["--ckpt"])
    print("[prepare] OK. Ready to resume.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
