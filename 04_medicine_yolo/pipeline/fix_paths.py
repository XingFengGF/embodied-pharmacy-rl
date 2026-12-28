"""Make the project relocatable: heal absolute paths for the current machine.

Everything here is idempotent and safe to run before every launch:

  1. .venv/pyvenv.cfg      -> point `home` to runtime/python312 inside THIS folder
  2. */data.yaml           -> rewrite the `path:` line of every merged dataset
  3. runtime/status.json   -> localize stale absolute paths of a previous location
  4. models/checkpoints/*.pt  (only with --ckpt, needs torch)
                           -> rewrite train_args data/project/save_dir/model/resume

Typical use:
  * stdlib only (works even when .venv is broken):
        runtime\\python312\\python.exe pipeline\\fix_paths.py
  * full repair (also checkpoints), called by the training bats:
        "%PY%" pipeline\\fix_paths.py --ckpt

Exits 0 even when a step is skipped, so it never blocks a launch by itself.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV_CFG = ROOT / ".venv" / "pyvenv.cfg"
RUNTIME = ROOT / "runtime" / "python312"
STATUS_FILE = ROOT / "runtime" / "status.json"
CKPT_DIR = ROOT / "models" / "checkpoints"

# Absolute path that ends at the old project folder name (any drive/letter).
_ABS = re.compile(r"^[A-Za-z]:[\\/].*?medicine_yolo(?=$|[\\/])", re.IGNORECASE)


def _say(msg: str) -> None:
    print(f"[fix_paths] {msg}", flush=True)


def _localize_str(value: str) -> str:
    """Rewrite an old absolute path under .../medicine_yolo to THIS folder."""
    m = _ABS.match(value)
    if not m:
        return value
    rest = value[m.end():]
    return str(ROOT) + rest.replace("/", "\\")


def fix_venv_cfg() -> bool:
    """Point .venv/pyvenv.cfg at runtime/python312 inside THIS folder."""
    venv_dir = ROOT / ".venv"
    exe = RUNTIME / "python.exe"
    if not venv_dir.is_dir() or not exe.is_file():
        return False
    text = (
        f"home = {RUNTIME}\n"
        "include-system-site-packages = false\n"
        "version = 3.12.10\n"
        f"executable = {exe}\n"
        f"command = {exe} -m venv {venv_dir}\n"
    )
    old = ""
    if VENV_CFG.is_file():
        old = VENV_CFG.read_text(encoding="utf-8", errors="replace")
    if old.replace("\r\n", "\n") != text:
        VENV_CFG.write_text(text, encoding="utf-8")
        _say(f".venv/pyvenv.cfg -> {RUNTIME}")
        return True
    return False


def fix_data_yamls() -> bool:
    """Rewrite the `path:` line of every merged dataset data.yaml in this folder."""
    changed = False
    for yml in sorted(ROOT.glob("*/data.yaml")):
        if yml.parent.name in {"configs", ".venv", "wheels"}:
            continue
        try:
            lines = yml.read_text(encoding="utf-8").splitlines()
        except Exception:
            continue
        want = f"path: {yml.parent.as_posix()}"
        out = []
        touched = False
        for line in lines:
            if line.strip().startswith("path:"):
                if line.strip() != want:
                    touched = True
                out.append(want)
            else:
                out.append(line)
        if touched:
            yml.write_text("\n".join(out) + "\n", encoding="utf-8")
            _say(f"{yml.relative_to(ROOT)} path -> {yml.parent.as_posix()}")
            changed = True
    return changed


def _localize_value(value):
    if isinstance(value, str):
        return _localize_str(value)
    if isinstance(value, list):
        return [_localize_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _localize_value(v) for k, v in value.items()}
    return value


def fix_status() -> bool:
    """Localize stale absolute paths in runtime/status.json (for the monitor)."""
    if not STATUS_FILE.is_file():
        return False
    try:
        data = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return False
    fixed = _localize_value(data)
    if fixed == data:
        return False
    text = json.dumps(fixed, ensure_ascii=False, indent=2)
    STATUS_FILE.write_text(text, encoding="utf-8")
    _say("runtime/status.json paths localized")
    return True


def _localize_train_args(args: dict) -> list[str]:
    """Pin checkpoint train_args to this copy of the project."""
    changed: list[str] = []
    logs_dir = ROOT / "results" / "logs"
    name = args.get("name") or ""
    for key in ("data", "project", "save_dir", "model", "resume"):
        val = args.get(key)
        if not isinstance(val, str) or not val:
            continue
        new = _localize_str(val)
        if key == "data":
            cand = Path(new)
            if not cand.is_file():
                parent_name = Path(val.replace("\\", "/")).parent.name
                alt = ROOT / parent_name / "data.yaml"
                if alt.is_file():
                    new = str(alt)
        elif key == "project":
            new = str(logs_dir)
        elif key == "save_dir":
            new = str(logs_dir / name) if name else str(logs_dir)
        elif key in ("model", "resume"):
            local = CKPT_DIR / Path(val.replace("\\", "/")).name
            if local.is_file():
                new = str(local)
        if new != val:
            args[key] = new
            changed.append(key)
    return changed


def fix_checkpoints() -> bool:
    """Rewrite stale paths stored inside models/checkpoints/*.pt (needs torch)."""
    try:
        import torch
    except Exception as exc:  # torch not installed yet (fresh setup)
        _say(f"torch unavailable, skip checkpoint repair ({exc})")
        return False
    if not CKPT_DIR.is_dir():
        return False
    changed_any = False
    # Only the two active weights: backup_*.pt / snapshot files are left untouched.
    for p in [CKPT_DIR / "last.pt", CKPT_DIR / "best.pt"]:
        if not p.is_file():
            continue
        try:
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as exc:
            _say(f"WARN cannot read {p.name}: {exc}")
            continue
        if not isinstance(ckpt, dict):
            continue
        args = ckpt.get("train_args")
        if not isinstance(args, dict):
            continue
        changed = _localize_train_args(args)
        if changed:
            ckpt["train_args"] = args
            tmp = p.with_suffix(".pt.fixtmp")
            torch.save(ckpt, tmp)
            tmp.replace(p)
            _say(f"{p.name}: updated train_args ({', '.join(changed)})")
            changed_any = True
        del ckpt
    return changed_any


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    fix_venv_cfg()
    fix_data_yamls()
    fix_status()
    if "--ckpt" in argv:
        fix_checkpoints()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
