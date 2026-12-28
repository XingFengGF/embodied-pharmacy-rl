"""Backward-compatible wrapper around pipeline/fix_paths.py.

Old versions of 11_train_merged_v2.bat / 12_resume_merged_v2.bat called this
script. It now delegates to the generic path healer, which fixes:
  - .venv/pyvenv.cfg         (points to runtime/python312 in THIS folder)
  - medicine_merged*/data.yaml (`path:` line for the current drive/folder)
  - runtime/status.json      (stale paths from the previous location)
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fix_paths  # noqa: E402


def main() -> int:
    return fix_paths.main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
