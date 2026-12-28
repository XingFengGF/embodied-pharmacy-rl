#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download public Roboflow medicine datasets via the official SDK/API.

SECURITY:
  - API key is read ONLY from the environment variable ROBOFLOW_API_KEY.
    It is never hardcoded, never printed, never written to any file.
  - Does not bypass access restrictions or license requirements.

Usage:
  export ROBOFLOW_API_KEY="..."          # set in shell first
  python pipeline/download_roboflow.py --probe    # probe metadata only, no download
  python pipeline/download_roboflow.py --download # download selected datasets

If ROBOFLOW_API_KEY is missing, the script exits with a clear message and
records the failure honestly (no fake success).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import traceback
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent
META_DIR = PIPELINE / "metadata"
RAW_ZIPS = PIPELINE / "raw_zips"
DATASETS = PIPELINE / "datasets"
META_DIR.mkdir(parents=True, exist_ok=True)
RAW_ZIPS.mkdir(parents=True, exist_ok=True)
DATASETS.mkdir(parents=True, exist_ok=True)

# Dataset registry parsed from the user-provided Roboflow Universe URLs.
# workspace / project / version (version=None -> let SDK resolve latest)
DATASET_SPECS = [
    {
        "key": "A",
        "name": "Medicine Packages 2",
        "workspace": "medicine-packages-ocr",
        "project": "medicine-packages-2-zoyqb",
        "version": None,
        "purpose": "药盒检测 (medicine_box)",
        "url": "https://universe.roboflow.com/medicine-packages-ocr/medicine-packages-2-zoyqb",
    },
    {
        "key": "B",
        "name": "Medicine Bottle Dataset",
        "workspace": "yeah-l76mr",
        "project": "medicine_bottle_dataset",
        "version": 9,
        "purpose": "药瓶检测 (medicine_bottle)",
        "url": "https://universe.roboflow.com/yeah-l76mr/medicine_bottle_dataset/dataset/9",
    },
    {
        "key": "C",
        "name": "Medicine Packaging",
        "workspace": "fyp-hdzz0",
        "project": "medicine-packaging",
        "version": None,
        "purpose": "补充药品包装",
        "url": "https://universe.roboflow.com/fyp-hdzz0/medicine-packaging",
    },
    {
        "key": "D",
        "name": "Medicine Bottle",
        "workspace": "littlefish-qbbgg",
        "project": "medicine-bottle-bdfhz",
        "version": None,
        "purpose": "补充药瓶",
        "url": "https://universe.roboflow.com/littlefish-qbbgg/medicine-bottle-bdfhz",
    },
]


def get_api_key() -> str:
    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not key:
        return ""
    return key


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def probe_one(rf, spec: dict) -> dict:
    """Probe a single dataset's metadata. Does NOT download images."""
    rec = {
        "key": spec["key"],
        "name": spec["name"],
        "url": spec["url"],
        "workspace": spec["workspace"],
        "project": spec["project"],
        "requested_version": spec["version"],
        "purpose": spec["purpose"],
        "probed_at": now(),
        "status": "unknown",
    }
    try:
        ws = rf.workspace(spec["workspace"])
        proj = ws.project(spec["project"])
        versions = proj.versions()
        rec["available_versions"] = [str(v.version) for v in versions]
        # pick requested version or latest
        ver = spec["version"]
        if ver is None and versions:
            ver = versions[0].version
        rec["selected_version"] = str(ver)
        v = proj.version(ver)
        rec["version"] = str(v.version)
        rec["image_count"] = getattr(v, "images", None)
        rec["is_public"] = getattr(v, "public", None)
        rec["split_sizes"] = getattr(v, "splits", None)
        # classes live on the project object: {name: count}
        cd = getattr(proj, "classes", {}) or {}
        rec["classes"] = list(cd.keys())
        rec["class_counts"] = cd
        rec["num_classes"] = len(cd)
        # license: try SDK helper, else mark as not returned by API
        lic = None
        try:
            info = proj.get_version_information(ver) or {}
            if isinstance(info, dict):
                lic = info.get("license") or info.get("licenseName") or info.get("license_name")
        except Exception:
            pass
        rec["license"] = lic if lic else "NOT_RETURNED_BY_API (confirm on Roboflow Universe page)"
        rec["license_url"] = spec["url"]
        rec["status"] = "ok"
    except Exception as exc:
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def download_one(rf, spec: dict, rec: dict) -> dict:
    """Download one dataset in YOLO11 format, preserving the original zip."""
    out = dict(rec)
    out["download_at"] = now()
    if rec.get("status") != "ok":
        out["download_status"] = "skipped_probe_failed"
        return out
    try:
        ws = rf.workspace(spec["workspace"])
        proj = ws.project(spec["project"])
        ver = rec.get("selected_version")
        v = proj.version(ver)
        target = DATASETS / f"{spec['key']}_{spec['project']}"
        # location=target makes SDK write the dataset there; it also keeps the zip.
        # Roboflow's yolov8 export is the standard YOLO .txt format, fully
        # compatible with YOLO11s. Try yolov11 first, fall back to yolov8.
        try:
            ds = v.download(model_format="yolov11", location=str(target), overwrite=True)
        except Exception as e11:
            print(f"   [warn] yolov11 export failed ({e11}); falling back to yolov8", flush=True)
            ds = v.download(model_format="yolov8", location=str(target), overwrite=True)
        out["download_status"] = "ok"
        out["local_path"] = str(ds.location)
        out["detected_classes"] = getattr(ds, "classes", None)
    except Exception as exc:
        out["download_status"] = "error"
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()[-1500:]
    return out


def write_json(name: str, payload):
    p = META_DIR / name
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[meta] wrote {p}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe", action="store_true", help="probe metadata only (no download)")
    ap.add_argument("--download", action="store_true", help="download selected datasets")
    ap.add_argument("--only", default="", help="comma-separated dataset keys, e.g. A,B")
    args = ap.parse_args()

    if not args.probe and not args.download:
        ap.error("specify --probe or --download")

    key = get_api_key()
    if not key:
        msg = {
            "checked_at": now(),
            "api_key_present": False,
            "status": "blocked",
            "reason": "ROBOFLOW_API_KEY environment variable is not set.",
            "datasets": [
                {k: s[k] for k in ("key", "name", "url", "purpose")} for s in DATASET_SPECS
            ],
        }
        write_json("download_status.json", msg)
        print("[BLOCKED] ROBOFLOW_API_KEY is NOT set.", flush=True)
        print("Set it first:  export ROBOFLOW_API_KEY=\"your-key\"", flush=True)
        print("No download attempted; nothing was faked.", flush=True)
        return 2

    print(f"[INFO] API key present ({len(key)} chars). Initializing Roboflow SDK...", flush=True)
    try:
        import roboflow
        rf = roboflow.Roboflow(api_key=key)
    except Exception as exc:
        write_json("download_status.json", {
            "checked_at": now(), "api_key_present": True,
            "status": "error", "reason": f"SDK init failed: {exc}",
        })
        print(f"[ERROR] SDK init failed: {exc}", flush=True)
        return 1

    only = {s.strip().upper() for s in args.only.split(",") if s.strip()}
    specs = [s for s in DATASET_SPECS if (not only or s["key"] in only)]

    if args.probe:
        results = []
        for spec in specs:
            print(f"[probe] {spec['key']} {spec['name']} ...", flush=True)
            rec = probe_one(rf, spec)
            results.append(rec)
            print(f"   status={rec['status']} versions={rec.get('available_versions')} "
                  f"imgs={rec.get('image_count')} classes={rec.get('num_classes')}", flush=True)
        write_json("dataset_probe.json", results)
        print("[DONE] probe results -> pipeline/metadata/dataset_probe.json", flush=True)

    if args.download:
        # reuse probe cache if present
        probe_cache = META_DIR / "dataset_probe.json"
        cache = {}
        if probe_cache.exists():
            try:
                for r in json.loads(probe_cache.read_text(encoding="utf-8")):
                    cache[r["key"]] = r
            except Exception:
                pass
        results = []
        for spec in specs:
            rec = cache.get(spec["key"]) or probe_one(rf, spec)
            if rec.get("status") != "ok":
                rec = probe_one(rf, spec)  # re-probe with valid key
            print(f"[download] {spec['key']} {spec['name']} ...", flush=True)
            out = download_one(rf, spec, rec)
            results.append(out)
            print(f"   download_status={out.get('download_status')}", flush=True)
        write_json("download_status.json", {
            "checked_at": now(), "api_key_present": True,
            "status": "done", "datasets": results,
        })
        print("[DONE] download results -> pipeline/metadata/download_status.json", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
