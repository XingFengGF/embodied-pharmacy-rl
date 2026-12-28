#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Multi-threaded segmented downloader for a Roboflow dataset zip.

Bypasses single-connection proxy throttling by using N parallel HTTP Range
requests. Supports resume: each segment is a .partNN file; re-running only
downloads missing/incomplete parts. Writes progress to _progress.txt.

Usage:
  python pipeline/fast_download.py --url "<signed-url>" --out <target.zip> --size <bytes>
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

SEG = 512 * 1024  # 512KB per segment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--progress", default="")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = args.size
    nseg = (total + SEG - 1) // SEG
    prog = Path(args.progress) if args.progress else out.parent / "_progress.txt"

    sess = requests.Session()
    sess.trust_env = False  # bypass proxy (single connection was throttled)
    adapters = {}
    from requests.adapters import HTTPAdapter
    sess.mount("http<LOCAL_PATH>", HTTPAdapter(pool_connections=args.threads, pool_maxsize=args.threads))
    sess.mount("htt<LOCAL_PATH>", HTTPAdapter(pool_connections=args.threads, pool_maxsize=args.threads))

    def fetch(i):
        part = out.parent / f"{out.name}.part{i:04d}"
        start = i * SEG
        end = min(start + SEG, total) - 1
        want = end - start + 1
        if part.exists() and part.stat().st_size == want:
            return want, True  # already done
        for attempt in range(5):
            try:
                r = sess.get(args.url, headers={"Range": f"bytes={start}-{end}"}, timeout=40)
                if r.status_code == 206 and len(r.content) == want:
                    part.write_bytes(r.content)
                    return want, False
                if r.status_code == 200:
                    # server ignored Range -> can't segment; abort loudly
                    return -1, False
            except Exception:
                time.sleep(1)
        return 0, False

    done_bytes = 0
    t0 = time.time()
    completed = 0
    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        futs = {ex.submit(fetch, i): i for i in range(nseg)}
        for fut in as_completed(futs):
            got, cached = fut.result()
            if got < 0:
                prog.write_text("ERROR: server ignored Range header; segmentation impossible\n", encoding="utf-8")
                print("ERROR: server ignored Range", flush=True)
                return 3
            completed += 1
            # recompute done from parts for accuracy
            done_bytes = sum(
                p.stat().st_size for p in out.parent.glob(f"{out.name}.part*")
            )
            pct = done_bytes / total * 100
            elapsed = time.time() - t0
            speed = done_bytes / elapsed / 1024 / 1024 if elapsed > 0 else 0
            line = (f"进度 {pct:5.1f}% | {done_bytes/1048576:6.1f} / {total/1048576:.1f} MB "
                    f"| {speed:.2f} MB/s | 分段 {completed}/{nseg} | 已用 {elapsed:.0f}s")
            prog.write_text(line + "\n", encoding="utf-8")
            if completed % 20 == 0 or completed == nseg:
                print(line, flush=True)

    # verify all parts then merge
    missing = []
    for i in range(nseg):
        part = out.parent / f"{out.name}.part{i:04d}"
        start = i * SEG
        want = min(start + SEG, total) - start
        if not part.exists() or part.stat().st_size != want:
            missing.append(i)
    if missing:
        prog.write_text(f"INCOMPLETE: {len(missing)} parts missing\n", encoding="utf-8")
        print(f"INCOMPLETE: {len(missing)} parts missing", flush=True)
        return 2

    with out.open("wb") as w:
        for i in range(nseg):
            part = out.parent / f"{out.name}.part{i:04d}"
            w.write(part.read_bytes())
    final = out.stat().st_size
    prog.write_text(f"DONE | {final} bytes | expected {total}\n", encoding="utf-8")
    print(f"DONE: {final} bytes (expected {total})", flush=True)
    # cleanup parts
    for i in range(nseg):
        (out.parent / f"{out.name}.part{i:04d}").unlink(missing_ok=True)
    return 0 if final == total else 4


if __name__ == "__main__":
    raise SystemExit(main())
