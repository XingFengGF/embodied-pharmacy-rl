# -*- coding: utf-8 -*-
"""GPU YOLO inference worker (run with the CUDA-enabled YOLO venv python).

The training environment runs in the motrixsim venv whose onnxruntime is CPU-only, so this
worker hosts the detector on the GPU and serves raw forward passes over a local TCP socket
to `perception_yolo.OnnxYolo` (set YOLO_GPU_ENDPOINT).

Batching:
  * a client may send several images in one request (the env sends both wrist cameras together)
  * requests from all parallel env processes are collected in a queue and merged into one
    batched GPU forward (micro-batching, YOLO_BATCH_MAX / YOLO_BATCH_WAIT_MS)

Protocol (all big-endian uint32 headers + float32 payloads):
  request : n_images, then n_images x (nbytes, image (1,3,640,640))
  response: n_results, then n_results x (nbytes, output row (1,C,N))

  *.torchscript -> torch.jit on CUDA (torch cu128 works with the RTX 5060 driver)
  *.onnx        -> onnxruntime CUDAExecutionProvider if it is actually available

Usage: <yolo_venv>/python yolo_gpu_worker.py <model.torchscript|model.onnx> [port]
"""
import os
import queue
import socket
import struct
import sys
import threading
import time

import numpy as np


def recv_exact(c, n):
    buf = bytearray()
    while len(buf) < n:
        d = c.recv(n - len(buf))
        if not d:
            raise EOFError('peer closed')
        buf += d
    return bytes(buf)


def main():
    # the model path is passed through the environment: non-ASCII paths get mangled when passed
    # as a command line argument on Windows (PowerShell/ANSI code page)
    model_path = os.environ.get('YOLO_MODEL_PATH') or sys.argv[1]
    port = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 47811
    batch_max = max(1, int(os.environ.get('YOLO_BATCH_MAX', '12')))
    batch_wait = max(0.0, float(os.environ.get('YOLO_BATCH_WAIT_MS', '3.0'))) / 1000.0
    if model_path.lower().endswith('.torchscript'):
        import shutil
        import tempfile
        import torch
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # torch's C++ loader uses a narrow fopen: a non-ASCII path fails with errno 2, so load
        # through an ASCII temporary copy
        try:
            model_path.encode('ascii')
            load_path = model_path
        except UnicodeEncodeError:
            load_path = os.path.join(tempfile.gettempdir(), 'yolo_gpu_model.torchscript')
            if not os.path.isfile(load_path) or os.path.getsize(load_path) != os.path.getsize(model_path):
                shutil.copyfile(model_path, load_path)
        net = torch.jit.load(load_path, map_location=dev).eval()

        def fwd(x):
            with torch.inference_mode():
                y = net(torch.from_numpy(x).to(dev))
                if isinstance(y, (tuple, list)):
                    y = y[0]
                return y.float().cpu().numpy()
        tag = 'torch-%s %s' % (dev.type, torch.__version__)
    else:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(model_path, sess_options=opts,
                                    providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        inp = sess.get_inputs()[0].name

        def fwd(x):
            return sess.run(None, {inp: x})[0]
        tag = 'ort-%s %s' % (sess.get_providers()[0], ort.__version__)
    # warm up CUDA kernels (batch 1 and batch 4) so the first real request is not delayed
    try:
        fwd(np.zeros((1, 3, 640, 640), dtype=np.float32))
        fwd(np.zeros((4, 3, 640, 640), dtype=np.float32))
    except Exception as exc:
        print('warmup failed: %r' % (exc,), flush=True)
    print('READY ' + tag + ' batch_max=%d' % batch_max, flush=True)

    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(('127.0.0.1', port))
    srv.listen(64)
    q = queue.Queue()
    stats = {'n': 0, 'req': 0, 'img': 0}
    last_good = [None]

    def reader(c):
        try:
            while True:
                nimg = struct.unpack('>I', recv_exact(c, 4))[0]
                arrs = []
                for _ in range(nimg):
                    nb = struct.unpack('>I', recv_exact(c, 4))[0]
                    buf = recv_exact(c, nb)
                    arrs.append(np.frombuffer(buf, dtype=np.float32).reshape(1, 3, 640, 640))
                if arrs:
                    q.put((c, arrs))
        except Exception:
            pass
        finally:
            try:
                c.close()
            except Exception:
                pass

    def infer_loop():
        while True:
            item = q.get()
            batch = [item]
            n_img = len(item[1])
            t_end = time.time() + batch_wait
            while n_img < batch_max:
                to = t_end - time.time()
                if to <= 0:
                    break
                try:
                    nxt = q.get(timeout=to)
                except queue.Empty:
                    break
                if n_img + len(nxt[1]) > batch_max and batch:
                    q.put(nxt)      # keep the batch bounded; serve this one next round
                    break
                batch.append(nxt)
                n_img += len(nxt[1])
            xs, owners = [], []      # owners: (conn, start, count)
            for c, arrs in batch:
                owners.append((c, len(xs), len(arrs)))
                xs.extend(arrs)
            rows = None
            try:
                x = np.concatenate(xs, axis=0) if len(xs) > 1 else xs[0]
                y = np.ascontiguousarray(fwd(x), dtype=np.float32)
                rows = [np.ascontiguousarray(y[i:i + 1]) for i in range(len(xs))]
            except Exception as exc:
                print('batch forward failed (%d): %r -> fallback single' % (len(xs), exc), flush=True)
                rows = []
                for xi in xs:
                    try:
                        rows.append(np.ascontiguousarray(fwd(xi), dtype=np.float32))
                    except Exception:
                        rows.append(None)
            # one row per image is always sent (the client reads exactly `cnt` rows): if a single
            # forward failed, substitute another row of this batch, else the last good row, else
            # an empty array (decodes to "no detections") so the stream never desynchronises
            fallback = next((r for r in rows if r is not None), None)
            if fallback is None:
                fallback = last_good[0]
            if fallback is None:
                fallback = np.zeros(0, dtype=np.float32)
            else:
                last_good[0] = fallback
            for c, start, cnt in owners:
                try:
                    parts = [struct.pack('>I', cnt)]
                    for i in range(start, start + cnt):
                        row = rows[i]
                        if row is None:
                            row = fallback
                        parts.append(struct.pack('>I', row.nbytes) + np.ascontiguousarray(row).tobytes())
                    c.sendall(b''.join(parts))
                except Exception:
                    pass
            stats['n'] += 1
            stats['req'] += len(batch)
            stats['img'] += len(xs)
            if stats['n'] % 500 == 0:
                print('batches=%d requests=%d images=%d avg_batch=%.2f imgs/req=%.2f' % (
                    stats['n'], stats['req'], stats['img'], stats['img'] / float(stats['n']),
                    stats['img'] / float(stats['req'])), flush=True)

    threading.Thread(target=infer_loop, daemon=True).start()
    while True:
        c, _ = srv.accept()
        try:
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass
        threading.Thread(target=reader, args=(c,), daemon=True).start()


if __name__ == '__main__':
    main()
