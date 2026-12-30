# -*- coding: utf-8 -*-
"""Sensor-only perception pipeline: wrist RGB-D + ONNX YOLO (detection + gripper pose) -> 3D estimates.

This is the ONLY source of object pose / slip information for the policy actor.  It never reads
simulator ground truth (no floatingbase / link pose): it uses rendered camera images, the raycast
depth sensor, camera calibration (from the MJCF) and colour markers, exactly like the real robot
would.  The camera pose itself is FK from the joint encoders + base odometry (legit on hardware).

Models (exported from the trained YOLO weights, see models/yolo/):
  med4_det.onnx      4-class detection: medicine_bottle / medicine_box / medicine_cabinet / robot_gripper
  gripper_pose.onnx  1-class 10-keypoint pose: base, r/l knuckles, fingers, tips, tcp

Pipeline per frame:
  1. YOLO det (640x480 wrist RGB) -> fragment merge (same-class adjacent boxes, e.g. bottle body+cap)
  2. raycast depth (64x48) -> vectorised world point cloud, bbox mask, gripper mask, depth-band filter
  3. known-shape fitting: bottle = PCA axis + cylinder radius offset; box = flat cuboid offset
  4. front direction: green marker pixels -> raycast depth -> vector from centre, orthogonal to up
  5. temporal filter (PerceptionTracker): EMA on matched tracks + short occlusion memory

Run self-test (pick scene, compares against ground truth for diagnostics only):
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts/perception_yolo.py
"""
from __future__ import annotations

import math
import os
import socket
import struct
import time


def _recv_all(sock, n):
    buf = bytearray()
    while len(buf) < n:
        d = sock.recv(n - len(buf))
        if not d:
            raise EOFError('yolo gpu worker closed the connection')
        buf += d
    return bytes(buf)
import sys
import time

import numpy as np
try:
    from PIL import Image
except Exception:  # v6: competition env has no Pillow; _letterbox falls back to NumPy
    Image = None
try:
    from scipy import ndimage
except Exception:  # pragma: no cover
    ndimage = None

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)

DET_ONNX = os.path.join(PROJ, 'models', 'yolo', 'med4_det.onnx')
POSE_ONNX = os.path.join(PROJ, 'models', 'yolo', 'gripper_pose.onnx')
DET_NAMES = ['medicine_bottle', 'medicine_box', 'medicine_cabinet', 'robot_gripper']
try:
    from anti_collapse_cfg import classify_geometry as _classify_geometry
except Exception:  # pragma: no cover
    _classify_geometry = None
# wrist raycast depth intrinsics (from MJCF <raycastcamera name="*_wrist_camera_depth">)
DEPTH_W, DEPTH_H, DEPTH_FX, DEPTH_FY, DEPTH_CX, DEPTH_CY = 64, 48, 50.0, 50.0, 32.0, 24.0

# known object models (metres); the same values are read from the scene manifest on real scenes
BOX_DIMS = (0.10, 0.025, 0.05)          # width X, thickness Y, height Z
BOTTLE_R, BOTTLE_H = 0.020, 0.100       # body radius, total height


def qmat_xyzw(q):
    x, y, z, w = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


def _letterbox(rgb, new=640):
    h, w = rgb.shape[:2]
    r = min(new / h, new / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    if Image is not None:
        res = np.array(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR), dtype=np.float32)
    else:  # NumPy bilinear resize (no Pillow in the competition environment)
        src = np.asarray(rgb, dtype=np.float32)
        ys = np.linspace(0, src.shape[0] - 1, nh)
        xs = np.linspace(0, src.shape[1] - 1, nw)
        y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
        y1, x1 = np.minimum(y0 + 1, src.shape[0] - 1), np.minimum(x0 + 1, src.shape[1] - 1)
        wy = (ys - y0)[:, None, None]; wx = (xs - x0)[None, :, None]
        res = (src[np.ix_(y0, x0)] * (1 - wy) * (1 - wx) + src[np.ix_(y0, x1)] * (1 - wy) * wx +
               src[np.ix_(y1, x0)] * wy * (1 - wx) + src[np.ix_(y1, x1)] * wy * wx).astype(np.float32)
    canvas = np.full((new, new, 3), 114.0, dtype=np.float32)
    top, left = (new - nh) // 2, (new - nw) // 2
    canvas[top:top + nh, left:left + nw] = res
    return (canvas / 255.0).transpose(2, 0, 1)[None].astype(np.float32), r, left, top


def _nms(boxes, scores, iou=0.45):
    idx = np.argsort(-scores)
    keep = []
    while len(idx):
        i = int(idx[0])
        keep.append(i)
        if len(idx) == 1:
            break
        b = boxes[i]
        rest = idx[1:]
        xx1 = np.maximum(b[0], boxes[rest, 0])
        yy1 = np.maximum(b[1], boxes[rest, 1])
        xx2 = np.minimum(b[2], boxes[rest, 2])
        yy2 = np.minimum(b[3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a = (b[2] - b[0]) * (b[3] - b[1])
        ar = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        idx = rest[inter / (a + ar - inter + 1e-9) <= iou]
    return keep


def _box_iou(a, b):
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    ar = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (ar + 1e-9)


def merge_fragments(dets, pad_frac=0.25):
    """Merge same-class adjacent/overlapping YOLO boxes that describe ONE object (e.g. a bottle
    split into body + cap boxes).  Two distinct objects side by side rarely share >65% of their
    projected width AND touch vertically, so the rule is conservative."""
    out = []
    for d in sorted(dets, key=lambda x: -x['conf']):
        merged = False
        for o in out:
            if o['name'] != d['name']:
                continue
            a, b = o['bbox'], d['bbox']
            wa, ha = a[2] - a[0], a[3] - a[1]
            wb, hb = b[2] - b[0], b[3] - b[1]
            if wa <= 0 or ha <= 0 or wb <= 0 or hb <= 0:
                continue
            ov_x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            ov_y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            gap_x = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
            gap_y = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
            vertical_join = ov_x > 0.65 * min(wa, wb) and gap_y < pad_frac * max(ha, hb)
            horizontal_join = ov_y > 0.65 * min(ha, hb) and gap_x < pad_frac * max(wa, wb)
            if _box_iou(a, b) > 0.15 or vertical_join or horizontal_join:
                o['bbox'] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                o['conf'] = max(o['conf'], d['conf'])
                merged = True
                break
        if not merged:
            out.append(dict(d))
    return out


class OnnxYolo:
    """ONNX runtime wrapper for the exported YOLO11 det / pose models (CPU)."""

    def __init__(self, path, task='det', conf=0.25, merge=False, remote=None, lazy=False):
        self.path = path
        self.sess = None
        self.inp = None
        self.task = task
        self.conf = float(conf)
        # optional GPU forward pass through yolo_gpu_worker.py (YOLO_GPU_ENDPOINT=host:port)
        self.remote = None
        self._sock = None
        ep = remote if remote is not None else os.environ.get('YOLO_GPU_ENDPOINT', '')
        if ep:
            try:
                host, port = ep.rsplit(':', 1)
                self.remote = (host, int(port))
            except Exception as exc:
                print('[yolo] bad YOLO_GPU_ENDPOINT %r: %r' % (ep, exc), flush=True)
                self.remote = None
        # the local CPU session (~40 MB each) is only created when actually needed: not when a
        # GPU worker is configured, and not at all until a local forward is requested (lazy)
        if self.remote is None and not lazy:
            self._ensure_local()
        # merge_fragments() was needed for the pick-scene model (a bottle split into body + cap
        # boxes); the clutter model labels every object as one box, so merging would fuse two
        # adjacent objects into one detection
        self.merge = bool(merge)

    def _ensure_local(self):
        if self.sess is not None:
            return
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(self.path, sess_options=opts, providers=['CPUExecutionProvider'])
        self.inp = self.sess.get_inputs()[0].name

    def _forward_remote(self, x, n):
        if self._sock is None:
            self._sock = socket.create_connection(self.remote, timeout=10.0)
            try:
                self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except Exception:
                pass
        xb = np.ascontiguousarray(x, dtype=np.float32)
        arrs = [xb[i:i + 1] for i in range(n)]
        parts = [struct.pack('>I', n)]
        for a in arrs:
            parts.append(struct.pack('>I', a.nbytes))
            parts.append(a.tobytes())
        self._sock.sendall(b''.join(parts))
        cnt = struct.unpack('>I', _recv_all(self._sock, 4))[0]
        c = (4 + len(DET_NAMES)) if self.task == 'det' else (5 + 30)
        rows = []
        for _ in range(cnt):
            nb = struct.unpack('>I', _recv_all(self._sock, 4))[0]
            y = np.frombuffer(_recv_all(self._sock, nb), dtype=np.float32)
            rows.append(y.reshape(1, c, -1))
        if not rows:
            raise RuntimeError('yolo worker returned no results')
        while len(rows) < n:
            rows.append(rows[-1])
        return rows[:n]

    def _forward_batch(self, x, n):
        """Raw forward for a batch of n images: one batched GPU worker roundtrip, or the local
        CPU session. A GPU worker failure mid-run (dead/hung socket) drops the connection, tries
        one reconnect, then falls back to the local CPU session so training degrades instead of
        crashing. Returns a list of n arrays shaped (1, C, N)."""
        if self.remote is not None:
            try:
                return self._forward_remote(x, n)
            except Exception as exc:
                try:
                    if self._sock is not None:
                        self._sock.close()
                except Exception:
                    pass
                self._sock = None
                try:
                    return self._forward_remote(x, n)
                except Exception as exc2:
                    print('[yolo] GPU worker failed (%r / %r): falling back to local CPU' % (exc, exc2),
                          flush=True)
                    self.remote = None
        if self.sess is None:
            self._ensure_local()
        y = self.sess.run(None, {self.inp: x})[0]
        return [np.ascontiguousarray(y[i:i + 1]) for i in range(n)]

    def _forward(self, x):
        return self._forward_batch(x, 1)[0]

    def infer_batch(self, rgbs):
        """Detect on several images in one GPU roundtrip (e.g. both wrist cameras)."""
        if not rgbs:
            return []
        if len(rgbs) == 1:
            return [self.infer(rgbs[0])]
        xs, metas = [], []
        for rgb in rgbs:
            h, w = rgb.shape[:2]
            x, r, left, top = _letterbox(rgb)
            xs.append(x)
            metas.append((h, w, r, left, top))
        outs = self._forward_batch(np.concatenate(xs, axis=0), len(xs))
        return [self._decode(outs[i][0], *metas[i]) for i in range(len(xs))]

    def infer(self, rgb):
        """rgb: (H,W,3) uint8 RGB. Returns list of detections in original pixel coords."""
        h, w = rgb.shape[:2]
        x, r, left, top = _letterbox(rgb)
        out = self._forward(x)[0]  # (C, N)
        return self._decode(out, h, w, r, left, top)

    def _decode(self, out, h, w, r, left, top):
        if self.task == 'det':
            boxes = out[:4].T
            cls = out[4:4 + len(DET_NAMES)].T
            scores = cls.max(axis=1)
            cids = cls.argmax(axis=1)
            m = scores > self.conf
            if not m.any():
                return []
            b, s, ci = boxes[m], scores[m], cids[m]
            xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                             b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], axis=1)
            keep = _nms(xyxy, s)
            res = []
            for k in keep:
                x1 = float(np.clip((xyxy[k, 0] - left) / r, 0, w))
                y1 = float(np.clip((xyxy[k, 1] - top) / r, 0, h))
                x2 = float(np.clip((xyxy[k, 2] - left) / r, 0, w))
                y2 = float(np.clip((xyxy[k, 3] - top) / r, 0, h))
                res.append({'cls': int(ci[k]), 'name': DET_NAMES[int(ci[k])],
                            'conf': float(s[k]), 'bbox': (x1, y1, x2, y2)})
            return merge_fragments(res) if self.merge else res
        # pose: 4 bbox + 1 score + K*3 (x, y, conf)
        boxes = out[:4].T
        scores = out[4]
        kpts = out[5:].T.reshape(-1, 10, 3)
        m = scores > self.conf
        if not m.any():
            return []
        b, s, kp = boxes[m], scores[m], kpts[m]
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                         b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], axis=1)
        keep = _nms(xyxy, s)
        res = []
        for k in keep:
            kk = kp[k].copy()
            kk[:, 0] = np.clip((kk[:, 0] - left) / r, 0, w)
            kk[:, 1] = np.clip((kk[:, 1] - top) / r, 0, h)
            res.append({'name': 'robot_gripper', 'conf': float(s[k]), 'bbox': tuple(
                float(v) for v in ((xyxy[k, 0] - left) / r, (xyxy[k, 1] - top) / r,
                                   (xyxy[k, 2] - left) / r, (xyxy[k, 3] - top) / r)),
                'kpts': kk})
        return res


class PerceptionTracker:
    """Temporal filter over per-frame object estimates (EMA on matched tracks + occlusion memory)."""

    def __init__(self, alpha=0.45, max_miss=8, match_dist=0.05):
        self.alpha = float(alpha)
        self.max_miss = int(max_miss)
        self.match_dist = float(match_dist)
        self.tracks = []

    def reset(self):
        self.tracks = []

    def update(self, objects):
        for t in self.tracks:
            t['miss'] += 1
        used = set()
        # tracks created in this frame are appended to self.tracks immediately; they must not
        # be matched again by a later object of the SAME frame (two adjacent boxes 6 cm apart
        # were otherwise fused into one track at their midpoint by the EMA)
        same_frame = set()
        for o in objects:
            best = None
            for i, t in enumerate(self.tracks):
                if i in used or i in same_frame or t['kind'] != o['kind']:
                    continue
                d = float(np.linalg.norm(t['center'] - o['center']))
                dz = abs(float(t['center'][2] - o['center'][2]))
                if d < self.match_dist and dz < 0.04 and (best is None or d < best[0]):
                    best = (d, i)
            if best is not None:
                i = best[1]
                used.add(i)
                t = self.tracks[i]
                a = self.alpha
                t['center'] = (1 - a) * t['center'] + a * o['center']
                up_n = o['up'] / (np.linalg.norm(o['up']) + 1e-9)
                up_m = (1 - a) * t['up'] + a * up_n
                t['up'] = up_m / (np.linalg.norm(up_m) + 1e-9)
                if o['front_conf'] > 0.15:
                    f = o['front'] - float(o['front'] @ t['up']) * t['up']
                    fn = np.linalg.norm(f)
                    if fn > 1e-4:
                        f = f / fn
                        fm = (1 - a) * t['front'] + a * f
                        t['front'] = fm / (np.linalg.norm(fm) + 1e-9)
                        t['front_conf'] = float(0.7 * t['front_conf'] + 0.3 * o['front_conf'])
                t['conf'] = float(0.7 * t['conf'] + 0.3 * o['conf'])
                t['dims'] = o.get('dims', t.get('dims'))
                t['geom_conf'] = float(o.get('geom_conf', t.get('geom_conf', 0.0)))
                t['source'] = o.get('source', t.get('source', 'yolo'))
                t['n_pts'] = o['n_pts']
                if o.get('top_z') is not None:
                    t['top_z'] = float(o['top_z']) if t.get('top_z') is None else \
                        float((1 - a) * t['top_z'] + a * o['top_z'])
                t['miss'] = 0
                t['age'] += 1
                t['bbox'] = o.get('bbox', t.get('bbox'))
            else:
                self.tracks.append({
                    'kind': o['kind'], 'center': o['center'].copy(), 'up': o['up'].copy(),
                    'front': o['front'].copy(), 'front_conf': float(o['front_conf']),
                    'conf': float(o['conf']), 'n_pts': int(o['n_pts']), 'miss': 0, 'age': 1,
                    'dims': o.get('dims'), 'geom_conf': float(o.get('geom_conf', 0.0)),
                    'source': o.get('source', 'yolo'),
                    'bbox': o.get('bbox'), 'top_z': o.get('top_z')})
                same_frame.add(len(self.tracks) - 1)
        self.tracks = [t for t in self.tracks if t['miss'] <= self.max_miss]
        return [dict(t) for t in self.tracks]

    def target(self, kind=None, ref=None):
        """Pick the most confident live track (optionally of a kind / nearest to a world ref point)."""
        live = [t for t in self.tracks if t['miss'] <= 2 and (kind is None or t['kind'] == kind)]
        if not live:
            return None
        if ref is not None:
            ref = np.asarray(ref, dtype=float)
            return min(live, key=lambda t: float(np.linalg.norm(t['center'] - ref)))
        return max(live, key=lambda t: (t['conf'] * (0.6 + 0.4 * t['front_conf'])))


class WristPerception:
    """Wrist RGB-D + YOLO -> object / gripper 3D estimates (no simulator ground truth)."""

    def __init__(self, model, data, cam_name='right_wrist_camera', det_conf=0.25, pose_conf=0.25,
                 rgb_w=640, rgb_h=480, fovy_deg=45.0, det=None):
        self.model = model
        self.data = data
        self.cam_name = cam_name
        self.depth_name = cam_name + '_depth'
        self.rgb_w, self.rgb_h = int(rgb_w), int(rgb_h)
        fy = (self.rgb_h / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
        self.rgb_intr = (fy, fy, self.rgb_w / 2.0, self.rgb_h / 2.0)
        self.cam_idx = None
        for c in model.cameras:
            if c.name == cam_name:
                self.cam_idx = c.index
                break
        if self.cam_idx is None:
            raise RuntimeError('camera %s not found' % cam_name)
        self._pose_conf = float(pose_conf)
        # `det` may be shared between cameras (one batched GPU request per tick, one session).
        # When created here it stays lazy: no local CPU ORT session is built while a GPU worker
        # is configured, and the pose model (unused by the env) is only built on demand.
        self.det = det if det is not None else OnnxYolo(
            DET_ONNX, task='det', conf=det_conf, lazy=bool(os.environ.get('YOLO_GPU_ENDPOINT', '')))
        self.pose = None
        self.tracker = PerceptionTracker()
        # rays hitting closer than this are the gripper's own fingers/knuckles (wrist camera
        # sits 6-16 cm behind them); 0.02 = keep everything (e.g. top-down inspection poses)
        self.min_depth = 0.02
        # optional static scene region (ix0, ix1, iy0, iy1, floor_top) of the bin: points on the
        # bin walls / table / floor are outside it and are dropped from object point sets
        self.region = None

    # ---------------- geometry ----------------
    def _rgb_to_depth_pixel(self, u, v):
        """RGB continuous pixel -> raycast depth pixel index (depth pixel centres at +0.5)."""
        fx, fy, cx, cy = self.rgb_intr
        xo = (u - cx) / fx            # x_opt / z_opt
        yo_down = (v - cy) / fy       # y_down / z_opt
        u_d = DEPTH_CX + DEPTH_FX * xo - 0.5
        v_d = DEPTH_CY + DEPTH_FY * yo_down - 0.5
        return u_d, v_d

    def _unproject(self, depth, cam_pose, u, v, win=1, cloud=None):
        """RGB pixel (u,v) -> world point: median of the valid depth hits projecting onto it."""
        cloud = cloud if cloud is not None else self._cloud(depth, cam_pose)
        valid = cloud['valid']
        if not valid.any():
            return None, 0.0
        uv = cloud['uv'][valid]
        d = np.hypot(uv[:, 0] - u, uv[:, 1] - v)
        sel = d <= 6.0 + 4.0 * win
        if not sel.any():
            return None, 0.0
        world = cloud['world'][valid][sel]
        zs = cloud['dist'][valid][sel]
        return np.median(world, axis=0), float(np.median(zs))

    def _cloud(self, depth, cam_pose):
        """Whole depth image -> world points + their RGB pixel coords + distance to camera.

        Accepts either the 4-channel raw raycast image [depth, X, Y, Z] (world hit points,
        exact) or a plain depth image.  Pixel coordinates are obtained by projecting the world
        points through the RGB camera pose/intrinsics (pixel centres at +0.5), so the RGB pixel
        of every depth point is exact even if the depth sensor's intrinsics differ slightly."""
        raw = np.asarray(depth, dtype=float)
        pos = np.asarray(cam_pose[:3], dtype=float)
        R = qmat_xyzw(cam_pose[3:7])
        if raw.ndim == 3 and raw.shape[2] >= 4:
            z = raw[..., 0]
            world = raw[..., 1:4].astype(float)
        else:
            z = raw.reshape(DEPTH_H, DEPTH_W)
            vv, uu = np.mgrid[0:DEPTH_H, 0:DEPTH_W]
            xo = (uu + 0.5 - DEPTH_CX) / DEPTH_FX
            yo_down = (vv + 0.5 - DEPTH_CY) / DEPTH_FY
            pc = np.stack([xo * z, -yo_down * z, -z], axis=-1)
            world = pos + pc @ R.T
        pc = (world - pos) @ R
        zc = -pc[..., 2]
        fx, fy, cx, cy = self.rgb_intr
        den = np.where(np.abs(zc) > 1e-6, zc, 1e-6)
        ur = cx + fx * pc[..., 0] / den
        vr = cy - fy * pc[..., 1] / den
        valid = (z > max(0.02, self.min_depth)) & (zc > 0.02)
        dist = np.linalg.norm(world - pos, axis=-1)
        return {'valid': valid, 'world': world, 'uv': np.stack([ur, vr], axis=-1), 'dist': dist}

    def _points_in_bbox(self, cloud, bbox, exclude=None, pad=2.0):
        uv, w, v = cloud['uv'], cloud['world'], cloud['valid']
        x1, y1, x2, y2 = bbox
        m = v & (uv[..., 0] >= x1 - pad) & (uv[..., 0] <= x2 + pad) & \
            (uv[..., 1] >= y1 - pad) & (uv[..., 1] <= y2 + pad)
        if exclude is not None:
            ex1, ey1, ex2, ey2 = exclude
            m &= ~((uv[..., 0] >= ex1) & (uv[..., 0] <= ex2) &
                   (uv[..., 1] >= ey1) & (uv[..., 1] <= ey2))
        return w[m], uv[m], cloud['dist'][m]

    def _marker_pixels(self, rgb, bbox):
        """Green front-label pixels inside bbox -> list of (u, v).
        The bright label colour (rendered ~ (75, 192, 96)) is separated from the darker green
        print on the carton artwork, and only solid blobs (>= 50 px) are kept so that printed
        text speckles cannot drag the marker position around."""
        x1, y1, x2, y2 = [int(max(0, round(v))) for v in bbox]
        x2 = min(rgb.shape[1], x2)
        y2 = min(rgb.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return np.zeros((0, 2))
        sub = rgb[y1:y2, x1:x2].astype(np.int16)
        R_, G_, B_ = sub[..., 0], sub[..., 1], sub[..., 2]
        mask = (G_ > 165) & (R_ < 110) & (B_ < 125) & (G_ > R_ + 55) & (G_ > B_ + 50)
        if not mask.any():
            return np.zeros((0, 2))
        if ndimage is None:
            vs, us = np.where(mask)
            return np.stack([us + x1, vs + y1], axis=1).astype(float)
        lab, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
        if n == 0:
            return np.zeros((0, 2))
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        big = [k for k in range(n) if sizes[k] >= 50.0]
        if not big:
            return np.zeros((0, 2))
        # several markers can fall inside a loose/merged detection box: prefer the blob nearest
        # to the box centre (slightly biased towards larger blobs)
        cu, cv = 0.5 * (x1 + x2) - x1, 0.5 * (y1 + y2) - y1
        best, best_d = None, 1e18
        for k in big:
            vs, us = np.where(lab == k + 1)
            d = math.hypot(float(us.mean()) - cu, float(vs.mean()) - cv) - 0.0005 * float(sizes[k])
            if d < best_d:
                best, best_d = k, d
        vs, us = np.where(lab == best + 1)
        return np.stack([us + x1, vs + y1], axis=1).astype(float)

    def _depth_at_rgb(self, depth, u, v, win=2):
        u_d, v_d = self._rgb_to_depth_pixel(u, v)
        ui, vi = int(round(u_d)), int(round(v_d))
        zs = []
        for dv in range(-win, win + 1):
            for du in range(-win, win + 1):
                uu, vv = ui + du, vi + dv
                if 0 <= uu < DEPTH_W and 0 <= vv < DEPTH_H:
                    z = float(depth[vv, uu, 0]) if depth.ndim == 3 else float(depth[vv, uu])
                    if z > max(0.02, self.min_depth):
                        zs.append(z)
        return float(np.median(zs)) if zs else None

    # ---------------- segmentation helpers ----------------
    @staticmethod
    def _green_blobs(rgb):
        """Solid green front-marker blobs (>= 140 px): (label image, keep-label mask).

        A real marker is 5.6x2.8 cm (box) / 1.5x3.8 cm (bottle) -> several hundred pixels at
        wrist-camera distance; smaller green specks are carton artwork, not markers."""
        sub = rgb.astype(np.int16)
        R_, G_, B_ = sub[..., 0], sub[..., 1], sub[..., 2]
        mask = (G_ > 165) & (R_ < 110) & (B_ < 125) & (G_ > R_ + 55) & (G_ > B_ + 50)
        if not mask.any() or ndimage is None:
            return None, None
        lab, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
        if n == 0:
            return None, None
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        keep = np.zeros(n + 1, dtype=bool)
        for k in range(n):
            if sizes[k] >= 140.0:
                keep[k + 1] = True
        if not keep.any():
            return None, None
        return lab, keep

    @staticmethod
    def _marker_labels_at(lab, keep, uv):
        """For each point pixel uv: the kept marker blob label at/next to it (0 = none)."""
        out = np.zeros(len(uv), dtype=int)
        if lab is None or len(uv) == 0:
            return out
        h, w = lab.shape
        ui = np.round(uv[:, 0]).astype(int)
        vi = np.round(uv[:, 1]).astype(int)
        for dv in (-1, 0, 1):
            for du in (-1, 0, 1):
                uu = ui + du
                vv = vi + dv
                inside = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
                l = np.where(inside, lab[np.clip(vv, 0, h - 1), np.clip(uu, 0, w - 1)], 0)
                ok = inside & (l > 0) & keep[l] & (out == 0)
                out = np.where(ok, l, out)
        return out

    @staticmethod
    def _clusters(pts, radius=0.013):
        """Single-linkage 3D clusters (objects are separated by >= 4 cm, depth spacing ~7 mm)."""
        n = len(pts)
        if n == 0:
            return []
        d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
        adj = d2 <= radius * radius
        seen = np.zeros(n, dtype=bool)
        comps = []
        for i in range(n):
            if seen[i]:
                continue
            stack = [i]
            seen[i] = True
            idx = []
            while stack:
                j = stack.pop()
                idx.append(j)
                for k in np.where(adj[j] & ~seen)[0]:
                    seen[int(k)] = True
                    stack.append(int(k))
            comps.append(np.asarray(idx, dtype=int))
        return comps

    @staticmethod
    def _circle_fit(xy, radius, c0):
        """Least-squares circle centre with known radius (bottle: visible half-cylinder)."""
        c = np.asarray(c0, dtype=float).copy()
        for _ in range(25):
            d = xy - c
            r = np.linalg.norm(d, axis=1) + 1e-9
            c = c + np.mean(((r - radius) / r)[:, None] * d, axis=0)
        return c

    def _build_instances(self, pts, uv):
        """Split candidate points into single-object instances: 3D clusters, box stacks by level.

        Geometry only (no YOLO class): a box is >= 9 cm wide (yaw stays within +-0.3 rad of the
        x axis), a bottle is a 4 cm cylinder; a touching pair of boxes is 0.10 m tall and is
        split into its two 0.05 m levels."""
        cands = []
        for comp in self._clusters(pts):
            p, u = pts[comp], uv[comp]
            if len(p) < 3:
                continue
            span = float(p[:, 2].max() - p[:, 2].min())
            ext = (float(np.percentile(p[:, 0], 98) - np.percentile(p[:, 0], 2)),
                   float(np.percentile(p[:, 1], 98) - np.percentile(p[:, 1], 2)),
                   span)
            # v4: kind from measured proportions, not a fixed width threshold alone;
            # a wide-but-short cluster is a box even if one axis is occluded
            if _classify_geometry is not None:
                gkind, gconf = _classify_geometry(ext[0], ext[1], ext[2])
            else:
                gkind, gconf = ('box' if max(ext[0], ext[1]) > 0.055 else 'bottle'), 0.5
            wide = gkind == 'box'
            if span > 0.075 and wide:
                # two stacked boxes touch: split at mid height (each box is 0.05 tall)
                base = float(p[:, 2].min())
                for lv in (0, 1):
                    sel = (p[:, 2] < base + 0.052) if lv == 0 else (p[:, 2] >= base + 0.052)
                    if int(sel.sum()) >= 3:
                        cands.append({'kind': 'box', 'pts': p[sel], 'uv': u[sel],
                                      'dims': (ext[0], ext[1], 0.05), 'geom_conf': gconf,
                                      'base': base + 0.05 * lv})
            elif wide:
                cands.append({'kind': 'box', 'pts': p, 'uv': u, 'dims': ext,
                              'geom_conf': gconf, 'base': float(p[:, 2].min())})
            else:
                cands.append({'kind': 'bottle', 'pts': p, 'uv': u, 'dims': ext,
                              'geom_conf': gconf, 'base': float(p[:, 2].min())})
        return cands

    @staticmethod
    def _bbox_score(u, bbox):
        """How well the projected point set matches the YOLO box (IoU + centre agreement)."""
        u0, v0 = float(u[:, 0].min()), float(u[:, 1].min())
        u1, v1 = float(u[:, 0].max()), float(u[:, 1].max())
        x1, y1, x2, y2 = bbox
        iw = max(0.0, min(u1, x2) - max(u0, x1))
        ih = max(0.0, min(v1, y2) - max(v0, y1))
        inter = iw * ih
        a1 = max(1e-6, (u1 - u0) * (v1 - v0))
        a2 = max(1e-6, (x2 - x1) * (y2 - y1))
        iou = inter / (a1 + a2 - inter + 1e-6)
        diag = math.hypot(x2 - x1, y2 - y1) + 1e-6
        dc = math.hypot(0.5 * (u0 + u1) - 0.5 * (x1 + x2),
                        0.5 * (v0 + v1) - 0.5 * (y1 + y2)) / diag
        return iou + 0.6 * max(0.0, 1.0 - dc)

    @staticmethod
    def _bottle_up(mid):
        """Cylinder axis from the body points (principal component). Returns None when the
        object is within ~6 deg of upright (keeps the exact +Z base for normal scenes)."""
        if len(mid) < 8:
            return None
        mu = mid.mean(axis=0)
        d = mid - mu
        w, V = np.linalg.eigh(d.T @ d / float(len(mid)))
        if w[-1] <= 2.0 * max(w[-2], 1e-12):
            return None
        ax = V[:, -1].copy()
        if ax[2] < 0:
            ax = -ax
        az = float(np.clip(ax[2], -1.0, 1.0))
        if az > math.cos(math.radians(6.0)):
            return None
        if az < 0.15:          # lying: keep the horizontal axis (up_z ~ 0 -> flagged as tipped)
            ax[2] = max(ax[2], 0.0)
        return ax / (np.linalg.norm(ax) + 1e-9)

    @staticmethod
    def _box_up(p, top_sel, n_hint, span_z):
        """Detect a tipped / lying box. Upright boxes keep the exact +Z base. A box lying on
        its large face is only ~0.025 m tall and its local +Z is horizontal along the visible
        thin-face normal; a leaning box is detected from the plane normal of its top face."""
        if span_z < 0.037 and n_hint is not None:
            h = np.array([float(n_hint[0]), float(n_hint[1]), 0.0])
            nn = float(np.linalg.norm(h))
            if nn > 1e-6:
                return h / nn
            return None
        top = p[top_sel]
        if len(top) < 6:
            return None
        d = top - top.mean(axis=0)
        w, V = np.linalg.eigh(d.T @ d / float(len(top)))
        if w[0] > 0.25 * max(w[1], 1e-12):
            return None            # top points not planar enough to trust a normal
        nr = V[:, 0].copy()
        if nr[2] < 0:
            nr = -nr
        nz = float(np.clip(nr[2], -1.0, 1.0))
        if nz > math.cos(math.radians(6.0)):
            return None
        if nz < 0.30:
            return None            # too ambiguous: keep the upright default
        return nr / (np.linalg.norm(nr) + 1e-9)

    def _filter_region(self, pts, uv):
        """Drop points outside the bin interior (walls / table) and on the floor plane."""
        if self.region is None or not len(pts):
            return pts, uv
        ix0, ix1, iy0, iy1, floor_top = self.region
        m = (pts[:, 0] >= ix0 + 0.003) & (pts[:, 0] <= ix1 - 0.003) & \
            (pts[:, 1] >= iy0 + 0.003) & (pts[:, 1] <= iy1 - 0.003) & \
            (pts[:, 2] >= floor_top + 0.003) & (pts[:, 2] <= floor_top + 0.17)
        return pts[m], uv[m]

    def _instance_pose(self, rgb, cloud, depth, cam_pose, det, inst, blobs=None):
        """Pose (centre / up / front) of one object instance from its RGB-D points + marker.

        Upright objects: top face -> height; box -> rectangle fit in xy (long axis e, thickness
        axis n towards the camera, visible face half a thickness in front of the centre); bottle
        -> fixed-radius circle fit on the visible cylinder.  Front direction: green front marker
        -> plane normal of its depth points (box, snapped to the box axis) or centroid relative to
        the cylinder axis (bottle); fallback: RGB ray through the marker centroid intersected
        with the front face at r_face from the centre."""
        bbox = det['bbox']
        kind, p, u = inst['kind'], inst['pts'], inst['uv']
        cam_pos = np.asarray(cam_pose[:3], dtype=float)
        center = None
        top_z = None
        up = np.array([0.0, 0.0, 1.0])
        box_axis = None  # box thickness (front/back) axis, horizontal, pointing towards camera
        floor_z = float(self.region[4]) if self.region is not None and len(self.region) >= 5 else None
        if len(p) >= 3:
            zmax = float(p[:, 2].max())
            top_sel = p[:, 2] >= zmax - (0.007 if kind == 'box' else 0.009)
            if int(top_sel.sum()) < 3:
                top_sel = p[:, 2] >= np.percentile(p[:, 2], 85)
            top_z = float(np.median(p[top_sel, 2]))
            mean_xy = p[:, :2].mean(axis=0)
            vh = mean_xy - cam_pos[:2]
            vh = vh / (np.linalg.norm(vh) + 1e-9)  # horizontal camera -> object direction
            # perceived height above the bin floor: an upright box is ~0.050 tall (lying on its
            # large face ~0.025), an upright bottle ~0.100 (lying ~0.040). Tilt is only reported
            # when the height clearly says the object is tipped, so upright objects keep the
            # exact +Z base (partial side-face views must not be mistaken for a tipped object)
            height = (top_z - floor_z) if floor_z is not None else None
            if kind == 'bottle':
                zlo = float(p[:, 2].min())
                mid = p[(p[:, 2] > zlo + 0.012) & (p[:, 2] < zmax - 0.012)]
                if len(mid) < 6:
                    mid = p
                cxy = self._circle_fit(mid[:, :2], BOTTLE_R, mean_xy + 0.65 * BOTTLE_R * vh)
                center = np.array([cxy[0], cxy[1], top_z - 0.5 * BOTTLE_H])
                if height is not None and height < 0.075:
                    up_b = self._bottle_up(mid)
                    if up_b is not None:
                        up = up_b
            else:
                rel = p[:, :2] - mean_xy
                w_, V = np.linalg.eigh(rel.T @ rel / max(1, len(rel)))
                e = V[:, 1]  # long axis (0.10 m)
                n = np.array([-e[1], e[0]])
                if n @ (cam_pos[:2] - mean_xy) < 0:
                    n = -n
                s = rel @ e
                t = rel @ n
                # robust extents: reject stray points from neighbouring objects in the crowded bin
                s_lo, s_hi = float(np.percentile(s, 2)), float(np.percentile(s, 98))
                t_lo, t_hi = float(np.percentile(t, 2)), float(np.percentile(t, 98))
                if (s_hi - s_lo) >= 0.085:
                    cs = 0.5 * (s_lo + s_hi)
                else:
                    cs = float(np.mean(s[top_sel]))
                if (t_hi - t_lo) >= 0.016:
                    # top face (or an end face) visible -> full thickness covered
                    ct = 0.5 * (t_lo + t_hi)
                else:
                    # only the vertical face is visible: it sits half a thickness in front of centre
                    vert = p[:, 2] < top_z - 0.006
                    tv = t[vert] if int(vert.sum()) >= 3 else t
                    ct = float(np.median(tv)) - 0.5 * BOX_DIMS[1]
                cxy = mean_xy + cs * e + ct * n
                center = np.array([cxy[0], cxy[1], top_z - 0.5 * BOX_DIMS[2]])
                box_axis = n
                if height is not None and height < 0.036:
                    up_b = self._box_up(p, top_sel, n, height)
                    if up_b is not None:
                        up = up_b
        if center is None:
            cu = 0.5 * (bbox[0] + bbox[2])
            cv = 0.5 * (bbox[1] + bbox[3])
            c_w, _ = self._unproject(depth, cam_pose, cu, cv, cloud=cloud)
            if c_w is None:
                return None
            center = np.asarray(c_w, dtype=float)
        center = np.asarray(center, dtype=float)
        up = up / (np.linalg.norm(up) + 1e-9)
        # ---- front direction from the green marker of this object
        front = np.array([0.0, -1.0, 0.0])
        front_conf = 0.0
        if blobs is None:
            blobs = self._green_blobs(rgb)
        lab, keep = blobs
        labels = self._marker_labels_at(lab, keep, u)
        if len(labels):
            vals, cnts = np.unique(labels[labels > 0], return_counts=True)
            if len(vals):
                lbl = int(vals[int(np.argmax(cnts))])
                mk_sel = labels == lbl
                mk_pts = p[mk_sel]
                n_mk = int(mk_sel.sum())
                ys, xs = np.where(lab == lbl)
                mu, mv = float(xs.mean()) + 0.5, float(ys.mean()) + 0.5
                npx = int(len(xs))  # full marker blob size in the RGB image (reliability)
                ref_px = 600.0 if kind == 'box' else 250.0
                r_face = 0.0133 if kind == 'box' else 0.0208
                fr = None
                conf = 0.0
                if kind == 'bottle':
                    if n_mk >= 3:
                        off = mk_pts[:, :2].mean(axis=0) - center[:2]
                        nn = float(np.linalg.norm(off))
                        if nn > 0.006:
                            fr = off / nn
                            conf = min(1.0, npx / ref_px)
                elif n_mk >= 4:
                    # flat marker on the front face: the xy line normal is the front normal
                    xy = mk_pts[:, :2] - mk_pts[:, :2].mean(axis=0)
                    w2, V2 = np.linalg.eigh(xy.T @ xy / len(xy))
                    if w2[1] > 4.0 * max(w2[0], 1e-10):
                        nrm = V2[:, 0]
                        nn = float(np.linalg.norm(nrm))
                        if nn > 1e-6:
                            nrm = nrm / nn
                            if nrm @ (cam_pos[:2] - center[:2]) < 0:
                                nrm = -nrm
                            fr = nrm
                            conf = min(1.0, npx / ref_px)
                if fr is None and n_mk >= 2:
                    # RGB ray through the marker centroid, horizontal plane, circle radius r_face
                    R_cam = qmat_xyzw(cam_pose[3:7])
                    fx, fy, cx, cy = self.rgb_intr
                    d_w = R_cam @ np.array([(mu - cx) / fx, -(mv - cy) / fy, -1.0])
                    d_h = d_w[:2]
                    nh = float(np.linalg.norm(d_h))
                    if nh > 1e-9:
                        d_h = d_h / nh
                        w2 = center[:2] - cam_pos[:2]
                        t_f = float(w2 @ d_h)
                        perp2 = float(w2 @ w2) - t_f * t_f
                        if perp2 < r_face * r_face:
                            t = t_f - math.sqrt(r_face * r_face - perp2)
                        else:
                            t = t_f
                        off = (cam_pos[:2] + t * d_h) - center[:2]
                        nn = float(np.linalg.norm(off))
                        if nn > 0.004:
                            fr = off / nn
                            conf = 0.7 * min(1.0, npx / ref_px)
                if fr is not None:
                    if kind == 'box' and box_axis is not None:
                        fr = box_axis if float(fr @ box_axis) >= 0 else -box_axis
                    front = np.array([float(fr[0]), float(fr[1]), 0.0])
                    front = front - float(front @ up) * up
                    front = front / (np.linalg.norm(front) + 1e-9)
                    front_conf = float(conf)
        extent_xy = 0.0
        if len(p) >= 4:
            extent_xy = float(max(p[:, 0].max() - p[:, 0].min(), p[:, 1].max() - p[:, 1].min()))
        # v4: unseen medicines have no green front marker. Infer a usable front from
        # geometry (box: thickness axis towards the camera; bottle: yaw-free, use the
        # camera direction) with modest confidence so the expert can still grasp, and
        # report measured dims + geometry confidence for size-scaled force limits.
        dims = inst.get('dims')
        if front_conf <= 0.0:
            if kind == 'box' and box_axis is not None:
                fh = np.array([float(box_axis[0]), float(box_axis[1]), 0.0])
                if float(np.linalg.norm(fh)) > 1e-6:
                    front = fh / np.linalg.norm(fh)
                    front_conf = 0.45
            elif kind == 'bottle':
                fh = cam_pos[:2] - center[:2]
                if float(np.linalg.norm(fh)) > 1e-6:
                    fh = fh / np.linalg.norm(fh)
                    front = np.array([float(fh[0]), float(fh[1]), 0.0])
                    front_conf = 0.40
        return {'kind': kind, 'center': center, 'up': up, 'front': front,
                'front_conf': front_conf, 'n_pts': int(len(p)), 'top_z': top_z,
                'extent_xy': extent_xy, 'dims': dims,
                'geom_conf': float(inst.get('geom_conf', 0.0)),
                'source': det.get('source', 'yolo')}

    def _object_pose(self, rgb, cloud, depth, cam_pose, det, exclude=None, blobs=None):
        """Single-detection fallback: build instances inside this detection's box and use the
        one whose projection best matches the box (estimate() does a global assignment)."""
        bbox = det['bbox']
        kind0 = 'bottle' if det['name'] == 'medicine_bottle' else 'box'
        pts, uv, dist = self._points_in_bbox(cloud, bbox, exclude=exclude)
        pts, uv = self._filter_region(pts, uv)
        cands = self._build_instances(pts, uv)
        if not cands:
            return None
        best = max(cands, key=lambda c: self._bbox_score(c['uv'], bbox) +
                   (0.25 if c['kind'] == kind0 else -0.25))
        return self._instance_pose(rgb, cloud, depth, cam_pose, det, best, blobs=blobs)

    def estimate(self, rgb, depth, cam_pose, use_tracker=True, use_pose=False, gripper_tcp=None,
                 approach=None, dets=None):
        """Run detection + 3D estimation on one wrist frame.

        use_pose=True also runs the gripper keypoint model (slow, ~0.18 s; the env uses encoder
        FK for the gripper TCP instead).  gripper_tcp/approach (from FK, world frame) let us drop
        detections that lie BEHIND the gripper (gripper mis-detected as an object).
        dets: optional precomputed detections (from OnnxYolo.infer_batch) to skip the inference."""
        if dets is None:
            dets = self.det.infer(rgb)
        cloud = self._cloud(depth, cam_pose)
        pose_conf = 0.0
        tcp_world = None
        pose_box = None
        if use_pose:
            if self.pose is None:
                self.pose = OnnxYolo(POSE_ONNX, task='pose', conf=self._pose_conf)
            pose_dets = self.pose.infer(rgb)
            if pose_dets:
                pd = max(pose_dets, key=lambda x: x['conf'])
                pose_conf = pd['conf']
                pose_box = pd['bbox']
                kt = pd['kpts'][9]
                if kt[2] > 0.1:
                    tcp_world, _ = self._unproject(depth, cam_pose, float(kt[0]), float(kt[1]),
                                                   cloud=cloud)
        img_area = float(rgb.shape[0] * rgb.shape[1])
        gripper_box = None
        for d in dets:
            if d['name'] == 'robot_gripper':
                bx = d['bbox']
                area = (bx[2] - bx[0]) * (bx[3] - bx[1])
                if 0.01 * img_area < area < 0.35 * img_area:
                    gripper_box = bx
                break
        if gripper_box is None and pose_box is not None:
            bx = pose_box
            area = (bx[2] - bx[0]) * (bx[3] - bx[1])
            if area < 0.35 * img_area:
                gripper_box = bx
        exclude = None
        if gripper_box is not None:
            gx1, gy1, gx2, gy2 = gripper_box
            gx, gy = gx2 - gx1, gy2 - gy1
            exclude = (gx1 + 0.12 * gx, gy1 + 0.12 * gy, gx2 - 0.12 * gx, gy2 - 0.12 * gy)
        cam_pos = np.asarray(cam_pose[:3], dtype=float)
        blobs = self._green_blobs(rgb)
        obj_dets = [d for d in dets if d['name'] in ('medicine_bottle', 'medicine_box')]
        # v4 geometry-only fallback: competition medicines may be entirely unseen, so a
        # YOLO miss must not mean "no object". With a known bin region, depth clusters
        # inside it become candidate objects classified by measured proportions.
        geometry_only = not obj_dets and self.region is not None
        # candidate points: inside any object detection box, gripper excluded, bin region only
        uv_all = cloud['uv']
        sel = np.zeros(cloud['valid'].shape, dtype=bool)
        if geometry_only:
            sel |= cloud['valid']
        for d in obj_dets:
            x1, y1, x2, y2 = d['bbox']
            sel |= (uv_all[..., 0] >= x1 - 4.0) & (uv_all[..., 0] <= x2 + 4.0) & \
                   (uv_all[..., 1] >= y1 - 4.0) & (uv_all[..., 1] <= y2 + 4.0)
        sel &= cloud['valid']
        if exclude is not None:
            ex1, ey1, ex2, ey2 = exclude
            sel &= ~((uv_all[..., 0] >= ex1) & (uv_all[..., 0] <= ex2) &
                     (uv_all[..., 1] >= ey1) & (uv_all[..., 1] <= ey2))
        pts, uvs = self._filter_region(cloud['world'][sel], uv_all[sel])
        insts = self._build_instances(pts, uvs)
        # one-to-one assignment of instances to detections (box match + class bonus): a box
        # stack's two levels and a bottle hidden behind it are separate instances, so every
        # detection gets its own object instead of all latching onto the most prominent cluster
        pairs = []
        for di, d in enumerate(obj_dets):
            k0 = 'bottle' if d['name'] == 'medicine_bottle' else 'box'
            for ii, inst in enumerate(insts):
                sc = self._bbox_score(inst['uv'], d['bbox']) + (0.25 if inst['kind'] == k0 else -0.25)
                pairs.append((sc, di, ii))
        pairs.sort(key=lambda t: -t[0])
        assigned = {}
        used_i = set()
        for sc, di, ii in pairs:
            if di in assigned or ii in used_i:
                continue
            assigned[di] = ii
            used_i.add(ii)
        if geometry_only:
            # synthesise one pseudo-detection per geometry instance (bbox from its
            # projected points); confidence comes from the geometry classification
            obj_dets = []
            assigned = {}
            for ii, inst in enumerate(insts):
                if len(inst['pts']) < 6:
                    continue
                u = inst['uv']
                obj_dets.append({'name': 'geometry_unknown', 'source': 'geometry',
                                 'conf': 0.35 + 0.4 * float(inst.get('geom_conf', 0.0)),
                                 'bbox': (float(u[:, 0].min()), float(u[:, 1].min()),
                                          float(u[:, 0].max()), float(u[:, 1].max()))})
                assigned[len(obj_dets) - 1] = ii
        objects = []
        for di, d in enumerate(obj_dets):
            if di not in assigned:
                continue
            est = self._instance_pose(rgb, cloud, depth, cam_pose, d, insts[assigned[di]],
                                      blobs=blobs)
            if est is None:
                continue
            center = est['center']
            if float(np.linalg.norm(center - cam_pos)) < 0.09:
                continue  # too close: almost certainly a gripper mis-detection
            if gripper_tcp is not None and approach is not None:
                rel = center - np.asarray(gripper_tcp, dtype=float)
                along = float(rel @ np.asarray(approach, dtype=float))
                if along < -0.02:
                    continue  # behind the gripper pinch point (base / knuckle region)
            conf = d['conf'] if est['n_pts'] >= 4 else d['conf'] * 0.6
            objects.append({'conf': conf, 'bbox': d['bbox'], **est})
        if not geometry_only and self.region is not None:
            # v4: instances no YOLO detection claimed are likely unseen medicines;
            # add them via the geometry path instead of dropping them silently
            claimed = set(assigned.values())
            for ii, inst in enumerate(insts):
                if ii in claimed or len(inst['pts']) < 8:
                    continue
                u = inst['uv']
                pseudo = {'name': 'geometry_unknown', 'source': 'geometry',
                          'conf': 0.30 + 0.4 * float(inst.get('geom_conf', 0.0)),
                          'bbox': (float(u[:, 0].min()), float(u[:, 1].min()),
                                   float(u[:, 0].max()), float(u[:, 1].max()))}
                est = self._instance_pose(rgb, cloud, depth, cam_pose, pseudo, inst,
                                          blobs=blobs)
                if est is None:
                    continue
                if float(np.linalg.norm(est['center'] - cam_pos)) < 0.09:
                    continue
                objects.append({'conf': pseudo['conf'], 'bbox': pseudo['bbox'], **est})
        if len(objects) > 1:
            # two detections of the same object: same xy and same height level.  Stacked boxes
            # share xy but differ in z by 0.05 m, so z must be part of the duplicate test.
            objects.sort(key=lambda o: -o['conf'])
            kept = []
            for o in objects:
                dup = False
                for k in kept:
                    dxy = float(np.hypot(o['center'][0] - k['center'][0],
                                         o['center'][1] - k['center'][1]))
                    dz = abs(float(o['center'][2] - k['center'][2]))
                    if dxy < 0.04 and dz < 0.03:
                        dup = True
                        break
                if not dup:
                    kept.append(o)
            objects = kept
        if use_tracker:
            objects = self.tracker.update(objects)
        return {'objects': objects, 'gripper_tcp': tcp_world, 'gripper_conf': pose_conf,
                'gripper_box': gripper_box, 'n_raw': len(dets)}


class WristCameraIO:
    """Capture helper around a motrixsim RenderApp (headless) + raycast depth."""

    def __init__(self, render, model, data, cam_name='right_wrist_camera'):
        self.render = render
        self.model = model
        self.data = data
        self.cam_name = cam_name
        self.cam_idx = next(c.index for c in model.cameras if c.name == cam_name)
        self.depth_name = cam_name + '_depth'

    def capture(self):
        rgb = None
        for outer in range(4):
            prev = None
            last_good = None
            for attempt in range(40):
                for _ in range(2):
                    self.render.sync(self.data, wait=True)
                task = self.render.get_camera(self.cam_idx).capture()
                self.render.sync(self.data, wait=True)
                img = task.take_image()
                if img is None:
                    time.sleep(0.004)
                    continue
                px = np.asarray(img.pixels)
                cand = np.ascontiguousarray(px[..., :3])
                # a half-rendered frame (e.g. only the bright markers drawn on a dark background, or
                # the scene before the textures/markers were drawn) still has std > 5; require a
                # plausible brightness AND two consecutive identical frames before accepting
                if float(cand.std()) > 20.0 and float(cand.mean()) > 85.0:
                    if prev is not None and float(np.abs(cand.astype(np.int16) - prev.astype(np.int16)).mean()) < 1.0:
                        rgb = cand
                        break
                    prev = cand
                    last_good = cand
                    continue
                prev = None
                time.sleep(0.004)
            if rgb is None:
                rgb = last_good      # validated but not confirmed twice: better than a bad frame
            if rgb is not None:
                break
            # renderer may still be warming up: give it a moment and retry the whole loop
            time.sleep(0.02 * (outer + 1))
        if rgb is None:
            # last resort: reuse the most recent valid frame instead of crashing a whole run
            rgb = getattr(self, '_last_rgb', None)
        if rgb is None:
            raise RuntimeError('wrist camera %s: no valid frame captured' % self.cam_name)
        self._last_rgb = rgb
        depth = np.asarray(self.model.get_sensor_value(self.depth_name, self.data),
                           dtype=np.float32).reshape(DEPTH_H, DEPTH_W, 4).copy()
        cam_pose = np.asarray(self.model.get_camera_poses(self.data), dtype=float)[self.cam_idx]
        return rgb, depth, cam_pose


def make_render_world(xml, cams=('right_wrist_camera', 'left_wrist_camera'), res=(640, 480)):
    """Build a render-enabled model from `xml` (image render target for wrist cameras)."""
    from motrixsim import msd
    world = msd.from_file(xml)
    for b in world.hierarchy.bodies:
        for nm in cams:
            c = b.find_camera(nm)
            if c is not None:
                c.render_target = msd.RenderTarget.Image
                c.resolution = [res[0], res[1]]
    return world


if __name__ == '__main__':
    # self-test on the pick scene: observation pose facing shelf_03; GT comparison is diagnostic only
    import dual_arm_bottle_env as E
    import motrixsim as mx
    from motrixsim.render import RenderApp

    env = E.DualArmBottleEnv(seed=2, randomize=False)
    env.reset(seed=2)
    for _ in range(30):
        env._hold_base_step()
    Q_OBS = [-1.556, -1.485, 1.294, 2.056, 2.589, 0.734, 1.059]
    world = make_render_world(E.XML)
    model = world.build()
    data = mx.SceneData(model)
    fb_m = model.get_body('base_link').floatingbase
    fb_m.set_translation(data, np.asarray(env.fb.get_translation(env.data), dtype=float))
    fb_m.set_rotation(data, np.asarray(env.fb.get_rotation(env.data), dtype=float))
    for n in env.hold_joint_names:
        q = np.asarray(env.model.get_joint(n).get_dof_pos(env.data), dtype=float)
        if n.startswith('right_arm_joint'):
            q = np.array([Q_OBS[int(n.replace('right_arm_joint', '')) - 1]], dtype=float)
        model.get_joint(n).set_dof_pos(data, q)
        model.get_actuator(n).set_ctrl(data, float(q[0]))
    for i in range(1, 5):
        model.get_joint('wheel%d_joint' % i).set_dof_vel(data, np.zeros(1))
        model.get_actuator('wheel%d_joint' % i).set_ctrl(data, 0.0)
    for _ in range(60):
        model.step(data)
    gt_pos = np.asarray(env.bottle_fb.get_translation(env.data), dtype=float)
    with RenderApp(headless=True) as render:
        render.launch(model)
        io = WristCameraIO(render, model, data)
        perc = WristPerception(model, data)
        for k in range(2):
            t0 = time.time()
            rgb, depth, cam_pose = io.capture()
            tc = time.time() - t0
            t1 = time.time()
            res = perc.estimate(rgb, depth, cam_pose)
            te = time.time() - t1
            print('[frame %d] capture %.3fs  estimate %.3fs  raw_dets %d  gripper_conf %.2f' % (
                k, tc, te, res['n_raw'], res['gripper_conf']))
            print('  FK tcp (encoder):', np.round(env._tcp('right')[0], 3))
            for o in res['objects']:
                err = float(np.linalg.norm(o['center'] - gt_pos))
                print('  %-6s conf=%.2f center=%s (err_vs_GT=%.3fm) up=%s front=%s fconf=%.2f npts=%d age=%s' % (
                    o['kind'], o['conf'], np.round(o['center'], 3), err, np.round(o['up'], 3),
                    np.round(o['front'], 3), o['front_conf'], o['n_pts'], o.get('age', 1)))
            print('  GT bottle pos:', np.round(gt_pos, 3))
