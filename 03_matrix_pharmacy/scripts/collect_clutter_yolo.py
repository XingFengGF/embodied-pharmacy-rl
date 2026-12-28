# -*- coding: utf-8 -*-
"""Render auto-labelled wrist-view YOLO data from the clutter scene (RGB + depth + GT projection).

For each sample:
  * random active subset (4-6 boxes + 1-2 bottles) placed as a random pile in the source bin,
    with a random right-arm pose (observe / pre-grasp / grasp / lifted) and gripper aperture
  * wrist RGB is captured through the render camera
  * labels come from projecting each object's 3D shape (box corners / cylinder rings) into the
    image and testing depth-based visibility; the gripper is labelled from its finger AABBs
Output: datasets/yolo_clutter/{train,val}/{images,labels} + data.yaml snippet

Run (motrixsim venv):
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts/collect_clutter_yolo.py --n-train 700 --n-val 120
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)

import motrixsim as mx
from motrixsim.render import RenderApp
import scene_discovery as SD
import perception_yolo as P
from g1_dual_arm_ik import DualArmIK, axis_angle
from robot_env import quat_from_yaw, quat_xyzw_to_mat

XML = os.path.join(PROJ, 'mjcf', 'pharmacy_clutter.xml')
MAN = os.path.join(PROJ, 'mjcf', 'pharmacy_clutter.json')
OUT = os.path.join(PROJ, 'datasets', 'yolo_clutter')
CLS_BOTTLE, CLS_BOX, CLS_GRIPPER = 0, 1, 3
BOTTLE_HALF = 0.05
BOTTLE_R = 0.020


def rot_to_quat_xyzw(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([x, y, z, w], dtype=float)


def box_corners(dims):
    hx, hy, hz = dims[0] / 2, dims[1] / 2, dims[2] / 2
    return np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def cylinder_points(r, hh, n=12):
    ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
    pts = []
    for z in (-hh, hh):
        for a in ang:
            pts.append([r * math.cos(a), r * math.sin(a), z])
    return np.array(pts)


class SceneSim:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.sc = SD.discover(XML, MAN)
        self.ik = DualArmIK(XML, tuple(self.sc['base_pose']))
        self.world = P.make_render_world(XML)
        self.model = self.world.build()
        self.model.reports.contact_forces = True
        self.data = mx.SceneData(self.model)
        for _ in range(300):
            self.model.step(self.data)
        fb = self.model.get_body('base_link').floatingbase
        self.rest_base_z = float(np.asarray(fb.get_translation(self.data), dtype=float)[2])
        self.hold_names = [n for n in self.model.actuator_names if not n.startswith('wheel')]
        self.hold_joints = [self.model.get_joint(n) for n in self.hold_names]
        self.hold_acts = [self.model.get_actuator(n) for n in self.hold_names]
        self.rest_q = [np.asarray(j.get_dof_pos(self.data), dtype=float).copy() for j in self.hold_joints]
        self.wheel_acts = [self.model.get_actuator('wheel%d_joint' % i) for i in range(1, 5)]
        self.wheel_joints = [self.model.get_joint('wheel%d_joint' % i) for i in range(1, 5)]
        self.arm_joints = {s: [self.model.get_joint('%s_arm_joint%d' % (s, i)) for i in range(1, 8)]
                           for s in ('left', 'right')}
        self.arm_acts = {s: [self.model.get_actuator('%s_arm_joint%d' % (s, i)) for i in range(1, 8)]
                         for s in ('left', 'right')}
        self.grip_act = {s: self.model.get_actuator('%s_gripper_joint' % s) for s in ('left', 'right')}
        self.grip_joint = {s: self.model.get_joint('%s_gripper_joint' % s) for s in ('left', 'right')}
        self.cam_idx = next(c.index for c in self.model.cameras if c.name == 'right_wrist_camera')
        self.objs = self.sc['objects']
        self.obj_fb = {o['name']: self.model.get_body(o['name']).floatingbase for o in self.objs}
        self.gripper_geoms = [self.model.get_geom(g) for g in self.model.geom_names
                              if g.startswith('right_gripper') and 'collision' in g]
        self.bin = self.sc['container']
        self.ix0, self.ix1 = self.bin['inner_x']
        self.iy0, self.iy1 = self.bin['inner_y']
        self.floor_top = self.bin['floor_top_z']
        self.fx = self.fy = 240.0 / math.tan(math.radians(45.0) / 2.0)  # fovy 45 deg, 640x480
        self.cx, self.cy = 320.0, 240.0
        self.mode_p = [0.40, 0.25, 0.20, 0.15]
        self.box_range = (4, 6)
        self.bot_range = (1, 2)
        self.stack_p = 0.35

    # ---------- scene setup ----------
    def reset_robot(self):
        bp = self.sc['base_pose']
        fb = self.model.get_body('base_link').floatingbase
        fb.set_translation(self.data, np.array([bp[0], bp[1], self.rest_base_z]))
        fb.set_rotation(self.data, quat_from_yaw(bp[2]))
        fb.set_global_linear_velocity(self.data, np.zeros(3))
        fb.set_global_angular_velocity(self.data, np.zeros(3))
        for j, a, q in zip(self.hold_joints, self.hold_acts, self.rest_q):
            j.set_dof_pos(self.data, q)
            j.set_dof_vel(self.data, np.zeros_like(q))
            a.set_ctrl(self.data, float(q[0]))
        for wj, wa in zip(self.wheel_joints, self.wheel_acts):
            wj.set_dof_vel(self.data, np.zeros(1))
            wa.set_ctrl(self.data, 0.0)

    def place_objects(self):
        """Slot layout identical to clutter_env._place_objects: two rows x two columns
        (front row graspable, back row behind it), bottles share the slots, extra boxes stack
        on the base boxes (back row first)."""
        rng = self.rng
        boxes = [o for o in self.objs if o['kind'] == 'box']
        bottles = [o for o in self.objs if o['kind'] == 'bottle']
        n_box = int(rng.integers(self.box_range[0], self.box_range[1] + 1))
        n_bot = int(rng.integers(self.bot_range[0], self.bot_range[1] + 1))
        if n_box + n_bot > 6:
            n_box = 6 - n_bot
        if n_box > len(boxes) or n_bot > len(bottles):
            return None
        active = boxes[:n_box] + bottles[:n_bot]
        names = {o['name'] for o in active}
        cols_x = [self.ix0 + 0.095, self.ix1 - 0.095]
        rows_y = [self.iy0 + 0.032, self.iy1 - 0.032]
        slots = [(cols_x[0], rows_y[0]), (cols_x[1], rows_y[0]),
                 (cols_x[0], rows_y[1]), (cols_x[1], rows_y[1])]
        order = list(rng.permutation(4))
        bot_ids = order[:n_bot]
        free = [i for i in order[n_bot:]]
        base_ids = ([i for i in free if i < 2] + [i for i in free if i >= 2])[:n_box]
        yaws, pos = {}, {}
        for k, o in enumerate(boxes[:n_box]):
            if k < len(base_ids):
                sx, sy = slots[base_ids[k]]
                yaws[o['name']] = float(rng.uniform(-0.30, 0.30)) + (math.pi if rng.random() < 0.5 else 0.0)
                pos[o['name']] = np.array([sx + rng.uniform(-0.004, 0.004), sy + rng.uniform(-0.004, 0.004),
                                           self.floor_top + 0.025 + 0.002])
            else:
                cand = [j for j in range(len(base_ids)) if base_ids[j] >= 2] + \
                       [j for j in range(len(base_ids)) if base_ids[j] < 2]
                j = cand[k - len(base_ids)]
                base = boxes[j]['name']
                yaws[o['name']] = yaws[base] + float(rng.uniform(-0.12, 0.12))
                pos[o['name']] = np.array([pos[base][0] + rng.uniform(-0.008, 0.008),
                                           pos[base][1] + rng.uniform(-0.008, 0.008),
                                           self.floor_top + 0.050 + 0.025 + 0.003])
        for k, o in enumerate(bottles[:n_bot]):
            sx, sy = slots[bot_ids[k]]
            yaws[o['name']] = float(rng.uniform(-math.pi, math.pi))
            pos[o['name']] = np.array([sx + rng.uniform(-0.004, 0.004), sy + rng.uniform(-0.004, 0.004),
                                       self.floor_top + BOTTLE_HALF + 0.002])
        for o in self.objs:
            n = o['name']
            b = self.obj_fb[n]
            if n not in names:
                b.set_translation(self.data, np.array([-2.0 - 0.20 * self.objs.index(o), -1.0, 0.12]))
                b.set_rotation(self.data, np.array([0.0, 0.0, 0.0, 1.0]))
            else:
                R0 = quat_xyzw_to_mat(quat_from_yaw(yaws[n]))
                tilt = axis_angle([1, 0, 0], float(rng.uniform(-0.03, 0.03))) @ \
                    axis_angle([0, 1, 0], float(rng.uniform(-0.03, 0.03))) @ R0
                b.set_translation(self.data, pos[n])
                b.set_rotation(self.data, rot_to_quat_xyzw(tilt))
            b.set_global_linear_velocity(self.data, np.zeros(3))
            b.set_global_angular_velocity(self.data, np.zeros(3))
        try:
            for _ in range(45):
                for wa in self.wheel_acts:
                    wa.set_ctrl(self.data, 0.0)
                self.model.step(self.data)
        except RuntimeError:
            try:
                self.data.reset()
            except Exception:
                pass
            return None
        return [o['name'] for o in active]

    def obj_pose(self, name):
        p = np.asarray(self.obj_fb[name].get_translation(self.data), dtype=float)
        R = quat_xyzw_to_mat(np.asarray(self.obj_fb[name].get_rotation(self.data), dtype=float))
        return p, R

    def set_right_arm(self, q, grip_q):
        for j, a, v in zip(self.arm_joints['right'], self.arm_acts['right'], q):
            j.set_dof_pos(self.data, np.array([v]))
            j.set_dof_vel(self.data, np.array([0.0]))
            a.set_ctrl(self.data, float(v))
        self.grip_joint['right'].set_dof_pos(self.data, np.array([grip_q]))
        self.grip_joint['right'].set_dof_vel(self.data, np.array([0.0]))
        self.grip_act['right'].set_ctrl(self.data, float(grip_q))
        # >= 14 steps (0.056 s) so the raycast depth camera (update_period 0.033 s) refreshes
        try:
            for _ in range(14):
                for wa in self.wheel_acts:
                    wa.set_ctrl(self.data, 0.0)
                self.model.step(self.data)
        except RuntimeError:
            # teleporting a closed gripper into an object can blow up the solver: skip this sample
            try:
                self.data.reset()
            except Exception:
                pass
            return False
        return True

    def pick_arm_pose(self, active_names):
        """Returns (q, grip_q) or None if IK fails."""
        rng = self.rng
        mode = rng.choice([0, 1, 2, 3], p=self.mode_p)
        name = active_names[int(rng.integers(0, len(active_names)))]
        p, R = self.obj_pose(name)
        yaw = float(rng.uniform(-0.35, 0.35))
        grip_q = float(rng.choice([0.0, 0.0, 0.25, 0.6, 0.9, 1.2, 1.35]))
        if mode == 0:
            # observe pose: centred over the bin (same as clutter_env)
            pos = np.array([self.bin['center'][0] + rng.uniform(-0.015, 0.015),
                            rng.uniform(2.37, 2.43), rng.uniform(0.88, 0.94)])
        elif mode == 1:
            pos = p + np.array([rng.uniform(-0.015, 0.015), -0.10 + rng.uniform(-0.02, 0.02),
                                0.035 + rng.uniform(-0.01, 0.02)])
            yaw = float(rng.uniform(-0.45, 0.45))
        elif mode == 2:
            pos = p + np.array([rng.uniform(-0.012, 0.012), -0.02 + rng.uniform(-0.012, 0.012),
                                0.005 + rng.uniform(-0.006, 0.010)])
            yaw = float(rng.uniform(-0.30, 0.30))
        else:
            pos = p + np.array([rng.uniform(-0.02, 0.02), -0.02 + rng.uniform(-0.02, 0.02),
                                0.06 + rng.uniform(-0.01, 0.03)])
            yaw = float(rng.uniform(-0.35, 0.35))
        roll = float(rng.uniform(-0.25, 0.25)) if mode >= 1 else 0.0
        R0 = self.ik.R_des_yaw('right', yaw)
        a_w = R0 @ self.ik.arm['right']['B_l'][:, 0]
        c_w = R0 @ self.ik.arm['right']['B_l'][:, 1]
        R_des = axis_angle(a_w, roll) @ R0
        q, pe, ae = self.ik.solve_R('right', pos, R_des, iters=120)
        if pe > 0.005 or ae > 0.04:
            return None
        return q, grip_q

    def capture(self, render):
        rgb = None
        for _ in range(12):
            for _ in range(2):
                render.sync(self.data, wait=True)
            task = render.get_camera(self.cam_idx).capture()
            render.sync(self.data, wait=True)
            px = np.asarray(task.take_image().pixels)
            rgb = np.ascontiguousarray(px[..., :3])
            if rgb.std() > 5.0 and rgb.mean() > 85.0:
                break
        depth = np.asarray(self.model.get_sensor_value('right_wrist_camera_depth', self.data),
                           dtype=np.float32).reshape(P.DEPTH_H, P.DEPTH_W, 4)[..., 0].copy()
        cam_pose = np.asarray(self.model.get_camera_poses(self.data), dtype=float)[self.cam_idx]
        return rgb, depth, cam_pose

    # ---------- labels ----------
    def project(self, pts_w, cam_pose):
        R = P.qmat_xyzw(cam_pose[3:7])
        pc = (pts_w - cam_pose[:3]) @ R
        z = -pc[:, 2]
        if np.any(z < 0.05):
            return None
        u = self.cx + self.fx * pc[:, 0] / z
        v = self.cy - self.fy * pc[:, 1] / z
        return np.stack([u, v], axis=1), z

    def labels_for(self, rgb, depth, cam_pose, active_names):
        H, W = rgb.shape[:2]
        R_cam = P.qmat_xyzw(cam_pose[3:7])
        cam_pos = cam_pose[:3]
        out = []
        for name in active_names:
            o = next(x for x in self.objs if x['name'] == name)
            p, R = self.obj_pose(name)
            if o['kind'] == 'box':
                pts = box_corners(o['size']) @ R.T + p
            else:
                pts = cylinder_points(BOTTLE_R, BOTTLE_HALF) @ R.T + p
            pr = self.project(pts, cam_pose)
            if pr is None:
                if getattr(self, 'debug', False):
                    print('  [lbl] %s: behind camera' % name)
                continue
            uv, z = pr
            x1, y1 = float(uv[:, 0].min()), float(uv[:, 1].min())
            x2, y2 = float(uv[:, 0].max()), float(uv[:, 1].max())
            x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(W - 1.0, x2), min(H - 1.0, y2)
            if (x2 - x1) < 18 or (y2 - y1) < 18 or (x2 - x1) * (y2 - y1) < 500:
                if getattr(self, 'debug', False):
                    print('  [lbl] %s: small/outside bbox (%.0f,%.0f)-(%.0f,%.0f)' % (name, x1, y1, x2, y2))
                continue
            # visibility: fraction of sample points on the object that are NOT occluded (depth test)
            if o['kind'] == 'box':
                hx, hy, hz = o['size'][0] / 2, o['size'][1] / 2, o['size'][2] / 2
                local = [[0, 0, 0], [hx, 0, 0], [-hx, 0, 0], [0, hy, 0], [0, -hy, 0], [0, 0, hz], [0, 0, -hz],
                         [hx, hy, hz], [-hx, hy, hz], [hx, -hy, hz], [-hx, -hy, hz],
                         [hx, hy, -hz], [-hx, hy, -hz], [hx, -hy, -hz], [-hx, -hy, -hz]]
            else:
                ang = np.linspace(0, 2 * math.pi, 8, endpoint=False)
                local = [[0, 0, 0], [0, 0, 0.035], [0, 0, -0.035]]
                for zz in (-BOTTLE_HALF, -0.01, 0.02, BOTTLE_HALF):
                    for a in ang:
                        local.append([BOTTLE_R * math.cos(a), BOTTLE_R * math.sin(a), zz])
            local = np.asarray(local, dtype=float)
            pts_w = local @ R.T + p
            pr_s = self.project(pts_w, cam_pose)
            if pr_s is None:
                continue
            uv_s, z_s = pr_s
            vis, tot = 0, 0
            for (uu, vv), zexp in zip(uv_s, z_s):
                if not (2 <= uu < W - 2 and 2 <= vv < H - 2):
                    continue
                tot += 1
                ud, vd = 32 + 50 * ((uu - self.cx) / self.fx), 24 - 50 * ((self.cy - vv) / self.fy)
                ui, vi = int(round(ud)), int(round(vd))
                zs = []
                for dv in (-1, 0, 1):
                    for du in (-1, 0, 1):
                        a_, b_ = ui + du, vi + dv
                        if 0 <= a_ < P.DEPTH_W and 0 <= b_ < P.DEPTH_H:
                            zz = float(depth[b_, a_])
                            if zz > 0.02:
                                zs.append(zz)
                if not zs:
                    continue
                z_obs = float(np.median(zs))
                # depth channel is z along the optical axis, same quantity as `zexp`.
                # hits closer than the gripper's own extent (knuckles/pads at 0.10..0.17 m from the
                # wrist camera) are the robot's own body, which is rendered translucent in RGB, so
                # they do not hide the object from the detector
                if z_obs < 0.175 or z_obs >= float(zexp) - 0.025:
                    vis += 1
            if tot < 3 or vis < 4 or vis / max(1, tot) < 0.30:
                if getattr(self, 'debug', False):
                    print('  [lbl] %s: occluded vis=%d/%d' % (name, vis, tot))
                continue
            cls = CLS_BOX if o['kind'] == 'box' else CLS_BOTTLE
            out.append((cls, x1, y1, x2, y2))
        # gripper: union of finger collision AABBs
        gx1, gy1, gx2, gy2 = 1e9, 1e9, -1e9, -1e9
        ok = False
        for g in self.gripper_geoms:
            try:
                aabb = np.asarray(g.get_world_aabb(self.data), dtype=float).reshape(2, 3)
            except Exception:
                continue
            corners = np.array([[aabb[0][0], aabb[0][1], aabb[0][2]], [aabb[1][0], aabb[0][1], aabb[0][2]],
                                [aabb[0][0], aabb[1][1], aabb[0][2]], [aabb[1][0], aabb[1][1], aabb[0][2]],
                                [aabb[0][0], aabb[0][1], aabb[1][2]], [aabb[1][0], aabb[0][1], aabb[1][2]],
                                [aabb[0][0], aabb[1][1], aabb[1][2]], [aabb[1][0], aabb[1][1], aabb[1][2]]])
            pr = self.project(corners, cam_pose)
            if pr is None:
                continue
            uv, _ = pr
            gx1, gy1 = min(gx1, float(uv[:, 0].min())), min(gy1, float(uv[:, 1].min()))
            gx2, gy2 = max(gx2, float(uv[:, 0].max())), max(gy2, float(uv[:, 1].max()))
            ok = True
        if ok:
            gx1, gy1, gx2, gy2 = max(0.0, gx1), max(0.0, gy1), min(W - 1.0, gx2), min(H - 1.0, gy2)
            if (gx2 - gx1) * (gy2 - gy1) > 900 and (gx2 - gx1) > 15 and (gy2 - gy1) > 15:
                out.append((CLS_GRIPPER, gx1, gy1, gx2, gy2))
        return out


def to_yolo_lines(labels, W, H):
    lines = []
    for cls, x1, y1, x2, y2 in labels:
        cx = 0.5 * (x1 + x2) / W
        cy = 0.5 * (y1 + y2) / H
        w = (x2 - x1) / W
        h = (y2 - y1) / H
        if w < 0.012 or h < 0.012:
            continue
        lines.append('%d %.6f %.6f %.6f %.6f' % (cls, cx, cy, w, h))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-train', type=int, default=700)
    ap.add_argument('--n-val', type=int, default=120)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--vis', type=int, default=8)
    ap.add_argument('--debug', action='store_true')
    ap.add_argument('--modes', type=str, default='0.40,0.25,0.20,0.15',
                    help='pose mixture probabilities: observe,pre-grasp,grasp,lifted')
    ap.add_argument('--box-range', type=str, default='4,6')
    ap.add_argument('--bot-range', type=str, default='1,2')
    ap.add_argument('--stack-p', type=float, default=0.35)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    sim = SceneSim(seed=args.seed)
    sim.debug = args.debug
    sim.mode_p = [float(v) for v in args.modes.split(',')]
    sim.box_range = tuple(int(v) for v in args.box_range.split(','))
    sim.bot_range = tuple(int(v) for v in args.bot_range.split(','))
    sim.stack_p = args.stack_p
    for split in ('train', 'val'):
        for sub in ('images', 'labels'):
            os.makedirs(os.path.join(args.out, split, sub), exist_ok=True)
    vis_dir = os.path.join(args.out, '_vis')
    os.makedirs(vis_dir, exist_ok=True)
    total = args.n_train + args.n_val
    t0 = time.time()
    made = {'train': 0, 'val': 0}
    vis_left = args.vis
    with RenderApp(headless=True) as render:
        render.launch(sim.model)
        for i in range(total):
            split = 'train' if i < args.n_train else 'val'
            sim.reset_robot()
            active = sim.place_objects()
            if active is None:
                continue
            pose = None
            for _ in range(8):
                pose = sim.pick_arm_pose(active)
                if pose is not None:
                    break
            if pose is None:
                continue
            q, grip_q = pose
            if not sim.set_right_arm(q, grip_q):
                continue
            rgb, depth, cam_pose = sim.capture(render)
            labels = sim.labels_for(rgb, depth, cam_pose, active)
            lines = to_yolo_lines(labels, rgb.shape[1], rgb.shape[0])
            if not lines:
                continue
            idx = made[split]
            stem = '%s_%05d' % (split, idx)
            Image.fromarray(rgb).save(os.path.join(args.out, split, 'images', stem + '.jpg'), quality=92)
            with open(os.path.join(args.out, split, 'labels', stem + '.txt'), 'w', encoding='utf-8') as f:
                f.write('\n'.join(lines) + '\n')
            made[split] += 1
            if vis_left > 0 and split == 'train':
                img = Image.fromarray(rgb)
                dr = ImageDraw.Draw(img)
                cols = {0: (0, 80, 255), 1: (255, 0, 0), 3: (0, 190, 0)}
                for cls, x1, y1, x2, y2 in labels:
                    dr.rectangle([x1, y1, x2, y2], outline=cols.get(cls, (255, 255, 0)), width=2)
                    dr.text((x1 + 2, max(0, y1 - 12)), str(cls), fill=cols.get(cls, (255, 255, 0)))
                img.save(os.path.join(vis_dir, stem + '_vis.jpg'), quality=90)
                vis_left -= 1
            if (i + 1) % 50 == 0:
                el = time.time() - t0
                print('progress %d/%d  train=%d val=%d  %.1fs (%.2fs/sample)' % (
                    i + 1, total, made['train'], made['val'], el, el / (i + 1)), flush=True)
    yaml = os.path.join(args.out, 'data_clutter.yaml')
    with open(yaml, 'w', encoding='utf-8') as f:
        f.write('path: %s\ntrain: train/images\nval: val/images\nnc: 4\nnames:\n  0: medicine_bottle\n'
                '  1: medicine_box\n  2: medicine_cabinet\n  3: robot_gripper\n' % args.out.replace('\\', '/'))
    print('DONE train=%d val=%d  %.1fs  -> %s' % (made['train'], made['val'], time.time() - t0, args.out))


if __name__ == '__main__':
    main()
