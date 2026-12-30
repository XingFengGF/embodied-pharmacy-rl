# -*- coding: utf-8 -*-
"""Dual-arm 6-DOF IK for the Galbot G1 grippers (kinematics solved with mujoco on the same MJCF).

Both grippers are modelled by a virtual TCP point 0.14 m along the gripper approach axis
from `<side>_gripper_base_link`.  Desired world orientation is described by
    approach a_w(yaw) = Rz(yaw) @ [0, 1, 0]   (gripper comes from -Y, pointing to +Y)
    closing  c_w(yaw) = Rz(yaw) @ [1, 0, 0]   (fingers pinch along X)
which is exactly the orientation convention used by the verified single-arm grasp baseline.

Run standalone smoke check:
    & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts/g1_dual_arm_ik.py
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)

XML = os.path.join(PROJ, 'mjcf', 'pharmacy_rl_grasp.xml')
ARM_JOINTS = {s: ['%s_arm_joint%d' % (s, i) for i in range(1, 8)] for s in ('left', 'right')}
TCP_OFFSET = 0.14


def _import_mujoco():
    """v9: mujoco is a TRAINING-side-only dependency (lazy import, not in
    competition_submission/requirements.txt). Fail with an actionable
    message instead of a bare ModuleNotFoundError deep in IK init."""
    try:
        import mujoco
    except ImportError as exc:
        raise RuntimeError(
            'g1_dual_arm_ik needs the mujoco package (training side only; '
            'not declared in competition_submission/requirements.txt). '
            'Install it in the sim venv, or keep IK out of the submission '
            'package. Original error: %r' % (exc,)) from exc
    return mujoco


def load_mujoco_compat(xml_path):
    """MuJoCo cannot parse motrixsim-only <lidar>/<raycastcamera>; strip them in a temp copy."""
    mujoco = _import_mujoco()
    tree = ET.parse(xml_path)
    root = tree.getroot()
    sens = root.find('sensor')
    if sens is not None:
        for ch in list(sens):
            if ch.tag in ('lidar', 'raycastcamera'):
                sens.remove(ch)
    asset = root.find('asset')
    if asset is not None:
        for ch in list(asset):
            if ch.tag == 'lidar':
                asset.remove(ch)
    fd, tmp = tempfile.mkstemp(prefix='_mujoco_compat_', suffix='.xml', dir=os.path.dirname(xml_path))
    os.close(fd)
    tree.write(tmp, encoding='utf-8', xml_declaration=True)
    try:
        return mujoco.MjModel.from_xml_path(tmp)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def quat_wxyz_from_yaw(yaw: float) -> np.ndarray:
    """MuJoCo quaternion order (w, x, y, z)."""
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)], dtype=float)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_err(R_des: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
    """Axis-angle error vector (world frame) rotating R_cur onto R_des."""
    Re = R_des @ R_cur.T
    ang = math.acos(max(-1.0, min(1.0, (float(np.trace(Re)) - 1.0) / 2.0)))
    if ang < 1e-6:
        return np.zeros(3)
    axis = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) / (2.0 * math.sin(ang))
    return axis * ang


def axis_angle(axis, ang: float) -> np.ndarray:
    """Rotation matrix about a (not necessarily unit) world axis by ang radians (Rodrigues)."""
    ax = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(ax))
    if n < 1e-9 or abs(ang) < 1e-12:
        return np.eye(3)
    ax = ax / n
    K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


class DualArmIK:
    """Damped-least-squares IK for both G1 arms, base fixed at `base_pose` (x, y, yaw)."""

    def __init__(self, xml_path: str = XML, base_pose=(1.21, 1.78, math.pi / 2.0),
                 flip: dict | None = None):
        mujoco = _import_mujoco()
        self.mujoco = mujoco
        # flip[side] = True rolls the gripper 180 deg about its approach axis (knuckles up instead of down)
        self.flip = {'left': False, 'right': False}
        if flip:
            self.flip.update(flip)
        self.mm = load_mujoco_compat(xml_path)
        self.dd = mujoco.MjData(self.mm)
        self.dd.qpos[:] = self.mm.qpos0
        bid_base = mujoco.mj_name2id(self.mm, mujoco.mjtObj.mjOBJ_BODY, 'base_link')
        jid_free = None
        for j in range(self.mm.njnt):
            if self.mm.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and self.mm.jnt_bodyid[j] == bid_base:
                jid_free = j
                break
        adr = self.mm.jnt_qposadr[jid_free]
        self._base_adr = adr
        self.dd.qpos[adr:adr + 3] = [base_pose[0], base_pose[1], self.mm.qpos0[adr + 2]]
        self.dd.qpos[adr + 3:adr + 7] = quat_wxyz_from_yaw(base_pose[2])
        mujoco.mj_forward(self.mm, self.dd)
        # joints that also move the arms (leg/torso column + head): synced from the sim each step
        self._sync_joints = {}
        for n in ('leg_joint1', 'leg_joint2', 'leg_joint3', 'leg_joint4', 'leg_joint5',
                  'head_joint1', 'head_joint2'):
            jid = mujoco.mj_name2id(self.mm, mujoco.mjtObj.mjOBJ_JOINT, n)
            if jid >= 0:
                self._sync_joints[n] = int(self.mm.jnt_qposadr[jid])

        self.arm = {}
        for side in ('left', 'right'):
            b = mujoco.mj_name2id(self.mm, mujoco.mjtObj.mjOBJ_BODY, '%s_gripper_base_link' % side)
            rf = mujoco.mj_name2id(self.mm, mujoco.mjtObj.mjOBJ_BODY, '%s_gripper_r_finger_link' % side)
            lf = mujoco.mj_name2id(self.mm, mujoco.mjtObj.mjOBJ_BODY, '%s_gripper_l_finger_link' % side)
            Rb = self.dd.xmat[b].reshape(3, 3)
            pb = self.dd.xpos[b].copy()
            a_l = Rb.T @ ((self.dd.xpos[rf] + self.dd.xpos[lf]) * 0.5 - pb)
            a_l = a_l / np.linalg.norm(a_l)
            c_l = Rb.T @ (self.dd.xpos[rf] - self.dd.xpos[lf])
            c_l = c_l / np.linalg.norm(c_l)
            B_l = np.column_stack([a_l, c_l, np.cross(a_l, c_l)])
            jids = [mujoco.mj_name2id(self.mm, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS[side]]
            aids = [mujoco.mj_name2id(self.mm, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_JOINTS[side]]
            self.arm[side] = {
                'bid': b, 'a_l': a_l, 'c_l': c_l, 'B_l': B_l, 'flip': bool(self.flip[side]),
                'qadr': [int(self.mm.jnt_qposadr[j]) for j in jids],
                'dadr': [int(self.mm.jnt_dofadr[j]) for j in jids],
                'lo': np.array([self.mm.jnt_range[j][0] for j in jids], dtype=float),
                'hi': np.array([self.mm.jnt_range[j][1] for j in jids], dtype=float),
                'lim': np.array([float(self.mm.actuator_forcerange[a][1]) for a in aids], dtype=float),
            }

        # geom groups for offline collision checks (shelf board vs arms, left arm vs right arm)
        self._geom_names = {}
        self._geom_body = {}
        self._side_geoms = {'left': set(), 'right': set()}
        self._shelf_geoms = set()
        for gi in range(self.mm.ngeom):
            nm = mujoco.mj_id2name(self.mm, mujoco.mjtObj.mjOBJ_GEOM, gi) or ''
            bn = mujoco.mj_id2name(self.mm, mujoco.mjtObj.mjOBJ_BODY, int(self.mm.geom_bodyid[gi])) or ''
            self._geom_names[gi] = nm
            self._geom_body[gi] = bn
            if 'shelf' in nm or 'shelf' in bn:
                self._shelf_geoms.add(gi)
            for s in ('left', 'right'):
                if bn.startswith(s + '_'):
                    self._side_geoms[s].add(gi)

    def fk(self, side: str, q: np.ndarray):
        a = self.arm[side]
        for i, adr in enumerate(a['qadr']):
            self.dd.qpos[adr] = q[i]
        self.mujoco.mj_forward(self.mm, self.dd)
        Rb = self.dd.xmat[a['bid']].reshape(3, 3)
        return self.dd.xpos[a['bid']] + Rb @ a['a_l'] * TCP_OFFSET, Rb

    def sync(self, base_pos, base_quat_xyzw, extra_q: dict | None = None):
        """Mirror the actual base pose and torso/head joints from the simulator into the IK model."""
        self.dd.qpos[self._base_adr:self._base_adr + 3] = base_pos
        q = base_quat_xyzw
        self.dd.qpos[self._base_adr + 3:self._base_adr + 7] = [q[3], q[0], q[1], q[2]]  # xyzw -> wxyz
        if extra_q:
            for n, adr in self._sync_joints.items():
                if n in extra_q:
                    self.dd.qpos[adr] = extra_q[n]

    def R_des_yaw(self, side: str, yaw: float):
        """Gripper base-link rotation for approach a_w = Rz(yaw)@[0,1,0], closing c_w = Rz(yaw)@[1,0,0]."""
        a = self.arm[side]
        Rz = rot_z(yaw)
        a_w = Rz @ np.array([0.0, 1.0, 0.0])
        c_w = Rz @ np.array([1.0, 0.0, 0.0])
        if a.get('flip', False):
            c_w = -c_w
        B_w = np.column_stack([a_w, c_w, np.cross(a_w, c_w)])
        return B_w @ a['B_l'].T

    def solve_R(self, side: str, pos, R_des, q_init=None, iters: int = 18, lam: float = 0.05,
                w_rot: float = 0.6, pos_tol: float = 0.0012, rot_tol: float = 0.015):
        """Damped-LS IK for TCP at `pos` with explicit gripper rotation R_des (world)."""
        a = self.arm[side]
        pos = np.asarray(pos, dtype=float)
        R_des = np.asarray(R_des, dtype=float)
        q = np.zeros(7) if q_init is None else np.array(q_init, dtype=float).copy()
        q = np.clip(q, a['lo'], a['hi'])
        for _ in range(iters):
            p, Rb = self.fk(side, q)
            ep = pos - p
            er = rot_err(R_des, Rb)
            if np.linalg.norm(ep) < pos_tol and np.linalg.norm(er) < rot_tol:
                break
            e = np.concatenate([ep, w_rot * er])
            jacp = np.zeros((3, self.mm.nv))
            jacr = np.zeros((3, self.mm.nv))
            self.mujoco.mj_jacBody(self.mm, self.dd, jacp, jacr, a['bid'])
            J = np.vstack([jacp[:, a['dadr']], jacr[:, a['dadr']]])
            dq = J.T @ np.linalg.solve(J @ J.T + (lam * lam) * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), a['lo'], a['hi'])
        p, Rb = self.fk(side, q)
        return q, float(np.linalg.norm(pos - p)), float(np.linalg.norm(rot_err(R_des, Rb)))

    def solve(self, side: str, pos, yaw: float, q_init=None, iters: int = 18, lam: float = 0.05,
              w_rot: float = 0.6, pos_tol: float = 0.0012, rot_tol: float = 0.015):
        """Return (q, pos_err, rot_err) for TCP at `pos` with gripper yaw (about Z) `yaw`."""
        return self.solve_R(side, pos, self.R_des_yaw(side, yaw), q_init=q_init, iters=iters, lam=lam,
                            w_rot=w_rot, pos_tol=pos_tol, rot_tol=rot_tol)

    def solve_best(self, side: str, pos, yaw: float, q_init=None, restarts: int = 24, seed: int = 0,
                   margin_weight: float = 0.03):
        """Multi-start IK picking the solution with the largest joint-limit margin (offline planning)."""
        a = self.arm[side]
        rng = np.random.default_rng(seed)
        seeds = [np.zeros(7) if q_init is None else np.array(q_init, dtype=float)]
        for _ in range(restarts):
            seeds.append(rng.uniform(a['lo'] * 0.8, a['hi'] * 0.8))
        best = None
        for q0 in seeds:
            q, pe, ae = self.solve(side, pos, yaw, q_init=q0, iters=220)
            if pe > 0.002 or ae > 0.02:
                continue
            margin = np.minimum(q - a['lo'], a['hi'] - q)
            cost = margin_weight * float(np.sum(1.0 / (margin + 0.05)))
            if q_init is not None:
                cost += 0.01 * float(np.sum(np.abs(q - q_init)))
            if best is None or cost < best[0]:
                best = (cost, q.copy(), pe, ae)
        if best is None:
            q, pe, ae = self.solve(side, pos, yaw, q_init=q_init, iters=300)
            return q, pe, ae
        return best[1], best[2], best[3]

    def solve_candidates(self, side: str, pos, yaw: float, n: int = 80, seed: int = 0, q_init=None):
        """All converged IK branches for a pose (random restarts, offline planning)."""
        a = self.arm[side]
        rng = np.random.default_rng(seed)
        out = []
        seeds = [np.zeros(7) if q_init is None else np.array(q_init, dtype=float)]
        seeds += [rng.uniform(a['lo'] * 0.85, a['hi'] * 0.85) for _ in range(n)]
        for q0 in seeds:
            q, pe, ae = self.solve(side, pos, yaw, q_init=q0, iters=180)
            if pe < 0.002 and ae < 0.02:
                if not any(np.max(np.abs(q - q2)) < 0.05 for q2 in out):
                    out.append(q.copy())
        return out

    def evaluate_pose(self, q_map: dict, other_side: str | None = None):
        """Offline check: gravity torque ratios, shelf collisions and arm-arm collisions for a pose."""
        for side, q in q_map.items():
            a = self.arm[side]
            for i, adr in enumerate(a['qadr']):
                self.dd.qpos[adr] = q[i]
        self.mujoco.mj_forward(self.mm, self.dd)
        res = {'torque_ratio': 0.0, 'shelf_contacts': 0, 'arm_contacts': 0, 'worst_dist': 0.0}
        for side, q in q_map.items():
            a = self.arm[side]
            tau = np.array([abs(self.dd.qfrc_bias[d]) for d in a['dadr']], dtype=float)
            res['torque_ratio'] = max(res['torque_ratio'], float(np.max(tau / a['lim'])))
        for ci in range(self.dd.ncon):
            c = self.dd.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            sides_hit = []
            for side in q_map:
                sg = self._side_geoms[side]
                if (g1 in sg and g2 in self._shelf_geoms) or (g2 in sg and g1 in self._shelf_geoms):
                    res['shelf_contacts'] += 1
                    res['worst_dist'] = min(res['worst_dist'], float(c.dist))
                if g1 in sg or g2 in sg:
                    sides_hit.append(side)
            if len(set(sides_hit)) == 2:
                res['arm_contacts'] += 1
                res['worst_dist'] = min(res['worst_dist'], float(c.dist))
        return res


if __name__ == '__main__':
    ik = DualArmIK()
    target = np.array([1.21, 2.65, 0.79])
    for side, yaw in (('right', math.radians(20.0)), ('left', math.radians(-20.0))):
        q, pe, ae = ik.solve(side, target, yaw)
        print('%s yaw=%+.0f pos_err=%.4f rot_err=%.4f q=%s' % (side, math.degrees(yaw), pe, ae, np.round(q, 3)))
