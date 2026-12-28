# -*- coding: utf-8 -*-
r"""Grasp test: Galbot G1 (right arm) picks a medicine box from shelf_03_layer_01.

IK is planned with mujoco (installed in the motrixsim venv) on the same merged MJCF,
then executed in MotrixSim (CPU) with position actuators.

Run:
    & 'D:\matrix sim\motrixsim\.venv\Scripts\python.exe' scripts/test_robot_grasp.py
"""
import os, sys, json, math, time
import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML = os.path.join(PROJ, 'mjcf', 'pharmacy_with_g1.xml')
sys.path.insert(0, os.path.join(PROJ, 'scripts'))
import layout as L

TARGET_ITEM = 'medicine_box_022'   # shelf_03_layer_01, slot 3: (0.90, 2.64, 0.775)
ARM_JOINTS = ['right_arm_joint%d' % i for i in range(1, 8)]


def load_mujoco_compat(xml_path):
    """MuJoCo cannot parse motrixsim-only <lidar>/<raycastcamera> elements; strip them in a temp copy."""
    import mujoco, xml.etree.ElementTree as ET
    tree = ET.parse(xml_path); root = tree.getroot()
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
    tmp = os.path.join(os.path.dirname(xml_path), '_tmp_mujoco_compat.xml')
    tree.write(tmp, encoding='utf-8', xml_declaration=True)
    try:
        return mujoco.MjModel.from_xml_path(tmp)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def quat2mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_err(R_des, R_cur):
    """axis-angle error vector (world frame) rotating R_cur onto R_des."""
    Re = R_des @ R_cur.T
    ang = math.acos(max(-1.0, min(1.0, (np.trace(Re) - 1.0) / 2.0)))
    if ang < 1e-6:
        return np.zeros(3)
    axis = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) / (2.0 * math.sin(ang))
    return axis * ang


def make_ik(mj):
    import mujoco
    m, d = mj
    tcp_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'right_gripper_tcp_link')
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
    qadr = [m.jnt_qposadr[j] for j in jids]
    dadr = [m.jnt_dofadr[j] for j in jids]
    ranges = [m.jnt_range[j] for j in jids]

    def fk(q):
        for i, a in enumerate(qadr):
            d.qpos[a] = q[i]
        mujoco.mj_forward(m, d)
        return d.xpos[tcp_bid].copy(), d.xmat[tcp_bid].reshape(3, 3).copy()

    def solve(target_pos, target_R, q0, iters=220, lam=0.04, w_rot=0.6):
        q = np.array(q0, dtype=float)
        for _ in range(iters):
            p, R = fk(q)
            er = rot_err(target_R, R)
            ang = float(np.linalg.norm(er))
            e = np.concatenate([target_pos - p, w_rot * er])
            if np.linalg.norm(e[:3]) < 0.002 and ang < 0.03:
                break
            jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
            mujoco.mj_jacBody(m, d, jacp, jacr, tcp_bid)
            J = np.vstack([jacp[:, dadr], jacr[:, dadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(6), e)
            dq = np.clip(dq, -0.3, 0.3)
            q = q + dq
            for i in range(7):
                lo, hi = ranges[i]
                q[i] = min(max(q[i], lo), hi)
        p, R = fk(q)
        return q, float(np.linalg.norm(target_pos - p)), float(np.linalg.norm(rot_err(target_R, R)))

    return fk, solve


def path_ok(fk, q_from, q_to, n=16, max_y=2.42, z_lo=0.55, z_hi=1.06, x_lo=0.15, x_hi=2.05):
    """Check the straight joint interpolation stays in the allowed box (clear of the shelf)."""
    for t in np.linspace(0.0, 1.0, n):
        p, _ = fk(q_from + (q_to - q_from) * t)
        if p[1] > max_y or p[2] > z_hi or p[2] < z_lo or p[0] < x_lo or p[0] > x_hi:
            return False
    return True


def plan_reach(fk, solve, target_pos, target_R, q_from, restarts=80, seed=11, **limits):
    """Pick a feasible IK branch whose straight joint path from q_from stays clear of the shelf."""
    best = None
    rng = np.random.default_rng(seed)
    cands = [solve(target_pos, target_R, q_from)] + [solve(target_pos, target_R, rng.uniform(-1.2, 1.2, 7)) for _ in range(restarts)]
    for q, pe, ae in cands:
        if pe > 0.006 or ae > 0.05:
            continue
        if not path_ok(fk, q_from, q, **limits):
            continue
        score = float(np.sum(np.abs(q - q_from))) + 5.0 * pe
        if best is None or score < best[3]:
            best = (q, pe, ae, score)
    if best is None:
        ok = [c for c in cands if c[1] <= 0.01]
        ok.sort(key=lambda c: c[1] + 0.2 * c[2])
        q, pe, ae = ok[0]
        best = (q, pe, ae, 0.0)
    return best[0], best[1], best[2]


def main():
    import motrixsim as mx
    items = {it['name']: it for it in L.medicine_layout()}
    target = items[TARGET_ITEM]
    box_pos = np.array(target['pos'], dtype=float)
    print('[grasp] target %s at %s size %s' % (TARGET_ITEM, np.round(box_pos, 4), target['size']))

    # ---- rest frame geometry in mujoco (merged model, robot yawed 90deg)
    import mujoco
    mm = load_mujoco_compat(XML)
    dd = mujoco.MjData(mm)
    dd.qpos[:] = mm.qpos0
    mujoco.mj_forward(mm, dd)
    bid_tcp = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, 'right_gripper_tcp_link')
    bid_base = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, 'right_gripper_base_link')
    bid_rf = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, 'right_gripper_r_finger_link')
    bid_lf = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, 'right_gripper_l_finger_link')
    R_base0 = dd.xmat[bid_base].reshape(3, 3)
    R_tcp0 = dd.xmat[bid_tcp].reshape(3, 3)
    appr_l = R_base0.T @ (dd.xpos[bid_tcp] - dd.xpos[bid_base]); appr_l /= np.linalg.norm(appr_l)
    close_l = R_base0.T @ (dd.xpos[bid_rf] - dd.xpos[bid_lf]); close_l /= np.linalg.norm(close_l)
    B_l = np.column_stack([appr_l, close_l, np.cross(appr_l, close_l)])
    # desired: approach +Y (towards shelf), closing along +X (pinch box width)
    a_w = np.array([0.0, 1.0, 0.0]); c_w = np.array([1.0, 0.0, 0.0])
    B_w = np.column_stack([a_w, c_w, np.cross(a_w, c_w)])
    R_des_base = B_w @ B_l.T
    R_rel = R_base0.T @ R_tcp0
    R_des_tcp = R_des_base @ R_rel
    print('[grasp] rest tcp=%s' % np.round(dd.xpos[bid_tcp], 3))
    mj = (mm, dd)

    fk, solve = make_ik(mj)
    q0 = np.zeros(7)
    pre_pos = np.array([box_pos[0], box_pos[1] - 0.24, box_pos[2]])      # 24 cm in front of box center (clear of shelf)
    # finger pads sit ~1 cm behind the TCP along the approach axis; put TCP just past box center
    grasp_pos = np.array([box_pos[0], box_pos[1] + 0.01, box_pos[2]])
    lift_pos = np.array([box_pos[0], box_pos[1] + 0.01, box_pos[2] + 0.12])

    q_pre, ep1, er1 = plan_reach(fk, solve, pre_pos, R_des_tcp, q0, restarts=80)
    print('[grasp] IK pre   err pos=%.4f rot=%.4f q=%s' % (ep1, er1, np.round(q_pre, 3)))
    q_grasp, ep2, er2 = plan_reach(fk, solve, grasp_pos, R_des_tcp, q_pre, restarts=20,
                                   max_y=2.78, z_lo=0.68, z_hi=0.95)
    print('[grasp] IK grasp err pos=%.4f rot=%.4f q=%s' % (ep2, er2, np.round(q_grasp, 3)))
    q_lift, ep3, er3 = plan_reach(fk, solve, lift_pos, R_des_tcp, q_grasp, restarts=20,
                                  max_y=2.78, z_lo=0.68, z_hi=1.05)
    print('[grasp] IK lift  err pos=%.4f rot=%.4f q=%s' % (ep3, er3, np.round(q_lift, 3)))

    # ---- execute in motrixsim
    model = mx.load_model(XML)
    data = mx.SceneData(model)
    def set_arm(q, grip):
        for n, v in zip(ARM_JOINTS, q):
            model.get_actuator(n).set_ctrl(data, float(v))
        model.get_actuator('right_gripper_joint').set_ctrl(data, float(grip))
    def cur_q():
        return np.array([float(model.get_joint(n).get_dof_pos(data)[0]) for n in ARM_JOINTS])
    def box_xyz():
        return np.asarray(model.get_body(TARGET_ITEM).floatingbase.get_dof_pos(data)[:3])
    def tcp_xyz():
        return np.asarray(model.get_link('right_gripper_tcp_link').get_pose(data)[:3])
    def run(steps):
        for _ in range(steps):
            mx.step(model, data)
    def ramp(q_to, grip, steps, hold=0):
        q_from = cur_q()
        for i in range(steps):
            a = min(1.0, (i + 1) / (steps * 0.6))
            a = a * a * (3 - 2 * a)
            set_arm(q_from + (q_to - q_from) * a, grip)
            mx.step(model, data)
        set_arm(q_to, grip)
        run(hold)

    run(300)  # settle robot + scene
    b0 = box_xyz(); print('[grasp] box before: %s | tcp=%s' % (np.round(b0, 4), np.round(tcp_xyz(), 4)))

    ramp(q_pre, 0.0, 1000, hold=200)    # 2 s move to pre-grasp
    print('[grasp] at pre-grasp: tcp=%s box=%s' % (np.round(tcp_xyz(), 4), np.round(box_xyz(), 4)))
    ramp(q_grasp, 0.0, 600, hold=200)   # move in
    print('[grasp] at grasp:     tcp=%s box=%s' % (np.round(tcp_xyz(), 4), np.round(box_xyz(), 4)))
    set_arm(q_grasp, 1.0); run(500)     # close gripper
    print('[grasp] after close:  box=%s' % np.round(box_xyz(), 4))
    ramp(q_lift, 1.0, 800, hold=0)      # lift
    b1 = box_xyz()
    print('[grasp] after lift:   box=%s | dz=%.3f | tcp=%s' % (np.round(b1, 4), float(b1[2] - b0[2]), np.round(tcp_xyz(), 4)))
    run(600)  # hold for 1.2 s to see if it stays in gripper
    b2 = box_xyz()
    print('[grasp] after hold:   box=%s | dz=%.3f' % (np.round(b2, 4), float(b2[2] - b0[2])))

    result = {
        'target': TARGET_ITEM, 'box_before': b0.tolist(), 'box_after_lift': b1.tolist(),
        'box_after_hold': b2.tolist(), 'dz_lift': float(b1[2] - b0[2]), 'dz_hold': float(b2[2] - b0[2]),
        'ik_err': {'pre': [ep1, er1], 'grasp': [ep2, er2], 'lift': [ep3, er3]},
        'grasp_success': bool((b2[2] - b0[2]) > 0.03),
    }
    out = os.path.join(PROJ, 'logs', 'robot_grasp_test.json')
    json.dump(result, open(out, 'w', encoding='utf-8'), indent=2)
    print('[grasp] RESULT', json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
