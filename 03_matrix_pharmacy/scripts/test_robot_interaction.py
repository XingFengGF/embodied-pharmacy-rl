# -*- coding: utf-8 -*-
r"""Test Galbot G1 + pharmacy scene interaction in MotrixSim CPU mode.

Run:
    & 'D:\matrix sim\motrixsim\.venv\Scripts\python.exe' scripts/test_robot_interaction.py [mode]
mode: settle (default) | reach
"""
import os, sys, time, math, json
import numpy as np
import motrixsim as mx

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML = os.path.join(PROJ, 'mjcf', 'pharmacy_with_g1.xml')
sys.path.insert(0, os.path.join(PROJ, 'scripts'))
import layout as L


def get_base_pose(model, data):
    fb = model.get_body('base_link').floatingbase
    return np.asarray(fb.get_dof_pos(data))


def med_pos(model, data, name):
    return np.asarray(model.get_body(name).floatingbase.get_dof_pos(data)[:3])


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'settle'
    t0 = time.time()
    model = mx.load_model(XML)
    data = mx.SceneData(model)
    print('[test] loaded in %.2fs: bodies=%d links=%d joints=%d actuators=%d' % (
        time.time() - t0, model.num_bodies, model.num_links, model.num_joints, model.num_actuators))
    items = L.medicine_layout()
    init = {it['name']: med_pos(model, data, it['name']) for it in items}
    base0 = get_base_pose(model, data)
    print('[test] base_link init pos=%s' % np.round(base0[:3], 4))

    # settle 1.0 s (500 steps @ 0.002)
    t1 = time.time()
    for _ in range(500):
        mx.step(model, data)
    print('[test] settle 500 steps %.2fs' % (time.time() - t1))
    base1 = get_base_pose(model, data)
    print('[test] base_link after settle pos=%s quat=%s' % (np.round(base1[:3], 4), np.round(base1[3:7], 3)))
    drift = {n: float(np.linalg.norm(med_pos(model, data, n) - init[n])) for n in init}
    moved = {n: d for n, d in drift.items() if d > 0.005}
    print('[test] medicines moved(>5mm) after settle: %d %s | max drift=%.4f' % (
        len(moved), list(moved.items())[:5], max(drift.values())))
    # robot link poses
    for ln in ['base_link', 'torso_link', 'right_arm_link7', 'right_gripper_base_link', 'left_gripper_base_link']:
        try:
            p = model.get_link(ln).get_pose(data)
            print('[test] link %-26s pos=%s' % (ln, np.round(np.asarray(p)[:3] if len(np.asarray(p).shape) else p, 4)))
        except Exception as e:
            print('[test] link %s err %s' % (ln, e))

    if mode == 'reach':
        # simple demo: drive right arm joints to swing gripper forward, check whether a medicine gets touched
        # print current gripper pos first
        g = np.asarray(model.get_link('right_gripper_base_link').get_pose(data))
        print('[test] right gripper pose raw:', np.round(g, 4))
        # move right arm joints toward a reach-forward posture
        targets = {
            'right_arm_joint1': 0.0, 'right_arm_joint2': -0.6, 'right_arm_joint3': 0.0,
            'right_arm_joint4': 0.9, 'right_arm_joint5': 0.0, 'right_arm_joint6': 0.0, 'right_arm_joint7': 0.0,
            'right_gripper_joint': 1.5,
        }
        for n, v in targets.items():
            model.get_actuator(n).set_ctrl(data, float(v))
        for i in range(1000):
            mx.step(model, data)
        g2 = np.asarray(model.get_link('right_gripper_base_link').get_pose(data))
        print('[test] right gripper after reach:', np.round(g2, 4))
        drift2 = {n: float(np.linalg.norm(med_pos(model, data, n) - init[n])) for n in init}
        moved2 = {n: d for n, d in drift2.items() if d > 0.005}
        print('[test] medicines moved after reach: %d %s' % (len(moved2), list(moved2.items())[:8]))


if __name__ == '__main__':
    main()
