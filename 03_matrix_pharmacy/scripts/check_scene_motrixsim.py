# -*- coding: utf-8 -*-
r"""Sanity check of the generated MJCF with the local MotrixSim SDK (NOT a MATRiX validation).

Run with the motrixsim venv python:
    & 'D:\matrix sim\motrixsim\.venv\Scripts\python.exe' scripts/check_scene_motrixsim.py
"""
import os, sys, json, math, time

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, 'scripts'))
import layout as L

import motrixsim as mx


def check(xml_name, n_steps, full=True):
    path = os.path.join(PROJ, 'mjcf', xml_name)
    t0 = time.time()
    model = mx.load_model(path)
    data = mx.SceneData(model)
    load_s = time.time() - t0
    print('== %s' % xml_name)
    print('  load_ok=%.3fs bodies=%d geoms=%d sites=%d dofs=%d' % (
        load_s, model.num_bodies, model.num_geoms, model.num_sites, model.num_dof_pos))

    # name checks
    if full:
        slots = L.slot_anchors()
        items = L.medicine_layout()
        missing_sites = [a['name'] for a in slots if model.get_site(a['name']) is None]
        missing_bodies = [it['name'] for it in items if model.get_body(it['name']) is None]
        print('  slots_found=%d/%d medicines_found=%d/%d missing_sites=%s missing_bodies=%s' % (
            len(slots) - len(missing_sites), len(slots), len(items) - len(missing_bodies), len(items),
            missing_sites[:3], missing_bodies[:3]))
        check_names = [it['name'] for it in items]
    else:
        check_names = ['medicine_box_001', 'medicine_box_002', 'medicine_box_003']
        print('  bodies=%s' % model.body_names)

    init = {}
    for n in check_names:
        b = model.get_body(n)
        fb = b.floatingbase
        init[n] = fb.get_dof_pos(data)[:3].copy()

    t0 = time.time()
    for _ in range(n_steps):
        mx.step(model, data)
    sim_s = time.time() - t0

    bad = []
    max_dz = 0.0
    max_dxy = 0.0
    for n in check_names:
        p = model.get_body(n).floatingbase.get_dof_pos(data)[:3]
        dz = float(p[2] - init[n][2])
        dxy = float(math.hypot(p[0] - init[n][0], p[1] - init[n][1]))
        if (not all(math.isfinite(v) for v in p)) or abs(dz) > 0.02 or dxy > 0.02:
            bad.append((n, [round(float(v), 4) for v in p], round(dz, 4), round(dxy, 4)))
        max_dz = max(max_dz, abs(dz))
        max_dxy = max(max_dxy, dxy)
    print('  steps=%d sim=%.3fs (%.1f x realtime, %d bodies) max_dz=%.4f max_dxy=%.4f unstable=%d' % (
        n_steps, sim_s, n_steps * model.options.timestep / max(sim_s, 1e-9), len(check_names), max_dz, max_dxy, len(bad)))
    for b in bad[:8]:
        print('   UNSTABLE', b)
    return {'xml': xml_name, 'bodies': model.num_bodies, 'geoms': model.num_geoms,
            'sites': model.num_sites, 'load_s': round(load_s, 3), 'steps': n_steps,
            'sim_s': round(sim_s, 3), 'max_dz': round(max_dz, 5), 'max_dxy': round(max_dxy, 5),
            'unstable': len(bad)}


def main():
    out = []
    out.append(check('minimal_sample.xml', 500, full=False))
    out.append(check('pharmacy_scene.xml', 500, full=True))
    path = os.path.join(PROJ, 'logs', 'motrixsim_load_check.json')
    json.dump(out, open(path, 'w', encoding='utf-8'), indent=2)
    print('CHECK_OK ->', path)


if __name__ == '__main__':
    main()
