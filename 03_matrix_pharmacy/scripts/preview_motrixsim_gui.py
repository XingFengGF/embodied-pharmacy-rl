# -*- coding: utf-8 -*-
r"""Smoke-test / screenshot of the pharmacy MJCF in the local MotrixSim viewer (CPU mode).

Follows the same pattern as <PROJECT_ROOT>/03_matrix_pharmacy sim\galbot_g1\launch_g1_gpu.py (CPU path).
Run with the motrixsim venv python:
    & '<MOTRIXSIM_ROOT>\.venv\Scripts\python.exe' scripts/preview_motrixsim_gui.py <xml> <out_png> [frames] [azimuth] [elevation] [distance] [lx ly lz]
"""
import os, sys, time
import numpy as np
import motrixsim as mx
from motrixsim.render import RenderApp

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

args = sys.argv[1:]
xml = args[0] if len(args) > 0 else os.path.join(PROJ, 'mjcf', 'pharmacy_scene.xml')
out_png = args[1] if len(args) > 1 else os.path.join(PROJ, 'renders', 'motrixsim_gui_check.png')
frames = int(args[2]) if len(args) > 2 else 30
azim = float(args[3]) if len(args) > 3 else -90.0
elev = float(args[4]) if len(args) > 4 else -12.0
dist = float(args[5]) if len(args) > 5 else 4.0
lookat = [float(x) for x in args[6:9]] if len(args) >= 9 else [0.0, 1.2, 1.0]

t0 = time.time()
model = mx.load_model(xml)
data = mx.SceneData(model)
print('[mx-gui] loaded %s: bodies=%d geoms=%d sites=%d (%.2fs)' % (
    os.path.basename(xml), model.num_bodies, model.num_geoms, model.num_sites, time.time() - t0))
with RenderApp("warn") as render:
    render.launch(model)
    try:
        render.system_camera.set_view(lookat=lookat, distance=dist, elevation=elev, azimuth=azim)
    except Exception as e:
        print('[mx-gui] set_view failed:', e)
    for i in range(frames):
        model.step(data)
        render.sync(data)
    # try to grab a frame from the system camera
    try:
        cap = render.system_camera.capture()
        render.sync(data)
        img = cap.take_image()
        if img is not None:
            px = np.asarray(img.pixels)
            print('[mx-gui] capture shape=%s dtype=%s mean=%s std=%.1f uniq=%d' % (
                px.shape, px.dtype, np.round(px[:, :, :3].reshape(-1, 3).mean(0), 1), px[:, :, :3].std(),
                len(np.unique(px[:, :, :3].reshape(-1, 3), axis=0))))
            try:
                from PIL import Image
                Image.fromarray(px[:, :, :3]).save(out_png)
                print('[mx-gui] saved', out_png)
            except Exception as e:
                print('[mx-gui] save failed:', e)
        else:
            print('[mx-gui] capture returned None')
    except Exception as e:
        print('[mx-gui] capture failed:', repr(e))
    print('[mx-gui] ran %d frames in %.2fs' % (frames, time.time() - t0))
