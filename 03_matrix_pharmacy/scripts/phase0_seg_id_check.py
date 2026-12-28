# -*- coding: utf-8 -*-
"""Synthetic check of MotrixSim R8 segmentation id clamping (ids >= 255 -> 255).

Run (MotrixSim venv):
  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts\\phase0_seg_id_check.py
Out: logs/phase0_seg_id_check.json
"""
import json
import math
import os

import numpy as np
from motrixsim import msd, SceneData, step
from motrixsim.render import RenderApp

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJ, "logs", "phase0_seg_id_check.json")


def main():
    n, cols, rows, sp, dist = 300, 20, 15, 0.06, 2.5
    boxes = []
    for k in range(n):
        r, c = divmod(k, cols)
        x = (c - (cols - 1) / 2) * sp
        z = (r - (rows - 1) / 2) * sp
        boxes.append('<geom name="g%03d" type="box" size="0.02 0.02 0.02" pos="%.4f %.2f %.4f" rgba="0.8 0.2 0.2 1"/>' % (k, x, dist, z))
    xml = ('<mujoco><worldbody><light pos="0 1 0" dir="0 1 0"/>' + "".join(boxes) +
           '<camera name="cam_rgb" pos="0 0 0" xyaxes="1 0 0 0 0 1" fovy="45"/>'
           '<camera name="cam_seg" pos="0 0 0" xyaxes="1 0 0 0 0 1" fovy="45"/></worldbody></mujoco>')
    world = msd.from_str(xml)
    for c in world.hierarchy.cameras:
        c.render_target = msd.RenderTarget.Image
        c.resolution = [1600, 1200]
        c.segmentation = msd.Segmentation.Id if c.name == "cam_seg" else msd.Segmentation.Disable
    model = world.build()
    data = SceneData(model)
    names = list(model.geom_names)
    with RenderApp(headless=True) as render:
        render.launch(model)
        for _ in range(3):
            step(model, data)
        for _ in range(4):
            render.sync(data, wait=True)
        task = render.get_camera(1).capture()
        render.sync(data, wait=True)
        img = task.take_image()
        seg = np.asarray(img.pixels)
        seg = seg[..., 0] if seg.ndim == 3 else seg
    vals = np.unique(seg)
    W, H = 1600, 1200
    fx = (H / 2.0) / math.tan(math.radians(45.0) / 2.0)
    res = {"num_geoms": len(names), "unique_seg_values": int(len(vals)), "min": int(vals.min()), "max": int(vals.max()), "samples": {}}
    for k in (0, 252, 253, 254, 255, 256, 299):
        r, c = divmod(k, cols)
        x = (c - (cols - 1) / 2) * sp
        z = (r - (rows - 1) / 2) * sp
        u = int(W / 2 + fx * x / dist)
        v = int(H / 2 - fx * z / dist)
        res["samples"]["g%03d" % k] = {
            "geom_index": int(names.index("g%03d" % k)),
            "expected_render_id": int(names.index("g%03d" % k) + 1),
            "pixel_id": int(seg[v, u]),
        }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
