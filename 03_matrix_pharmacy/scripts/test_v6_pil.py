# -*- coding: utf-8 -*-
"""v6 PIL lazy-load checks (no simulator, no Pillow needed)."""
import os
import sys

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
passed = 0


def check(name, cond):
    global passed
    assert cond, 'FAIL: ' + name
    passed += 1
    print('ok -', name)


import perception_yolo as perc  # noqa: E402
img = (np.random.default_rng(0).random((48, 64, 3)) * 255).astype(np.uint8)
out, r, left, top = perc._letterbox(img, 640)
check('letterbox shape', out.shape == (1, 3, 640, 640) and 0 < r <= 10)
check('letterbox finite', bool(np.isfinite(out).all()))
env_src = open(os.path.join(SCRIPTS, 'clutter_env.py'), encoding='utf-8').read()
check('clutter_env lazy perception import',
      'except Exception:' in env_src and 'P = None' in env_src)
perc_src = open(os.path.join(SCRIPTS, 'perception_yolo.py'), encoding='utf-8').read()
check('perception lazy PIL', 'Image = None' in perc_src)

print('\n%d v6 PIL checks passed' % passed)
