# -*- coding: utf-8 -*-
"""v10-iii synthetic checks: identity assignment + submission selector.

Run: python test_v10_iii.py
"""
import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

from identity import assign_slots, identity_config, resolve_pad

passed = 0


def check(name, cond):
    global passed
    assert cond, 'FAIL: %s' % name
    passed += 1
    print('ok -', name)


# contest-like pads: slot 1..4 with drug names, arms alternate
PADS = [
    {'name': 'slot_1', 'drug_name': 'tuiretie', 'arm': 'left',
     'xy': np.array([0.8, 2.6]), 'z': 0.8, 'r': 0.045},
    {'name': 'slot_2', 'drug_name': '999ganmaoling', 'arm': 'right',
     'xy': np.array([1.2, 2.6]), 'z': 0.8, 'r': 0.045},
    {'name': 'slot_3', 'drug_name': 'ganmaoling_keli', 'arm': 'left',
     'xy': np.array([0.8, 2.8]), 'z': 0.8, 'r': 0.045},
    {'name': 'slot_4', 'drug_name': 'chuangketie', 'arm': 'right',
     'xy': np.array([1.2, 2.8]), 'z': 0.8, 'r': 0.045},
]
PADS_BY_ARM = {'left': [PADS[0], PADS[2]], 'right': [PADS[1], PADS[3]]}
# shuffled staging order: position rule would misassign every box
OBJS = [
    {'name': 'box_a', 'kind': 'box', 'center': np.array([0.95, 2.60, 0.8]),
     'drug_name': 'chuangketie'},
    {'name': 'box_b', 'kind': 'box', 'center': np.array([0.95, 2.80, 0.8]),
     'drug_name': 'tuiretie'},
    {'name': 'box_c', 'kind': 'box', 'center': np.array([1.05, 2.60, 0.8]),
     'drug_name': 'ganmaoling_keli'},
    {'name': 'box_d', 'kind': 'box', 'center': np.array([1.05, 2.80, 0.8]),
     'drug_name': '999ganmaoling'},
]
MANIFEST = {'box_a': 4, 'box_b': 1, 'box_c': 3, 'box_d': 2}

pos = assign_slots(OBJS, PADS_BY_ARM, 1.0, source='position')
check('position default assigns by row (shuffled = wrong slots)',
      pos['box_a'][1]['name'] == 'slot_1')
man = assign_slots(OBJS, PADS_BY_ARM, 1.0, source='manifest',
                   identity_map=MANIFEST, all_pads=PADS)
check('manifest assigns shuffled boxes to correct slots',
      man['box_a'][1]['name'] == 'slot_4'
      and man['box_b'][1]['name'] == 'slot_1'
      and man['box_c'][1]['name'] == 'slot_3'
      and man['box_d'][1]['name'] == 'slot_2')
check('manifest arm follows pad', man['box_a'][0] == 'right')
by_drug = assign_slots(OBJS, PADS_BY_ARM, 1.0, source='manifest',
                       identity_map={}, all_pads=PADS)
check('manifest drug_name matches pad drug_name',
      by_drug['box_a'][1]['name'] == 'slot_4')
scene_objs = [dict(o, name='med_%s_01' % o['drug_name']) for o in OBJS]
scene = assign_slots(scene_objs, PADS_BY_ARM, 1.0, source='scene_name',
                     identity_map={}, all_pads=PADS)
check('scene_name parses body name to slot',
      scene['med_chuangketie_01'][1]['name'] == 'slot_4')
ocr = assign_slots(OBJS, PADS_BY_ARM, 1.0, source='ocr',
                   identity_map={}, all_pads=PADS,
                   ocr_labels={o['name']: 'label: %s 10g' % o['drug_name']
                               for o in OBJS})
check('ocr labels assign correct slots', ocr['box_b'][1]['name'] == 'slot_1')
try:
    assign_slots([dict(OBJS[0], drug_name='unknown_drug')], PADS_BY_ARM,
                 1.0, source='manifest', identity_map={}, all_pads=PADS)
    check('unresolved identity raises, no silent fallback', False)
except ValueError as e:
    check('unresolved identity raises, no silent fallback',
          'refusing silent position fallback' in str(e))
try:
    assign_slots(OBJS[:2], PADS_BY_ARM, 1.0, source='manifest',
                 identity_map={'box_a': 1, 'box_b': 1}, all_pads=PADS)
    check('duplicate pad assignment raises', False)
except ValueError:
    check('duplicate pad assignment raises', True)
src, mp = identity_config({'identity': {'source': 'manifest',
                                        'map': MANIFEST}})
check('identity_config reads manifest block',
      src == 'manifest' and mp == MANIFEST)
check('identity_config default position',
      identity_config(None) == ('position', {}))
check('resolve_pad by slot index',
      resolve_pad(OBJS[0], PADS, 'manifest', MANIFEST)['name'] == 'slot_4')

# ---- submission selector = dev selector behaviour -------------------------
from competition_submission.src.model_policy import ModelPolicy
from competition_submission.src.sim_adapter import SceneSnapshot

with tempfile.TemporaryDirectory() as root:
    wdir = os.path.join(root, 'model', 'weights')
    os.makedirs(wdir)
    rng = np.random.default_rng(0)
    for name in ('grasp', 'orient', 'lift_carry', 'place'):
        for suffix in ('', '_best'):
            np.savez(os.path.join(wdir, 'ckpt_skill_%s%s.npz' % (name, suffix)),
                     a_W0=rng.normal(0, 0.1, (254, 8)), a_b0=np.zeros(8),
                     a_W1=rng.normal(0, 0.1, (8, 14)), a_b1=np.zeros(14),
                     obs_mean=np.zeros(254), obs_std=np.ones(254))
    logger = logging.getLogger('v10iii')
    pol = ModelPolicy(Path(root), logger, n_boxes=1)
    check('submission loads _best weights',
          all(v.endswith('_best.npz') for v in pol.weight_files.values()))
    check('submission budget 9000', pol.selector.total_step_budget == 9000)
    base = {'placed_count': 0, 'cur_grasped': False, 'cur_lifted': False,
            'cur_dropped': False, 'cur_force': 5.0, 'cur_peak_force': 5.0,
            'cur_f_crush': 18.0, 'peak_force': 5.0, 'up_z': 1.0,
            'cos_front': 1.0, 'sin_front': 0.0, 'psi': 0.0, 'held': False}

    def snap(state):
        return SceneSnapshot(0.0, {}, {},
                             {'obs': np.zeros(254), 'state': dict(state)})

    cmd = pol.act(snap(base))
    check('submission enters grasp', cmd['skill'] == 'grasp')
    # spike: recorded, not aborted (same as dev selector v10)
    cmd = pol.act(snap(dict(base, held=True, cur_grasped=True,
                            cur_force=45.0, cur_peak_force=45.0,
                            peak_force=45.0)))
    check('submission spike records force_over_18, no abort',
          cmd['event'] == 'force_over_18' and pol.boxes_aborted == 0)
    for state in (dict(base, held=True, cur_grasped=True, peak_force=45.0,
                       cur_peak_force=45.0),
                  dict(base, held=True, cur_grasped=True, cur_lifted=True,
                       carry_ready=True, peak_force=45.0),
                  dict(base, placed_count=1, peak_force=45.0)):
        for _ in range(5):
            cmd = pol.act(snap(state))
    check('submission completes box after spike (placed credit)',
          pol.boxes_done == 1 and pol.act(snap(base)) is None)

# vendored copies byte-identical to dev below header (merged tree)
for name in ('skill_cfg.py', 'skill_selector.py'):
    dev = open(os.path.join(HERE, name), encoding='utf-8').read()
    vend = open(os.path.join(REPO, 'competition_submission', 'src', name),
                encoding='utf-8').read()
    body = vend.split('\n', 4)[4] if vend.startswith('# VENDORED') else vend
    merged = 'force_over_18' in open(os.path.join(HERE, 'skill_selector.py'),
                                     encoding='utf-8').read()
    if merged:                   # merged tree: must be identical
        check('vendored %s identical to dev' % name, body == dev)
    else:                        # group iii alone on v9 base
        check('vendored %s carries v10 semantics' % name,
              'force_over_18' in vend or name == 'skill_cfg.py')

print('\n%d v10-iii checks passed' % passed)
