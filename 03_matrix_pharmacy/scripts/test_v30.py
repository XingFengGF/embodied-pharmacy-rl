# -*- coding: utf-8 -*-
"""v30 synthetic checks (86号: default placed0.90/force0.85 but
>18N rate 10%, 2 spikes left descend stage2 hand_yaw16 single-
step 30/28N, rel 3.1/7.5deg xy aligned; hand-yaw off spikes 0;
700000/700011 rescued, 700012/700015 success->spike fail).
Investigation: yaw16 shrank rel under v19 rel>=8 stage2 slow
trigger, rotated fingers descended at full gain. Fix: favourable
cap 12deg compromise + hand_yaw>8deg stage2 slow ps>=0.22.
Run: python test_v30.py"""
import math, os, sys
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
import descend_ctrl as dc
passed = 0
def check(name, cond):
    global passed; assert cond, 'FAIL: ' + name; passed += 1
    print('ok -', name)
def read(n):
    with open(os.path.join(SCRIPTS, n), encoding='utf-8') as f:
        return f.read()
D = math.radians

# cap12 favourable both sides
check('left favourable cap12',
      abs(dc.clamp_hand_yaw(D(22), 'left', 0.088,
                            v30_cap12=True) - D(12)) < 1e-9)
check('right favourable cap12',
      abs(dc.clamp_hand_yaw(D(-22), 'right', 0.088,
                            v30_cap12=True) + D(12)) < 1e-9)
# rescued-seed geometry: box yaw 20deg -> rel 8deg at cap12
check('box20 rel at cap12 = 8deg',
      abs(D(20) - dc.clamp_hand_yaw(D(20), 'left', 0.088,
                                    v30_cap12=True) - D(8)) < 1e-9)
# spike seeds: box 19.1/23.5 -> rel 7.1/11.5 (slow via hand>8)
check('spike seed rel grows vs yaw16',
      D(19.1) - dc.clamp_hand_yaw(D(19.1), 'left', 0.088,
                                  v30_cap12=True) > D(3.1))
# unfavourable headroom also capped 12
check('unfavourable headroom cap12',
      abs(dc.clamp_hand_yaw(D(-30), 'left', 0.120,
                            v30_cap12=True)) <= D(12) + 1e-9)
# unfavourable nominal floor unchanged 8
check('unfavourable nominal stays 8',
      abs(dc.clamp_hand_yaw(D(-22), 'left', 0.088,
                            v30_cap12=True) + D(8)) < 1e-9)
# cap12 off = v29 16; v29 off = 8 regardless
check('cap12 off restores 16',
      abs(dc.clamp_hand_yaw(D(22), 'left', 0.088) - D(16)) < 1e-9)
check('v29 off 8 even cap12 on',
      abs(dc.clamp_hand_yaw(D(22), 'left', 0.088, v29_on=False,
                            v30_cap12=True) - D(8)) < 1e-9)
check('small theta untouched cap12',
      dc.clamp_hand_yaw(D(5), 'left', 0.088, v30_cap12=True) == D(5))

# stage2 slow keyed on hand yaw
check('hand12 slow ps0.22', dc.hand_yaw_stage2_ps(0.10, D(12)) == 0.22)
check('hand-12 slow', dc.hand_yaw_stage2_ps(0.10, D(-12)) == 0.22)
check('hand8 boundary no slow',
      dc.hand_yaw_stage2_ps(0.10, D(8)) == 0.10)
check('hand5 no slow', dc.hand_yaw_stage2_ps(0.10, D(5)) == 0.10)
check('already slower kept',
      dc.hand_yaw_stage2_ps(0.30, D(12)) == 0.30)
check('v30 off no slow',
      dc.hand_yaw_stage2_ps(0.10, D(16), v30_on=False) == 0.10)

# wiring
exp = read('clutter_expert.py'); diag = read('diagnose_skills.py')
check('expert cap12 ablation',
      "EPR_V30_YAW_CAP12" in exp and 'v30_cap12=' in exp)
check('expert stage2 slow wiring',
      'hand_yaw_stage2_ps' in exp and 'EPR_V30_STAGE2_SLOW' in exp)
check('diagnose flags', '--no-v30-yaw-cap12' in diag
      and '--no-v30-stage2-slow' in diag)
check('diagnose env+ablation', 'EPR_V30_YAW_CAP12' in diag
      and 'v30_yaw_cap12' in diag and 'v30_stage2_slow' in diag)

# --- pre-training must-fix 1: spike hand_yaw + peak sampling ---
import types as _types
_stub = _types.ModuleType('clutter_env')
_stub.ClutterEnv = object; _stub.ACT_DIM = 14; _stub.ACT_POS = 3
_stub.ACT_ROT = 3; _stub.GRIPPER_CMD_MAX = 0.85
_stub.SIDES = ('left', 'right')
sys.modules.setdefault('clutter_env', _stub)
from clutter_expert import _ArmExpert
arm = _ArmExpert.__new__(_ArmExpert)
arm.t_phase = 10; arm.cmd = 0.3; arm.rel_yaw = D(3.1)
arm.grasp_yaw = D(12.0); arm.desc_stage = 2
arm.spike_trace = []; arm.spike_events = []; arm.spike_pending = 0
arm._trace_spike('descend', 20.0, 5.0, xy_err_m=0.0016)
ev = arm.spike_events[0]
check('spike event hand_yaw', ev['hand_yaw_deg'] == 12.0
      and ev['rel_yaw_deg'] == 3.1 and ev['desc_stage'] == 2)
check('spike window hand_yaw', ev['window'][-1]['hand_yaw_deg'] == 12.0)
arm.t_phase = 11; arm.grasp_yaw = D(11.0)
arm._trace_spike('close', 30.0, 4.0)
check('spike peak follows later sample',
      ev['peak_fmax'] == 30.0 and ev['peak_phase'] == 'close'
      and ev['hand_yaw_deg'] == 11.0)
arm._trace_spike('close', 10.0, 4.0)
check('spike peak not lowered', ev['peak_fmax'] == 30.0)

# --- must-fix 3: diagnose validation / snapshot exit code ---
import subprocess
def diag_rc(*a):
    r = subprocess.run([sys.executable,
                        os.path.join(SCRIPTS, 'diagnose_skills.py')] + list(a),
                       capture_output=True, text=True)
    return r.returncode, r.stderr
rc, err = diag_rc('--skills', 'grasp,bogus', '--episodes', '20')
check('diagnose unknown skill rejected', rc == 2 and 'bogus' in err)
rc, err = diag_rc('--skills', '', '--episodes', '20')
check('diagnose empty skills rejected', rc == 2)
rc, err = diag_rc('--skills', 'grasp', '--episodes', '0')
check('diagnose episodes>=1', rc == 2 and 'episodes' in err)
check('diagnose snapshot in exit code',
      "report.get('snapshot', {})" in diag and "'snapshot', s, ''" in diag)

print('test_v30: %d passed' % passed)
