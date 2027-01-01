# -*- coding: utf-8 -*-
"""v17 synthetic checks: close force-control curve (close_ctrl),
scene tiers (skill_cfg), diagnose contact fields. No simulator.
Run: python test_v17.py"""
import math
import os
import sys

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
import close_ctrl as cc  # noqa: E402
import skill_cfg as cfg  # noqa: E402

passed = 0


def check(name, cond):
    global passed
    assert cond, 'FAIL: %s' % name
    passed += 1
    print('ok -', name)


def read(name):
    with open(os.path.join(SCRIPTS, name), encoding='utf-8') as f:
        return f.read()


def approx(a, b, tol=1e-9):
    return abs(a - b) <= tol


# ---- gate-A path equivalence: no contact / balanced pinch, yaw ~ 0
check('free ramp = v16 0.015 at yaw 0',
      approx(cc.close_ramp(0.0, 0.0, 0.0)['ramp'], 0.015))
check('free ramp side-lying = v16 0.008',
      approx(cc.close_ramp(0.0, 0.0, 0.0, side_lying=True)['ramp'], 0.008))
check('balanced pinch ramp unchanged (6N/6N, yaw 0)',
      approx(cc.close_ramp(6.0, 6.0, 0.0)['ramp'], 0.015))
check('balanced pinch ramp unchanged at window top (8N/8N)',
      approx(cc.close_ramp(8.0, 8.0, 0.0)['ramp'], 0.015))
check('base_ramp yaw scaling = v12 formula',
      approx(cc.base_ramp(math.radians(14.0)),
             0.015 * (1.0 - 14.0 / 25.0))
      and approx(cc.base_ramp(0.60), 0.015 * 0.35))

# ---- contact segment: creep scaled by asymmetry / diff / rel_yaw
r_bal = cc.close_ramp(4.0, 4.0, 0.0)['ramp']
r_mid = cc.close_ramp(4.0, 2.0, 0.0)['ramp']
r_one = cc.close_ramp(4.0, 0.0, 0.0)['ramp']
check('ramp monotone decreasing in asymmetry',
      r_bal > r_mid > r_one > 0.0)
check('single-finger contact creeps far below v16 ramp',
      r_one < 0.25 * 0.015)
check('ramp monotone decreasing in |rel_yaw| (contact)',
      cc.close_ramp(4.0, 1.0, 0.0)['ramp']
      > cc.close_ramp(4.0, 1.0, 0.15)['ramp']
      > cc.close_ramp(4.0, 1.0, 0.30)['ramp'])
check('ramp monotone decreasing in force diff at fixed fmax',
      all(cc.close_ramp(4.5, fmin, 0.1)['ramp']
          >= cc.close_ramp(4.5, fmin - 0.5, 0.1)['ramp']
          for fmin in (4.5, 4.0, 3.5, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5)))
check('creep floor prevents contact stall',
      cc.close_ramp(4.9, 0.0, 0.60)['ramp'] >= cc.RAMP_FLOOR)
check('rel_yaw predicts corner: contact from 1N at yaw>=10deg',
      cc.close_ramp(1.5, 0.0, math.radians(12.0))['contact']
      and not cc.close_ramp(1.5, 0.0, 0.0)['contact']
      and cc.close_ramp(1.5, 0.0, math.radians(12.0))['ramp']
      < cc.base_ramp(math.radians(12.0)))

# ---- corner early intervention at 5N (v12 waited for f_hi=8N)
d = cc.close_ramp(5.5, 0.5, 0.2)
check('corner >5N free finger: freeze + small backoff',
      d['freeze'] and d['ramp'] == 0.0 and d['backoff'] == 0.01
      and d['reason'] == 'corner')
check('corner at exactly 5N not yet intervened',
      not cc.close_ramp(5.0, 0.0, 0.2)['corner'])
check('corner ratio boundary fmin=0.35*fmax is a pinch, not corner',
      not cc.close_ramp(6.0, 0.35 * 6.0, 0.2)['corner'])
d = cc.close_ramp(9.0, 1.0, 0.2)
check('corner above f_hi keeps v12 0.03 backoff',
      d['backoff'] == 0.03 and d['freeze'])
d = cc.close_ramp(11.0, 1.0, 0.2)
check('corner above f_safe backoff 0.04',
      d['backoff'] == 0.04 and d['freeze'])
d = cc.close_ramp(11.0, 10.5, 0.0)
check('balanced over f_safe: freeze + 0.04, no ramp added first',
      d['reason'] == 'over_safe' and d['ramp'] == 0.0
      and d['backoff'] == 0.04)

# ---- df/dt freeze
d = cc.close_ramp(6.0, 5.0, 0.0, prev_fmax=2.0)
check('df>3N/step in contact freezes ramp, no backoff',
      d['freeze'] and d['reason'] == 'df_freeze'
      and d['ramp'] == 0.0 and d['backoff'] == 0.0)
check('df at threshold does not freeze',
      not cc.close_ramp(6.0, 5.0, 0.0, prev_fmax=3.0)['freeze'])
check('fast rise before contact does not freeze (free segment)',
      not cc.close_ramp(1.5, 1.5, 0.0, prev_fmax=0.0)['freeze'])
check('no prev sample -> df=0, no freeze',
      not cc.close_ramp(6.0, 5.0, 0.0, prev_fmax=None)['freeze'])
check('corner intervention outranks df freeze',
      cc.close_ramp(6.0, 0.0, 0.2, prev_fmax=1.0)['reason'] == 'corner')

# ---- curve invariants over a grid
grid_ok = True
for fmax in (0.0, 1.0, 2.5, 4.0, 5.5, 7.0, 9.0, 11.0):
    for ratio in (0.0, 0.2, 0.5, 0.8, 1.0):
        for yaw in (0.0, 0.15, 0.30, 0.60):
            d = cc.close_ramp(fmax, ratio * fmax, yaw,
                              prev_fmax=max(0.0, fmax - 1.0))
            grid_ok &= d['ramp'] >= 0.0 and d['backoff'] >= 0.0
            grid_ok &= d['ramp'] == 0.0 or d['backoff'] == 0.0
            grid_ok &= d['ramp'] <= cc.base_ramp(yaw) + 1e-12
check('grid: ramp/backoff exclusive, ramp never above v16 base', grid_ok)

# ---- scene tiers
check('tier table values',
      cfg.SCENE_TIERS['current'] == {'yaw_range': 0.30,
                                     'tilt_range': 0.10, 'pos_xy_m': 0.0}
      and cfg.SCENE_TIERS['extended']['yaw_range'] == 0.45
      and cfg.SCENE_TIERS['extended']['tilt_range'] == 0.15
      and cfg.SCENE_TIERS['extended']['pos_xy_m'] > 0.0
      and cfg.SCENE_TIERS['stress']['yaw_range'] == 0.60
      and cfg.SCENE_TIERS['stress']['tilt_range'] == 0.20
      and cfg.SCENE_TIERS['stress']['pos_xy_m']
      > cfg.SCENE_TIERS['extended']['pos_xy_m'])
cur = cfg.apply_scene_tier(cfg.SKILLS['grasp'], 'current')
check('current tier = grasp spec unchanged + pos_xy 0',
      cur['yaw_range'] == 0.30 and cur['tilt_range'] == 0.10
      and cur['pos_xy_m'] == 0.0
      and cur['start_noise'] == cfg.SKILLS['grasp']['start_noise'])
cur_lc = cfg.apply_scene_tier(cfg.SKILLS['lift_carry'], 'current')
check('current tier keeps lift_carry narrower baseline',
      cur_lc['yaw_range'] == 0.20 and cur_lc['tilt_range'] == 0.05)
ext = cfg.apply_scene_tier(cfg.SKILLS['grasp'], 'extended')
check('extended tier overrides grasp cell',
      ext['yaw_range'] == 0.45 and ext['tilt_range'] == 0.15
      and ext['pos_xy_m'] == 0.015
      and ext['max_steps'] == cfg.SKILLS['grasp']['max_steps'])
check('apply_scene_tier does not mutate SKILLS',
      'pos_xy_m' not in cfg.SKILLS['grasp'])
try:
    cfg.apply_scene_tier(cfg.SKILLS['grasp'], 'bogus')
    bogus_ok = False
except ValueError:
    bogus_ok = True
check('unknown tier rejected', bogus_ok)
check('tiers widen monotonically',
      all(cfg.SCENE_TIERS[a][k] <= cfg.SCENE_TIERS[b][k]
          for a, b in (('current', 'extended'), ('extended', 'stress'))
          for k in ('yaw_range', 'tilt_range', 'pos_xy_m')))

# ---- diagnose summarize contact fields
import diagnose_skills as diag  # noqa: E402

base_stat = {'peak_step': 60, 'peak_force': 10.0, 'fail': None,
             'first_forces': [0.0], 'placed_count': 1,
             'preroll_ok': True, 'peak_phase': 'skill',
             'peak_expert_phase': 'close', 'crush_phase': None,
             'expert_phases': {}, 'peak_fmin': 5.0, 'peak_fmax': 10.0,
             'preroll_fail_reason': None, 'placed_success': True,
             'force_success': True}
stats = [dict(base_stat, guard_trigger_count=2,
              directed_off_mm=[8.0, 4.5], close_corner_freezes=10,
              close_df_freezes=1),
         dict(base_stat, guard_trigger_count=0, directed_off_mm=[],
              close_corner_freezes=0, close_df_freezes=0),
         dict(base_stat, guard_trigger_count=4,
              directed_off_mm=[8.0], close_corner_freezes=20,
              close_df_freezes=2)]
summ = diag.summarize(stats)
check('summarize guard_trigger_count dist',
      summ['guard_trigger_count'] == {'mean': 2.0, 'max': 4, 'total': 6})
check('summarize directed_off_mm dist + 8mm saturation frac',
      summ['directed_off_mm']['count'] == 3
      and summ['directed_off_mm']['max'] == 8.0
      and abs(summ['directed_off_mm']['mean'] - 6.83) < 0.01
      and abs(summ['directed_off_mm']['full_8mm_frac'] - 0.667) < 0.001)
check('summarize close freeze means',
      summ['close_corner_freezes_mean'] == 10.0
      and summ['close_df_freezes_mean'] == 1.0)
summ_old = diag.summarize([dict(base_stat)])
check('summarize tolerates pre-v17 stats (fields default 0)',
      summ_old['guard_trigger_count']['total'] == 0
      and summ_old['directed_off_mm']['count'] == 0)

# ---- wiring (source-level, simulator not required)
src = read('clutter_expert.py')
check('close v17 ablation switch default ON',
      "_ablation('EPR_CLOSE_V17', True)" in src)
check('expert uses close_ctrl curve with prev fmax',
      '_close.close_ramp(' in src and 'prev_fmax=self.close_prev_fmax' in src)
check('f_abort retry logic kept',
      'f_abort = min(0.85 * env.F_crush[kind], 1.25 * f_safe)' in src
      and "_fail_or_skip(env, 'over_force')" in src)
check('v16 legacy backoff kept for ablation',
      'if not close_v17:' in src
      and 'self.cmd = max(0.0, self.cmd - 0.03)' in src)
check('guard/directed counters recorded at trigger',
      'self.guard_trigger_count += 1' in src
      and 'self.directed_offs.append(float(directed))' in src)
check('v17 state in snapshot keys',
      "'close_prev_fmax'" in src.split('_STATE_KEYS')[1][:1600]
      and "'directed_offs'" in src.split('_STATE_KEYS')[1][:1600])

env_src = read('skill_env.py')
check('skill_env scene_tier param + apply',
      "scene_tier='current'" in env_src
      and 'apply_scene_tier(SKILLS[skill], scene_tier)' in env_src)
check('xy perturbation drawn only when pos_xy_m > 0',
      'if pos_xy > 0.0:' in env_src and 'rng.uniform(-pos_xy, pos_xy)' in env_src)

diag_src = read('diagnose_skills.py')
check('diagnose --tier / --no-close-v17 wired',
      "'--tier'" in diag_src and "'--no-close-v17'" in diag_src
      and "os.environ['EPR_CLOSE_V17']" in diag_src
      and 'scene_tier=tier' in diag_src
      and "'close_v17'" in diag_src and "'tier': args.tier" in diag_src)

train_src = read('train_skills.py')
check('train_skills stat carries contact fields',
      "'guard_trigger_count'" in train_src
      and "'directed_off_mm'" in train_src
      and '_contact_stats(expert, contact_base)' in train_src)

print('test_v17: %d checks passed' % passed)
