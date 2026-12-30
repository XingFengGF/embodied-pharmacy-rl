"""v8 reward self-checks: monotonicity, transient vs sustained, terminal
economics, caliber alignment. Pure NumPy, no simulator."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skill_cfg as S

def main():
    n = 0
    # monotonic in force for fixed streak
    for streak in (1, 3, 10):
        prev = -1.0
        for f in [0,5,8,9,10,12,14,16,18,20,25,45,100,500]:
            v = S.force_penalty_v8(f, streak=streak); assert v >= prev, (f, streak); prev = v; n += 1
    # safe band free, hard line steep
    assert S.force_penalty_v8(8) == 0 and S.force_penalty_v8(18) == 2.0; n += 1
    assert S.force_penalty_v8(16) > 3 * S.force_penalty_v8(12); n += 1
    # transient discounted, sustained escalates
    assert S.force_penalty_v8(45, streak=1) < S.force_penalty_v8(45, streak=3) < S.force_penalty_v8(45, streak=10); n += 1
    # crossing charge aligned with force caliber; v9: first crossing =
    # 15 + per-newton record excess, later records keep a marginal charge
    assert S.force_cross_penalty(17.9, 18.0) == 0
    assert S.force_cross_penalty(18.0, 18.1) > 15.0
    assert S.force_cross_penalty(30, 45) > 0; n += 3
    assert not S.force_ok({'peak_force': 18.1}) and S.force_ok({'peak_force': 18.0}); n += 1
    # terminal economics: fast crush never beats continuing carefully
    for steps in (0, 100, 400, 679):
        tp = S.terminal_penalty('crush', steps, 680)
        max_future_gain = 5 + 8 + 10 + 10 + 20  # all milestones + success
        assert tp > max_future_gain, (steps, tp); n += 1
    # shaping: potential diff, no farming by oscillation
    a = {'held': True, 'carry_dist_xy': 0.30, 'carry_clearance_m': 0.08}
    b = {'held': True, 'carry_dist_xy': 0.05, 'carry_clearance_m': 0.08}
    assert S.skill_shaping('lift_carry', a, b) > 0
    assert abs(S.skill_shaping('lift_carry', a, b) + S.skill_shaping('lift_carry', b, a)) < 1e-9; n += 2
    # orient potential rises toward expert window
    bad = {'held': True, 'up_z': -1.0, 'cos_front': -1.0}
    good = {'held': True, 'up_z': 0.99, 'cos_front': 0.98}
    assert S.skill_potential('orient', good) > 0.95 > S.skill_potential('orient', bad); n += 1
    # reward table complete, completion only force caliber (checked in skill_env wiring)
    for sk in ('grasp','orient','lift_carry','place','full'):
        assert S.SKILL_REWARD[sk]['complete'] > S.SKILL_REWARD[sk]['shape_k']; n += 1
    # PPO gate
    assert not S.ppo_allowed(0.35, 0.20) and S.ppo_allowed(0.70, 0.02); n += 1
    print('ALL V8 REWARD CHECKS PASSED (%d checks)' % n)

if __name__ == '__main__':
    main()
