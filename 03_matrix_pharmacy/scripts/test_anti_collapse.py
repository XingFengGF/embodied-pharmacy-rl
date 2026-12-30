# -*- coding: utf-8 -*-
"""Synthetic self-test for the anti-collapse patch (no simulator / no YOLO needed).

Run:  python 03_matrix_pharmacy/scripts/test_anti_collapse.py
Expected output: ALL ANTI-COLLAPSE CHECKS PASSED
"""
from __future__ import annotations

import os
import re
import sys
import tempfile

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)

import anti_collapse_cfg as cfg  # noqa: E402
from ppo_numpy import PPOAgent  # noqa: E402

CHECKS = []


def check(name, cond, detail=''):
    if not cond:
        raise AssertionError('%s FAILED %s' % (name, detail))
    CHECKS.append(name)
    print('[ok] %s %s' % (name, detail))


def read_src(name):
    with open(os.path.join(SCRIPTS, name), 'r', encoding='utf-8') as f:
        return f.read()


def main():
    # ---- 1. reward scale ----
    check('reward_constants', cfg.K_PHI == 5.0 and cfg.R_PLACE == 10.0 and cfg.R_NO_GRASP == 0.03,
          '(K_PHI=5, place=10, no_grasp=0.03)')
    env_src = read_src('clutter_env.py')
    check('env_uses_reward_constants',
          'K_PHI = float(_AC_K_PHI)' in env_src and 'float(_AC_R_PLACE)' in env_src and
          'R_NO_GRASP = float(_AC_R_NO_GRASP)' in env_src)

    # ---- 2. exploration noise bounds ----
    lo, hi = cfg.log_std_bounds(cfg.ACT_DIM)
    arm_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    arm_std_lo, arm_std_hi = np.exp(lo[arm_idx]), np.exp(hi[arm_idx])
    grip_std = np.exp(np.concatenate([lo[list(cfg.GRIPPER_DIMS)], hi[list(cfg.GRIPPER_DIMS)]]))
    check('noise_init_std', abs(np.exp(cfg.LOG_STD_INIT) - 0.10) < 1e-6)
    check('noise_arm_bounds', abs(arm_std_lo.min() - 0.04) < 1e-6 and abs(arm_std_hi.max() - 0.20) < 1e-6,
          '(0.04..0.20)')
    check('noise_gripper_lower', grip_std.max() < 0.10 and grip_std.min() < 0.04, '(0.02..0.06)')

    # ---- 3. weighted Huber loss ----
    check('bc_weights', list(cfg.BC_WEIGHTS) == [3, 3, 3, 1, 1, 1, 2, 3, 3, 3, 1, 1, 1, 2])
    rng = np.random.default_rng(0)
    mean = rng.normal(size=(8, cfg.ACT_DIM))
    target = rng.normal(size=(8, cfg.ACT_DIM))
    loss0, grad = cfg.weighted_huber_loss_and_grad(mean, target)
    eps = 1e-6
    mean2 = mean.copy()
    mean2[0, 0] += eps
    loss1, _ = cfg.weighted_huber_loss_and_grad(mean2, target)
    num = (loss1 - loss0) / eps
    check('huber_grad_matches_finite_diff', abs(num - grad[0, 0]) < 1e-4,
          '(%.6f vs %.6f)' % (num, grad[0, 0]))
    zero_loss, zero_grad = cfg.weighted_huber_loss_and_grad(target, target)
    check('huber_zero_at_target', zero_loss == 0.0 and float(np.abs(zero_grad).max()) == 0.0)

    # ---- 4. PPO agent: noise bounds, KL gate/rollback, obs norm save/load ----
    obs_dim, cobs_dim = 12, 16
    agent = PPOAgent(obs_dim, cfg.ACT_DIM, hidden=16, lr=1e-2, epochs=4, minibatch=8,
                     critic_obs_dim=cobs_dim, seed=0)
    arm_dims = [i for i in range(cfg.ACT_DIM) if i not in cfg.GRIPPER_DIMS]
    init_std = np.exp(agent.log_std)
    check('agent_init_std', float(np.abs(init_std[arm_dims] - 0.10).max()) < 1e-6 and
          float(init_std[list(cfg.GRIPPER_DIMS)].max()) <= 0.06 + 1e-9,
          '(arm=0.10, grip=%.2f)' % float(init_std[list(cfg.GRIPPER_DIMS)].max()))
    check('agent_kl_gate', agent.kl_gate == 0.02 and agent.kl_rollback == 0.08)

    obs = rng.normal(size=(64, obs_dim)) * 3.0 + 5.0
    cobs = rng.normal(size=(64, cobs_dim)) * 2.0 - 1.0
    agent.set_obs_norm(obs, cobs)
    check('obs_norm_fitted', agent.obs_mean is not None and agent.cobs_mean is not None)
    # action mean must equal actor forward on normalized obs
    m_ref = agent.actor.forward((obs - agent.obs_mean) / agent.obs_std)[0][0]
    m_act = agent.actor_mean(obs[0])
    check('obs_norm_used_in_forward', float(np.abs(m_ref - m_act).max()) < 1e-9)

    # save/load roundtrip + old-checkpoint compatibility
    tmp = tempfile.mkdtemp(prefix='anti_collapse_')
    p_new = os.path.join(tmp, 'new.npz')
    agent.save(p_new)
    a2 = PPOAgent(obs_dim, cfg.ACT_DIM, hidden=16, critic_obs_dim=cobs_dim, seed=1)
    a2.load(p_new)
    check('norm_save_load', np.allclose(a2.obs_mean, agent.obs_mean) and
          np.allclose(a2.cobs_std, agent.cobs_std))
    z = dict(np.load(p_new))
    for k in ('obs_mean', 'obs_std', 'cobs_mean', 'cobs_std'):
        z.pop(k, None)
    p_old = os.path.join(tmp, 'old.npz')
    np.savez(p_old, **z)
    a3 = PPOAgent(obs_dim, cfg.ACT_DIM, hidden=16, critic_obs_dim=cobs_dim, seed=2)
    a3.load(p_old)
    check('old_ckpt_loads', a3.obs_mean is None and a3.cobs_mean is None)

    # get/set weights carries normalization (worker path)
    w = agent.get_weights()
    a4 = PPOAgent(obs_dim, cfg.ACT_DIM, hidden=16, critic_obs_dim=cobs_dim, seed=3)
    a4.set_weights(w)
    check('weights_carry_norm', np.allclose(a4.obs_mean, agent.obs_mean))

    # KL rollback: force a huge step with tiny rollback threshold -> params restored
    actions = np.clip(rng.normal(size=(64, cfg.ACT_DIM)), -1, 1)
    logp_old = np.full(64, -5.0)
    adv = rng.normal(size=64)
    ret = rng.normal(size=64) * 10.0
    W_before = [w_.copy() for w_ in agent.actor.W]
    agent.kl_rollback = 1e-12
    st = agent.update(obs, actions, logp_old, adv, ret, critic_obs=cobs)
    check('kl_rollback_triggers', st['rollback'] == 1.0, '(kl_after=%.4f)' % st.get('kl_after', -1))
    check('kl_rollback_restores_params',
          all(np.array_equal(a, b) for a, b in zip(W_before, agent.actor.W)))
    # normal run: no rollback, std stays inside bounds (logp from the current policy -> ratio ~1)
    agent.kl_rollback = 0.08
    agent.lr = 1e-4
    agent.lr_critic = 4e-4
    agent.epochs = 1
    import math as _math
    std0 = np.exp(agent.log_std)
    mean0 = agent.actor_mean(obs)
    z0 = (actions - mean0) / std0
    logp_cur = np.sum(-0.5 * z0 * z0 - agent.log_std - 0.5 * _math.log(2.0 * _math.pi), axis=1)
    st2 = agent.update(obs, actions, logp_cur, adv, ret, critic_obs=cobs)
    check('no_rollback_normal', st2['rollback'] == 0.0 and 'std' in st2 and 'kl_after' in st2)
    std = np.exp(agent.log_std)
    arm = np.array([i for i in range(cfg.ACT_DIM) if i not in cfg.GRIPPER_DIMS])
    grip = list(cfg.GRIPPER_DIMS)
    check('std_clamped_after_update',
          std[arm].min() >= 0.04 - 1e-9 and std[arm].max() <= 0.20 + 1e-9 and
          std[grip].min() >= 0.02 - 1e-9 and std[grip].max() <= 0.06 + 1e-9,
          '(arm %.3f..%.3f grip %.3f..%.3f)' % (std[arm].min(), std[arm].max(),
                                               std[grip].min(), std[grip].max()))

    # ---- 5. DAgger schedule / selection / PPO gate ----
    probs = [cfg.dagger_policy_prob(i, 8) for i in range(8)]
    check('dagger_policy_prob_schedule',
          abs(probs[0] - 0.2) < 1e-9 and abs(probs[-1] - 0.8) < 1e-9 and
          all(b > a for a, b in zip(probs, probs[1:])), str([round(p, 2) for p in probs]))
    check('dagger_defaults',
          cfg.DAGGER_ITERS == 6 and cfg.DAGGER_EPISODES == 12 and cfg.DAGGER_EVAL_EPISODES == 12,
          '(v4 cost cut)')
    k_more_placed = cfg.dagger_score_key(0.0, 1.0, 0.2, 0.3, -50)
    k_more_succ = cfg.dagger_score_key(0.5, 0.5, 0.2, 0.3, -50)
    k_more_lift = cfg.dagger_score_key(0.0, 0.5, 0.2, 0.3, -50, lift_rate=0.6)
    k_more_grasp = cfg.dagger_score_key(0.0, 0.5, 0.8, 0.3, -50, lift_rate=0.1)
    check('dagger_selection_order',
          k_more_placed > k_more_succ > k_more_lift > k_more_grasp,
          '(v4: placed > success > lift > grasp)')
    check('ppo_gate_threshold', cfg.should_run_ppo(0.19) is False and cfg.should_run_ppo(0.20) is True)
    check('train_defaults',
          cfg.TRAIN_CURRICULUM == 0 and cfg.TRAIN_MAX_STEPS == 400 and
          cfg.TRAIN_BC_EPISODES == 150 and cfg.TRAIN_UPDATES == 60 and
          cfg.TRAIN_HIDDEN == 256 and cfg.TRAIN_EPISODES_PER_UPDATE == 16,
          '(v4: max_steps back to 400)')

    # ---- 6. training script wiring ----
    train_src = read_src('train_clutter_rl.py')
    for pat in (r"'placed_mean', 'action_std', 'kl', 'kl_ref', 'rollback'",
                r"--dagger-iters', type=int, default=DAGGER_ITERS",
                r"--dagger-episodes', type=int, default=DAGGER_EPISODES",
                r"--dagger-eval-episodes', type=int, default=DAGGER_EVAL_EPISODES",
                r"--bc-episodes', type=int, default=TRAIN_BC_EPISODES",
                r"--updates', type=int, default=TRAIN_UPDATES",
                r"--curriculum', type=int, default=TRAIN_CURRICULUM",
                r"--max-steps', type=int, default=TRAIN_MAX_STEPS",
                r"agent\.set_obs_norm\(obs, cobs\)",
                r"weighted_huber_loss_and_grad\(",
                r"should_run_ppo\("):
        check('train_wiring:' + pat[:32], re.search(pat, train_src) is not None)

    # ---- 7. round 2: force shield + log over-force penalty (T-22) ----
    act = np.ones(cfg.ACT_DIM)  # saturated closing on both arms
    grip_q = [0.85, 0.85]       # closure fraction ~0.5
    # expert-level force with an expert-like (unsaturated) command: shield must not trigger
    act_expert = np.zeros(cfg.ACT_DIM)
    act_expert[6] = act_expert[13] = 0.2  # cmd 0.6 vs closure 0.5
    out, lvl = cfg.force_shield_action(act_expert, [[5.0, 11.0], [3.0, 4.0]], grip_q,
                                       [10.0, 15.0], [18.0, 30.0],
                                       prev_forces=[[5.0, 10.5], [3.0, 4.0]])
    check('shield_expert_untouched', lvl == [0, 0] and np.allclose(out, act_expert), str(lvl))
    # safe-level force on right: gripper capped near current closure, position damped
    out, lvl = cfg.force_shield_action(act, [[13.0, 13.0], [3.0, 4.0]], grip_q,
                                       [10.0, 15.0], [18.0, 30.0])
    check('shield_safe_caps_gripper', lvl == [1, 0] and out[6] < 0.1 and out[13] == 1.0,
          '(lvl=%s grip=%.3f)' % (lvl, out[6]))
    check('shield_safe_damps_position', np.allclose(out[0:3], 0.5) and out[7] == 1.0)
    # crush-level force: micro-release + arm frozen
    out, lvl = cfg.force_shield_action(act, [[276.0, 100.0], [3.0, 4.0]], grip_q,
                                       [10.0, 15.0], [18.0, 30.0])
    check('shield_crush_releases_and_freezes',
          lvl == [2, 0] and np.allclose(out[0:6], 0.0) and out[6] < 0.0,
          '(lvl=%s grip=%.3f)' % (lvl, out[6]))
    check('over_force_log_scale',
          cfg.over_force_penalty(10.0, 10.0) == 0.0 and
          cfg.over_force_penalty(276.0, 10.0) > 3.0 * cfg.over_force_penalty(20.0, 10.0),
          '(20N=%.3f 276N=%.3f)' % (cfg.over_force_penalty(20.0, 10.0),
                                     cfg.over_force_penalty(276.0, 10.0)))
    check('env_shield_wiring',
          'force_shield_action' in env_src and 'over_force_penalty' in env_src and
          'shield_triggers' in env_src)

    # ---- 8. round 2: PPO tightening + 20-episode fixed-seed selection ----
    check('ppo_round2_defaults',
          cfg.PPO_LR == 4e-5 and cfg.KL_REF_BETA == 0.5 and
          cfg.PPO_EVAL_EPISODES == 12 and cfg.PPO_EVAL_EVERY == 5 and
          cfg.PPO_EVAL_SEED0 == 70000)
    for pat in (r"--eval-episodes', type=int, default=PPO_EVAL_EPISODES",
                r"--eval-every', type=int, default=PPO_EVAL_EVERY",
                r"--lr', type=float, default=PPO_LR",
                r"PPO_EVAL_SEED0 \+ args\.seed \* 10",
                r"--no-force-shield"):
        check('train_round2_wiring:' + pat[:28], re.search(pat, train_src) is not None)

    # ---- 9. round 3: rate limiting + overall-best wiring ----
    out = cfg.rate_limit_action(np.ones(cfg.ACT_DIM), -np.ones(cfg.ACT_DIM))
    check('rate_limit_gripper', abs(out[6] - (-1.0 + cfg.GRIPPER_RATE_STEP)) < 1e-9 and
          abs(out[13] - out[6]) < 1e-9, '(grip=%.3f)' % out[6])
    check('rate_limit_position', abs(out[0] - (-1.0 + cfg.POS_RATE_STEP)) < 1e-9)
    check('rate_limit_noop_when_close',
          np.allclose(cfg.rate_limit_action(np.zeros(cfg.ACT_DIM), np.zeros(cfg.ACT_DIM)), 0.0))
    for pat in (r"ckpt_best_overall\.npz", r"PPO_PATIENCE_EVALS",
                r"--hidden', type=int, default=TRAIN_HIDDEN",
                r"--bc-epochs', type=int, default=TRAIN_BC_EPOCHS"):
        check('train_round3_wiring:' + pat[:28], re.search(pat, train_src) is not None)
    check('env_round3_wiring', 'rate_limit_action' in env_src and 'M_SUCCESS' in env_src)


    # ---- 10. v4: predictive shield (v3 crush 24%: shield reacted too late) ----
    # fast rise 4->9 N in one step, F_safe=10: predicted crossing -> crush-level release
    out, lvl = cfg.force_shield_action(act, [[9.0, 9.0], [3.0, 4.0]], grip_q,
                                       [10.0, 15.0], [18.0, 30.0],
                                       prev_forces=[[4.0, 4.0], [3.0, 4.0]])
    check('shield_predictive_crush', lvl[0] == 2 and np.allclose(out[0:6], 0.0),
          '(lvl=%s)' % (lvl,))
    # moderate fast rise 6->8 N: predicted safe crossing -> closing nearly frozen
    out, lvl = cfg.force_shield_action(act, [[8.0, 8.0], [3.0, 4.0]], grip_q,
                                       [10.0, 15.0], [18.0, 30.0],
                                       prev_forces=[[6.0, 6.0], [3.0, 4.0]])
    check('shield_predictive_safe', lvl[0] == 1 and out[6] < 0.05, '(grip=%.3f)' % out[6])
    # same force, slow rise (expert-like): no predictive trigger
    out, lvl = cfg.force_shield_action(act_expert, [[8.0, 8.0], [3.0, 4.0]], grip_q,
                                       [10.0, 15.0], [18.0, 30.0],
                                       prev_forces=[[7.8, 7.8], [3.0, 4.0]])
    check('shield_no_trigger_slow_rise', lvl == [0, 0], str(lvl))
    # saturated command at contact onset: closing slowed to a creep
    out, lvl = cfg.force_shield_action(act, [[5.0, 5.0], [3.0, 4.0]], [0.34, 0.85],
                                       [10.0, 15.0], [18.0, 30.0],
                                       prev_forces=[[4.8, 4.8], [3.0, 4.0]])
    check('shield_contact_slowdown', lvl[0] == 1 and out[6] < -0.5, '(grip=%.3f)' % out[6])
    check('env_predictive_wiring', 'prev_forces' in env_src and '_prev_forces' in env_src)
    # asymmetric rate limit: closing slow, opening fast
    out_open = cfg.rate_limit_action(-np.ones(cfg.ACT_DIM), np.ones(cfg.ACT_DIM))
    check('rate_limit_opening_fast',
          abs(out_open[6] - (1.0 - cfg.GRIPPER_OPEN_RATE_STEP)) < 1e-9 and
          cfg.GRIPPER_RATE_STEP < cfg.GRIPPER_OPEN_RATE_STEP)

    # ---- 11. v4: geometry classification + size-scaled force limits ----
    check('geom_box', cfg.classify_geometry(0.10, 0.025, 0.05)[0] == 'box')
    check('geom_bottle', cfg.classify_geometry(0.04, 0.04, 0.10)[0] == 'bottle')
    check('geom_unknown_low_conf', cfg.classify_geometry(0.05, 0.05, 0.03)[1] < 0.6)
    fs, fc = cfg.grasp_force_limits('box', (0.10, 0.05, 0.05), {'box': 10.0}, {'box': 18.0})
    check('force_limits_scale_with_size', fs > 10.0 and fc > 18.0, '(fs=%.1f fc=%.1f)' % (fs, fc))
    fs0, fc0 = cfg.grasp_force_limits('box', None, {'box': 10.0}, {'box': 18.0})
    check('force_limits_default_without_dims', fs0 == 10.0 and fc0 == 18.0)
    perc_src = read_src('perception_yolo.py')
    check('perc_geometry_fallback',
          'geometry_only' in perc_src and 'geometry_unknown' in perc_src and
          'classify_geometry' in perc_src and 'geom_conf' in perc_src)
    check('env_geometry_fields', "'geom_conf'" in env_src and "'dims'" in env_src)

    # ---- 12. v4: expert recovery + configurable profile ----
    expert_src = read_src('clutter_expert.py')
    check('expert_recovery',
          '_recover_to_select' in expert_src and 'dropped_' in expert_src and
          'rescan cycle' in expert_src)
    check('expert_geom_feasible', "t.get('geom_conf', 0.0)) >= 0.6" in expert_src)
    check('robot_profile_config',
          'robot_profile' in env_src and 'expert_cfg' in env_src and
          '_max_attempts' in expert_src)

    # ---- 13. v4: DAgger quality gate + training cost defaults ----
    keep, next_p, bad, stop = cfg.dagger_quality_gate(0.0, 0.10, 0.8, 0)
    check('dagger_gate_drops_bad_data', keep is False and next_p < 0.8 and bad == 1 and not stop)
    keep, next_p, bad, stop = cfg.dagger_quality_gate(0.0, 0.10, 0.48, 1)
    check('dagger_gate_stops_after_two_bad', stop is True and bad == 2)
    keep, next_p, bad, stop = cfg.dagger_quality_gate(0.25, 0.9, 0.5, 1)
    check('dagger_gate_keeps_good_data', keep is True and bad == 0 and not stop)
    check('train_gui_opt_in', "'--gui'" in train_src and 'args.gui and not args.no_gui' in train_src)
    check('train_dagger_gate_wiring', 'dagger_quality_gate(' in train_src)
    check('train_lift_before_grasp_key', 'key = (esr, eplm, elr, eor, egr' in train_src)

    # ---- 14. v5: reward redesign (crush not a cheap exit, uncapped over-force) ----
    import skill_cfg as sk
    check('over_force_uncapped', cfg.over_force_penalty(200.0, 10.0) >
          10 * cfg.over_force_penalty(20.0, 10.0) > 0)
    check('over_force_zero_below_safe', cfg.over_force_penalty(8.0, 10.0) == 0.0)
    early = sk.terminal_penalty('crush', 50, 400)
    late = sk.terminal_penalty('crush', 390, 400)
    check('crush_not_cheap_exit', early > late > sk.R_CRUSH_V5,
          '(early=%.1f late=%.1f)' % (early, late))
    check('lift_shaping_positive_only',
          sk.lift_shaping(0.0, 0.10) > 0 and sk.lift_shaping(0.10, 0.05) == 0.0 and
          sk.lift_shaping(0.14, 0.30) == sk.lift_shaping(0.14, 0.15))
    check('grasp_no_lift_ramp',
          sk.grasp_no_lift_penalty(10) == 0.0 and
          0 < sk.grasp_no_lift_penalty(60) < sk.grasp_no_lift_penalty(200) <=
          sk.R_GRASP_NO_LIFT_CAP)
    check('env_v5_reward_wiring',
          '_terminal_penalty(' in env_src and '_lift_shaping(' in env_src and
          '_grasp_no_lift_penalty(' in env_src and 'R_CRUSH = 60.0' in env_src)

    # ---- 15. v5: hard force clamp ----
    a_sat = np.ones(14)
    a_out, lv = sk.hard_clamp_action(a_sat, [[8.0, 7.0], [3.0, 3.0]], [0.5, 0.5],
                                     [10.0, 10.0], [18.0, 18.0])
    check('hard_clamp_expert_untouched', lv == [0, 0] and np.allclose(a_out, a_sat))
    a_out, lv = sk.hard_clamp_action(a_sat, [[11.0, 9.0], [3.0, 3.0]], [0.85, 0.5],
                                     [10.0, 10.0], [18.0, 18.0])
    check('hard_clamp_freezes_closing', lv[0] == 1 and
          0.5 * (a_out[6] + 1.0) <= 0.85 / 1.703 + 1e-9)
    a_out, lv = sk.hard_clamp_action(a_sat, [[14.0, 12.0], [3.0, 3.0]], [1.2, 0.5],
                                     [10.0, 10.0], [18.0, 18.0])
    # v6: e-stop micro-releases but must NOT freeze the arm delta (freezing
    # also froze the un-jamming retreat; ablation peak force was higher ON)
    check('hard_clamp_estop', lv[0] == 2 and np.allclose(a_out[0:6], a_sat[0:6]) and
          0.5 * (a_out[6] + 1.0) < 1.2 / 1.703)
    check('env_hard_clamp_wiring',
          '_hard_clamp_action(' in env_src and 'hard_clamp_triggers' in env_src)

    # ---- 16. v5: skill lines + worker allocation ----
    check('skill_specs_complete',
          set(sk.SKILLS) == {'grasp', 'orient', 'lift_carry', 'place', 'full'} and
          all(sk.SKILLS[s]['max_steps'] >= 300 for s in sk.SKILL_ORDER[:-1]))
    alloc = sk.allocate_workers(11)
    check('worker_alloc_sums', sum(alloc.values()) == 11 and all(v >= 1 for v in alloc.values()),
          str(alloc))
    check('worker_alloc_small', sum(sk.allocate_workers(3).values()) == 3)
    check('default_workers_headroom',
          sk.default_workers(16) == 12 and sk.default_workers(8) == 4 and
          sk.default_workers(4) == 2)
    check('skill_success_criteria',
          sk.skill_success('grasp', {'grasped': True, 'held': True, 'peak_force': 8,
                                     'f_crush': 18}) and
          not sk.skill_success('grasp', {'grasped': True, 'held': True,
                                         'peak_force': 30, 'f_crush': 18}) and
          sk.skill_success('orient', {'held': True, 'up_z': 0.99, 'cos_front': 0.98}) and
          not sk.skill_success('lift_carry', {'lifted': True, 'dropped': True}))
    check('chained_estimate', abs(sk.chained_success_estimate(
        {'grasp': 0.95, 'lift_carry': 0.95, 'place': 0.95}) - 0.95 ** 3) < 1e-9)
    skill_env_src = read_src('skill_env.py')
    train_skills_src = read_src('train_skills.py')
    check('skill_env_wiring',
          'class SkillEnv' in skill_env_src and '_preroll' in skill_env_src and
          'abnormal' in skill_env_src)
    check('train_skills_parallel',
          'allocate_workers' in train_skills_src and 'dispatch(' in train_skills_src and
          'ckpt_skill_' in train_skills_src)
    check('train_workers_expanded', 'default_workers' in train_src and
          '--no-hard-clamp' in train_src)

    print('\nALL ANTI-COLLAPSE CHECKS PASSED (%d checks)' % len(CHECKS))


if __name__ == '__main__':
    main()
