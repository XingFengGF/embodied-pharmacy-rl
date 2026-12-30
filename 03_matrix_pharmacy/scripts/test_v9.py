"""v9 self-checks (group i): seed blocks, transient-discount budget,
crossing marginal, PPO gate wiring helpers, best-checkpoint key.
Pure NumPy / stdlib, no simulator."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skill_cfg as S

def main():
    n = 0
    # --- seed blocks disjoint: selection != decision ---
    assert S.seed_block_name(S.SELECTION_SEED_BASE) == 'selection'; n += 1
    assert S.seed_block_name(S.DECISION_SEED_BASE) == 'decision'; n += 1
    assert S.SELECTION_SEED_END < S.DECISION_SEED_BASE; n += 1
    assert S.seed_block_name(0) == 'other'; n += 1
    # eval_chained default must be the decision block, train_skills the
    # selection block (source check: defaults are argparse literals via
    # the shared constants, so the two cannot drift back together)
    here = os.path.dirname(os.path.abspath(__file__))
    ec = open(os.path.join(here, 'eval_chained.py'), encoding='utf-8').read()
    ts = open(os.path.join(here, 'train_skills.py'), encoding='utf-8').read()
    assert 'default=DECISION_SEED_BASE' in ec; n += 1
    assert 'default=SELECTION_SEED_BASE' in ts; n += 1
    assert '950000' not in ts.split('eval_seeds')[1].split('\n')[0]; n += 1

    # --- transient discount is a budget, not per-streak ---
    # first transient steps discounted
    d1 = S.force_penalty_v8(45, streak=1, cum_over_steps=1)
    d2 = S.force_penalty_v8(45, streak=2, cum_over_steps=2)
    full = S.force_penalty_v8(45, streak=3, cum_over_steps=3)
    assert d1 == d2 < full; n += 1
    # gaming cycle: over 2 / dip 1 / over again -> streak resets to 1 but
    # cumulative budget is spent, so no discount on the repeat
    repeat = S.force_penalty_v8(45, streak=1, cum_over_steps=3)
    assert repeat == full > d1; n += 1
    # repeated cycles keep paying full price forever
    for cum in (4, 10, 100):
        assert S.force_penalty_v8(45, streak=1, cum_over_steps=cum) == full
        n += 1
    # legacy callers (cum None) keep v8 streak-only behaviour
    assert S.force_penalty_v8(45, streak=1) == d1; n += 1

    # --- crossing marginal never collapses to zero ---
    assert S.force_cross_penalty(17.9, 18.0) == 0; n += 1
    first = S.force_cross_penalty(18.0, 18.1)
    assert first > S.FORCE_CROSS_PENALTY; n += 1  # 15 + record excess
    rec = S.force_cross_penalty(30, 45)
    assert rec > 0; n += 1  # v8 charged 0 here
    assert abs(rec - S.FORCE_RECORD_PENALTY_PER_N * 15) < 1e-9; n += 1
    assert S.force_cross_penalty(45, 45) == 0; n += 1  # non-record: 0
    assert S.force_cross_penalty(45, 30) == 0; n += 1
    # bigger new record costs more (marginal monotone)
    assert S.force_cross_penalty(30, 60) > S.force_cross_penalty(30, 45); n += 1

    # --- PPO gate helpers ---
    ok, msg = S.ppo_gate_report(0.70, 0.02)
    assert ok and 'ALLOWED' in msg; n += 1
    ok, msg = S.ppo_gate_report(0.35, 0.20)
    assert not ok and 'REFUSED' in msg; n += 1
    try:
        S.require_ppo_allowed(0.35, 0.20)
        raise AssertionError('require_ppo_allowed should have raised')
    except RuntimeError as e:
        assert 'REFUSED' in str(e); n += 1
    assert 'ALLOWED' in S.require_ppo_allowed(0.50, 0.05); n += 1
    # training entry actually calls the gate (v8: predicate, no caller)
    tc = open(os.path.join(here, 'train_clutter_rl.py'),
              encoding='utf-8').read()
    assert 'ppo_gate_report(' in tc and '--allow-ppo-ungated' in tc; n += 1

    # --- best checkpoint key: force caliber first ---
    assert S.checkpoint_key(0.9, 0.9, 0.0) > S.checkpoint_key(0.8, 1.0, 0.0); n += 1
    assert S.checkpoint_key(0.9, 0.95, 0.0) > S.checkpoint_key(0.9, 0.9, 0.0); n += 1
    assert S.checkpoint_key(0.9, 0.9, 0.01) > S.checkpoint_key(0.9, 0.9, 0.05); n += 1
    assert 'ckpt_skill_%s_best.npz' in ts; n += 1

    # --- safety layer not silent (source-level: clutter_env needs sim) ---
    ce = open(os.path.join(here, 'clutter_env.py'), encoding='utf-8').read()
    assert 'SAFETY_IMPORT_STATUS' in ce and 'UNAVAILABLE' in ce; n += 1
    assert "info['safety_status']" in ce or "'safety_status'" in ce; n += 1
    assert '_force_cum_over' in ce; n += 1

    print('ALL V9 CHECKS PASSED (%d checks)' % n)

if __name__ == '__main__':
    main()
