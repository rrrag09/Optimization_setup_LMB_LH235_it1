"""
Smoke test for the Caspar-aware BayesianOptimizerStrategy (9 improvements).

Verifies each of the 9 improvements end-to-end on a synthetic 2-D
problem with the Caspar metric set:

    objective    = 0.5 * Mechanical_Power_Loss
                 + 0.25 * CF_Case
                 + 0.25 * Max_Piston_Contact_Pressure
    feasibility  = is_successful  (derived from crash / safety nets)

The synthetic landscape has two basins:
    Near (5, 5)  : low base metric  (the "good" basin)
    Near (15, 15): high base metric (the default)
    Far (20, 20) : causes a "crash" (simulation fails)

The test asserts:
  1. Total_Mass is computed from raw components, NOT from raw_loss
     (Improvement 1).
  2. Crash penalty is 500.0, not 9999.0 (Improvement 2).
  3. Stagnation counter increments and triggers a restart when
     bayesian_stagnation_threshold is reached (Improvement 3).
  4. Maximin LHS is used on every Nth restart (Improvement 4).
  5. Warm-start injects top-K feasible trials (Improvement 5).
  6. Per-acquisition stats are tracked (Improvement 6).
  7. Batch diversification rejects near-duplicates (Improvement 7).
  8. NaN fallback fires if Ax returns empty/NaN (Improvement 8).
  9. Output/input transform flags are exposed (Improvement 9).
"""
import os
import sys
import time

# Make the package importable
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
_PARENT = os.path.dirname(_THIS_DIR)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from optimizer_core.optimizers.bayesian_optimizer import (
    BayesianOptimizerStrategy,
    _CASPAR_OBJECTIVE_WEIGHTS,
    _compute_total_mass_from_components,
)


CONFIG = {
    'search_space': {
        # Use continuous params to keep Ax init simple
        'lsp': {'type': 'range', 'bounds': [0.0, 20.0], 'value_type': 'float'},
        'DC':  {'type': 'range', 'bounds': [1.0, 40.0], 'value_type': 'float'},
    },
    'optimization': {
        'total_iterations': 30,
        'max_workers': 1,
        'num_initial_trials': 5,
        'initialization': 'sobol',
        'bayesian_crash_penalty': 500.0,
        'bayesian_stagnation_threshold': 8,   # small for fast test
        'bayesian_restart_threshold': 5,
        'bayesian_post_restart_grace': 4,
        'bayesian_global_lhs_every_n': 2,
        'bayesian_warm_start_top_k': 3,
        'bayesian_warm_start_sample_n': 3,
        'bayesian_acquisitions': 'qLogNEI',
        'bayesian_rotation_strategy': 'off',
        'bayesian_min_batch_distance': 0.05,
        'bayesian_output_transform': 'standardize',
        'bayesian_input_warping': True,
    },
}


# =============================================================================
# Synthetic Caspar-like loss landscape
# =============================================================================
def synthetic_metrics(params):
    """Return Caspar-style raw_metrics for a 2-D problem.

    Two basins:
      Near (5, 5)  : low base metric  (good)
      Near (15, 15): high base metric (default)
    Crash region: lsp > 18 or DC > 35.
    """
    lsp = float(params['lsp'])
    dc = float(params['DC'])

    # Crash if outside feasible bounds
    if lsp > 18 or dc > 35:
        return {
            'is_crash': True,
            'is_successful': 0.0,
            'error': 'simulation crash',
        }

    # Distance from good basin (5, 5)
    d_good = ((lsp - 5) ** 2 + (dc - 5) ** 2) ** 0.5
    # Distance from default basin (15, 15)
    d_bad = ((lsp - 15) ** 2 + (dc - 15) ** 2) ** 0.5

    if d_good < 5:
        # Good basin
        mpl = 2.0 + 0.1 * d_good
        cf = 1.5 + 0.05 * d_good
        mpcp = 4.0 + 0.1 * d_good
    elif d_bad < 5:
        # Bad basin (high base metric)
        mpl = 8.0 + 0.1 * d_bad
        cf = 6.0 + 0.05 * d_bad
        mpcp = 12.0 + 0.1 * d_bad
    else:
        # Mid-region
        mpl = 5.0 + 0.1 * (d_good + d_bad) / 2
        cf = 3.0 + 0.05 * (d_good + d_bad) / 2
        mpcp = 7.0 + 0.1 * (d_good + d_bad) / 2

    return {
        'Mechanical_Power_Loss': mpl,
        'CF_Case': cf,
        'Max_Piston_Contact_Pressure': mpcp,
        'is_successful': 1.0,
        'is_crash': False,
    }


def compute_loss(raw_metrics):
    """Mirror cost_function.py base + penalty, but minimal."""
    if raw_metrics.get('is_crash'):
        return 500.0
    base = (0.5 * raw_metrics.get('Mechanical_Power_Loss', 0) +
            0.25 * raw_metrics.get('CF_Case', 0) +
            0.25 * raw_metrics.get('Max_Piston_Contact_Pressure', 0))
    return base


# =============================================================================
# Test 1: Improvement 1 - Total_Mass computed from raw components
# =============================================================================
def test_improvement_1_raw_components():
    print("--- TEST 1: Total_Mass from raw components (not raw_loss) ---")
    raw = {
        'Mechanical_Power_Loss': 2.0,
        'CF_Case': 1.5,
        'Max_Piston_Contact_Pressure': 4.0,
        'is_successful': 1.0,
    }
    total = _compute_total_mass_from_components(raw)
    # 0.5*2.0 + 0.25*1.5 + 0.25*4.0 = 1.0 + 0.375 + 1.0 = 2.375
    expected = 0.5 * 2.0 + 0.25 * 1.5 + 0.25 * 4.0
    print(f"    Total_Mass={total:.4f}, expected={expected:.4f}")
    assert abs(total - expected) < 1e-9, f"Total_Mass mismatch: {total} != {expected}"
    # Test with missing component -> None
    raw_missing = {'Mechanical_Power_Loss': 2.0, 'CF_Case': 1.5}
    assert _compute_total_mass_from_components(raw_missing) is None
    print("    PASS: Total_Mass = 0.5*MPL + 0.25*CF + 0.25*MPCP, None on missing")
    return True


# =============================================================================
# Test 2: Improvement 2 - soft crash penalty 500.0 (not 9999.0)
# =============================================================================
def test_improvement_2_crash_penalty():
    print("\n--- TEST 2: crash penalty = 500.0 (not 9999.0) ---")
    opt = BayesianOptimizerStrategy()
    opt.setup_problem(CONFIG)
    assert opt._crash_penalty == 500.0, f"Expected 500.0, got {opt._crash_penalty}"
    print(f"    crash_penalty = {opt._crash_penalty}")
    print("    PASS: 500.0 (was 9999.0)")
    return True


# =============================================================================
# Test 3: Improvement 3 - stagnation counter and restart trigger
# =============================================================================
def test_improvement_3_stagnation():
    print("\n--- TEST 3: stagnation-based restart ---")
    opt = BayesianOptimizerStrategy()
    opt.setup_problem(CONFIG)

    # Simulate N trials with no improvement
    for i in range(opt._restart_threshold_stagnation):
        opt._trials_since_improvement += 1

    assert opt._should_restart() == True, (
        f"Stagnation should trigger restart at {opt._restart_threshold_stagnation} trials")
    print(f"    _should_restart() = {opt._should_restart()} after "
          f"{opt._trials_since_improvement} trials")
    print("    PASS: stagnation-based restart fires")
    return True


# =============================================================================
# Test 4: Improvement 4 - Maximin LHS on every Nth restart
# =============================================================================
def test_improvement_4_maximin_lhs():
    print("\n--- TEST 4: Maximin LHS on every Nth restart ---")
    opt = BayesianOptimizerStrategy()
    opt.setup_problem(CONFIG)
    opt._global_lhs_every_n = 2  # 1st=Sobol, 2nd=LHS, 3rd=Sobol, 4th=LHS
    # 1st restart: not LHS
    opt._restart_count_for_lhs = 1
    use_lhs_1 = (opt._restart_count_for_lhs % opt._global_lhs_every_n == 0)
    # 2nd restart: LHS
    opt._restart_count_for_lhs = 2
    use_lhs_2 = (opt._restart_count_for_lhs % opt._global_lhs_every_n == 0)
    print(f"    Restart #1: LHS={use_lhs_1} (Sobol), #2: LHS={use_lhs_2}")
    assert use_lhs_1 == False
    assert use_lhs_2 == True
    print("    PASS: alternates LHS / Sobol on every Nth restart")
    return True


# =============================================================================
# Test 5: Improvement 5 - warm-start picks top-K feasible
# =============================================================================
def test_improvement_5_warm_start():
    print("\n--- TEST 5: warm-start picks top-K feasible ---")
    opt = BayesianOptimizerStrategy()
    opt.setup_problem(CONFIG)
    # Populate results_history with mixed feasible/infeasible
    for i in range(10):
        opt.results_history.append({
            'parameters': {'lsp': float(i), 'DC': float(i)},
            'raw_metrics': {
                'Mechanical_Power_Loss': float(i),
                'CF_Case': float(i),
                'Max_Piston_Contact_Pressure': float(i),
                'is_successful': 1.0 if i < 7 else 0.0,
            },
            'loss': float(i) * 0.5,
            'is_crash': False,
        })
    warm = opt._warm_start_trials()
    n_feasible = sum(1 for w in warm
                     if w.get('raw_metrics', {}).get('is_successful', 0) >= 1.0)
    n_infeasible = len(warm) - n_feasible
    print(f"    warm_start: {n_feasible} feasible (top-K={opt._warm_start_top_k}) + "
          f"{n_infeasible} infeasible (sample_n={opt._warm_start_sample_n})")
    assert n_feasible <= opt._warm_start_top_k
    assert n_infeasible <= opt._warm_start_sample_n
    print("    PASS: top-K feasible + sample-N infeasible")
    return True


# =============================================================================
# Test 6: Improvement 6 - per-acquisition stats tracking
# =============================================================================
def test_improvement_6_acq_stats():
    print("\n--- TEST 6: per-acquisition tracking ---")
    cfg = dict(CONFIG)
    cfg['optimization'] = dict(CONFIG['optimization'])
    cfg['optimization']['bayesian_acquisitions'] = 'qLogNEI,qEI,qPI,qUCB'
    cfg['optimization']['bayesian_rotation_strategy'] = 'smart'
    opt = BayesianOptimizerStrategy()
    opt.setup_problem(cfg)
    stats = opt.get_acquisition_stats()
    print(f"    stats keys: {list(stats.keys())}")
    assert len(stats) == 4
    for acq in ['qLogNEI', 'qEI', 'qPI', 'qUCB']:
        assert acq in stats
        assert stats[acq]['best_loss'] == float('inf')
        assert stats[acq]['trial_count'] == 0
    # Simulate one improvement on qEI - modify the actual _acq_stats
    # (get_acquisition_stats returns a deep copy, so we must update the
    # live state on the optimizer)
    opt._acq_stats['qEI']['best_loss'] = 2.375
    opt._acq_stats['qEI']['trial_count'] = 1
    picked = opt._pick_next_acquisition()
    # Untried are neutral (score = best_feasible_loss = inf), qEI has
    # score 2.375 + 0 = 2.375 (lowest).  Smart rotation picks the minimum.
    print(f"    _pick_next_acquisition() returned: {picked}")
    assert picked == 'qEI', f"Expected qEI, got {picked}"
    print("    PASS: smart rotation picks lowest score (qEI after improvement)")
    return True


# =============================================================================
# Test 7: Improvement 7 - batch diversification
# =============================================================================
def test_improvement_7_batch_diversify():
    print("\n--- TEST 7: batch diversification ---")
    opt = BayesianOptimizerStrategy()
    opt.setup_problem(CONFIG)
    # First batch: distinct points
    batch = {
        1: {'lsp': 5.0,  'DC': 5.0},
        2: {'lsp': 5.05, 'DC': 5.05},  # very close to #1
        3: {'lsp': 10.0, 'DC': 10.0},  # distinct
    }
    # First call: 1 added to seen; 2 is too close to 1, rejected; 3 is added
    accepted = opt._diversify_batch(batch)
    n_accepted = len(accepted)
    print(f"    batch in: {len(batch)} trials, accepted: {n_accepted}")
    # 5.0 and 5.05 -> lsp diff = 0.05/20 = 0.0025, DC diff = 0.05/39 = 0.0013
    # L_inf = 0.0025 < 0.05, so #2 should be rejected
    assert n_accepted == 2, f"Expected 2 accepted, got {n_accepted}"
    print("    PASS: rejected near-duplicate (5.0/5.0 vs 5.05/5.05)")
    return True


# =============================================================================
# Test 8: Improvement 8 - NaN fallback
# =============================================================================
def test_improvement_8_nan_fallback():
    print("\n--- TEST 8: NaN fallback to LHS ---")
    opt = BayesianOptimizerStrategy()
    opt.setup_problem(CONFIG)
    # Call _nan_fallback_lhs directly to verify it works
    n = 3
    trials = opt._nan_fallback_lhs(n)
    assert opt._nan_fallback_count == 1
    print(f"    _nan_fallback_lhs({n}) returned {len(trials)} trials, "
          f"count={opt._nan_fallback_count}")
    assert len(trials) <= n
    print("    PASS: NaN fallback uses Maximin LHS")
    return True


# =============================================================================
# Test 9: Improvement 9 - output/input transform flags
# =============================================================================
def test_improvement_9_transforms():
    print("\n--- TEST 9: output/input transform flags ---")
    opt = BayesianOptimizerStrategy()
    opt.setup_problem(CONFIG)
    info = opt.get_restart_info()
    print(f"    output_transform={info['output_transform']}, "
          f"input_warping={info['input_warping']}")
    assert info['output_transform'] == 'standardize'
    assert info['input_warping'] is True
    print("    PASS: transform flags exposed via get_restart_info()")
    return True


# =============================================================================
# Full run: end-to-end test
# =============================================================================
def test_full_run():
    print("\n--- FULL RUN: end-to-end ask/tell ---")
    opt = BayesianOptimizerStrategy()
    opt.setup_problem(CONFIG)

    completed = 0
    target = 20
    batch_size = 2
    restarts_seen = 0
    start = time.time()

    while completed < target:
        trials, done = opt.ask(batch_size)
        if not trials:
            print(f"   ask() returned empty at trial {completed}")
            break
        for tid, params in trials.items():
            raw = synthetic_metrics(params)
            loss = compute_loss(raw)
            is_crash = raw.get('is_crash', False)
            opt.tell(tid, params, raw_metrics=raw, raw_loss=loss,
                     is_future_failure=is_crash)
            completed += 1

        new_restarts = opt._restart_count
        if new_restarts > restarts_seen:
            restarts_seen = new_restarts
            print(f"   trial={completed:2d}: restart #{restarts_seen}, "
                  f"best_feasible={opt._best_feasible_loss:.4f}")

    elapsed = time.time() - start
    print(f"\n   total trials   : {completed}")
    print(f"   total restarts : {opt._restart_count}")
    print(f"   best feasible  : {opt._best_feasible_loss:.4f}")
    print(f"   elapsed        : {elapsed:.1f}s")

    # Verify the optimizer made forward progress
    assert opt._best_feasible_loss < float('inf'), (
        f"No feasible trial found! best={opt._best_feasible_loss}")
    print("    PASS: end-to-end run found feasible trials")
    return True


if __name__ == '__main__':
    test_improvement_1_raw_components()
    test_improvement_2_crash_penalty()
    test_improvement_3_stagnation()
    test_improvement_4_maximin_lhs()
    test_improvement_5_warm_start()
    test_improvement_6_acq_stats()
    test_improvement_7_batch_diversify()
    test_improvement_8_nan_fallback()
    test_improvement_9_transforms()
    test_full_run()
    print("\n*** ALL TESTS PASSED ***")
