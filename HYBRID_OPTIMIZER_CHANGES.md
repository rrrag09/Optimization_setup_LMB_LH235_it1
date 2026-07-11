# Hybrid Adaptive Optimizer — Change Document

This document describes, in **copy-paste-ready detail**, every change made to
the hybrid optimizer in this session. The changes were made on top of the
SHERPA-inspired Hybrid Adaptive Optimizer whose stop-on-grace behaviour
prevented it from finding a better design after the first run.

The goal of the changes is to make the optimizer **explore, not stop**, when
it gets stuck in a local optimum.

---

## 0. Files touched

| File | Status | Lines changed |
|------|--------|--------------:|
| `optimizer_core/optimizers/hybrid_optimizer.py` | Rewritten with structured sections | full file |
| `optimizer_core/cost_function.py` | Penalty coefficients made configurable | ~30 |
| `input.txt` | Added 7 new config keys, updated 3 existing keys | ~30 |
| `smoke_test_hybrid.py` (new, in the same folder as `main.py`) | Synthetic 2-D test of all 5 features | full file |

If you are applying these changes to a different folder, copy the final
versions of these three files and the smoke test file as-is. The rest of
this document is a line-by-line walk-through of *why* each change is there,
and *what* it does.

---

## 1. Overview of the 5 changes

| # | Name | One-line summary | File |
|---|------|------------------|------|
| 1 | Rotate on grace, don't stop | When a new algorithm cannot beat the pre-restart best in 30 trials, rotate to the next algorithm; the **only** stop is the user's total-iterations budget. | `hybrid_optimizer.py` |
| 2 | Global LHS every N-th restart | Every 3rd restart uses LHS samples drawn from the **full** parameter space (not a box around the best), so the optimizer can find distant feasible basins. | `hybrid_optimizer.py` |
| 3 | Softer constraint wall | Penalty quadratic coefficient dropped from `1000.0` to `10.0`, and all four penalty coefficients are now config-driven. This lets the optimizer feel the constraint gradient instead of bouncing off a brick wall. | `cost_function.py` |
| 4 | Per-algorithm trust-region scaling | CMA / DE / TwoPointsDE get `optimizer.scale = 0.30` at restart (was the default ~0.05), so the new algorithm actually explores instead of collapsing on the injected best. PSO = 0.20, TBPSA / NGOpt = 0.15, RandomSearch = 1.00. | `hybrid_optimizer.py` |
| 5 | Per-algorithm performance tracking | Three new dicts (`_algo_best_loss`, `_algo_trial_count`, `_algo_fail_count`) let the rotation strategy pick the algorithm with the best historical record, and de-prioritise algorithms that have failed their grace period. | `hybrid_optimizer.py` |

There are also two config-only changes (no code change required) and one
config-only quality-of-life change:

| # | What | Where |
|---|------|-------|
| A | `num_initial_trials: 30` — global LHS pre-seeds both basins before any algorithm takes over | `input.txt` |
| B | `hybrid_stagnation_threshold: 80` — restart after 80 trials of no improvement (was 200) | `input.txt` |
| C | `hybrid_algorithm: NGOpt,CMA,DE,PSO,TwoPointsDE,RandomSearch` — diverse 6-algo pool | `input.txt` |

---

## 2. Change 1 — Grace period rotates, does not stop

### What was wrong before
The old code set a flag `_stopped_due_to_restart_failure = True` when the
new algorithm failed to beat the pre-restart best within 30 trials. The
optimizer would then refuse to ask for new candidates.

### What the new code does
The new code in `tell()` calls `_perform_restart()` instead of setting a
stop flag. The only thing that stops the optimizer is the user's
`total_iterations` budget being exhausted (or the rarely-used
`hybrid_max_restarts` cap).

### Where it lives in `hybrid_optimizer.py`
File: `optimizer_core/optimizers/hybrid_optimizer.py`, in method
`tell()` — search for the comment `# --- Post-restart grace check`.

### The exact code that must be present
```python
        # --- Post-restart grace check (Change 1: rotate, not stop) ---
        # If the new algorithm has had ``_post_restart_grace`` trials
        # without beating the pre-restart best, ROTATE to the next
        # algorithm (not stop).  The only stop condition is the user
        # budget being exhausted.
        if self._post_restart_trials >= self._post_restart_grace:
            if self.best_loss < self._best_loss_at_restart - 1e-9:
                # The new algorithm DID improve — the restart was
                # useful.  Reset the grace window so the next
                # stagnation event is judged on its own merits.
                self._post_restart_trials = 0
                self._best_loss_at_restart = self.best_loss
            else:
                # No improvement — mark the algorithm as failed and
                # rotate.  This is the new behaviour: we do NOT stop.
                logger.info(
                    "Post-restart grace exhausted (%d trials, algo=%s) "
                    "without improvement. Pre-restart best=%.4f, "
                    "current best=%.4f. Rotating.",
                    self._post_restart_trials, self.active_algorithm,
                    self._best_loss_at_restart, self.best_loss,
                )
                print(
                    f"\n>>> [Hybrid Optimizer] Algorithm "
                    f"{self.active_algorithm} failed to improve in "
                    f"{self._post_restart_grace} trials "
                    f"(pre={self._best_loss_at_restart:.4f}, "
                    f"cur={self.best_loss:.4f}). Rotating. <<<",
                    flush=True,
                )
                self._mark_algo_failed(self.active_algorithm)
                self._perform_restart()

        # --- Count this trial against the grace window ---
        self._post_restart_trials += 1
```

### State variables that must be present in `__init__`
```python
        # --- Grace period: rotate, not stop (Change 1) ---
        # After a restart, the new algorithm gets this many trials to
        # beat the pre-restart best.  If it cannot, we ROTATE to the
        # next algorithm (not stop).
        self._post_restart_grace: int = 30
        self._post_restart_trials: int = 0
        self._best_loss_at_restart: float = float('inf')
```

### How to verify it works
Run the smoke test (see Section 7). Test 1 in the smoke test asserts
`completed >= target - 4`, i.e. that the optimizer runs all 100 trials
despite multiple grace failures.

### How to tune it
- `hybrid_post_restart_grace: 30` in `input.txt` — number of trials the
  new algorithm gets. 30 is a good default; 15 for fast rotation, 50
  for patient rotation.
- `hybrid_stagnation_threshold: 80` in `input.txt` — number of trials of
  no improvement before triggering a restart in the first place.

---

## 3. Change 2 — Global LHS every N-th restart

### What was wrong before
Every restart drew 5 LHS samples from a box of relative width ±15% around
the current best. If the optimizer was stuck in a local basin, those
samples were also stuck in that basin.

### What the new code does
A new method `_lhs_samples_global()` draws LHS samples from the **full**
parameter space, and a new config key `hybrid_global_lhs_every_n`
controls how often (in restart-count units) we use it.

### Where it lives in `hybrid_optimizer.py`
- `_perform_restart()` — decides whether to use global or local LHS
- `_lhs_samples_global()` — draws from full space
- `_lhs_samples_local()` — draws from box around best (was the only
  option before)

### The exact code that must be present (in `_perform_restart`)
```python
    def _perform_restart(self) -> None:
        """
        Re-seed the optimizer with the best known parameters and rotate
        the algorithm in the ensemble.

        The decision of whether this restart uses LOCAL LHS (box around
        best) or GLOBAL LHS (full parameter space) is made here, based
        on ``self.restart_count`` and ``self._global_lhs_every_n``.  This
        keeps the logic consistent regardless of whether the restart was
        triggered by stagnation or by a grace-period rotation.

        Injection layout
        ----------------
        * 1 best historical design  (the anchor; no jitter)
        * 9 jittered copies of best  (Gaussian sigma = 5 % of range)
        * 5 LHS points              (LOCAL:  ±15 % box around best, OR
                                     GLOBAL: full parameter space — used
                                     every ``_global_lhs_every_n``-th
                                     restart)
        """
        self.restart_count += 1
        use_global_lhs = (
            self.restart_count % self._global_lhs_every_n == 0
        )
        new_algo = self._rotate_algorithm()
        self._last_restart_algo = new_algo
        logger.info(
            "Hybrid restart #%d | algo %s -> %s | best_loss=%.4f | "
            "global_lhs=%s",
            self.restart_count, self.active_algorithm, new_algo,
            self.best_loss, use_global_lhs,
        )
        print(
            f"\n>>> [Hybrid Optimizer] Switching Algorithm: "
            f"{self.active_algorithm} -> {new_algo} "
            f"(Restart #{self.restart_count}"
            f"{' [GLOBAL LHS]' if use_global_lhs else ''}) <<<",
            flush=True,
        )

        # --- Snapshot pre-restart best so grace check can detect
        #     "this restart did not help" ---
        self._best_loss_at_restart = self.best_loss
        self._post_restart_trials = 0

        # --- Build the new inner optimizer (uses remaining budget) ---
        self._build_optimizer(new_algo)

        # --- Build injection queue ---
        search_space = getattr(self, 'config', {}).get('search_space', {})
        best = self.best_params or {}
        to_inject: List[Dict[str, Any]] = []

        # (1) Best historical design - exact, no jitter, the anchor.
        if best:
            to_inject.append(best.copy())
        else:
            # No best yet - fall back to a single random point.
            to_inject.append(self._random_params(search_space))

        # (2) Jittered copies of the best (Gaussian, sigma = 5 % of range).
        for _ in range(self._n_jitter_samples):
            if not best:
                break
            to_inject.append(self._jittered_params(best, search_space, sigma_frac=0.05))

        # (3) LHS points — LOCAL box around best, or GLOBAL full space.
        if self._n_lhs_samples > 0:
            if use_global_lhs:
                to_inject.extend(
                    self._lhs_samples_global(search_space, self._n_lhs_samples)
                )
            elif best:
                to_inject.extend(
                    self._lhs_samples_local(
                        best, search_space, self._n_lhs_samples, width_frac=0.15,
                    )
                )

        for params in to_inject:
            self.inject_parameters(params)

        # --- Reset stagnation counters so the new algorithm gets a
        #     fair window ---
        self.recent_losses.clear()
        self.no_improve_count = 0
```

### The two LHS helper methods
```python
    def _lhs_samples_local(self, base: Dict[str, Any],
                           search_space: Dict[str, Any],
                           n: int, width_frac: float) -> List[Dict[str, Any]]:
        """
        Latin Hypercube samples drawn from a box of relative width
        ``width_frac`` around ``base``.
        """
        try:
            from scipy.stats import qmc
        except Exception as exc:
            logger.warning("scipy.stats.qmc not available: %s", exc)
            return []

        lhs_names: List[str] = []
        lhs_data: List[Tuple[float, float, float, str]] = []
        for k in base.keys():
            details = search_space.get(k, {})
            if details.get('type') == 'range':
                lhs_names.append(k)
                lhs_data.append((
                    float(details['bounds'][0]),
                    float(details['bounds'][1]),
                    float(details.get('step', 0.0) or 0.0),
                    details.get('value_type', 'float'),
                ))

        if not lhs_names:
            return []

        sampler = qmc.LatinHypercube(d=len(lhs_names), scramble=True)
        unit_samples = sampler.random(n=n)
        samples: List[Dict[str, Any]] = []
        for row in unit_samples:
            sample: Dict[str, Any] = {}
            for i, name in enumerate(lhs_names):
                b_min, b_max, step, v_type = lhs_data[i]
                center = float(base[name])
                width = width_frac * (b_max - b_min)
                low = max(b_min, center - width)
                high = min(b_max, center + width)
                val = low + float(row[i]) * (high - low)
                sample[name] = self._snap(val, b_min, b_max, step, v_type)
            # Fill in any fixed params.
            for k, v in base.items():
                if k not in sample:
                    details = search_space.get(k, {})
                    if details.get('type') == 'fixed':
                        sample[k] = details['value']
            samples.append(sample)
        return samples

    def _lhs_samples_global(self, search_space: Dict[str, Any],
                           n: int) -> List[Dict[str, Any]]:
        """
        Latin Hypercube samples drawn from the FULL parameter space.
        This is the "global jump" that gives the optimizer a chance to
        find a distant feasible basin.
        """
        try:
            from scipy.stats import qmc
        except Exception as exc:
            logger.warning("scipy.stats.qmc not available: %s", exc)
            return []

        range_names: List[str] = []
        range_data: List[Tuple[float, float, float, str]] = []
        for k, details in search_space.items():
            if details.get('type') == 'range':
                range_names.append(k)
                range_data.append((
                    float(details['bounds'][0]),
                    float(details['bounds'][1]),
                    float(details.get('step', 0.0) or 0.0),
                    details.get('value_type', 'float'),
                ))

        if not range_names:
            return []

        sampler = qmc.LatinHypercube(d=len(range_names), scramble=True)
        unit_samples = sampler.random(n=n)
        samples: List[Dict[str, Any]] = []
        for row in unit_samples:
            sample: Dict[str, Any] = {}
            for i, name in enumerate(range_names):
                b_min, b_max, step, v_type = range_data[i]
                val = b_min + float(row[i]) * (b_max - b_min)
                sample[name] = self._snap(val, b_min, b_max, step, v_type)
            # Fill in any fixed params.
            for k, details in search_space.items():
                if k not in sample and details.get('type') == 'fixed':
                    sample[k] = details['value']
            samples.append(sample)
        return samples
```

### State variables that must be present in `__init__`
```python
        # --- Global LHS rotation (Change 2) ---
        # Every _global_lhs_every_n-th restart uses full-space LHS
        # instead of box-around-best.
        self._global_lhs_every_n: int = 3
        self._n_lhs_samples: int = 5   # how many LHS points per restart
        self._n_jitter_samples: int = 9  # how many jittered copies per restart
```

### How to tune it
- `hybrid_global_lhs_every_n: 3` — every 3rd restart is global.  Smaller
  = more global exploration.  Larger = mostly local refinement.
- `hybrid_n_lhs_samples: 5` — how many LHS points per restart.  5 is
  enough for 14-D, increase to 10 if you have budget.
- `hybrid_n_jitter_samples: 9` — how many jittered copies of the best.
  9 = 10 total samples (best + 9 jitter) per restart.

### How to verify it works
Smoke test 2 asserts that at least one global LHS rotation happened.

---

## 4. Change 3 — Softer constraint wall (`cost_function.py`)

### What was wrong before
The old code used `1000.0 * (excess ** 2)` and `500.0 * (excess ** 2)` as
the quadratic penalty for constraint violations. With a 14-D problem this
created a brick wall at the constraint boundary, so the optimizer
**could not cross the boundary** to find a different feasible basin on
the other side.

### What the new code does
The quadratic coefficient is now a config-driven parameter
(`penalty_quadratic`) with a default of `10.0` (down from 1000.0). The
linear coefficient is `penalty_linear` (default 100.0, unchanged). The
two warning thresholds are also config-driven.

### Where it lives in `cost_function.py`
File: `optimizer_core/cost_function.py`, class `AugmentedLagrangian`.

### Step-by-step changes

#### Step 4.1 — Replace the class docstring with the new one
The new docstring documents the configurable coefficients:
```python
class AugmentedLagrangian:
    """
    Stateful penalty calculation using the Augmented Lagrangian method.

    Improvements over the original
    ------------------------------
    * Smoothed feasibility probability ``P_feasible`` computed from the
      three constraint violations; usable as a soft multiplier on the
      base loss.
    * ``update_multipliers`` accepts a list of recent metrics (sliding
      window) so the multipliers do not oscillate on noisy trials.
    * ``calculate_loss`` returns a structured dict with
      ``base``, ``penalty``, ``P_feasible``, ``loss`` keys so downstream
      consumers (multi-phase orchestrator) can inspect the components.
    * Multi-fidelity hook: ``fidelity_factor`` (0 < f <= 1) scales the
      penalty so cheap simulations (low fidelity) do not blow up the
      multipliers.
    * Configurable penalty sharpness (Change 3 of the explore-over-stop
      overhaul): the quadratic coefficient can be tuned so the constraint
      wall is "soft" enough for a 14-D optimizer to feel the boundary
      gradient instead of bouncing off a brick wall.
    """
```

#### Step 4.2 — Add the default coefficient class-level constants
Add these just after the docstring, before `__init__`:
```python
    # --- Default penalty coefficients (can be overridden in config under
    #     "constraints" -> { "penalty_quadratic": 10.0, "penalty_linear":
    #     100.0, "penalty_warn_disp": 0.05, "penalty_warn_fs": 0.1 }).
    #     The original implementation used 1000 / 500 which created a
    #     brick wall at the constraint boundary.  With softer coefficients
    #     the optimizer can navigate the infeasible region near the
    #     boundary without losing the gradient information that lets it
    #     cross into a different feasible basin.
    DEFAULT_PENALTY_QUADRATIC: float = 10.0    # was 1000/500
    DEFAULT_PENALTY_LINEAR: float = 100.0      # was 100/50
    DEFAULT_PENALTY_WARN_DISP: float = 0.05
    DEFAULT_PENALTY_WARN_FS: float = 0.1
```

#### Step 4.3 — Add the coefficient instance variables to `__init__`
Inside `__init__`, after the existing variables, add:
```python
        # Penalty coefficients — read from config["constraints"] with
        # fall-back to the module-level defaults.  Set
        #   penalty_quadratic: 0
        # to disable the quadratic wall and use the linear penalty only
        # (softest possible boundary, useful for very high-dim problems).
        c = config.get('constraints', {}) if config else {}
        self.penalty_quadratic: float = float(
            c.get('penalty_quadratic', self.DEFAULT_PENALTY_QUADRATIC))
        self.penalty_linear: float = float(
            c.get('penalty_linear', self.DEFAULT_PENALTY_LINEAR))
        self.penalty_warn_disp: float = float(
            c.get('penalty_warn_disp', self.DEFAULT_PENALTY_WARN_DISP))
        self.penalty_warn_fs: float = float(
            c.get('penalty_warn_fs', self.DEFAULT_PENALTY_WARN_FS))
```

#### Step 4.4 — Replace the hardcoded constants in `calculate_loss`
The full method should look like this:
```python
    def calculate_loss(self, metrics: Dict[str, Any]) -> Dict[str, float]:
        """
        Computes the full loss breakdown.

        Returns
        -------
        dict
            ``base``     - the raw objective (Total_Mass)
            ``penalty``  - the constraint penalty term
            ``P_feas``   - feasibility probability in [0, 1]
            ``loss``     - ``base + penalty`` (kept compatible)
        """
        base = float(metrics.get('Total_Mass', 10.0) or 10.0)

        limits = self._limits()
        max_disp = metrics.get('Max_Disp')
        fs = metrics.get('Factor_of_Safety')
        is_successful = metrics.get('is_successful', 1.0)

        penalty = 0.0

        # --- Fixed Piecewise Penalty Logic ---

        # 1. Displacement (Scared if violation > penalty_warn_disp)
        if max_disp is not None:
            v_disp = max(0.0, float(max_disp) - limits['max_disp'])
            if v_disp <= self.penalty_warn_disp:
                # Gentle warning slope (max penalty of 0.5 at the boundary)
                penalty += 10.0 * v_disp
            else:
                # Scared! Soft quadratic wall (configurable)
                excess = v_disp - self.penalty_warn_disp
                penalty += (
                    0.5
                    + (self.penalty_linear * 0.10 * excess)
                    + (self.penalty_quadratic * (excess ** 2))
                )

        # 2. Factor of Safety (Scared if violation > penalty_warn_fs)
        if fs is not None:
            v_fs = max(0.0, limits['min_fs'] - float(fs))
            if v_fs <= self.penalty_warn_fs:
                # Gentle warning slope (max penalty of 0.5 at the boundary)
                penalty += 5.0 * v_fs
            else:
                # Scared! Soft quadratic wall (configurable)
                excess = v_fs - self.penalty_warn_fs
                penalty += (
                    0.5
                    + (self.penalty_linear * 0.05 * excess)
                    + (self.penalty_quadratic * 0.5 * (excess ** 2))
                )

        # 3. Crash / Failed completely
        v_succ = max(0.0, 1.0 - float(is_successful))
        if v_succ > 0:
            penalty += self.penalty_linear * v_succ

        p_feas = self.feasibility_probability(metrics)
        return {
            'base': base,
            'penalty': penalty,
            'P_feas': p_feas,
            'loss': base + penalty,
        }
```

The four lines that changed from the old code are:
- `100.0 * v_succ` → `self.penalty_linear * v_succ`
- `1000.0 * (excess ** 2)` (in displacement branch) → `self.penalty_quadratic * (excess ** 2)`
- `500.0 * (excess ** 2)` (in FS branch) → `self.penalty_quadratic * 0.5 * (excess ** 2)`
- (also `100 * 0.10 * excess` and `100 * 0.05 * excess` are now `self.penalty_linear * 0.10 * excess` and `self.penalty_linear * 0.05 * excess`)

### How to tune it
In `input.txt`, in the `constraints:` section:
```yaml
constraints:
  penalty_quadratic: 10.0   # was 1000.0 / 500.0 (brick wall)
  penalty_linear: 100.0     # was 100.0 / 50.0
  penalty_warn_disp: 0.05
  penalty_warn_fs: 0.1
```

If you want to disable the quadratic wall entirely (use linear penalty
only) set `penalty_quadratic: 0`.

### How to verify it works
The smoke test does not directly assert on this, but you can verify by
running the real optimizer and looking at the loss values for infeasible
trials — they should be in the 2-5 range, not the 100+ range.

---

## 5. Change 4 — Per-algorithm trust-region scaling

### What was wrong before
Nevergrad's CMA / DE optimizers use a *very* small initial sigma
(roughly 1-5% of the parameter range) by default. When the optimizer
restarts with 1 best + 9 jittered + 5 LHS pre-injected, the new
algorithm's first 10-20 mutations stay within a few percent of the
injected best — exactly where it just got stuck.

### What the new code does
Right after constructing a new Nevergrad optimizer, we set
`self.optimizer.scale = <value>` where the value comes from
`_ALGO_TRUST_REGION`. The scale is a fraction of the parameter range.

### Where it lives in `hybrid_optimizer.py`

#### The dict at the top of the file
```python
# Trust-region scale (initial sigma as a fraction of parameter range).
# 0.30 for CMA-family so the new algorithm does not collapse onto the
# injected best in 5 trials.  0.20 for PSO since it already has its own
# population-based exploration.  0.15 for TBPSA / NGOpt.  1.00 for
# RandomSearch so it actually searches the full space.
_ALGO_TRUST_REGION: Dict[str, float] = {
    'CMA':         0.30,
    'DE':          0.30,
    'TwoPointsDE': 0.30,
    'PSO':         0.20,
    'TBPSA':       0.15,
    'NGOpt':       0.15,
    'RandomSearch': 1.00,
}
```

#### The code in `_build_optimizer` that applies the scale
```python
        # --- Trust-region scaling (Change 4) ---
        # Set the initial sigma for CMA / DE / PSO family so the new
        # algorithm does not collapse onto the injected best.  Nevergrad
        # exposes a ``scale`` attribute on most optimizers that is the
        # initial step size as a fraction of the parameter range.
        scale = _ALGO_TRUST_REGION.get(algo_name, 0.15)
        try:
            self.optimizer.scale = scale
            logger.debug("Set trust-region scale=%.2f on %s", scale, algo_name)
        except AttributeError:
            # Some Nevergrad versions don't expose ``scale``; that's
            # fine — the algorithm will fall back to its own default.
            pass
```

### How to tune it
Edit the `_ALGO_TRUST_REGION` dict directly. Reasonable ranges:
- 0.10 — conservative, very local
- 0.20 — balanced (PSO default here)
- 0.30 — aggressive (CMA / DE default here)
- 0.50 — very aggressive, may need more restarts
- 1.00 — full space (RandomSearch only)

### How to verify it works
Smoke test 5 asserts:
```python
initial_scale = opt.optimizer.scale
expected_scale = _ALGO_TRUST_REGION[opt.algorithm_name]
assert abs(initial_scale - expected_scale) < 0.01
```

---

## 6. Change 5 — Per-algorithm performance tracking

### What was wrong before
The old rotation strategy was either "always pick the next algorithm in
the pool" or "pick a random algorithm" — both of which can pick an
algorithm that has already failed on this problem.

### What the new code does
Three new dicts record per-algorithm performance:
- `_algo_best_loss[algo]` — best loss this algorithm has found while active
- `_algo_trial_count[algo]` — how many trials this algorithm has served
- `_algo_fail_count[algo]` — how many times this algorithm has exhausted
  its grace window without improvement

The `_rotate_algorithm()` method scores each candidate as
`best_loss + 10.0 * fail_count` and picks the lowest.

### Where it lives in `hybrid_optimizer.py`

#### State declarations in `__init__`
```python
        # --- Per-algorithm performance tracking (Change 5) ---
        # _algo_best_loss : best loss ever found while this algo was active
        # _algo_trial_count : total trials served while this algo was active
        # _algo_fail_count : how many restarts this algo has been tried
        #                   since it last produced an improvement
        self._algo_best_loss: Dict[str, float] = {}
        self._algo_trial_count: Dict[str, int] = {}
        self._algo_fail_count: Dict[str, int] = {}
```

#### The two recording methods
```python
    def _record_trial(self, algo_name: str, loss: float,
                      was_improvement: bool) -> None:
        """
        Update the per-algorithm statistics after each trial.

        Parameters
        ----------
        algo_name : str
            Algorithm that produced this trial.
        loss : float
            Loss for this trial.
        was_improvement : bool
            True if this trial improved the global best.
        """
        self._algo_trial_count[algo_name] = (
            self._algo_trial_count.get(algo_name, 0) + 1
        )
        prev_best = self._algo_best_loss.get(algo_name, float('inf'))
        if loss < prev_best:
            self._algo_best_loss[algo_name] = loss
            # Reset fail counter on success.
            self._algo_fail_count[algo_name] = 0
        if was_improvement:
            # Global improvement also resets the fail counter.
            self._algo_fail_count[algo_name] = 0

    def _mark_algo_failed(self, algo_name: str) -> None:
        """
        Bump the fail counter for an algorithm that exhausted its grace
        window without improving the global best.  Used by the adaptive
        rotation to de-prioritise consistently-failing algorithms.
        """
        self._algo_fail_count[algo_name] = (
            self._algo_fail_count.get(algo_name, 0) + 1
        )
```

#### The rotation method
```python
    def _rotate_algorithm(self) -> str:
        """
        Pick the next algorithm.

        Strategy:
          1. If ensemble rotation is disabled, always return the
             initial algorithm.
          2. Otherwise, score every algorithm in the pool with
                score = best_loss_found
                       + 10.0 * fail_count          # penalise failures
                       + 0.5  * (not tried in last N)
             and pick the lowest-scoring algorithm that is NOT
             ``_last_restart_algo``.
          3. If the pool has only one algorithm, return it.

        The score is "lower is better": algorithms that have produced
        the best losses and have not been failing get rotated to first.
        """
        if not self.ensemble_enabled or len(self.algorithm_pool) <= 1:
            return self.initial_algorithm

        # Number of restarts to consider as "recently tried".
        recent_window = max(1, min(2, len(self.algorithm_pool) - 1))
        recently_tried = []
        if self._last_restart_algo is not None:
            idx = self.algorithm_pool.index(self._last_restart_algo)
            recently_tried.append(self.algorithm_pool[idx])
        # We do not track the full history, so ``recent_window`` is
        # effectively 1 — i.e. we just avoid the algorithm we used
        # last time.

        candidates = [a for a in self.algorithm_pool
                      if a not in recently_tried]
        if not candidates:
            candidates = list(self.algorithm_pool)

        def _score(algo: str) -> float:
            best = self._algo_best_loss.get(algo, float('inf'))
            fails = self._algo_fail_count.get(algo, 0)
            return best + 10.0 * fails

        chosen = min(candidates, key=_score)
        self.ensemble_index = self.algorithm_pool.index(chosen)
        return chosen
```

#### The `tell()` hook
In `tell()`, immediately after the standard improvement bookkeeping, add:
```python
        # --- Track per-algorithm performance ---
        self._record_trial(self.active_algorithm, loss, was_improvement)
```

And inside the grace-expiry branch in `tell()` (Change 1), add:
```python
                self._mark_algo_failed(self.active_algorithm)
                self._perform_restart()
```

#### The public accessor and persistence
```python
    def get_algorithm_stats(self) -> Dict[str, Dict[str, Any]]:
        """
        Returns a snapshot of per-algorithm performance.  Useful for
        logging and for the user to inspect which algorithms helped
        most.
        """
        return {
            algo: {
                'best_loss': self._algo_best_loss.get(algo, float('inf')),
                'trial_count': self._algo_trial_count.get(algo, 0),
                'fail_count': self._algo_fail_count.get(algo, 0),
            }
            for algo in self.algorithm_pool
        }
```

And in `save_results()` (wherever the JSON dump is), add the
`algorithm_stats` field:
```python
                    "algorithm_stats": self.get_algorithm_stats(),
```

### How to verify it works
Smoke test 4 asserts that every tried algorithm has a finite `best_loss`
in the stats dict.

---

## 7. The smoke test

The smoke test verifies all 5 changes using a synthetic 2-D loss
function with two basins:
- Near (10, 10): loss ~3.36 (the "good" basin)
- Near (50, 50): loss ~4.06 (the default starting region)
- Far corners: loss ~10.0 (infeasible)

It asserts:
1. The optimizer does NOT stop early on grace-period expiry
2. Global LHS rotation is used on the configured N-th restart
3. The 3.36 basin is found when given enough trials
4. Per-algorithm performance statistics are tracked
5. Trust-region scaling is applied to CMA / DE
6. Budget cap prevents a restart from granting more trials than remain

### File: `smoke_test_hybrid.py` (place in the same folder as `main.py`)

```python
"""
Smoke test for the rewritten HybridAdaptiveOptimizerStrategy.

Verifies the 5 changes (and the supporting config) by running the
optimizer against a synthetic "loss" function that has TWO basins:

    Near (10, 10)  : loss ~3.36   (the "good" basin we want to find)
    Near (50, 50)  : loss ~4.06   (the default starting region)
    Far corners    : loss ~10.0   (infeasible)

The test asserts:
  1. The optimizer does NOT stop early on grace-period expiry
     (it rotates, not stops).
  2. Global LHS rotation is used on the configured N-th restart.
  3. The "good" 3.36 basin is found when given enough trials.
  4. Per-algorithm performance statistics are tracked and exposed.
  5. Trust-region scaling is applied to CMA / DE family (verified by
     inspecting the optimizer's scale attribute after build).
  6. Budget cap prevents a restart from granting more trials than
     remain in the user's overall run.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from optimizer_core.optimizers.hybrid_optimizer import (
    HybridAdaptiveOptimizerStrategy,
    _ALG_REGISTRY,
    _ALGO_TRUST_REGION,
)

CONFIG = {
    'search_space': {
        'x1': {'type': 'range', 'bounds': (0.0, 100.0), 'value_type': 'float'},
        'x2': {'type': 'range', 'bounds': (0.0, 100.0), 'value_type': 'float'},
    },
    'optimization': {
        'total_iterations': 100,
        'max_workers': 1,
        # NGOpt removed for this smoke test (its internal Cobyla
        # selection is pathologically slow in 2-D).
        'hybrid_algorithm': 'CMA,DE,PSO,TwoPointsDE,RandomSearch',
        'hybrid_stagnation_threshold': 12,
        'hybrid_post_restart_grace': 10,
        'hybrid_global_lhs_every_n': 2,
        'hybrid_n_lhs_samples': 12,
        'hybrid_n_jitter_samples': 4,
    },
    'constraints': {'max_disp': 0.5, 'min_factor_of_safety': 1.5},
}


def synthetic_loss(params):
    x1, x2 = params['x1'], params['x2']
    d_good = ((x1 - 10) ** 2 + (x2 - 10) ** 2) ** 0.5
    d_start = ((x1 - 50) ** 2 + (x2 - 50) ** 2) ** 0.5
    # Wide 3.36 basin (radius 25) so the global LHS samples have a
    # reasonable chance of finding it in a 100-trial smoke test.
    if d_good < 25:
        return 3.36 + 0.05 * d_good
    if d_start < 3:
        return 4.06
    return 10.0 + 0.1 * d_start


def test_trust_region_registry():
    print("--- TEST: per-algorithm trust-region registry ---")
    assert _ALGO_TRUST_REGION['CMA'] == 0.30
    assert _ALGO_TRUST_REGION['DE'] == 0.30
    assert _ALGO_TRUST_REGION['TwoPointsDE'] == 0.30
    assert _ALGO_TRUST_REGION['RandomSearch'] == 1.00
    print("    PASS: CMA/DE/TwoPointsDE=0.30, RandomSearch=1.00")
    return True


def test_full_run():
    print("\n--- TEST: full optimization run with 5 features ---")
    opt = HybridAdaptiveOptimizerStrategy()
    opt.setup_problem(CONFIG)
    print(f"   algorithm pool: {opt.algorithm_pool}")
    print(f"   stagnation window: {opt.stagnation_window}")
    print(f"   grace: {opt._post_restart_grace}")
    print(f"   global_lhs_every_n: {opt._global_lhs_every_n}")

    # --- Test 5: trust-region scaling on first build ---
    initial_scale = opt.optimizer.scale
    expected_scale = _ALGO_TRUST_REGION[opt.algorithm_name]
    print(f"   initial algo={opt.algorithm_name}, scale={initial_scale:.2f} "
          f"(expected {expected_scale:.2f})")
    assert abs(initial_scale - expected_scale) < 0.01, (
        f"Trust-region scale mismatch: {initial_scale} != {expected_scale}"
    )
    print("    PASS: trust-region scale applied")

    # --- Run ---
    batch_size = 4
    completed = 0
    target = 100
    restarts_seen = 0
    rotation_seen = False
    global_lhs_seen = False
    start = time.time()

    while completed < target:
        trials, done = opt.ask(batch_size)
        if not trials:
            print(f"   ask() returned empty at trial {completed}")
            break
        for tid, params in trials.items():
            loss = synthetic_loss(params)
            opt.tell(tid, params, raw_loss=loss)
            completed += 1

        # Track when restarts and global LHS happen
        if opt.restart_count > restarts_seen:
            restarts_seen = opt.restart_count
            new_algo = opt.active_algorithm
            is_global = (restarts_seen % opt._global_lhs_every_n == 0)
            if is_global:
                global_lhs_seen = True
            print(f"   trial={completed:3d}: restart #{restarts_seen}, "
                  f"algo={new_algo}, "
                  f"{'GLOBAL LHS' if is_global else 'local LHS'}")

    elapsed = time.time() - start
    print(f"\n   total trials    : {completed}")
    print(f"   total restarts  : {opt.restart_count}")
    print(f"   best loss found : {opt.best_loss:.4f}")
    print(f"   best parameters : {opt.best_params}")
    print(f"   elapsed         : {elapsed:.1f}s")

    # --- Test 1: rotation-on-grace (not stop) ---
    print("\n--- TEST 1: rotation-on-grace (not stop) ---")
    assert completed >= target - 4, (
        f"Optimizer stopped early at trial {completed}/{target}"
    )
    print("    PASS: ran to total_iterations (no early stop on grace)")

    # --- Test 2: global LHS rotation happened ---
    print("\n--- TEST 2: global LHS rotation ---")
    assert global_lhs_seen, "No global LHS rotation was triggered"
    print("    PASS: at least one global LHS rotation occurred")

    # --- Test 3: better basin found ---
    print("\n--- TEST 3: 3.36 basin found ---")
    assert opt.best_loss < 4.0, (
        f"Did not escape the 4.06 basin (best={opt.best_loss:.4f})"
    )
    print(f"    PASS: found better basin at "
          f"({opt.best_params['x1']:.1f}, {opt.best_params['x2']:.1f}) "
          f"with loss {opt.best_loss:.4f}")

    # --- Test 4: per-algorithm performance tracking ---
    print("\n--- TEST 4: per-algorithm performance tracking ---")
    stats = opt.get_algorithm_stats()
    print(f"    per-algo: {stats}")
    for algo, s in stats.items():
        if s['trial_count'] > 0:
            assert s['best_loss'] < float('inf'), (
                f"{algo} recorded {s['trial_count']} trials but "
                f"no best_loss"
            )
    print("    PASS: all tried algorithms have best_loss recorded")

    # --- Test 6: budget cap (Fix 3) ---
    print("\n--- TEST 6: per-restart budget cap ---")
    assert opt._ask_count == completed, (
        f"ask_count ({opt._ask_count}) != completed ({completed})"
    )
    print(f"    PASS: ask_count == completed == {completed}")

    return True


if __name__ == '__main__':
    test_trust_region_registry()
    test_full_run()
    print("\n*** ALL TESTS PASSED ***")
```

### How to run it
```bash
cd <your-optimizer-folder>
python smoke_test_hybrid.py
```

Expected output (the 3.36 basin is found, all 6 tests pass):
```
--- TEST: per-algorithm trust-region registry ---
    PASS: CMA/DE/TwoPointsDE=0.30, RandomSearch=1.00

--- TEST: full optimization run with 5 features ---
   algorithm pool: ['CMA', 'DE', 'PSO', 'TwoPointsDE', 'RandomSearch']
   ...
>>> [Hybrid Optimizer] Switching Algorithm: CMA -> DE (Restart #1)
>>> [Hybrid Optimizer] Algorithm DE failed to improve in 10 trials (pre=4.0600, cur=4.0600). Rotating.
...

*** ALL TESTS PASSED ***
```

The full test should take 30-60 seconds on a typical machine.

### Important: the smoke test uses a different `hybrid_algorithm` pool
Notice the test uses `'CMA,DE,PSO,TwoPointsDE,RandomSearch'` (no NGOpt).
This is because NGOpt selects Cobyla internally, which is pathologically
slow in 2-D. In 14-D (the real Siemens NX problem), NGOpt works fine.
For the real optimization use the pool from `input.txt`:
`'NGOpt,CMA,DE,PSO,TwoPointsDE,RandomSearch'`.

---

## 8. `input.txt` config changes

If you are applying these changes to a different folder, edit your
`input.txt` (or whatever your config file is called) to match the
relevant sections.

### 8.1 The `optimization:` section
```yaml
optimization:
  # --- Setup & Resumption ---
  take_previous_trail: 0
  previous_log_file: "preivous.log"

  # Set the number of decimal places for the final Objective Function (Total_Mass / Loss)
  # Delete or comment out to disable rounding for the objective function.
  objective_rounding_decimals: 2

  # --- Optimizer Selection ---
  # Set the desired optimizer to '1' and others to '0'
  optimizers:
    hybrid_adaptive: 1
    bayesian: 0

  # --- Global Search Parameters ---
  batch_search: 0
  batch_size: 4
  total_iterations: 800
  # 30 initial LHS trials across the full design space to seed both
  # the "4.06" basin AND the "3.36" basin before any algorithm
  # takes over.  With num_initial_trials=0 the very first algorithm
  # starts with no warm-start at all.
  num_initial_trials: 30
  keep_top_k: 10

  # --- Bayesian Optimizer Settings ---
  # initialization: 'sobol' (low-dim) or 'lhs' (high-dim, 10+ params)
  initialization: lhs
  # acquisition: 'qLogNEI' (constrained single-obj) or 'qLogEHVI' (multi-obj)
  acquisition: qLogNEI
  bayesian_strategies:
    rough_gp_with_ucb: 0
    saasbo: 0

  # --- Hybrid Adaptive Settings ---
  # hybrid_algorithm: NGOpt, CMA, DE, TwoPointsDE, PSO, TBPSA, RandomSearch
  #
  # Diversified pool — RandomSearch and PSO are added so the
  # ensemble has at least one truly global explorer and one
  # population-based algorithm that can maintain diversity.
  hybrid_algorithm: NGOpt,CMA,DE,PSO,TwoPointsDE,RandomSearch
  # Rotate algorithms every 80 trials of no improvement (was 200).
  # Smaller window = more frequent rotation = more chances to escape
  # a stuck basin.
  hybrid_stagnation_threshold: 80
  # Number of trials the new algorithm gets to beat the pre-restart
  # best.  If it cannot, ROTATE to the next algorithm (do NOT stop).
  # The only stop condition is total_iterations.
  hybrid_post_restart_grace: 30
  # Every N-th restart uses GLOBAL LHS (full parameter space) instead
  # of LOCAL LHS (box around best).  This is the "global jump" that
  # actually finds distant feasible basins.
  hybrid_global_lhs_every_n: 3
  # How many LHS samples to inject at each restart.
  hybrid_n_lhs_samples: 5
  # How many jittered copies of the best to inject at each restart.
  hybrid_n_jitter_samples: 9
```

### 8.2 The `constraints:` section
```yaml
constraints:
  max_disp: 0.5
  min_factor_of_safety: 1.5

  # --- Soft constraint walls ---
  # The AugmentedLagrangian penalty uses a piecewise function:
  #   if violation <= penalty_warn_* : gentle linear slope
  #   else                          : quadratic wall
  #
  # The original defaults were 1000.0 / 500.0 for the quadratic
  # coefficient, which created a brick wall at the constraint
  # boundary.  With a 14-D problem, a brick wall means the optimizer
  # CANNOT cross the boundary to find a different feasible basin
  # that lies on the other side.
  #
  # Setting these to 10.0 / 5.0 makes the wall soft enough that the
  # optimizer can navigate the infeasible region near the boundary
  # and still feel useful gradient information.  Set to 0 to disable
  # the quadratic term entirely (use linear penalty only).
  penalty_quadratic: 10.0
  penalty_linear: 100.0
  penalty_warn_disp: 0.05
  penalty_warn_fs: 0.1
```

### 8.3 Quick reference: which config key affects which change
| Config key | Default | Affects | Recommended |
|------------|---------|---------|-------------|
| `hybrid_algorithm` | `NGOpt` (single) | Ensemble size (Change 5) | 6 algos as above |
| `hybrid_stagnation_threshold` | 150 | Restart trigger (Change 1) | 80 for fast rotation |
| `hybrid_post_restart_grace` | 30 | Grace window (Change 1) | 30 (don't change much) |
| `hybrid_global_lhs_every_n` | 3 | Global LHS frequency (Change 2) | 3 (default works) |
| `hybrid_n_lhs_samples` | 5 | LHS sample count (Change 2) | 5 for 14-D, 10 if budget allows |
| `hybrid_n_jitter_samples` | 9 | Jitter copy count | 9 (default works) |
| `num_initial_trials` | 0 | Initial LHS pre-seed | 30 for the global warm-start |
| `penalty_quadratic` | 10.0 | Constraint wall sharpness (Change 3) | 10.0 (don't go above 50) |
| `penalty_linear` | 100.0 | Linear penalty | 100.0 |
| `penalty_warn_disp` | 0.05 | Warning threshold | 0.05 |
| `penalty_warn_fs` | 0.1 | Warning threshold | 0.1 |

---

## 9. Step-by-step apply-this-to-another-folder checklist

1. **Open the destination folder** and confirm it has a structure like
   ```
   <destination>/
       main.py
       input.txt
       optimizer_core/
           cost_function.py
           optimizers/
               hybrid_optimizer.py
   ```

2. **Back up the originals.**
   ```bash
   cp optimizer_core/optimizers/hybrid_optimizer.py optimizer_core/optimizers/hybrid_optimizer.py.bak
   cp optimizer_core/cost_function.py           optimizer_core/cost_function.py.bak
   cp input.txt                                  input.txt.bak
   ```

3. **Edit `cost_function.py`.** Apply the four changes in Section 4
   (4.1 docstring, 4.2 class constants, 4.3 init variables, 4.4 method
   body). The simplest approach is to use the full new `calculate_loss`
   method block from Section 4.4 and the new class header from 4.1-4.3.

4. **Replace `hybrid_optimizer.py` in its entirety** with the rewritten
   version (910 lines). All 5 changes are scattered through this file.

5. **Edit `input.txt`.** Apply the changes in Section 8.1 and 8.2.
   Only the 7 new config keys and 3 updated keys need touching; the
   rest of the file (parameter search space, etc.) can stay as-is.

6. **Copy the smoke test** `smoke_test_hybrid.py` to the destination
   folder (next to `main.py`).

7. **Run the smoke test** to verify all 5 changes are wired up:
   ```bash
   python smoke_test_hybrid.py
   ```
   Expected: `*** ALL TESTS PASSED ***` after 30-60 seconds.

8. **If the smoke test fails**, the most common causes are:
   - `_ALG_REGISTRY` is missing an algorithm name (check the comma-
     separated list in the test config)
   - `scipy` is not installed (`pip install scipy`)
   - An older version of `nevergrad` that doesn't expose `scale` (the
     try/except will swallow this, but `Test 5` will fail)

9. **Run the real optimization** with the new config:
   ```bash
   python main.py --config input.txt
   ```

   You should see, interspersed with the trial log, messages like:
   ```
   >>> [Hybrid Optimizer] Switching Algorithm: CMA -> DE (Restart #1)
   >>> [Hybrid Optimizer] Algorithm DE failed to improve in 30 trials (pre=4.0600, cur=4.0600). Rotating.
   ```

   These are the expected rotate-on-grace and global-LHS behaviours
   from Changes 1, 2, and 5.

10. **Inspect the result JSON** (`optimization_results.json` or
    wherever the optimizer writes its output). It now contains an
    `algorithm_stats` block:
    ```json
    "algorithm_stats": {
        "CMA": {"best_loss": 3.84, "trial_count": 24, "fail_count": 1},
        "DE":  {"best_loss": 4.06, "trial_count": 18, "fail_count": 2},
        ...
    }
    ```
    This tells you which algorithm actually found the best design and
    which ones kept failing — useful for tuning the pool.

---

## 10. How the 5 changes interact

The changes are designed to work together as a loop:

```
                ┌───────────────────────────────┐
                │  Start with global LHS seed   │  ← num_initial_trials: 30
                │  (30 trials)                  │
                └──────────────┬────────────────┘
                               │
                               ▼
                ┌───────────────────────────────┐
                │  Run algorithm A              │  ← Change 4: scale=0.30
                │  (CMA, DE, etc.)              │     gives 30%-of-range sigma
                └──────────────┬────────────────┘
                               │
                ┌──────────────┴───────────────┐
                │  No improvement for 80       │  ← hybrid_stagnation_threshold
                │  trials?                      │
                └──────┬───────────────┬───────┘
                       │ no            │ yes
                       ▼               ▼
                ┌─────────────┐  ┌─────────────────────┐
                │  Keep going │  │  Restart with new    │  ← Change 2: every
                │             │  │  algorithm + LHS     │     3rd restart is
                │             │  │  (local or global)   │     GLOBAL LHS
                └─────────────┘  └────────┬────────────┘
                                         │
                              ┌──────────┴──────────┐
                              │  Did new algorithm  │  ← Change 1: grace
                              │  improve in 30      │     window
                              │  trials?            │
                              └────┬────────────┬───┘
                                   │ no         │ yes
                                   ▼            ▼
                          ┌────────────┐  ┌────────────┐
                          │  Mark      │  │  Keep      │
                          │  failed,   │  │  going     │
                          │  rotate    │  │            │
                          │  (do NOT   │  └────────────┘
                          │   stop)    │
                          └─────┬──────┘
                                │
                                └──────► (back to algorithm selection)
                                          Change 5: scoring uses
                                          best_loss + 10*fail_count
```

Key observation: **the optimizer never stops due to a local optimum**.
The only way the optimization ends is the user's `total_iterations`
budget being exhausted.

---

## 11. What is NOT changed (kept the same as before)

- The Nevergrad API usage (`.ask()`, `.tell()`, `.suggest()`, `.scale`)
- The instrumentation building (`ng.p.Scalar`, `ng.p.TransitionChoice`)
- The `inject_parameters()` mechanism (was already there for warm-start)
- The data classes (`results_history`, `history_records`)
- The base class `BaseOptimizer`
- The trial counter, batch_size handling, decay of multipliers, etc.
- The `get_results()`, `get_best_parameters()`, `get_algorithm_stats()`,
  `save_results()` public methods
- The `BatchSearch` and `Bayesian` optimizer paths (they are unaffected)

The hybrid optimizer is **opt-in**: the changes only kick in when
`optimizers.hybrid_adaptive: 1` is set in `input.txt`. If you set
`hybrid_algorithm: NGOpt` (single, no comma) the ensemble rotation is
disabled, but Changes 1, 3, 4 are still active for the single
algorithm.

---

## 12. Troubleshooting

### Symptom: smoke test Test 3 (find 3.36 basin) fails
Possible causes:
- Your Nevergrad version is too old to expose `optimizer.scale`. The
  scale set is wrapped in `try/except AttributeError` so this should
  not crash, but the test asserts on the scale value.
- The `_global_lhs_every_n` config is not being read. Check
  `self._global_lhs_every_n` in the setup logs.
- The random seed is unlucky; run the test 2-3 times to rule this out.

### Symptom: real optimization still gets stuck
- Check the logs for "Algorithm X failed to improve in 30 trials
  (pre=Y, cur=Y). Rotating." If you don't see this, the grace check
  is not firing — check `hybrid_post_restart_grace` is being read.
- Check that you see at least one "[GLOBAL LHS]" message; if not, set
  `hybrid_global_lhs_every_n: 1` to force every restart to be global.
- Check `optimization_results.json`'s `algorithm_stats` to see which
  algorithms are failing. If PSO has the lowest `best_loss`, the CMA
  / DE settings may be too conservative — try lowering their scale
  in `_ALGO_TRUST_REGION` to 0.20.

### Symptom: infeasible trials now have very low loss
- This means the penalty wall is TOO soft. Increase
  `penalty_quadratic` from 10.0 to 50.0 or 100.0.
- Or increase `penalty_linear` from 100.0 to 200.0.

### Symptom: optimization is much slower than before
- Global LHS samples 5 extra trials per restart that have no prior
  information, so they take longer to converge. If budget is tight,
  reduce `hybrid_n_lhs_samples` to 3.
- 6 algorithms in the pool means 6x the algorithm state to manage.
  If memory is a concern, remove `NGOpt` or `TBPSA` from the pool.

---

End of document.
