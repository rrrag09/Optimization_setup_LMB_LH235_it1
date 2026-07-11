import json
import logging
import random as _random
import numpy as np
import pandas as pd
import nevergrad as ng
from typing import Dict, Any, Tuple, Optional, List

from optimizer_core.optimizers.base_optimizer import BaseOptimizer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------- algorithm
_ALG_REGISTRY = {
    'NGOpt':      lambda p, b, w: ng.optimizers.NGOpt(parametrization=p, budget=b, num_workers=w),
    'CMA':        lambda p, b, w: ng.optimizers.CMA(parametrization=p, budget=b, num_workers=w),
    'DE':         lambda p, b, w: ng.optimizers.DE(parametrization=p, budget=b, num_workers=w),
    'TwoPointsDE': lambda p, b, w: ng.optimizers.TwoPointsDE(parametrization=p, budget=b, num_workers=w),
    'PSO':        lambda p, b, w: ng.optimizers.PSO(parametrization=p, budget=b, num_workers=w),
    'TBPSA':      lambda p, b, w: ng.optimizers.TBPSA(parametrization=p, budget=b, num_workers=w),
    'RandomSearch': lambda p, b, w: ng.optimizers.RandomSearch(parametrization=p, budget=b, num_workers=w),
}


# ---------------------------------------------------------------- trust region
# Per-algorithm initial sigma as a fraction of the parameter range.
# Nevergrad's defaults (0.01-0.05) collapse the search onto the injected
# best within 10-20 trials, so we widen the trust region here:
#   * 0.30 for CMA / DE / TwoPointsDE so the new algorithm actually
#     explores after a restart instead of hovering over the anchor.
#   * 0.20 for PSO  (it has its own population-based exploration).
#   * 0.15 for TBPSA / NGOpt (they have their own internal search
#     distribution).
#   * 1.00 for RandomSearch so it actually searches the full space.
_ALGO_TRUST_REGION: Dict[str, float] = {
    'CMA':          0.30,
    'DE':           0.30,
    'TwoPointsDE':  0.30,
    'PSO':          0.20,
    'TBPSA':        0.15,
    'NGOpt':        0.15,
    'RandomSearch': 1.00,
}


# Loss used to mark a "crashed" trial when seeding Nevergrad's state
# from history.  We need a FINITE large value because Nevergrad
# emits ``LossTooLargeWarning`` and clips ``inf`` internally -- the
# clipped value still affects CMA / DE / PSO but the warning pollutes
# the log.  1e6 is well above any realistic loss (the Caspar row-count
# safety net is 10000) so the optimizer learns to strongly avoid the
# crashed region without producing warnings.
_WARM_START_CRASH_LOSS: float = 1.0e6


class HybridAdaptiveOptimizerStrategy(BaseOptimizer):
    """
    SHERPA-inspired hybrid adaptive strategy with:
      * Configurable algorithm (CMA, DE, TwoPointsDE, NGOpt, ...).
      * Algorithm ensemble: rotates through a portfolio of algorithms so
        the search does not depend on a single meta-heuristic.
      * Forced warm-start (injection queue) for top-K designs from a
        prior phase.
      * Adaptive restart when no improvement is observed for many
        trials - re-seeds from the best-known point and switches
        algorithm.
      * State persistence (best parameters, results, algorithm) for
        checkpointing.
    """

    def __init__(self):
        self.optimizer = None
        self.algorithm_name: str = 'NGOpt'
        self.algorithm_pool: List[str] = ['NGOpt']
        self.active_algorithm: str = 'NGOpt'
        self.candidates: Dict[int, Any] = {}
        self.trial_counter: int = 0
        self.results_history: List[Dict[str, Any]] = []
        self.best_params: Optional[Dict[str, Any]] = None
        self.best_loss: float = float('inf')
        self.injected_params_queue: List[Dict[str, Any]] = []

        # Stagnation tracking & restart
        self.recent_losses: List[float] = []
        self.stagnation_window: int = 150
        self.no_improve_count: int = 0
        self.history_records: List[Dict[str, Any]] = []
        self.max_restarts: int = 999  # Increased to allow continuous rotation
        self.restart_count: int = 0
        self.ensemble_index: int = 0
        self.ensemble_enabled: bool = False
        self.initial_algorithm: str = 'NGOpt'

        # Build instrumentation on first setup
        self._instrumentation = None
        self._budget: int = 0

        # --- Post-restart grace period (Feature 1) -----------------
        # After a restart the new algorithm gets this many trials to
        # beat the pre-restart best.  If it cannot, we ROTATE to the
        # next algorithm (not stop).  Only the user's total_iterations
        # budget ever stops the run.
        self._post_restart_grace: int = 30
        self._post_restart_trials: int = 0
        self._best_loss_at_restart: float = float('inf')
        self._last_restart_algo: Optional[str] = None

        # --- Global-LHS rotation (Feature 2) ------------------------
        # Every ``_global_lhs_every_n``-th restart uses LHS samples
        # drawn from the FULL parameter space, not a box around the
        # best.  This is the "global jump" that lets the optimizer
        # find distant feasible basins.
        self._global_lhs_every_n: int = 3
        self._n_lhs_samples: int = 5       # LHS points per restart
        self._n_jitter_samples: int = 9   # jittered copies of the best

        # --- Per-algorithm performance tracking (Feature 5) ---------
        # Used by the smart rotation to pick the next algorithm and to
        # de-prioritise algorithms that have been failing.
        self._algo_best_loss: Dict[str, float] = {}
        self._algo_trial_count: Dict[str, int] = {}
        self._algo_fail_count: Dict[str, int] = {}

    # ----------------------------------------------------------------- setup
    def setup_problem(self, config: Dict[str, Any]) -> None:
        """
        Translates config search space into Nevergrad instrumentation and
        initializes the hybrid optimizer with the requested algorithm.
        """
        self.config = config
        # Build instrumentation
        instrumentation_dict = {}
        for param, details in config['search_space'].items():
            if details['type'] == 'range':
                bounds = details['bounds']
                step = details.get('step', 0.0)
                
                if step > 0.0:
                    b_min, b_max = bounds
                    points_array = np.arange(b_min, b_max + (step / 2), step)
                    
                    step_str = str(step).lower()
                    if 'e' in step_str:
                        decimals = abs(int(step_str.split('e')[1]))
                    else:
                        decimals = len(step_str.split('.')[1]) if '.' in step_str else 0
                    decimals = min(max(decimals, 1), 6)
                    
                    if details['value_type'] == 'int':
                        points_list = [int(round(p)) for p in points_array]
                    else:
                        points_list = [float(round(p, decimals)) for p in points_array]
                        
                    # TransitionChoice is better for ordered discrete parameters in nevergrad
                    instrumentation_dict[param] = ng.p.TransitionChoice(points_list)
                else:
                    if details['value_type'] == 'int':
                        instrumentation_dict[param] = (
                            ng.p.Scalar(lower=bounds[0], upper=bounds[1])
                            .set_integer_casting()
                        )
                    else:
                        instrumentation_dict[param] = ng.p.Scalar(
                            lower=bounds[0], upper=bounds[1])
            elif details['type'] == 'fixed':
                instrumentation_dict[param] = details['value']

        self._instrumentation = ng.p.Dict(**instrumentation_dict)

        self._budget = int(config['optimization'].get('total_iterations', 10))
        self._num_workers = int(config['optimization'].get('max_workers', 3))

        # Algorithm choice / ensemble
        opt_cfg = config.get('optimization', {})
        requested = str(opt_cfg.get('hybrid_algorithm', 'NGOpt')).strip()

        # Ensemble config: "CMA,DE,TwoPointsDE" -> rotate every restart
        if ',' in requested:
            self.algorithm_pool = [a.strip() for a in requested.split(',')
                                   if a.strip() in _ALG_REGISTRY]
            if not self.algorithm_pool:
                self.algorithm_pool = ['NGOpt']
            self.ensemble_enabled = True
            self.initial_algorithm = self.algorithm_pool[0]
        else:
            self.algorithm_pool = [requested if requested in _ALG_REGISTRY else 'NGOpt']
            self.initial_algorithm = self.algorithm_pool[0]
            self.ensemble_enabled = False

        self.algorithm_name = self.initial_algorithm
        self._build_optimizer(self.initial_algorithm)

        # Reset stagnation state
        self.recent_losses.clear()
        self.no_improve_count = 0
        self.restart_count = 0
        self.ensemble_index = 0

        # Reset grace / LHS / per-algo state (so a second setup_problem
        # call on the same instance starts from a clean slate).
        self._post_restart_trials = 0
        self._best_loss_at_restart = float('inf')
        self._last_restart_algo = None
        self._algo_best_loss.clear()
        self._algo_trial_count.clear()
        self._algo_fail_count.clear()
        
        # Read stagnation window from config
        self.stagnation_window = int(opt_cfg.get('hybrid_stagnation_threshold', 150))
        # Read max_restarts from config or default to a very high number
        self.max_restarts = int(opt_cfg.get('hybrid_max_restarts', 999))

        # --- Read the new hybrid-feature config keys (Features 1, 2) ---
        self._post_restart_grace = int(
            opt_cfg.get('hybrid_post_restart_grace', 30))
        self._global_lhs_every_n = int(
            opt_cfg.get('hybrid_global_lhs_every_n', 3))
        self._n_lhs_samples = int(
            opt_cfg.get('hybrid_n_lhs_samples', 5))
        self._n_jitter_samples = int(
            opt_cfg.get('hybrid_n_jitter_samples', 9))

        logger.info(
            "Hybrid setup: algo=%s, pool=%s, ensemble=%s, budget=%d",
            self.algorithm_name, self.algorithm_pool,
            self.ensemble_enabled, self._budget,
        )
        print(
            f"\n>>> [Hybrid Optimizer] Using Algorithm: {self.algorithm_name} "
            f"(pool: {self.algorithm_pool}) <<<",
            flush=True,
        )

    def _build_optimizer(self, algo_name: str) -> None:
        """Instantiate a new Nevergrad optimizer for the given algorithm."""
        builder = _ALG_REGISTRY.get(algo_name, _ALG_REGISTRY['NGOpt'])
        self.optimizer = builder(self._instrumentation, self._budget, getattr(self, '_num_workers', 1))
        self.active_algorithm = algo_name

        # --- Trust-region scaling (Feature 4) -----------------------
        # Set the initial sigma for CMA / DE / PSO family so the new
        # algorithm does not collapse onto the injected best.  Nevergrad
        # exposes a ``scale`` attribute on most optimizers; if the
        # version we are running does not, we fall back silently.
        scale = _ALGO_TRUST_REGION.get(algo_name, 0.15)
        try:
            self.optimizer.scale = scale
            logger.debug("Set trust-region scale=%.2f on %s", scale, algo_name)
        except AttributeError:
            pass

        # When the optimizer is rebuilt, num_ask resets to 0, so we have
        # to re-inject any queued candidates.
        if self.injected_params_queue:
            queue, self.injected_params_queue = self.injected_params_queue, []
            for params in queue:
                self.inject_parameters(params)

    # --------------------------------------------------------- warm start
    def inject_parameters(self, params: Dict[str, Any]) -> None:
        """
        Injects a parameter set for forced initialization.
        These designs will be returned by ask() BEFORE any random designs.
        """
        self.injected_params_queue.append(params.copy())

    # ---------------------------------------------------------- warm_start_from_history
    def warm_start_from_history(self, historical_trials: List[Dict[str, Any]]) -> None:
        """
        Seed Nevergrad's internal state from a list of previously-
        evaluated trials loaded from a prior log file.

        Each item in ``historical_trials`` is a dict with at least:
            'params'   : {name: value, ...}
            'loss'     : float
            'is_crash' : bool
            'raw_metrics' (optional) : dict of metric values

        For each trial we:
            1. Get a real candidate via ``self.optimizer.ask()`` and
               ``spawn_child()`` to obtain a modifiable copy (Nevergrad
               freezes asked candidates, so we cannot mutate them in
               place -- this is by design to prevent border effects).
            2. Set the child's ``.value`` to the historical params.
            3. Call ``self.optimizer.tell(candidate, loss)`` so the
               algorithm (CMA, DE, TwoPointsDE, PSO, TBPSA, NGOpt,
               RandomSearch) updates its internal state -- mean /
               covariance for CMA, population for DE / PSO, best-known
               for TBPSA, etc.  After this call, the next ``ask()`` is
               conditioned on these historical points.
            4. Append a row to ``results_history`` with
               ``source='warm_start'`` so the summary table and the
               progress PNG pick them up.
            5. Update ``self.best_loss`` and ``self.best_params`` from
               the best non-crash historical trial.

        Trials that cannot be built into a candidate (out-of-bounds,
        unknown parameter, etc.) are logged and skipped -- they do
        not abort the warm-start.

        Budget accounting: each successful seed consumes one
        ``self.optimizer.ask()`` slot.  With ``total_iterations=150``
        and ``num_initial_trials=60``, 60 of the 150 budget are used
        for warm-start, leaving 90 for the main loop.  This matches
        the user-facing interpretation that historical trials count
        toward ``total_iterations``.
        """
        if not historical_trials:
            return
        if self.optimizer is None:
            logger.warning(
                "warm_start_from_history called before setup_problem -- "
                "skipping %d historical trials",
                len(historical_trials),
            )
            return

        seeded = 0
        skipped = 0
        # Sort by loss so the best historical trial seeds
        # self.best_loss / self.best_params first.  Crashed trials
        # sort to the end (we still seed them so the optimizer
        # learns to avoid those regions, just after the good ones).
        def _sort_key(t: Dict[str, Any]) -> float:
            return _WARM_START_CRASH_LOSS if t.get('is_crash') else float(t.get('loss', _WARM_START_CRASH_LOSS))
        sorted_trials = sorted(historical_trials, key=_sort_key)

        for t in sorted_trials:
            params = t.get('params') or {}
            if not params:
                skipped += 1
                continue

            is_crash = bool(t.get('is_crash', False))
            # Use a large finite loss for crashes (Nevergrad clips inf
            # and warns); otherwise the actual logged loss.
            loss = _WARM_START_CRASH_LOSS if is_crash else float(
                t.get('loss', float('inf')))

            # 1) Get a real candidate via ask(), then spawn a child we
            #    can modify.  We do NOT use self.optimizer.suggest(**params)
            #    because in this Nevergrad version, suggest() asserts
            #    ``len(args) == 1 and not kwargs`` -- it only accepts a
            #    single positional arg (and calls provide_recommendation).
            try:
                real_candidate = self.optimizer.ask()
                candidate = real_candidate.spawn_child()
                candidate.value = {k: float(v) for k, v in params.items()}
            except Exception as exc:
                logger.debug(
                    "warm_start: could not build candidate for %s: %s",
                    params, exc,
                )
                skipped += 1
                continue

            # 2) Tell Nevergrad -- updates CMA mean / DE pop / PSO swarm
            try:
                self.optimizer.tell(candidate, loss)
            except Exception as exc:
                logger.debug(
                    "warm_start: nevergrad tell() rejected: %s", exc,
                )
                skipped += 1
                continue

            # 3) Local best-loss tracking
            if not is_crash and loss < self.best_loss:
                self.best_loss = loss
                self.best_params = dict(params)

            # 4) Append to results_history with source='warm_start'
            row = {
                'trial_index': self.trial_counter,
                'loss': loss,
                'source': 'warm_start',
                'is_crash': is_crash,
                'generation_node': 'warm_start',
            }
            for k, v in params.items():
                row[k] = v
            raw_metrics = t.get('raw_metrics') or {}
            for k, v in raw_metrics.items():
                if k not in row:
                    row[k] = v
            self.results_history.append(row)
            self.trial_counter += 1
            seeded += 1

        logger.info(
            "warm_start_from_history: seeded=%d skipped=%d (total %d) "
            "best_loss=%.4f",
            seeded, skipped, len(historical_trials),
            self.best_loss if self.best_loss != float('inf') else float('nan'),
        )
        if seeded > 0:
            print(
                f"\n>>> [Hybrid Optimizer] Warm-started from history: "
                f"{seeded} trials seeded, {skipped} skipped. "
                f"Initial best_loss={self.best_loss:.4f} <<<",
                flush=True,
            )

    # -------------------------------------------------- _record_warm_start_tell
    def _record_warm_start_tell(
        self,
        trial_index: int,
        parameters: Dict[str, Any],
        raw_loss: Optional[float],
        raw_metrics: Optional[Dict[str, float]],
        is_future_failure: bool,
    ) -> None:
        """
        Bookkeeping for ``tell()`` calls that arrive without a matching
        candidate in ``self.candidates``.  This is the defensive path
        used by historical / warm-start tells.

        It records the trial in ``results_history`` and updates
        ``best_loss`` / ``best_params`` if the new trial beats the
        current best.  It does NOT call ``self.optimizer.tell()``
        (no candidate to tell Nevergrad about) and does NOT touch
        ``no_improve_count`` (the trial came from a different run,
        not the active search).
        """
        loss = _WARM_START_CRASH_LOSS if is_future_failure else (
            float(raw_loss) if raw_loss is not None else float('inf')
        )
        if not is_future_failure and loss < self.best_loss:
            self.best_loss = loss
            if parameters:
                self.best_params = dict(parameters)
        row = {
            'trial_index': trial_index,
            'loss': loss,
            'source': 'warm_start',
            'is_crash': is_future_failure,
            'generation_node': 'warm_start',
        }
        if parameters:
            for k, v in parameters.items():
                row[k] = v
        if raw_metrics:
            for k, v in raw_metrics.items():
                if k not in row:
                    row[k] = v
        self.results_history.append(row)

    def _rotate_algorithm(self) -> str:
        """
        Pick the next algorithm in the ensemble pool.

        Smart scoring (Feature 5): when we have per-algorithm performance
        stats, score each candidate as
            score = best_loss_found + 10.0 * fail_count
        and pick the lowest-scoring algorithm that is NOT
        ``self._last_restart_algo``.  Algorithms that have produced the
        best losses and have not been failing get rotated to first;
        algorithms that exhausted their grace window get de-prioritised.
        """
        if not self.ensemble_enabled or len(self.algorithm_pool) <= 1:
            return self.initial_algorithm

        # Avoid the algorithm we used last time so we always get a
        # change of perspective (when there are >=2 in the pool).
        candidates = list(self.algorithm_pool)
        if self._last_restart_algo in candidates and len(candidates) > 1:
            candidates = [a for a in candidates
                          if a != self._last_restart_algo]
        if not candidates:
            candidates = list(self.algorithm_pool)

        def _score(algo: str) -> float:
            best = self._algo_best_loss.get(algo, float('inf'))
            fails = self._algo_fail_count.get(algo, 0)
            return best + 10.0 * fails

        chosen = min(candidates, key=_score)
        if chosen in self.algorithm_pool:
            self.ensemble_index = self.algorithm_pool.index(chosen)
        return chosen

    # ----------------------------------------------------- per-algo tracking
    def _record_trial(self, algo_name: str, loss: float,
                      was_improvement: bool) -> None:
        """
        Update per-algorithm statistics after each trial.
        """
        self._algo_trial_count[algo_name] = (
            self._algo_trial_count.get(algo_name, 0) + 1
        )
        prev_best = self._algo_best_loss.get(algo_name, float('inf'))
        if loss < prev_best:
            self._algo_best_loss[algo_name] = loss
            # Reset fail counter on any personal best.
            self._algo_fail_count[algo_name] = 0
        if was_improvement:
            # Global improvement also resets the fail counter.
            self._algo_fail_count[algo_name] = 0

    def _mark_algo_failed(self, algo_name: str) -> None:
        """
        Bump the fail counter for an algorithm that exhausted its grace
        window without improving the global best.
        """
        self._algo_fail_count[algo_name] = (
            self._algo_fail_count.get(algo_name, 0) + 1
        )

    def get_algorithm_stats(self) -> Dict[str, Dict[str, Any]]:
        """
        Snapshot of per-algorithm performance.  Used by ``save_results``
        to dump into the JSON output, and by the smoke test.
        """
        return {
            algo: {
                'best_loss': self._algo_best_loss.get(algo, float('inf')),
                'trial_count': self._algo_trial_count.get(algo, 0),
                'fail_count': self._algo_fail_count.get(algo, 0),
            }
            for algo in self.algorithm_pool
        }

    # --------------------------------------------------- LHS / jitter helpers
    def _snap(self, val: float, b_min: float, b_max: float,
              step: float, value_type: str) -> Any:
        """Snap a value to bounds, optional discrete step, and int/float type."""
        v = max(b_min, min(b_max, float(val)))
        if step and step > 0.0:
            n = round((v - b_min) / step)
            v = b_min + n * step
            v = max(b_min, min(b_max, v))
        if value_type == 'int':
            return int(round(v))
        return float(v)

    def _random_params(self, search_space: Dict[str, Any]) -> Dict[str, Any]:
        """Draw a single uniform-random sample from the search space."""
        out: Dict[str, Any] = {}
        for k, details in search_space.items():
            if details.get('type') == 'range':
                b_min, b_max = details['bounds']
                out[k] = self._snap(
                    _random.uniform(b_min, b_max), b_min, b_max,
                    float(details.get('step', 0.0) or 0.0),
                    details.get('value_type', 'float'))
            elif details.get('type') == 'fixed':
                out[k] = details['value']
        return out

    def _jittered_params(self, base: Dict[str, Any],
                         search_space: Dict[str, Any],
                         sigma_frac: float = 0.05) -> Dict[str, Any]:
        """
        Add Gaussian noise (sigma = ``sigma_frac`` of the parameter range)
        to ``base`` and snap to the search-space constraints.
        """
        out: Dict[str, Any] = {}
        for k, v in base.items():
            details = search_space.get(k, {})
            if details.get('type') == 'range':
                b_min, b_max = details['bounds']
                sigma = sigma_frac * (b_max - b_min)
                noisy = float(v) + _random.gauss(0.0, sigma) if sigma > 0 else float(v)
                out[k] = self._snap(
                    noisy, b_min, b_max,
                    float(details.get('step', 0.0) or 0.0),
                    details.get('value_type', 'float'))
            elif details.get('type') == 'fixed':
                out[k] = details['value']
            else:
                out[k] = v
        return out

    def _lhs_samples_local(self, base: Dict[str, Any],
                           search_space: Dict[str, Any],
                           n: int, width_frac: float) -> List[Dict[str, Any]]:
        """
        Latin Hypercube samples drawn from a box of relative width
        ``width_frac`` around ``base``.  Falls back to ``_random_params``
        if scipy is not available.
        """
        try:
            from scipy.stats import qmc
        except Exception as exc:
            logger.warning("scipy.stats.qmc not available, "
                           "falling back to random: %s", exc)
            return [self._random_params(search_space) for _ in range(n)]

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
        find a distant feasible basin.  Falls back to ``_random_params``
        if scipy is not available.
        """
        try:
            from scipy.stats import qmc
        except Exception as exc:
            logger.warning("scipy.stats.qmc not available, "
                           "falling back to random: %s", exc)
            return [self._random_params(search_space) for _ in range(n)]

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

    def should_restart(self) -> bool:
        """Returns True if optimizer has stagnated enough to justify a restart."""
        # If ensemble rotation is disabled (only 1 algorithm), NEVER restart so we don't lose its memory!
        if not self.ensemble_enabled or len(self.algorithm_pool) <= 1:
            return False
            
        if self.restart_count >= self.max_restarts:
            return False
            
        # Only restart if we haven't seen any improvement for 'stagnation_window' trials
        return self.no_improve_count >= self.stagnation_window

    def _perform_restart(self) -> None:
        """
        Re-seed the optimizer with the best known parameters and rotate
        the algorithm in the ensemble (Features 1, 2, 5).

        Injection layout
        ----------------
        * 1 best historical design     (the anchor; no jitter)
        * ``_n_jitter_samples`` jittered copies of best
                                     (Gaussian sigma = 5% of range)
        * ``_n_lhs_samples`` LHS points (LOCAL: ±15% box around best, OR
                                      GLOBAL: full parameter space - used
                                      every ``_global_lhs_every_n``-th
                                      restart)

        The grace-period window is reset here so the new algorithm
        gets a fair trial.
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

        # --- Snapshot pre-restart best so the grace check can detect
        #     "this restart did not help" ---
        self._best_loss_at_restart = self.best_loss
        self._post_restart_trials = 0

        # --- Build the new inner optimizer (uses remaining budget) ---
        self._build_optimizer(new_algo)

        # --- Build the injection queue ---
        search_space = getattr(self, 'config', {}).get('search_space', {})
        best = self.best_params or {}
        to_inject: List[Dict[str, Any]] = []

        # (1) Best historical design - exact, no jitter, the anchor.
        if best:
            to_inject.append(best.copy())
        else:
            # No best yet - fall back to a single random point.
            to_inject.append(self._random_params(search_space))

        # (2) Jittered copies of the best (Gaussian, sigma = 5% of range).
        for _ in range(self._n_jitter_samples):
            if not best:
                break
            to_inject.append(
                self._jittered_params(best, search_space, sigma_frac=0.05))

        # (3) LHS points - LOCAL box around best, or GLOBAL full space.
        if self._n_lhs_samples > 0:
            if use_global_lhs:
                to_inject.extend(
                    self._lhs_samples_global(search_space, self._n_lhs_samples)
                )
            elif best:
                to_inject.extend(
                    self._lhs_samples_local(
                        best, search_space, self._n_lhs_samples,
                        width_frac=0.15,
                    )
                )

        for params in to_inject:
            self.inject_parameters(params)

        # --- Reset stagnation counters so the new algorithm gets a
        #     fair window ---
        self.recent_losses.clear()
        self.no_improve_count = 0

    # ----------------------------------------------------------------- ask
    def ask(self, batch_size: int) -> Tuple[Dict[int, Dict[str, Any]], bool]:
        """
        Asks Nevergrad for the next batch of candidates.
        Forced initialization designs (from inject_parameters) are
        returned FIRST before any exploration designs.
        """
        trials_dict: Dict[int, Dict[str, Any]] = {}

        for _ in range(batch_size):
            if self.optimizer is None:
                break
            if self.optimizer.num_ask >= self.optimizer.budget:
                break

            if self.injected_params_queue:
                raw_params = self.injected_params_queue.pop(0)
                params: Dict[str, Any] = {}
                for k, v in raw_params.items():
                    if isinstance(v, (np.floating, np.integer)):
                        params[k] = float(v) if isinstance(v, np.floating) else int(v)
                    else:
                        params[k] = v
                # ``suggest(**params)`` is a HINT to the optimizer.  If it
                # works we use the resulting candidate; if it fails or
                # silently rounds, we still emit the raw injected params
                # so the caller sees exactly what was requested.
                try:
                    candidate = self.optimizer.suggest(**params)
                except Exception as exc:
                    logger.debug("Hybrid suggest failed for injected params: %s", exc)
                    candidate = None
                # Always return the raw injected params - the injection
                # is a contract, not a hint.
                if candidate is not None:
                    self.candidates[self.trial_counter] = candidate
                else:
                    # Fallback: ask() so the optimizer still receives
                    # the next trial, but report the injected params.
                    self.candidates[self.trial_counter] = self.optimizer.ask()
                trials_dict[self.trial_counter] = params
                self.trial_counter += 1
                continue

            try:
                candidate = self.optimizer.ask()
            except Exception as exc:
                logger.error("Hybrid ask() failed: %s", exc)
                break
            self.candidates[self.trial_counter] = candidate
            
            raw_params = candidate.value[1] if isinstance(candidate.value, tuple) else candidate.value
            rounded_params = {}
            for k, v in raw_params.items():
                if isinstance(v, (float, np.floating)):
                    details = self.config['search_space'].get(k, {}) if hasattr(self, 'config') else {}
                    if details.get('step', 0.0) <= 0.0:
                        decimals = details.get('decimals', 3)
                        rounded_params[k] = float(round(v, decimals))
                    else:
                        rounded_params[k] = float(v)
                else:
                    rounded_params[k] = v
            
            trials_dict[self.trial_counter] = rounded_params
            self.trial_counter += 1

        optimization_complete = (
            self.optimizer is not None
            and self.optimizer.num_ask >= self.optimizer.budget
        )
        return trials_dict, optimization_complete

    # ----------------------------------------------------------------- tell
    def tell(self, trial_index: int, parameters: Dict[str, Any],
             raw_loss: float = None,
             raw_metrics: Dict[str, float] = None,
             is_future_failure: bool = False) -> None:
        candidate = self.candidates.pop(trial_index, None)
        if candidate is None:
            # Historical / warm-start path: this tell() arrived without
            # a matching candidate in self.candidates.  Record the trial
            # in results_history via the dedicated helper, but do NOT
            # call self.optimizer.tell() (no candidate to tell Nevergrad
            # about -- those went through warm_start_from_history instead
            # which uses self.optimizer.suggest + self.optimizer.tell
            # directly to seed the internal state).
            self._record_warm_start_tell(
                trial_index, parameters, raw_loss, raw_metrics, is_future_failure,
            )
            return

        loss = float('inf') if is_future_failure else float(raw_loss)
        try:
            self.optimizer.tell(candidate, loss)
        except Exception as exc:
            logger.debug("Hybrid tell() rejected candidate: %s", exc)

        was_improvement = False
        if loss < self.best_loss:
            self.best_loss = loss
            if parameters:
                self.best_params = parameters.copy()
            self.no_improve_count = 0
            was_improvement = True
        else:
            self.no_improve_count += 1
        self.recent_losses.append(loss)

        # --- Per-algorithm performance tracking (Feature 5) ---
        self._record_trial(self.active_algorithm, loss, was_improvement)

        # --- Post-restart grace check (Feature 1: rotate, not stop) ---
        # If the new algorithm has had ``_post_restart_grace`` trials
        # without beating the pre-restart best, ROTATE to the next
        # algorithm (not stop).  The only stop condition is the user
        # budget being exhausted.
        if self._post_restart_trials >= self._post_restart_grace:
            if self.best_loss < self._best_loss_at_restart - 1e-9:
                # The new algorithm DID improve - the restart was
                # useful.  Reset the grace window.
                self._post_restart_trials = 0
                self._best_loss_at_restart = self.best_loss
            else:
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

        # Adaptive restart (stagnation-driven)
        if self.should_restart():
            self._perform_restart()

        # History
        self.history_records.append({'loss': loss, 'params': parameters.copy() if parameters else {}})
        row = {'trial_index': trial_index, 'loss': loss, 'source': 'hybrid'}
        if parameters:
            row.update(parameters)
        if raw_metrics:
            row.update(raw_metrics)
        row['generation_node'] = self.active_algorithm
        row['is_crash'] = is_future_failure
        self.results_history.append(row)

    # ------------------------------------------------------------- results
    def get_results(self) -> pd.DataFrame:
        return pd.DataFrame(self.results_history)

    def get_best_parameters(self) -> Tuple[Dict[str, Any], Any]:
        if self.best_params is None:
            return {}, ({}, None)
        return self.best_params, ({"loss": self.best_loss}, None)

    def save_results(self, path: str) -> None:
        try:
            with open(path, 'w') as f:
                json.dump({
                    "best_loss": self.best_loss,
                    "best_parameters": self.best_params,
                    "history": self.results_history,
                    "algorithm": self.active_algorithm,
                    "algorithm_pool": self.algorithm_pool,
                    "algorithm_stats": self.get_algorithm_stats(),
                    "restart_count": self.restart_count,
                    "grace_window": self._post_restart_grace,
                    "global_lhs_every_n": self._global_lhs_every_n,
                }, f, indent=4)
        except Exception as exc:
            logger.error("Failed to save hybrid results: %s", exc)
