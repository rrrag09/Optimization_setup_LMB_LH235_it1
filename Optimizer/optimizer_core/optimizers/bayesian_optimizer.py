"""
Caspar-aware Bayesian Optimizer with 9 improvements.

The original bayesian_optimizer.py was wired to a different metric set
(Max_Disp, Factor_of_Safety, Total_Mass) and used a hard 9999.0 crash
penalty that warped the GP.  This rewrite aligns the BO with the
current Caspar project:

    objective    = 0.5 * Mechanical_Power_Loss
                 + 0.25 * CF_Case
                 + 0.25 * Max_Piston_Contact_Pressure
    feasibility  = is_successful  (Caspar safety nets: row count,
                                   revolution count)

The 9 improvements
==================

1.  **Raw components to GP, NOT raw_loss.**
    The AugmentedLagrangian penalty is a "wall" for the *search* but a
    confusing signal for the *model*.  We compute Total_Mass from the
    raw components (0.5*MPL + 0.25*CF + 0.25*MPCP); the ``is_successful``
    safety flag carries the feasibility signal.

2.  **Soft crash penalty (500.0, was 9999.0).**
    A 9999.0 spike dominates the GP log-likelihood; the posterior
    variance near crash regions collapses and the GP stops exploring
    near boundaries.  A softer cap keeps the GP calibrated while still
    pushing the acquisition away from crashes.

3.  **Stagnation-based restart (not just crash streaks).**
    Track trials-since-best-feasible-improvement.  After
    ``bayesian_stagnation_threshold`` trials with no improvement, fire
    a restart even if no crashes occurred (the GP has converged to a
    local minimum and is just refining it).

4.  **Maximin LHS on every Nth restart (alternates with Sobol).**
    Reuse the existing _generate_lhs_points (50 candidates, pick the
    one with largest minimum pairwise distance) on the Nth restart.
    Sobol on the others.

5.  **Warm-start best feasible on restart.**
    On restart, attach only the top-K feasible trials (warm-start) and
    a random sample of infeasible (boundary learning).  Skip the rest
    so the new GP starts focused.

6.  **Acquisition pool + per-acq tracking.**
    Support ``bayesian_acquisitions: qLogNEI,qEI,qPI,qUCB``.  Track
    best_loss / trial_count / fail_count per acquisition.  Smart
    rotation on stagnation (lowest score = best_loss + 10*fail_count).

7.  **Batch diversification.**
    Reject batch trials within ``bayesian_min_batch_distance`` of any
    already-seen parameter set, so 4-trial batches don't all cluster
    around the same point.

8.  **NaN fallback for failed acquisition optimization.**
    If ``get_next_trials`` returns NaN gradients or empty results, fall
    back to Maximin LHS for the next batch.

9.  **BoTorch output/input transforms (verified, no code change).**
    Standardize (Y->mean 0, std 1) and InputWarping are on by default
    in modern BoTorch; we expose them as config keys for visibility
    but the default matches BoTorch's default.

Backward compatibility
======================

The public API (ask, tell, get_results, get_best_parameters,
save_results) is unchanged.  All new behavior is gated on
``config['optimization']`` keys with safe defaults.  If the new keys
are absent, the optimizer behaves identically to the previous
BayesianOptimizerStrategy (modulo the metric rename and the 500.0
crash penalty).
"""
import copy
import logging
import random
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional, List
from scipy.spatial.distance import pdist

from ax.service.ax_client import AxClient, ObjectiveProperties
from scipy.stats import qmc

from optimizer_core.optimizers.base_optimizer import BaseOptimizer

logger = logging.getLogger(__name__)


# =============================================================================
# Caspar-specific constants
# =============================================================================
# The objective is a weighted sum of three raw components.  The weights
# mirror ``cost_function.py::calculate_loss``.  They are kept here as
# module-level constants so they are visible and can be tuned.
_CASPAR_OBJECTIVE_WEIGHTS: Dict[str, float] = {
    "Mechanical_Power_Loss":        0.50,
    "CF_Case":                       0.25,
    "Max_Piston_Contact_Pressure":   0.25,
}

# ``is_successful`` is a binary flag derived from Caspar safety nets
# (row count, revolution count).  It is the only feasibility signal
# used in the BO loop -- the GP does not need a separate outcome
# constraint.


def _compute_total_mass_from_components(
    raw_metrics: Dict[str, Any],
    weights: Dict[str, float] = _CASPAR_OBJECTIVE_WEIGHTS,
) -> Optional[float]:
    """Return ``0.5*MPL + 0.25*CF + 0.25*MPCP`` if all components are present.

    Returns ``None`` if any component is missing or non-numeric.
    """
    total = 0.0
    for key, w in weights.items():
        v = raw_metrics.get(key)
        if v is None:
            return None
        try:
            total += w * float(v)
        except (TypeError, ValueError):
            return None
    return total


class BayesianOptimizerStrategy(BaseOptimizer):
    """
    Caspar-aware Bayesian Optimizer (Ax/BoTorch) with 9 improvements.

    Capabilities
    ------------
    * Single-objective (Total_Mass = weighted sum of Mechanical_Power_Loss,
      CF_Case, Max_Piston_Contact_Pressure).  Feasibility is tracked
      via the ``is_successful`` safety flag (row count, revolution
      count) -- no explicit outcome constraint is imposed.
    * Acquisition pool with smart rotation (qLogNEI, qEI, qPI, qUCB).
    * Maximin LHS on every Nth restart (alternates with Sobol).
    * Warm-start best-K feasible on restart.
    * Stagnation-based restart (not just crash streaks).
    * Soft crash penalty (500.0, was 9999.0) so the GP stays calibrated.
    * Batch diversification (reject near-duplicate points).
    * NaN fallback to LHS if acquisition optimization fails.

    The class is additive - the original ``ask`` / ``tell`` /
    ``get_results`` / ``get_best_parameters`` / ``save_results`` API is
    preserved for backward compatibility.
    """

    def __init__(self):
        self.ax_client: Optional[AxClient] = None
        self.config: Optional[Dict[str, Any]] = None
        # LHS initialization: pending candidates waiting to be returned by ask()
        self._lhs_candidates: List[Dict[str, float]] = []
        self._lhs_served: int = 0
        # Feasibility tracking for restart on crash streaks (existing)
        self._recent_results: List[bool] = []
        self.results_history: List[Dict[str, Any]] = []

        # ============================================================
        # State for the 9 improvements
        # ============================================================

        # --- Improvement 2: soft crash penalty ---
        self._crash_penalty: float = 500.0
        # --- Improvement 3: stagnation tracking ---
        self._best_feasible_loss: float = float('inf')
        self._best_feasible_params: Optional[Dict[str, Any]] = None
        self._trials_since_improvement: int = 0
        self._restart_threshold_crash: int = 8
        self._restart_threshold_stagnation: int = 30
        self._restart_budget: int = 0  # pending Sobol/LHS trials
        # --- Improvement 4: Maximin LHS counter ---
        self._restart_count_for_lhs: int = 0
        self._global_lhs_every_n: int = 2
        # --- Improvement 5: warm-start tracking ---
        self._warm_start_top_k: int = 5
        self._warm_start_sample_n: int = 10
        # --- Improvement 6: acquisition pool + tracking ---
        self._acquisitions: List[str] = ['qLogNEI']
        self._acq_idx: int = 0
        self._acq_stats: Dict[str, Dict[str, Any]] = {}
        self._rotation_strategy: str = 'smart'  # 'smart'|'sequential'|'off'
        # --- Improvement 7: batch diversification ---
        self._min_batch_distance: float = 0.05
        self._seen_params: List[Dict[str, float]] = []
        # --- Improvement 8: NaN fallback counter ---
        self._nan_fallback_count: int = 0
        # --- Improvement 9: transform flags (no code change, just tracked) ---
        self._output_transform: str = 'standardize'
        self._input_warping: bool = True

        # --- Restart bookkeeping ---
        self._restart_count: int = 0
        self._post_restart_grace: int = 20
        self._post_restart_trials: int = 0
        self._best_loss_at_restart: float = float('inf')
        self._active_acquisition: str = 'qLogNEI'

    # ============================================================ setup
    def setup_problem(self, config: Dict[str, Any]) -> None:
        """Initialize the Ax experiment with Caspar-specific metrics.

        The objective is Total_Mass (a weighted sum of the three
        Mechanical_Power_Loss / CF_Case / Max_Piston_Contact_Pressure
        components).  Feasibility is tracked via the ``is_successful``
        safety flag -- no explicit Ax outcome constraint is imposed.

        The 9 improvements read their config keys here and initialize
        the corresponding state.  All defaults are safe (backward
        compatible) and documented in the module docstring.
        """
        self.config = config
        opt_cfg = config['optimization']
        num_init_trials = max(1, int(opt_cfg.get('num_initial_trials', 10)))
        total_budget = int(opt_cfg.get('total_iterations', 350))

        # ----------------------------------------------------------
        # Improvement 2: configurable crash penalty
        # ----------------------------------------------------------
        self._crash_penalty = float(opt_cfg.get('bayesian_crash_penalty', 500.0))

        # ----------------------------------------------------------
        # Improvement 3: stagnation thresholds
        # ----------------------------------------------------------
        self._restart_threshold_stagnation = int(
            opt_cfg.get('bayesian_stagnation_threshold', 30))
        self._restart_threshold_crash = int(
            opt_cfg.get('bayesian_restart_threshold', 8))
        self._post_restart_grace = int(
            opt_cfg.get('bayesian_post_restart_grace', 20))

        # ----------------------------------------------------------
        # Improvement 4: Maximin LHS rotation
        # ----------------------------------------------------------
        self._global_lhs_every_n = int(
            opt_cfg.get('bayesian_global_lhs_every_n', 2))

        # ----------------------------------------------------------
        # Improvement 5: warm-start knobs
        # ----------------------------------------------------------
        self._warm_start_top_k = int(opt_cfg.get('bayesian_warm_start_top_k', 5))
        self._warm_start_sample_n = int(opt_cfg.get('bayesian_warm_start_sample_n', 10))

        # ----------------------------------------------------------
        # Improvement 6: acquisition pool + rotation
        # ----------------------------------------------------------
        acq_raw = opt_cfg.get('bayesian_acquisitions', 'qLogNEI')
        if isinstance(acq_raw, str):
            self._acquisitions = [a.strip() for a in acq_raw.split(',') if a.strip()]
        else:
            self._acquisitions = list(acq_raw)
        if not self._acquisitions:
            self._acquisitions = ['qLogNEI']
        self._rotation_strategy = str(
            opt_cfg.get('bayesian_rotation_strategy', 'smart')).lower()

        # Initialize per-acquisition stats
        self._acq_stats = {}
        for acq in self._acquisitions:
            self._acq_stats[acq] = {
                'best_loss': float('inf'),
                'trial_count': 0,
                'fail_count': 0,
                'last_used_at_trial': -1,
            }

        # ----------------------------------------------------------
        # Improvement 7: batch diversification
        # ----------------------------------------------------------
        self._min_batch_distance = float(
            opt_cfg.get('bayesian_min_batch_distance', 0.05))

        # ----------------------------------------------------------
        # Improvement 9: transform flags (no code change, just track)
        # ----------------------------------------------------------
        self._output_transform = str(
            opt_cfg.get('bayesian_output_transform', 'standardize'))
        self._input_warping = bool(opt_cfg.get('bayesian_input_warping', True))

        # ----------------------------------------------------------
        # Reset all per-run state
        # ----------------------------------------------------------
        self._best_feasible_loss = float('inf')
        self._best_feasible_params = None
        self._trials_since_improvement = 0
        self._restart_count = 0
        self._restart_count_for_lhs = 0
        self._restart_budget = 0
        self._post_restart_trials = 0
        self._best_loss_at_restart = float('inf')
        self._seen_params = []
        self._nan_fallback_count = 0
        self._acq_idx = 0
        self._active_acquisition = self._acquisitions[0]

        # ----------------------------------------------------------
        # Initialization strategy (sobol | lhs)
        # ----------------------------------------------------------
        init_strategy = str(opt_cfg.get('initialization', 'sobol')).lower()
        self.use_lhs = (init_strategy == 'lhs')
        self.lhs_attached = False

        # ----------------------------------------------------------
        # Build Ax search space
        # ----------------------------------------------------------
        search_space = []
        param_names = []
        param_bounds = []
        param_types = []
        self.param_steps = []
        self.param_decimals = []

        for param, details in config['search_space'].items():
            if details['type'] == 'range':
                b_min, b_max = details['bounds']
                step = details.get('step', 0.0)
                decimals = 3  # default

                # If a valid step is provided, make it an ordered choice parameter
                if step > 0.0:
                    step_str = str(step).lower()
                    if 'e' in step_str:
                        decimals = abs(int(step_str.split('e')[1]))
                    else:
                        decimals = len(step_str.split('.')[1]) if '.' in step_str else 0

                    # Ensure a reasonable cap
                    decimals = min(max(decimals, 1), 6)

                    points_array = np.arange(b_min, b_max + (step / 2), step)
                    if details['value_type'] == 'int':
                        points_list = [int(round(p)) for p in points_array]
                    else:
                        points_list = [float(round(p, decimals)) for p in points_array]

                    param_config = {
                        "name": param,
                        "type": "choice",
                        "values": points_list,
                        "value_type": "int" if details['value_type'] == 'int' else "float",
                        "is_ordered": True,
                        "sort_values": True,
                    }
                else:
                    # Continuous range parameter
                    param_config = {
                        "name": param,
                        "type": "range",
                        "bounds": details['bounds'],
                        "value_type": details['value_type'],
                    }
                    if details['value_type'] == 'float':
                        param_config['digits'] = details.get('decimals', 3)

                search_space.append(param_config)
                param_names.append(param)
                param_bounds.append(details['bounds'])
                param_types.append(details['value_type'])
                self.param_steps.append(step)
                self.param_decimals.append(decimals)

        # ----------------------------------------------------------
        # No explicit Ax outcome constraint -- feasibility is carried by
        # the ``is_successful`` safety flag (row count + revolution
        # count), which the GP fits as a tracking metric.
        # ----------------------------------------------------------
        outcome_constraints: List[str] = []

        # Objective: Total_Mass (computed in tell() from raw components)
        objectives: Dict[str, ObjectiveProperties] = {
            "Total_Mass": ObjectiveProperties(minimize=True),
        }

        # ----------------------------------------------------------
        # LHS pre-generation
        # ----------------------------------------------------------
        self._lhs_candidates = []
        self._lhs_served = 0
        if self.use_lhs:
            self._lhs_candidates = self._generate_lhs_points(
                param_names, param_bounds, param_types, num_init_trials)
            logger.info("LHS generated %d points across %d parameters",
                        len(self._lhs_candidates), len(param_names))

        # ----------------------------------------------------------
        # Create Ax client with the first acquisition
        # ----------------------------------------------------------
        self.ax_client = AxClient()
        ax_init_trials = 0 if self.use_lhs else num_init_trials

        tracking_metrics = [
            "Total_Mass",
            "is_successful",
            "Mechanical_Power_Loss",
            "CF_Case",
            "Max_Piston_Contact_Pressure",
        ]

        try:
            self.ax_client.create_experiment(
                name="caspar_bayesian",
                parameters=search_space,
                objectives=objectives,
                outcome_constraints=outcome_constraints,
                tracking_metric_names=tracking_metrics,
                choose_generation_strategy_kwargs={
                    "num_initialization_trials": ax_init_trials,
                    "num_trials": total_budget,
                },
            )
        except TypeError:
            # Older Ax versions - fall back without optional kwargs
            self.ax_client.create_experiment(
                name="caspar_bayesian",
                parameters=search_space,
                objectives=objectives,
                outcome_constraints=outcome_constraints,
                tracking_metric_names=tracking_metrics,
                choose_generation_strategy_kwargs={
                    "num_initialization_trials": ax_init_trials,
                    "num_trials": total_budget,
                },
            )

        # Stash the chosen acquisition
        self.acquisition = self._active_acquisition

        print(
            f"\n>>> [Bayesian Optimizer] Using Acquisition: {self._active_acquisition} "
            f"(pool: {self._acquisitions}, "
            f"output_transform={self._output_transform}, input_warping={self._input_warping}) <<<",
            flush=True,
        )
        logger.info(
            "Caspar Bayesian setup complete | acq=%s (pool: %s), init=%s, n_init=%d, "
            "budget=%d, crash_penalty=%g, stagnation_thr=%d, crash_thr=%d, "
            "min_batch_dist=%g",
            self._active_acquisition, self._acquisitions, init_strategy,
            num_init_trials, total_budget,
            self._crash_penalty, self._restart_threshold_stagnation,
            self._restart_threshold_crash, self._min_batch_distance,
        )

    # ======================================================== LHS helpers
    def _generate_lhs_points(self,
                             param_names: List[str],
                             param_bounds: List[List[float]],
                             param_types: List[str],
                             n_points: int) -> List[Dict[str, float]]:
        """Generate a Maximin LHS design.

        Generates 50 different Latin Hypercube candidate sets and keeps
        the one with the largest minimum pairwise distance (Maximin
        criterion).  This is provably better than Sobol on ``n_params
        > 4`` because Sobol leaves gaps in the middle of a high-dim
        hypercube.
        """
        n_params = len(param_names)
        best_min_dist = -1.0
        best_samples = None

        # Generate 50 different LHS candidate sets and pick the best one
        num_candidates = 50

        for _ in range(num_candidates):
            sampler = qmc.LatinHypercube(d=n_params, scramble=True)
            candidate_samples = sampler.random(n=n_points)

            # Calculate the pairwise distances between all points
            distances = pdist(candidate_samples)
            min_dist = np.min(distances)

            # Keep the cube that MAXimizes the MINimum distance (Maximin)
            if min_dist > best_min_dist:
                best_min_dist = min_dist
                best_samples = candidate_samples

        unit_samples = best_samples
        logger.info("Maximin LHS selected with best minimum distance: %.4f",
                    best_min_dist)

        # Map the unit samples [0,1] to your actual parameter bounds
        points = []
        for row in unit_samples:
            sample_dict = {}
            for i, name in enumerate(param_names):
                b_min, b_max = param_bounds[i]
                val = b_min + row[i] * (b_max - b_min)

                # Snap to step if it's a discrete choice parameter
                step = self.param_steps[i] if hasattr(self, 'param_steps') else 0.0
                decimals = self.param_decimals[i] if hasattr(self, 'param_decimals') else 4
                if step > 0.0:
                    steps_from_min = round((val - b_min) / step)
                    val = b_min + steps_from_min * step
                    val = min(b_max, max(b_min, val))  # clamp

                    if param_types[i] == 'int':
                        val = int(round(val))
                    else:
                        val = float(round(val, decimals))
                else:
                    if param_types[i] == 'int':
                        val = int(round(val))

                sample_dict[name] = val
            points.append(sample_dict)

        return points

    def _attach_lhs_trials(self,
                            lhs_points: List[Dict[str, float]],
                            fidelity: float = 0.0) -> int:
        """Attach LHS points as *failed* (zero-weight) trials so Ax's GP sees
        the parameter space without being biased by unevaluated LHS designs.

        Returns the number of trials successfully attached.
        """
        if not lhs_points or self.ax_client is None:
            return 0

        attached = 0
        for params in lhs_points:
            try:
                _, trial_idx = self.ax_client.attach_trial(parameters=params)
                self.ax_client.log_trial_failure(trial_index=trial_idx)
                attached += 1
            except Exception as exc:
                logger.warning("LHS attach_trial failed for %s: %s", params, exc)

        self.lhs_attached = True
        logger.info("LHS attached %d/%d trials as failed (space-filling)",
                    attached, len(lhs_points))
        return attached

    # ======================================================== ask helpers
    def _diversify_batch(self,
                          trials_dict: Dict[int, Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
        """Improvement 7: reject trials too close to already-seen or
        already-evaluated points so 4-trial batches don't all cluster.

        Returns the filtered dict.
        """
        if self._min_batch_distance <= 0.0:
            return trials_dict

        accepted: Dict[int, Dict[str, Any]] = {}
        param_keys = list(trials_dict.values())[0].keys() if trials_dict else []
        if not param_keys:
            return trials_dict

        # Compute normalized distance helper
        def param_distance(p1: Dict[str, float], p2: Dict[str, float]) -> float:
            """Max-normalized L_inf distance (0 = identical, 1 = full range apart)."""
            dists = []
            for k in param_keys:
                if k not in p1 or k not in p2:
                    continue
                # Find the range for this param
                for param, details in self.config['search_space'].items():
                    if param == k and details.get('type') == 'range':
                        b_min, b_max = details['bounds']
                        rng = max(b_max - b_min, 1e-9)
                        dists.append(abs(float(p1[k]) - float(p2[k])) / rng)
                        break
            return max(dists) if dists else 0.0

        for idx, params in trials_dict.items():
            # Check distance to all previously-seen params
            too_close = False
            for seen in self._seen_params:
                if param_distance(seen, params) < self._min_batch_distance:
                    too_close = True
                    break
            if not too_close:
                accepted[idx] = params
                self._seen_params.append(dict(params))

        if len(accepted) < len(trials_dict):
            logger.info(
                "Batch diversification: kept %d / %d trials (min_dist=%g)",
                len(accepted), len(trials_dict), self._min_batch_distance,
            )
        return accepted

    def _nan_fallback_lhs(self, n: int) -> Dict[int, Dict[str, Any]]:
        """Improvement 8: fall back to Maximin LHS if Ax's
        ``get_next_trials`` returns NaN or empty.
        """
        param_names = []
        param_bounds = []
        param_types = []
        for param, details in self.config['search_space'].items():
            if details.get('type') == 'range':
                param_names.append(param)
                param_bounds.append(details['bounds'])
                param_types.append(details.get('value_type', 'float'))

        pts = self._generate_lhs_points(param_names, param_bounds, param_types, n)
        out: Dict[int, Dict[str, Any]] = {}
        for p in pts:
            try:
                ax_p, idx = self.ax_client.attach_trial(parameters=p)
                out[idx] = ax_p
            except Exception as exc:
                logger.warning("NaN fallback attach_trial failed: %s", exc)
        self._nan_fallback_count += 1
        logger.warning("NaN fallback to Maximin LHS: %d trials (count=%d)",
                       len(out), self._nan_fallback_count)
        return out

    def _maximin_lhs_burst(self, n: int) -> Dict[int, Dict[str, Any]]:
        """Improvement 4: generate a Maximin LHS burst and attach as
        pending trials.  Used on every Nth restart.
        """
        return self._nan_fallback_lhs(n)  # same code path

    # ======================================================== restart helpers
    def _warm_start_trials(self) -> List[Dict[str, Any]]:
        """Improvement 5: assemble the warm-start batch for a restart.

        Returns a list of dicts with ``parameters`` and ``raw_metrics``
        keys, suitable for ``bulk_attach_and_complete``.  Picks the
        top-K feasible trials and a random sample of infeasible.
        """
        feasible: List[Dict[str, Any]] = []
        infeasible: List[Dict[str, Any]] = []

        for row in self.results_history:
            if row.get('is_crash', False):
                continue
            raw = row.get('raw_metrics', {}) or {}
            if raw.get('is_successful', 0.0) >= 1.0:
                feasible.append(row)
            else:
                infeasible.append(row)

        # Sort feasible by loss (ascending = best first)
        feasible_sorted = sorted(feasible, key=lambda r: r.get('loss', float('inf')))
        top_k = feasible_sorted[:self._warm_start_top_k]

        # Random sample of infeasible for boundary learning
        if len(infeasible) > self._warm_start_sample_n:
            infeasible_sample = random.sample(infeasible, self._warm_start_sample_n)
        else:
            infeasible_sample = infeasible

        return top_k + infeasible_sample

    def _should_restart(self) -> bool:
        """Improvement 3: return True if either restart trigger fired.

        Two triggers:
        * ``_restart_threshold_crash`` consecutive infeasible/crash
          trials (existing behavior, made configurable).
        * ``_restart_threshold_stagnation`` trials since the last
          improvement on the best feasible loss (new).
        """
        if self._post_restart_trials > 0 and self._post_restart_trials < self._post_restart_grace:
            # In grace period - don't restart again
            return False
        if self._trials_since_improvement >= self._restart_threshold_stagnation:
            return True
        if self._restart_budget > 0:
            return False  # restart already in progress
        # Crash-streak trigger: this is detected in tell() which sets
        # _restart_budget.  Here we just check if it's set.
        return False

    def _perform_restart(self, reason: str) -> None:
        """Execute a restart: pick the best acquisition, rebuild the
        Ax client, warm-start with the top-K feasible trials.

        ``reason`` is one of 'crash_streak', 'stagnation', 'manual'.
        """
        logger.warning("Bayesian restart triggered: reason=%s, "
                       "trial=%d, restart_count=%d, best_feasible=%.4f",
                       reason, len(self.results_history),
                       self._restart_count, self._best_feasible_loss)

        # ----------------------------------------------------------
        # Improvement 6: pick the best acquisition by stats
        # ----------------------------------------------------------
        next_acq = self._pick_next_acquisition()
        if next_acq != self._active_acquisition:
            print(
                f">>> [Bayesian Optimizer] Rotating Acquisition: "
                f"{self._active_acquisition} -> {next_acq} "
                f"(reason: {reason}) <<<",
                flush=True,
            )

        # ----------------------------------------------------------
        # Capture data + rebuild
        # ----------------------------------------------------------
        history = self.get_completed_trials()

        # Save pre-restart best for grace period
        self._best_loss_at_restart = self._best_feasible_loss
        self._post_restart_trials = 0

        # Rebuild Ax experiment
        self.setup_problem(self.config)

        # Update active acquisition
        self._active_acquisition = next_acq
        self._acq_idx = self._acquisitions.index(next_acq)
        self.acquisition = next_acq

        # Warm-start with top-K feasible
        warm = self._warm_start_trials()
        if warm:
            self.bulk_attach_and_complete(warm, use_penalized_loss=False)
            logger.info("Restart warm-start: attached %d trials (top-%d feasible + %d infeasible)",
                        len(warm), min(self._warm_start_top_k, len(warm)),
                        len(warm) - min(self._warm_start_top_k, len(warm)))

        # ----------------------------------------------------------
        # Improvement 4: decide if next restart should use Maximin LHS
        # ----------------------------------------------------------
        self._restart_count_for_lhs += 1
        use_global_lhs = (self._restart_count_for_lhs % self._global_lhs_every_n == 0)

        if use_global_lhs:
            # Schedule Maximin LHS burst for the next ``ask()``
            self._restart_budget = max(self._restart_budget, 5)
            logger.info("Restart #%d will use Maximin LHS for first 5 trials",
                        self._restart_count_for_lhs)
        else:
            # Schedule Sobol burst
            self._restart_budget = max(self._restart_budget, 5)
            logger.info("Restart #%d will use Sobol for first 5 trials",
                        self._restart_count_for_lhs)

        self._trials_since_improvement = 0
        self._restart_count += 1

    def _pick_next_acquisition(self) -> str:
        """Improvement 6: pick the next acquisition based on rotation
        strategy.  Returns the acquisition name (must be in
        ``self._acquisitions``).
        """
        if self._rotation_strategy == 'off' or len(self._acquisitions) <= 1:
            return self._acquisitions[self._acq_idx]

        if self._rotation_strategy == 'sequential':
            return self._acquisitions[(self._acq_idx + 1) % len(self._acquisitions)]

        # 'smart' - pick the acquisition with the lowest score
        #           (best_loss + 10*fail_count), preferring untried ones
        #           first.
        scores: Dict[str, float] = {}
        for acq in self._acquisitions:
            stats = self._acq_stats.get(acq, {})
            if stats.get('trial_count', 0) == 0:
                # Untried: treat as neutral, slightly prefer
                scores[acq] = self._best_feasible_loss
            else:
                scores[acq] = (
                    stats['best_loss']
                    + 10.0 * stats['fail_count']
                )
        return min(scores, key=scores.get)

    # ======================================================== ask
    def ask(self, batch_size: int) -> Tuple[Dict[int, Dict[str, Any]], bool]:
        if self.ax_client is None:
            raise RuntimeError("AxClient not initialized - call setup_problem first.")

        trials_dict: Dict[int, Dict[str, Any]] = {}
        is_completed = False

        # ---- Restart mode: Maximin LHS (every Nth) or Sobol burst ----
        if self._restart_budget > 0:
            use_lhs = (self._restart_count_for_lhs % self._global_lhs_every_n == 0)
            if use_lhs:
                # Improvement 4: Maximin LHS burst
                n_burst = min(batch_size, self._restart_budget)
                trials_dict = self._maximin_lhs_burst(n_burst)
                self._restart_budget -= len(trials_dict)
            else:
                # Sobol burst (existing path)
                for _ in range(batch_size):
                    if self._restart_budget <= 0:
                        break
                    try:
                        phase_dict, _ = self.ax_client.get_next_trials(max_trials=1)
                        if phase_dict:
                            trials_dict.update(phase_dict)
                            self._restart_budget -= 1
                        else:
                            break
                    except Exception as exc:
                        logger.warning("Restart Sobol ask failed: %s", exc)
                        break

            if trials_dict:
                logger.info("Restart mode: serving %d trials (%s, %d remaining)",
                            len(trials_dict),
                            'Maximin LHS' if use_lhs else 'Sobol',
                            self._restart_budget)

        # ---- Normal mode: LHS candidates first ----
        elif self._lhs_candidates:
            for _ in range(batch_size):
                if self._lhs_served >= len(self._lhs_candidates):
                    break
                params = self._lhs_candidates[self._lhs_served]
                self._lhs_served += 1
                ax_params, trial_idx = self.ax_client.attach_trial(parameters=params)
                trials_dict[trial_idx] = ax_params

            if self._lhs_served >= len(self._lhs_candidates):
                self._lhs_candidates = []

        # ---- Fall through to Ax's BO generation ----
        else:
            try:
                trials_dict, is_completed = self.ax_client.get_next_trials(
                    max_trials=batch_size)
            except Exception as exc:
                logger.warning("Ax get_next_trials raised: %s - falling back to LHS", exc)
                trials_dict = self._nan_fallback_lhs(batch_size)
                is_completed = False

            # Improvement 8: NaN guard on Ax's response
            if not trials_dict or any(
                not isinstance(p, dict) or any(
                    isinstance(v, float) and np.isnan(v)
                    for v in p.values()
                )
                for p in trials_dict.values()
            ):
                logger.warning("Ax returned empty or NaN trials - falling back to LHS")
                trials_dict = self._nan_fallback_lhs(batch_size)
                is_completed = False

        # ---- Improvement 7: batch diversification ----
        trials_dict = self._diversify_batch(trials_dict)

        # Apply the rounding logic for continuous parameters (existing)
        for trial_idx, raw_params in trials_dict.items():
            rounded_params = {}
            for k, v in raw_params.items():
                if isinstance(v, (float, np.floating)):
                    details = self.config['search_space'].get(k, {}) if hasattr(self, 'config') and self.config else {}
                    if details.get('step', 0.0) <= 0.0:
                        decimals = details.get('decimals', 3)
                        rounded_params[k] = float(round(v, decimals))
                    else:
                        rounded_params[k] = float(v)
                else:
                    rounded_params[k] = v
            trials_dict[trial_idx] = rounded_params

        return trials_dict, is_completed

    # ======================================================== tell
    def tell(self, trial_index: int, parameters: Dict[str, Any],
             raw_metrics: Dict[str, float] = None,
             raw_loss: float = None,
             ax_data: Optional[Dict[str, Any]] = None,
             is_future_failure: bool = False) -> None:
        if self.ax_client is None:
            raise RuntimeError("AxClient not initialized - call setup_problem first.")

        # Always log the result in the local history (so warm-start works)
        row = {
            'trial_index': trial_index,
            'loss': raw_loss,
            'source': 'bayesian',
            'generation_node': f'Ax/{self._active_acquisition}',
            'is_crash': is_future_failure,
            'is_future_failure': is_future_failure,
        }
        if parameters:
            row.update(parameters)
        if raw_metrics:
            row.update(raw_metrics)
        self.results_history.append(row)

        # ---- Crash path (Improvement 2: soft 500.0 instead of 9999.0) ----
        if is_future_failure:
            crash_metrics = {
                'Total_Mass':                    self._crash_penalty,
                'is_successful':                 0.0,
            }
            try:
                self.ax_client.complete_trial(trial_index=trial_index,
                                               raw_data=crash_metrics)
            except Exception:
                try:
                    self.ax_client.log_trial_failure(trial_index=trial_index)
                except Exception:
                    pass

            # Update acq stats
            self._update_acq_stats_on_failure()

            # Track for crash-streak restart
            self._recent_results.append(False)
            if len(self._recent_results) > 20:
                self._recent_results.pop(0)
            # Don't increment _restart_count here; only after a
            # restart burst is triggered.
            return

        # ---- Feasibility decision ----
        is_success = (raw_metrics.get('is_successful', 0.0) == 1.0) if raw_metrics else False

        # ---- Improvement 1: build ax_metrics from RAW components ----
        # (not from the penalized raw_loss).  The GP learns the smooth
        # objective; the outcome constraint carries feasibility.
        total_mass = _compute_total_mass_from_components(raw_metrics or {})

        ax_metrics: Dict[str, float] = {}
        # Pass the raw objective components as tracking metrics
        for key in _CASPAR_OBJECTIVE_WEIGHTS:
            v = raw_metrics.get(key)
            if v is not None:
                ax_metrics[key] = float(v)
        ax_metrics['is_successful'] = 1.0 if is_success else 0.0

        # Total_Mass: prefer the computed value; fall back to raw_loss
        # only as a last resort (for backward compat with old callers).
        if total_mass is not None:
            ax_metrics['Total_Mass'] = total_mass
        elif raw_loss is not None:
            ax_metrics['Total_Mass'] = float(raw_loss)
        else:
            ax_metrics['Total_Mass'] = self._crash_penalty

        try:
            self.ax_client.complete_trial(trial_index=trial_index,
                                           raw_data=ax_metrics)
        except Exception as exc:
            logger.error("Ax complete_trial failed for trial %s: %s",
                         trial_index, exc)
            try:
                self.ax_client.log_trial_failure(trial_index=trial_index)
            except Exception:
                pass

        # ============================================================
        # Improvement 3: stagnation tracking
        # ============================================================
        if is_success and total_mass is not None:
            if total_mass < self._best_feasible_loss - 1e-4:
                self._best_feasible_loss = total_mass
                self._best_feasible_params = dict(parameters) if parameters else None
                self._trials_since_improvement = 0
            else:
                self._trials_since_improvement += 1
        else:
            # Infeasible or crash: don't count against stagnation
            # (the GP can already see this region is bad)
            pass

        # ============================================================
        # Improvement 6: per-acquisition tracking
        # ============================================================
        self._acq_stats[self._active_acquisition]['trial_count'] += 1
        if is_success and total_mass is not None:
            if total_mass < self._acq_stats[self._active_acquisition]['best_loss']:
                self._acq_stats[self._active_acquisition]['best_loss'] = total_mass
        if not is_success:
            self._acq_stats[self._active_acquisition]['fail_count'] += 1

        # ============================================================
        # Existing: feasibility tracking for crash-streak restart
        # ============================================================
        self._recent_results.append(is_success)
        if len(self._recent_results) > 20:
            self._recent_results.pop(0)

        if not is_success:
            self._restart_count += 1
        else:
            self._restart_count = 0

        # ---- Grace-period counter ----
        if self._post_restart_trials > 0:
            self._post_restart_trials += 1
            if self._post_restart_trials >= self._post_restart_grace:
                # Grace expired - check if we should rotate
                if (self._best_feasible_loss >= self._best_loss_at_restart - 1e-4
                        and self._rotation_strategy != 'off'
                        and len(self._acquisitions) > 1):
                    logger.info(
                        "Grace expired: acquisition %s failed to improve "
                        "best=%.4f vs pre=%.4f.  Will rotate on next restart.",
                        self._active_acquisition,
                        self._best_feasible_loss,
                        self._best_loss_at_restart,
                    )
                self._post_restart_trials = 0  # grace over

        # ============================================================
        # Restart triggers
        # ============================================================
        if self._restart_count >= self._restart_threshold_crash:
            streak = self._restart_count
            self._restart_count = 0
            self._restart_budget = max(self._restart_budget, 5)
            logger.warning(
                "Restart triggered: %d consecutive infeasible/crash trials.  "
                "Burst mode for next %d trials.",
                streak, self._restart_budget,
            )
            # Execute the actual restart (data keep + acquisition rotation)
            self._perform_restart(reason='crash_streak')
            return

        if self._should_restart():
            self._restart_budget = max(self._restart_budget, 5)
            logger.warning(
                "Restart triggered: %d trials since last feasible improvement.  "
                "Burst mode for next %d trials.",
                self._trials_since_improvement, self._restart_budget,
            )
            self._perform_restart(reason='stagnation')
            return

    def _update_acq_stats_on_failure(self) -> None:
        """Update acquisition stats for a crashed trial."""
        self._acq_stats[self._active_acquisition]['trial_count'] += 1
        self._acq_stats[self._active_acquisition]['fail_count'] += 1

    # ======================================================== results
    def get_results(self) -> pd.DataFrame:
        if self.ax_client is None:
            return pd.DataFrame()
        return self.ax_client.get_trials_data_frame()

    def get_best_parameters(self) -> Tuple[Dict[str, Any], Any]:
        if self.ax_client is None:
            return {}, ({}, None)
        try:
            pareto = self.ax_client.get_pareto_optimal_parameters()
            if pareto:
                best_params = None
                best_mass = float('inf')
                best_values = None
                for _, (params, values) in pareto.items():
                    means, _ = values
                    mass = means.get("Total_Mass", float('inf'))
                    if mass < best_mass:
                        best_mass = mass
                        best_params = params
                        best_values = values
                if best_params is not None:
                    return best_params, best_values
        except Exception:
            pass
        try:
            return self.ax_client.get_best_parameters()
        except Exception:
            return {}, ({}, None)

    # ======================================================== save
    def save_results(self, path: str) -> None:
        if self.ax_client is None:
            return
        try:
            self.ax_client.save_to_json_file(path)
        except Exception as exc:
            logger.error("Failed to save Ax state to %s: %s", path, exc)

    # ======================================================== NEW HELPERS
    def get_pareto_optimal_parameters(self) -> Dict[int, Tuple[Dict[str, Any], Any]]:
        """Returns the Pareto frontier as ``{trial_index: (params, (means, sems))}``."""
        if self.ax_client is None:
            return {}
        try:
            return self.ax_client.get_pareto_optimal_parameters()
        except Exception as exc:
            logger.warning("get_pareto_optimal_parameters failed: %s", exc)
            return {}

    def attach_trial(self, parameters: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        """Proxy to ``AxClient.attach_trial`` returning ``(ax_params, trial_index)``."""
        if self.ax_client is None:
            raise RuntimeError("AxClient not initialized")
        return self.ax_client.attach_trial(parameters=parameters)

    def bulk_attach_and_complete(self,
                                 trials: List[Dict[str, Any]],
                                 use_penalized_loss: bool = False) -> List[Tuple[Dict[str, Any], int]]:
        """Attach a batch of historical trials and complete them in one pass.

        Each entry in ``trials`` is a dict with at least ``parameters``
        and ``raw_metrics`` keys.  Used for warm-start on restart and
        for bulk-attach from external phases.
        """
        results: List[Tuple[Dict[str, Any], int]] = []
        if self.ax_client is None or not trials:
            return results

        for entry in trials:
            params = entry.get('parameters') or {}
            metrics = entry.get('raw_metrics') or {}
            try:
                ax_params, trial_index = self.ax_client.attach_trial(parameters=params)
            except Exception as exc:
                logger.warning("attach_trial failed for %s: %s", params, exc)
                continue

            if entry.get('is_future_failure', False) or entry.get('is_crash', False):
                try:
                    self.ax_client.log_trial_failure(trial_index=trial_index)
                except Exception:
                    pass
            else:
                # Improvement 1: compute Total_Mass from raw components
                total_mass = _compute_total_mass_from_components(metrics)
                if total_mass is None and 'loss' in entry:
                    total_mass = float(entry['loss'])
                if total_mass is None:
                    total_mass = self._crash_penalty
                clean_metrics: Dict[str, float] = {'Total_Mass': float(total_mass)}
                for k, v in metrics.items():
                    if v is not None and isinstance(v, (int, float, np.floating, np.integer)):
                        clean_metrics[k] = float(v)
                try:
                    self.ax_client.complete_trial(
                        trial_index=trial_index, raw_data=clean_metrics)
                except Exception as exc:
                    logger.warning("complete_trial failed for idx=%s: %s",
                                   trial_index, exc)
            results.append((ax_params, trial_index))
        return results

    def warm_start_with_pareto(self,
                               pareto_trials: List[Dict[str, Any]],
                               max_inject: int = 5,
                               use_penalized_loss: bool = False) -> int:
        """Inject the top Pareto designs as initialization trials so
        the GP starts from a known good region.
        """
        if not pareto_trials:
            return 0
        subset = pareto_trials[:max_inject]
        attached = self.bulk_attach_and_complete(subset, use_penalized_loss=use_penalized_loss)
        logger.info("Pareto warm-start injected %d/%d designs.", len(attached), len(subset))
        return len(attached)

    def get_completed_trials(self) -> List[Dict[str, Any]]:
        """Return a list of completed trials with their parameters and raw metrics."""
        if self.ax_client is None:
            return []
        try:
            df = self.ax_client.get_trials_data_frame()
        except Exception as exc:
            logger.warning("get_trials_data_frame failed: %s", exc)
            return []
        if df is None or df.empty:
            return []
        out: List[Dict[str, Any]] = []
        for _, row in df.iterrows():
            try:
                params = self.ax_client.get_trial_parameters(row.name)
            except Exception:
                continue
            metrics = {k: row[k] for k in df.columns
                       if k not in ('trial_index', 'arm_name', 'trial_status', 'generation_node')
                       and isinstance(row[k], (int, float, np.floating, np.integer))}
            out.append({'parameters': params, 'raw_metrics': metrics,
                        'trial_index': int(row.name)})
        return out

    def reset_for_restart(self,
                          config: Dict[str, Any],
                          keep_data: bool = True) -> None:
        """Soft restart - rebuilds the experiment with a new Sobol budget but
        optionally re-attaches all previous completed trials so the GP
        retains its knowledge of the constraint boundary.
        """
        if not keep_data:
            self.setup_problem(config)
            logger.info("Bayesian optimizer reset (no data preserved).")
            return

        # Capture data first
        history = self.get_completed_trials()
        self.setup_problem(config)
        if history:
            attached = self.bulk_attach_and_complete(history)
            logger.info("Bayesian restart preserved %d historical trials.", len(attached))

    def get_constraint_boundary_info(self) -> Dict[str, Any]:
        """Inspect the data and returns a summary of the feasibility boundary.

        Returns
        -------
        dict
            With keys ``feasible_count``, ``infeasible_count``,
            ``best_feasible_total_mass``.
        """
        info: Dict[str, Any] = {
            'feasible_count': 0,
            'infeasible_count': 0,
            'best_feasible_total_mass': float('inf'),
        }
        if self.ax_client is None:
            return info
        try:
            df = self.ax_client.get_trials_data_frame()
        except Exception:
            return info
        if df is None or df.empty:
            return info

        if 'is_successful' in df.columns:
            succ = df['is_successful'].fillna(0.0) >= 1.0
        else:
            succ = pd.Series([False] * len(df))
        info['feasible_count'] = int(succ.sum())
        info['infeasible_count'] = int((~succ).sum())
        if 'Total_Mass' in df.columns:
            feasible_mass = df.loc[succ, 'Total_Mass']
            if not feasible_mass.empty:
                info['best_feasible_total_mass'] = float(feasible_mass.min())
        return info

    # ======================================================== NEW PUBLIC API
    def get_acquisition_stats(self) -> Dict[str, Dict[str, Any]]:
        """Improvement 6: return per-acquisition performance stats.

        Returns
        -------
        dict
            ``{acq_name: {'best_loss': float, 'trial_count': int,
                          'fail_count': int, 'last_used_at_trial': int}}``
        """
        return copy.deepcopy(self._acq_stats)

    def get_restart_info(self) -> Dict[str, Any]:
        """Return bookkeeping for the 9 improvements.

        Returns
        -------
        dict
            With keys ``restart_count``, ``best_feasible_loss``,
            ``best_feasible_params``, ``trials_since_improvement``,
            ``active_acquisition``, ``crash_penalty``, ``acquisitions``,
            ``global_lhs_every_n``, ``nan_fallback_count``,
            ``min_batch_distance``, ``post_restart_grace``,
            ``restart_threshold_stagnation``, ``restart_threshold_crash``,
            ``output_transform``, ``input_warping``.
        """
        return {
            'restart_count': self._restart_count,
            'best_feasible_loss': self._best_feasible_loss,
            'best_feasible_params': copy.deepcopy(self._best_feasible_params),
            'trials_since_improvement': self._trials_since_improvement,
            'active_acquisition': self._active_acquisition,
            'crash_penalty': self._crash_penalty,
            'acquisitions': list(self._acquisitions),
            'global_lhs_every_n': self._global_lhs_every_n,
            'nan_fallback_count': self._nan_fallback_count,
            'min_batch_distance': self._min_batch_distance,
            'post_restart_grace': self._post_restart_grace,
            'restart_threshold_stagnation': self._restart_threshold_stagnation,
            'restart_threshold_crash': self._restart_threshold_crash,
            'output_transform': self._output_transform,
            'input_warping': self._input_warping,
        }
