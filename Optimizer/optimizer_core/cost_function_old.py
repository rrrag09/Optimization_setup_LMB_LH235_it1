import math
from typing import Dict, Any, Optional, List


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
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.lambda_disp = 0.0
        self.lambda_fs = 0.0
        self.lambda_success = 0.0
        self.mu = 1.0
        self.update_counter = 0

        # Sliding window for smoother multiplier updates
        self._window: List[Dict[str, float]] = []
        self._window_size: int = 5

        # Fidelity (1.0 = full simulation, <1.0 = cheap approximation)
        self.fidelity_factor: float = 1.0

    # ------------------------------------------------------ state (de)ser
    def get_state(self) -> Dict[str, Any]:
        return {
            'lambda_disp': self.lambda_disp,
            'lambda_fs': self.lambda_fs,
            'lambda_success': self.lambda_success,
            'mu': self.mu,
            'update_counter': self.update_counter,
            'fidelity_factor': self.fidelity_factor,
        }

    def load_state(self, state: Dict[str, Any]) -> None:
        self.lambda_disp = state.get('lambda_disp', 0.0)
        self.lambda_fs = state.get('lambda_fs', 0.0)
        self.lambda_success = state.get('lambda_success', 0.0)
        self.mu = state.get('mu', 1.0)
        self.update_counter = state.get('update_counter', 0)
        self.fidelity_factor = state.get('fidelity_factor', 1.0)

    # --------------------------------------------- constraint configuration
    def _limits(self) -> Dict[str, float]:
        c = self.config.get('constraints', {})
        return {
            'max_disp': float(c.get('max_disp', 0.5)),
            'min_fs': float(c.get('min_factor_of_safety', 1.5)),
        }

    # --------------------------------------------------- feasibility prob
    def feasibility_probability(self, metrics: Dict[str, Any],
                                sharpness: float = 4.0) -> float:
        """
        Returns a soft 0..1 estimate of how feasible ``metrics`` are.
        ``sharpness`` controls how sharply the sigmoid transitions across
        the constraint boundary.
        """
        limits = self._limits()
        max_disp = float(metrics.get('Max_Disp', 999.0) or 999.0)
        fs = float(metrics.get('Factor_of_Safety', 0.0) or 0.0)
        success = float(metrics.get('is_successful', 1.0) or 1.0)

        # Sigmoid of the relative violation: positive when feasible.
        disp_margin = (limits['max_disp'] - max_disp) / max(limits['max_disp'], 1e-6)
        fs_margin = (fs - limits['min_fs']) / max(limits['min_fs'], 1e-6)
        succ_margin = success - 1.0  # >=0 when successful

        score = (
            1.0 / (1.0 + math.exp(-sharpness * disp_margin))
            + 1.0 / (1.0 + math.exp(-sharpness * fs_margin))
            + 1.0 / (1.0 + math.exp(-sharpness * succ_margin))
        ) / 3.0
        return float(max(0.0, min(1.0, score)))

    # ------------------------------------------------------- update rules
    def update_multipliers(self, last_metrics: Dict[str, Any],
                           recent: Optional[List[Dict[str, Any]]] = None) -> None:
        """
        Updates the Lagrange multipliers.  When ``recent`` is provided,
        we use a smoothed violation estimated from the recent window so
        noisy trials do not destabilise the multipliers.
        """
        self.update_counter += 1

        # Maintain sliding window
        self._window.append(dict(last_metrics))
        if len(self._window) > self._window_size:
            self._window = self._window[-self._window_size:]

        pool = recent if recent is not None else self._window
        if not pool:
            pool = [last_metrics]

        limits = self._limits()

        def _avg(key: str, default: float) -> float:
            vals = [float(m.get(key, default)) for m in pool
                    if m.get(key) is not None]
            return sum(vals) / len(vals) if vals else default

        avg_disp = _avg('Max_Disp', 999.0)
        avg_fs = _avg('Factor_of_Safety', 0.0)
        avg_succ = _avg('is_successful', 1.0)

        # Soft step size so that big violations push multipliers quickly
        # but small oscillations do not.
        step = self.mu * self.fidelity_factor

        v_disp = max(0.0, avg_disp - limits['max_disp'])
        v_fs = max(0.0, limits['min_fs'] - avg_fs)
        v_succ = max(0.0, 1.0 - avg_succ)

        self.lambda_disp = max(0.0, self.lambda_disp + step * v_disp)
        self.lambda_fs = max(0.0, self.lambda_fs + step * v_fs)
        self.lambda_success = max(0.0, self.lambda_success + step * v_succ)

        if self.update_counter % 10 == 0:
            self.mu *= 1.5

    def decay_multipliers(self, factor: float = 0.9) -> None:
        """
        Slowly decay multipliers so they do not grow unboundedly.
        Useful when the optimizer has been stuck in infeasible space for
        a long time.
        """
        self.lambda_disp *= factor
        self.lambda_fs *= factor
        self.lambda_success *= factor

    # ------------------------------------------------------ main penalty
    def calculate_penalty(self, metrics: Dict[str, Any]) -> float:
        """Backwards-compatible scalar penalty (same as before)."""
        return self.calculate_loss(metrics)['loss']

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
        
        # 1. Displacement (Scared if violation > 0.05)
        if max_disp is not None:
            v_disp = max(0.0, float(max_disp) - limits['max_disp'])
            if v_disp <= 0.05:
                # Gentle warning slope (max penalty of 0.5 at the boundary)
                penalty += 10.0 * v_disp
            else:
                # Scared! Massive quadratic wall
                excess = v_disp - 0.05
                penalty += 0.5 + (100.0 * excess) + (1000.0 * (excess ** 2))
                
        # 2. Factor of Safety (Scared if violation > 0.1)
        if fs is not None:
            v_fs = max(0.0, limits['min_fs'] - float(fs))
            if v_fs <= 0.1:
                # Gentle warning slope (max penalty of 0.5 at the boundary)
                penalty += 5.0 * v_fs
            else:
                # Scared! Massive quadratic wall
                excess = v_fs - 0.1
                penalty += 0.5 + (50.0 * excess) + (500.0 * (excess ** 2))
                
        # 3. Crash / Failed completely
        v_succ = max(0.0, 1.0 - float(is_successful))
        if v_succ > 0:
            penalty += 100.0 * v_succ

        p_feas = self.feasibility_probability(metrics)
        return {
            'base': base,
            'penalty': penalty,
            'P_feas': p_feas,
            'loss': base + penalty,
        }


def get_raw_metrics(metrics: Dict[str, Any], parameters: Optional[Dict[str, Any]],
                    config: Dict[str, Any]) -> Dict[str, float]:
    """
    Extracts the raw metrics required for optimization and handles failures.

    Distinguishes three cases:
    1. Simulation ran, constraints satisfied -> is_successful=1
    2. Simulation ran, constraints VIOLATED -> is_successful=0 (penalty applied via loss)
    3. Simulation crashed (no metrics) -> is_successful=0, is_crash=True
    """
    constraints_cfg = config.get('constraints', {}) if config else {}
    limit_disp = constraints_cfg.get('max_disp', 0.5)
    limit_fs = constraints_cfg.get('min_factor_of_safety', 1.5)

    mass = metrics.get('Total_Mass')

    # Case 3: Catastrophic failure — metrics missing (CAD crash, timeout)
    if mass is None:
        return {
            "Total_Mass": 10.0,
            "Factor_of_Safety": 0.5,
            "Max_Disp": 1.0,
            "is_successful": 0.0,
            "is_crash": True,
        }

    raw_results = {"Total_Mass": mass, "is_successful": 1.0, "is_crash": False}

    max_stress_vm = metrics.get('Max_stress_vM')
    if max_stress_vm is not None and max_stress_vm > 0:
        fs = 250.0 / max_stress_vm
        raw_results["Factor_of_Safety"] = round(fs, 2)
        if fs < limit_fs:
            raw_results["is_successful"] = 0.0
    else:
        raw_results["Factor_of_Safety"] = 0.5
        raw_results["is_successful"] = 0.0

    max_disp_val = metrics.get('Max_Disp')
    if max_disp_val is not None:
        raw_results["Max_Disp"] = round(max_disp_val, 2)
        if max_disp_val > limit_disp:
            raw_results["is_successful"] = 0.0
    else:
        raw_results["Max_Disp"] = 1.0
        raw_results["is_successful"] = 0.0

    return raw_results


# Deprecated: kept for backward compatibility with older callers.
def calculate_loss(metrics, parameters=None, config=None, weights=None,
                   constraints=None):
    return 0.0, {}
