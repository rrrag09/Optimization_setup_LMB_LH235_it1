import math
import numpy as np
from typing import Dict, Any, Optional

# ----------------------------------------------------------------------------
# Default penalty coefficients (configurable via config["constraints"]).
#
# The AugmentedLagrangian penalty reads two scalars from
# ``config['constraints']`` so the failure penalty can be retuned from
# input.txt without code edits.  Both are exposed for backward
# compatibility with prior input.txt files; ``penalty_quadratic`` is
# kept as a no-op default (no quadratic term is currently used in the
# Caspar penalty formulation).
# ----------------------------------------------------------------------------
DEFAULT_PENALTY_QUADRATIC: float = 10.0
DEFAULT_PENALTY_LINEAR:    float = 100.0


def _penalty_coefficients(config: Dict[str, Any]) -> Dict[str, float]:
    """
    Read penalty coefficients from ``config['constraints']`` with
    fall-back to the module-level defaults.  Returns a dict with
    ``penalty_quadratic`` and ``penalty_linear`` keys.
    """
    c = config.get('constraints', {}) if config else {}
    return {
        'penalty_quadratic': float(c.get('penalty_quadratic', DEFAULT_PENALTY_QUADRATIC)),
        'penalty_linear':    float(c.get('penalty_linear',    DEFAULT_PENALTY_LINEAR)),
    }


def calculate_loss(metrics: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, float]:
    """
    Calculates the penalty function combining objectives and constraints.

    Penalty coefficients are read from ``config['constraints']`` under the
    keys ``penalty_quadratic`` (default 10.0) and ``penalty_linear``
    (default 100.0).  These drive the simulation-failure penalty:

        failure penalty      = penalty_linear * 10.0 * v_succ

    The piston-row-count hard penalty (10000) and the revolution
    multiplier (1.0 + 0.10 * missed) are Caspar-specific safety nets
    and are kept UNCHANGED.
    """
    base = 0.0
    if metrics.get('Mechanical_Power_Loss') is not None:
        base += 0.50 * metrics['Mechanical_Power_Loss']
    if metrics.get('CF_Case') is not None:
        base += 0.25 * metrics['CF_Case']
    if metrics.get('Max_Piston_Contact_Pressure') is not None:
        base += 0.25 * metrics['Max_Piston_Contact_Pressure']

    coefs = _penalty_coefficients(config)
    penalty = 0.0

    is_successful = metrics.get('is_successful', 1.0)
    v_succ = max(0.0, 1.0 - float(is_successful))
    if v_succ > 0:
        penalty += coefs['penalty_linear'] * 10.0 * v_succ

    # Piston Row Count Penalty  (Caspar-specific safety net - unchanged)
    row_count = metrics.get('Piston_Txt_Row_Count', 360)
    if row_count < 360:
        penalty += 10000.0

    total_loss = base + penalty

    # Revolution penalty multiplier  (Caspar-specific safety net - unchanged)
    target_revs = metrics.get('Target_Revolutions', 5)
    completed_revs = metrics.get('Completed_Revolutions', 5)

    if completed_revs < target_revs:
        missed_revs = target_revs - completed_revs
        # 1 missed = 10% (1.1x), 2 missed = 20% (1.2x), etc.
        multiplier = 1.0 + (0.10 * missed_revs)
        total_loss = total_loss * multiplier

    return {
        'base': base,
        'penalty': penalty,
        'P_feas': 1.0 if penalty == 0 else 0.0,
        'loss': total_loss
    }

class AugmentedLagrangian:
    """
    Thin wrapper that exposes the cost function as a class so the rest
    of the codebase (e.g. ``main.py``, ``plot_optimization_history``)
    can call ``instance.calculate_penalty(metrics)`` without changes.

    The penalty coefficients are read once at construction time from
    ``config['constraints']``; pass ``config=None`` to use defaults.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        coefs = _penalty_coefficients(config or {})
        self.penalty_quadratic: float = coefs['penalty_quadratic']
        self.penalty_linear:    float = coefs['penalty_linear']

    def calculate_penalty(self, metrics: Dict[str, Any]) -> float:
        res = calculate_loss(metrics, self.config)
        return res['loss']

def get_raw_metrics(metrics: Dict[str, Any], parameters: Optional[Dict[str, Any]], config: Dict[str, Any]) -> Dict[str, Any]:
    raw_results = {}
    if not metrics:
        return {"is_successful": 0.0, "is_crash": True}

    for k, v in metrics.items():
        if v is not None:
            raw_results[k] = float(v)

    if metrics.get('Mechanical_Power_Loss') is None:
        raw_results["is_crash"] = True
        return raw_results
    else:
        raw_results["is_crash"] = False

    raw_results["is_successful"] = 1.0

    return raw_results
