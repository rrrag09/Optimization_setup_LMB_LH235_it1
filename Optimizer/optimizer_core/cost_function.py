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
DEFAULT_PENALTY_QUADRATIC: float = 1
DEFAULT_PENALTY_LINEAR:    float = 1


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

    The wear depth is penalized if it exceeds 5.0 before being normalized.
    The revolution multiplier (1.0 + 0.10 * missed) is a Caspar-specific safety net
    and is kept UNCHANGED.
    """
    base = 0.0
    
    total_powerloss = metrics.get('Total_powerloss')
    wear_depth = metrics.get('Wear_depth')
    
    # Baseline Normalization (divide by 1 for now)
    norm_powerloss = (total_powerloss / 11718) if total_powerloss is not None else None
    
    if norm_powerloss is not None:
        base += 0.50 * norm_powerloss
    if wear_depth is not None:
        limit = 5.0
        if wear_depth > limit:
            excess = wear_depth - limit
            penalized_wear = wear_depth + excess
        else:
            penalized_wear = wear_depth
            
        norm_wear = penalized_wear / 1.0
        base += 0.50 * norm_wear

    coefs = _penalty_coefficients(config)
    penalty = 0.0

    total_loss = base + penalty

    target_revs = metrics.get('Target_Revolutions', 5)
    completed_revs = metrics.get('Completed_Revolutions', 5)
    trial_index = int(metrics.get('trial_index', 1))

    p_feas = 1.0 if penalty == 0 else 0.0

    if completed_revs < target_revs:
        # User requested penalty based on iteration number
        if trial_index <= 10:
            total_loss = 10.0
        else:
            total_loss = float(trial_index)
        p_feas = 0.0

    return {
        'base': base,
        'penalty': penalty,
        'P_feas': p_feas,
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

    if metrics.get('Total_powerloss') is None or metrics.get('Wear_depth') is None:
        raw_results["is_crash"] = True
        return raw_results
    else:
        raw_results["is_crash"] = False

    target_revs = raw_results.get('Target_Revolutions', 5.0)
    completed_revs = raw_results.get('Completed_Revolutions', 5.0)
    
    if completed_revs < target_revs:
        raw_results["is_successful"] = 0.0
    else:
        raw_results["is_successful"] = 1.0

    return raw_results
