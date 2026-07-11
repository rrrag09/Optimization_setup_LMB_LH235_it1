from typing import Dict, Any
from optimizer_core.optimizers.base_optimizer import BaseOptimizer
from optimizer_core.optimizers.bayesian_optimizer import BayesianOptimizerStrategy
from optimizer_core.optimizers.hybrid_optimizer import HybridAdaptiveOptimizerStrategy


def get_optimizer(config: Dict[str, Any]) -> BaseOptimizer:
    """
    Factory function to return the correct optimizer strategy
    based on the configuration.

    Selection priority:
    1. New toggle system (optimizers dict with 0/1 flags)
    2. Explicit ``algorithm`` key in config
    3. Fallback to bayesian

    Supported algorithms
    --------------------
    * ``bayesian``           - Multi-objective Ax/BoTorch (qLogEHVI / SAASBO)
    * ``hybrid_adaptive``    - Nevergrad-based CMA/DE/NGOpt ensemble with
      warm-start injection and adaptive restarts.
    """
    opt_config = config.get('optimization', {})
    optimizers = opt_config.get('optimizers', {})

    # Priority 1: New Toggle System (1 = active, 0 = inactive)
    if optimizers:
        if optimizers.get('hybrid_adaptive') == 1:
            return HybridAdaptiveOptimizerStrategy()
        if optimizers.get('bayesian') == 1:
            return BayesianOptimizerStrategy()

    # Priority 2: Fallback to old 'algorithm' key
    algorithm = str(opt_config.get('algorithm', 'bayesian')).lower()

    if algorithm == 'bayesian':
        return BayesianOptimizerStrategy()
    if algorithm == 'hybrid_adaptive':
        return HybridAdaptiveOptimizerStrategy()
    raise ValueError(
        f"Unknown optimization algorithm '{algorithm}'. "
        f"Must be 'bayesian' or 'hybrid_adaptive'.")

