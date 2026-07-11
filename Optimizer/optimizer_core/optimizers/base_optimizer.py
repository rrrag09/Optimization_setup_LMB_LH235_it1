import abc
import pandas as pd
from typing import Dict, Any, Tuple, Optional

class BaseOptimizer(abc.ABC):
    """
    Abstract Base Class for optimization strategies.
    Defines the required methods for any optimization backend.
    """

    @abc.abstractmethod
    def setup_problem(self, config: Dict[str, Any]) -> None:
        """
        Initializes the optimization problem based on the configuration.
        """
        pass

    @abc.abstractmethod
    def ask(self, batch_size: int) -> Tuple[Dict[int, Dict[str, Any]], bool]:
        """
        Requests the next batch of trials to evaluate.

        Returns:
            Tuple containing:
            - Dict mapping trial indices to parameter dictionaries.
            - Boolean indicating if the optimization is complete.
        """
        pass

    @abc.abstractmethod
    def tell(self, trial_index: int, parameters: Dict[str, Any], raw_metrics: Dict[str, float] = None, raw_loss: float = None, is_future_failure: bool = False) -> None:
        """
        Provides the optimizer with the result of a trial.

        Args:
            trial_index: The index of the evaluated trial.
            parameters: The parameters used in the trial.
            raw_metrics: Dictionary of raw multi-objective metrics.
            raw_loss: The single-score objective value (loss).
            is_future_failure: If the evaluation failed unexpectedly.
        """
        pass

    @abc.abstractmethod
    def get_results(self) -> pd.DataFrame:
        """
        Returns the history of evaluated trials as a pandas DataFrame.
        """
        pass

    @abc.abstractmethod
    def get_best_parameters(self) -> Tuple[Dict[str, Any], Any]:
        """
        Returns the best found parameters and their objective value.
        """
        pass

    @abc.abstractmethod
    def save_results(self, path: str) -> None:
        """
        Saves the optimization results to a file.
        """
        pass
