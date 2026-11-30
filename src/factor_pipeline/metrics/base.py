"""Metric interface."""

from abc import ABC , abstractmethod
from typing import Any

class Metric(ABC):
    """
    Base Class for any evaluation metric
    pure function over inputs -> f(i)
    """
    @abstractmethod
    def compute(self, data: Any) -> Any:
        """Compute the metric from a dict of inputs and return a dict of results."""
        pass
    
    
