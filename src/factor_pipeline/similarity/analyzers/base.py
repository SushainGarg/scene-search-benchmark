"""Analyzer interface and neighbour-graph helpers."""

from abc import ABC , abstractmethod
import numpy as np
from factor_pipeline.similarity.backends.base import SimilarityBackend


def neighbours_without_self(nn):
    """Neighbour indexes and distances with each item's own entry removed (keeping k columns)."""
    indexes, distances = np.asarray(nn["indexes"]), np.asarray(nn["distances"])
    is_self = indexes == np.arange(len(indexes))[:, None]
    keep = ~is_self
    keep[~is_self.any(axis=1), -1] = False
    return indexes[keep].reshape(len(indexes), -1), distances[keep].reshape(len(indexes), -1)

class SimilarityAnalyzer(ABC):
    """
    Converts backend similarity strucutre
    into desirable components
    """
    
    def __init__(self , backend: SimilarityBackend):
        """Keep the backend whose neighbour graph is analysed."""
        self.backend = backend
    
    @abstractmethod
    def run(self, config: dict | None = None) -> dict:
        """
        run Analysing Metric passed for Execution
        """
        pass
    