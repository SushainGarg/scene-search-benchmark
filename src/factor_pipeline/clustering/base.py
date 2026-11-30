"""
Abstract base class for clustering algorithms.

Defines the interface for clustering embedding vectors. Implementations
can include HDBSCAN, K-Means, Spectral Clustering, etc.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict

import numpy as np


class Clusterer(ABC):
    """
    Abstract base class for clustering algorithms.
    
    Provides a unified interface for clustering embedding vectors
    into groups based on similarity. Supports both hard clustering
    (discrete labels) and soft clustering (probability distributions).
    
    Args:
        **params: Algorithm-specific parameters stored in self.params
        
    Example:
        >>> clusterer = HDBSCANClusterer(min_cluster_size=15)
        >>> clusterer.fit(embeddings)
        >>> labels = clusterer.labels()
        >>> probabilities = clusterer.soft_labels()
    """
    
    def __init__(self, **params: Any):
        """
        Initialize clusterer with algorithm parameters.
        
        Args:
            **params: Algorithm-specific keyword arguments
        """
        self.params: Dict[str, Any] = params
    
    @abstractmethod
    def labels(self) -> np.ndarray:
        """
        Return hard cluster assignments.
        
        Returns:
            1D array of cluster labels. Use -1 for outliers/noise
            if the algorithm supports outlier detection.
        """
        pass
    
    @abstractmethod
    def soft_labels(self) -> np.ndarray:
        """
        Return soft cluster assignments or membership probabilities.
        
        Returns:
            Array of shape [N, K] with membership probabilities for
            K clusters, or [N] with cluster membership confidence scores.
        """
        pass