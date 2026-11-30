"""
Abstract base class for manifold learning methods.

Defines the interface for learning low-dimensional manifold representations
of embedding vectors, such as UMAP, t-SNE, Isomap, etc.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np

from factor_pipeline.factorization.factor import Factor


class ManifoldBuilder(ABC):
    """
    Abstract base class for manifold learning algorithms.
    
    Provides a unified interface for constructing low-dimensional
    manifold representations of high-dimensional embedding spaces.
    Optionally builds representations conditioned on specific factors.
    
    Args:
        **params: Algorithm-specific parameters stored in self.params
        
    Example:
        >>> manifold = UMAPManifold(n_components=2, n_neighbors=15)
        >>> manifold.build(embeddings)
        >>> coords_2d = manifold.embedding()
        >>> graph = manifold.graph()  # KNN graph if available
    """

    def __init__(self, **params: Any):
        """
        Initialize manifold builder with algorithm parameters.
        
        Args:
            **params: Algorithm-specific keyword arguments
        """
        self.params: Dict[str, Any] = params

    @abstractmethod
    def build(self, X: np.ndarray, factor: Optional[Factor] = None) -> None:
        """
        Construct the manifold representation.
        
        Args:
            X: Array of shape [N, D] containing embeddings
            factor: Optional Factor to condition the manifold on
        """
        pass

    @abstractmethod
    def embedding(self) -> np.ndarray:
        """
        Return the low-dimensional coordinates.
        
        Returns:
            Array of shape [N, n_components] with manifold coordinates
        """
        pass

    @abstractmethod
    def graph(self) -> Optional[Any]:
        """
        Return the underlying graph structure if available.
        
        Returns:
            Graph object (e.g., sparse matrix, NetworkX graph) or None
            if the algorithm doesn't construct a graph
        """
        pass