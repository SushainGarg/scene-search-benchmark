"""
Abstract base class for factorization methods.

Defines the interface for dimensionality reduction and factor extraction
methods such as PCA, NMF, ICA, etc.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List

import numpy as np

from factor_pipeline.factorization.factor import Factor


class Factoriser(ABC):
    """
    Abstract base class for factorization/dimensionality reduction.
    
    Provides a unified interface for learning latent factors from
    embedding vectors. Supports fit/transform pattern and factor
    extraction for interpretability.
    
    Args:
        **params: Algorithm-specific parameters stored in self.params
        
    Example:
        >>> factoriser = PCAFactoriser(n_components=50)
        >>> factoriser.fit(embeddings)
        >>> activations = factoriser.transforms(embeddings)
        >>> factors = factoriser.extract_factors()
    """
    
    def __init__(self, **params: Any):
        """
        Initialize factoriser with algorithm parameters.
        
        Args:
            **params: Algorithm-specific keyword arguments
        """
        self.params: Dict[str, Any] = params
    
    @abstractmethod
    def fit(self, X: np.ndarray) -> None:
        """
        Learn factor structure from embeddings.
        
        Args:
            X: Array of shape [N, D] containing N embeddings of dimension D
        """
        pass
    
    @abstractmethod
    def transforms(self, X: np.ndarray) -> np.ndarray:
        """
        Project embeddings into factor space.
        
        Args:
            X: Array of shape [N, D] containing embeddings
            
        Returns:
            Array of shape [N, K] with factor activations for K factors
        """
        pass
    
    @abstractmethod
    def extract_factors(self) -> List[Factor]:
        """
        Extract discovered factors as Factor objects.
        
        Returns:
            List of Factor objects with direction vectors and metadata
        """
        pass