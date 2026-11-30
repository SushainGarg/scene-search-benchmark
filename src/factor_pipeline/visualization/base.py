"""Visualiser interface for factorisation results (factors, manifolds, clusters)."""

from abc import ABC , abstractmethod
import numpy as np
from factor_pipeline.factorization.factor import Factor

def Visualiser(ABC):
    """
    Base class for defining visulisation artefacts
    """
    
    def __init__(self, factor: Factor):
        pass
    
    @abstractmethod
    def plot_factor(self, factor: Factor):
        pass
    
    @abstractmethod
    def plot_manifold(self, Z: np.ndarray , factor: Factor):
        pass
    
    @abstractmethod
    def plot_cluster(
        self,
        Z: np.ndarray,
        labels: np.ndarray,
        factor: Factor):
        pass